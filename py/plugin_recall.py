"""Shared recall policy for DSH turns, the test bench, and offline evaluation."""
from __future__ import annotations

import inspect
import logging
from contextlib import contextmanager, nullcontext


@contextmanager
def read_only(store):
    if hasattr(store, "read_snapshot"):
        with store.read_snapshot():
            yield
        return
    previous = store.conn.execute("PRAGMA query_only").fetchone()[0]
    store.conn.execute("PRAGMA query_only = ON")
    try:
        yield
    finally:
        store.conn.execute(f"PRAGMA query_only = {int(previous)}")


class _LegacyReadView:
    """Suppress the empty-query audit in external backends predating audit_gap."""

    def __init__(self, store):
        self._store = store

    def __getattr__(self, name):
        return getattr(self._store, name)

    def log(self, kind, memory_id, action, detail=""):
        if action != "retrieval_gap":
            self._store.log(kind, memory_id, action, detail)


def retrieve_read_only(store, query, top_k, min_vec=None):
    from memagent.retrieval import retrieve

    options = {} if top_k is None else {"top_k": top_k}
    if "audit_gap" in inspect.signature(retrieve).parameters:
        if min_vec is not None and "min_vec" in inspect.signature(retrieve).parameters:
            options["min_vec"] = min_vec
        return retrieve(store, query, boost_access=False, audit_gap=False, **options)
    return retrieve(_LegacyReadView(store), query, boost_access=False, **options)


def capture_embedding():
    try:
        from memagent.adapters.llm.embedding_trace import capture
    except ImportError:
        return nullcontext()
    return capture()


def recall(store, query, *, top_k=None, max_chars=800, min_vec=None, min_skill=None, gate=True):
    from memagent.retrieval import build_context

    with read_only(store):
        with capture_embedding() as embedding:
            hits = retrieve_read_only(store, query, top_k, min_vec=min_vec)
        raw_count = len(hits)
        gate_fn = None
        if gate:
            try:
                from memagent.agent.injector import recall_gate as gate_fn
            except ImportError:
                # 兼容旧后端：没有公开 recall_gate 时退回只做检索 + 预算裁剪，
                # 不让一个可选门槛把整轮召回炸掉。
                logging.getLogger(__name__).debug(
                    "recall_gate unavailable; using legacy retrieval fallback")
            if gate_fn is not None:
                hits = gate_fn(store, hits, query, top_k=top_k or 20,
                               min_vec=min_vec, min_skill=min_skill,
                               asked=None)

        try:
            from memagent.agent.injector import render_injection
        except ImportError:
            render_injection = None
        if render_injection is not None:
            context, _, selected, diagnostics = render_injection(
                store, query, hits, max_chars, include_advisory=gate_fn is not None)
        else:
            # External versions may predate rendering diagnostics or even the collector.
            selected, diagnostics = [], {}
            params = inspect.signature(build_context).parameters
            options = {}
            if "collected" in params:
                options["collected"] = selected
            if "diagnostics" in params:
                options["diagnostics"] = diagnostics
            context = build_context(hits, max_chars=max_chars, store=store, **options) if hits else ""
            if "collected" not in params:
                selected = [h for h in hits if h.text and (h.meta.get("rule_value") or h.text) in context]
            if gate_fn is not None:
                try:
                    from memagent.agent.advisory import build_advisory
                    advisory = build_advisory(store, query, selected)
                    combined = f"{context}\n\n{advisory}" if context else advisory
                    if advisory and len(combined) <= max_chars:
                        context = combined
                except Exception as exc:
                    logging.getLogger(__name__).debug("advisory skipped: %s", exc)
        selected_ids = {id(hit) for hit in selected}
        for hit in hits:
            hit.meta["injected"] = id(hit) in selected_ids

        return {
            "context": context,
            "injectedCount": len(selected),
            "rawCount": raw_count,
            "afterGateCount": len(hits) if gate_fn is not None else None,
            "embedding": embedding or None,
            # 候选 / 实际写入上下文 / 预算跳过原因；injected 只表示写进提示词，
            # 召回端无法观测模型是否采纳，不把它当“模型用了”的统计。
            "diagnostics": diagnostics,
            "hits": [
                {
                    "kind": hit.kind, "id": hit.id, "score": round(hit.score, 3),
                    "text": hit.text[:400], "vec": hit.meta.get("vec"),
                    "fts": hit.meta.get("fts"), "associated": hit.meta.get("associated"),
                    "trigger": hit.meta.get("trigger"), "successRate": hit.meta.get("success_rate"),
                    "injected": bool(hit.meta.get("injected")),
                    "truncated": bool(hit.meta.get("truncated")),
                    "skipReason": hit.meta.get("skip_reason"),
                }
                for hit in hits
            ],
        }
