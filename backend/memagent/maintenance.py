"""维护任务：嵌入回填（B5）与实体归一迁移（B2）。

约定：默认 dry-run 只出报告；apply 前自动备份并写 migration_log。
"""
from __future__ import annotations

import hashlib
import json
import math

from memagent import settings, token_usage
from memagent.adapters import llm
from memagent.consolidation.cluster import _DSU
from memagent.core.text import bigram
from memagent.core.vectors import cosine, hash_embed
from memagent.encoding.entity_resolver import normalize_entity, normalize_relation
from memagent.storage import SqliteStore
from memagent.storage import full_text
from memagent.storage.vector_search import (
    encode_embedding,
    record_vector_provenance,
    set_vector_model_state,
    vector_provenance_map,
)


def _dim_stats(vectors: list[list[float]]) -> dict[int, int]:
    stats: dict[int, int] = {}
    for v in vectors:
        stats[len(v)] = stats.get(len(v), 0) + 1
    return stats


# 嵌入模型身份探测文本：固定文本 + 同一模型 ⇒ 同一输出指纹。两个探针降低碰撞概率；
# 文本不含用户数据、不入库，只用于调用 llm.embed。
_EMBED_PROBES = (
    "memory agent embedding identity probe 记忆系统嵌入身份探针",
    "second probe for embedding fingerprint 嵌入指纹第二探针",
)

_FAILED_DETAIL_MAX = 100   # 报告里最多保留多少条失败明细（failed_count 另有全量计数）


def _finite_embedding(raw) -> list[float] | None:
    """把嵌入输出规整成有限浮点列表；空/非数值/NaN/Inf 一律 None（与检索同口径）。"""
    if raw is None or isinstance(raw, (str, bytes, bytearray)):
        return None
    try:
        vector = [float(value) for value in raw]
    except (TypeError, ValueError, OverflowError):
        return None
    if not vector:
        return None
    norm_sq = 0.0
    for value in vector:
        if not math.isfinite(value):
            return None
        norm_sq += value * value
    # 零向量/溢出向量无法参与余弦比较（检索侧 _decode 同样会拒绝），不能算成功写入。
    if not math.isfinite(norm_sq) or norm_sq <= 0.0:
        return None
    return vector


def _embedding_fingerprint(vectors: list[list[float]]) -> str:
    """由固定探针文本的输出算模型行为指纹（保留 6 位小数，容忍浮点末位抖动）。

    身份不能只看「模型名 + 维度」：同名网关模型换版本、本地换权重、或哈希兜底与
    真模型恰好同维时都区分不出来。指纹是同一探针输入的输出摘要——同模型稳定，
    换模型/换实现必变，同维不同模型由此可判。
    """
    payload = "\n".join(",".join(f"{value:.6f}" for value in vector) for vector in vectors)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _target_model_name(backend: str) -> str:
    """把嵌入后端标识映射成可读模型名（真正的区分靠 fingerprint）。"""
    if backend == "cloud":
        return settings.CLOUD_EMBED_MODEL or "cloud-embed"
    if backend == "local":
        return f"local:{settings.LLM_MODEL or 'lm-studio'}"
    return "hash-embed"


def _is_hash_fallback(text: str, vector: list[float], backend: str) -> bool:
    """识别适配层的「静默哈希兜底」：真实后端失败时 embed() 返回 hash_embed 向量。

    这是旧 reembed 最危险的盲区——兜底向量被当成成功写库，全库被悄悄降级成哈希
    嵌入，而维度统计依旧「一致」。只有 backend 不是 hash 时才判定：哈希后端本身
    返回哈希向量是正常输出，不是兜底。
    """
    if backend == "hash" or len(vector) != settings.EMBED_FALLBACK_DIM:
        return False
    try:
        return vector == hash_embed(text, settings.EMBED_FALLBACK_DIM)
    except (TypeError, ValueError):
        return False


def _probe_embedding_target() -> tuple[dict | None, str]:
    """探测「当前嵌入服务真正会产出什么」：模型名 + 维度 + 行为指纹。

    不能只信配置：适配层在云端/本地失败时会静默退哈希（见
    adapters/llm/cloud_client.py::embed / local_client.py::embed）。若探测结果就是
    哈希兜底，说明嵌入服务不可用——此时拒绝迁移（返回 None），由调用方写 error，
    绝不把整库向量换成兜底向量。离线且未配置任何真实嵌入时，哈希本身就是目标后端，
    照常返回可迁移的 hash 身份（backend == "hash"）。
    """
    vectors: list[list[float]] = []
    for text in _EMBED_PROBES:
        try:
            raw = llm.embed(text)
        except Exception as exc:  # noqa: BLE001 - 探测失败只影响迁移，不向上抛
            return None, f"嵌入服务探测失败: {exc}"
        vector = _finite_embedding(raw)
        if vector is None:
            return None, "嵌入服务返回空向量或非有限数值，拒绝迁移"
        backend = llm.embed_backend()
        if _is_hash_fallback(text, vector, backend):
            return None, (f"嵌入服务不可用（backend={backend}）：探测返回哈希兜底向量，"
                          "拒绝把整库向量静默降级为哈希嵌入")
        vectors.append(vector)
    dims = {len(vector) for vector in vectors}
    if len(dims) != 1:
        return None, f"嵌入服务对同一模型的探针返回了不一致的维度 {sorted(dims)}，拒绝迁移"
    backend = llm.embed_backend()
    target = {"model": _target_model_name(backend), "dim": dims.pop(),
              "backend": backend, "fingerprint": _embedding_fingerprint(vectors)}
    return target, ""


def _identity_label(identity: dict | None) -> str | None:
    if not identity:
        return None
    return f"{identity['model']}@{identity['dim']}#{identity['fingerprint']}"


def _same_identity(provenance: dict | None, identity: dict | None) -> bool:
    """provenance 三元组（model/dim/fingerprint）是否与目标身份完全一致。"""
    if not provenance or not identity:
        return False
    return (provenance.get("model") == identity["model"]
            and int(provenance.get("dim", -1)) == identity["dim"]
            and (provenance.get("fingerprint") or "") == identity["fingerprint"])


def _fetch_retrievable(store: SqliteStore, kind: str) -> list:
    """按 settings.RETRIEVABLE_STATUSES 取全部参与检索的行（active+pending 等）。

    旧 reembed 只处理 active，pending（试用期事实）保留旧模型向量却参与检索——同维
    换模型时它们就是静默混用的另一半。口径与 rebuild_fts 统一，排序固定为 id 升序。
    """
    repo = store.episodic if kind == "episodic" else store.semantic
    rows: list = []
    for status in settings.RETRIEVABLE_STATUSES:
        rows.extend(repo.fetch(status=status, limit=10 ** 9))
    rows.sort(key=lambda item: item.id)
    return rows


def _split_rows(rows, provenance: dict[int, dict], target: dict | None) -> dict:
    """把行分成「已被目标模型覆盖」与「待重嵌」，并统计来源分布。"""
    pending: list = []
    current = 0
    unknown = 0
    stale = 0
    no_vector = 0
    model_counts: dict[str, int] = {}
    identity_counts: dict[str, int] = {}
    for row in rows:
        prov = provenance.get(row.id)
        if not row.embedding:
            no_vector += 1
            pending.append(row)
            continue
        if prov is None:
            unknown += 1
            pending.append(row)
            continue
        label = f"{prov.get('model')}@{prov.get('dim')}#{prov.get('fingerprint') or ''}"
        identity_counts[label] = identity_counts.get(label, 0) + 1
        model_counts[prov["model"]] = model_counts.get(prov["model"], 0) + 1
        if _same_identity(prov, target):
            current += 1
        else:
            stale += 1
            pending.append(row)
    return {"pending": pending, "current": current, "unknown": unknown,
            "stale": stale, "no_vector": no_vector,
            "model_counts": model_counts, "identity_counts": identity_counts}


def _coverage_entry(split: dict, total: int) -> dict:
    return {"total": total, "covered": split["current"],
            "unknown": split["unknown"], "stale": split["stale"],
            "no_vector": split["no_vector"],
            "coverage": (split["current"] / total) if total else 1.0}


def _mixed_state(split_by_kind: dict) -> bool:
    """是否存在「无法证明全库同一模型」的状态（多种已知身份，或已知+未知并存）。"""
    identities: set[str] = set()
    unknown = 0
    for split in split_by_kind.values():
        identities.update(split["identity_counts"])
        unknown += split["unknown"]
    return len(identities) > 1 or (bool(identities) and unknown > 0)


def _embedding_text(kind: str, row) -> str:
    if kind == "episodic":
        return row.summary
    return f"{row.entity} {row.relation} {row.value}"


def _write_embedding(store: SqliteStore, kind: str, memory_id: int,
                     vector: list[float]) -> None:
    """只更新向量列（不动 FTS/其他字段）：embedding 内容未变，FTS 无同步义务。"""
    if kind == "episodic":
        store.conn.execute(
            "UPDATE episodic SET embedding=?, embedding_blob=? WHERE id=?",
            (json.dumps(vector), encode_embedding(vector), memory_id))
    else:
        store.conn.execute(
            "UPDATE semantic SET embedding=?, embedding_blob=? WHERE id=?",
            (json.dumps(vector), encode_embedding(vector), memory_id))


@token_usage.scoped("maintenance", "maintenance.reembed")
def reembed(store: SqliteStore, dry_run: bool = True, batch_size: int = 50) -> dict:
    """用当前嵌入服务重算全部可检索记忆的向量，并记录每个向量的模型来源。

    维护迁移可靠性增强（task-8）——旧实现只统计维度，有三个致命盲区：
      1. 云端/本地嵌入失败时适配层静默返回哈希兜底向量，旧实现把它当成功写库：
         全库被悄悄换成 64 维哈希、维度依旧「一致」，于是 migration_log 写 ok。
      2. 同维不同模型（例如从一个 1024 维模型换到另一个）完全不可见：旧向量与新
         向量在同一余弦空间里静默混用。
      3. embedded=0 / 有失败时，只要 after 维度仍是单值，dim_consistent=True 并记 ok。
    现在的判据：
      · 目标身份 = 真实探测（llm.embed 两次固定探针）得到的 模型名 + 维度 + 行为指纹；
        探测若命中哈希兜底（真实后端却返回哈希向量）直接拒绝迁移。
      · 每个成功写入的向量在 vector_provenance 记录 (model, dim, fingerprint)；
        失败/跳过的行保留旧记录（或保持无记录），绝不给旧向量打新模型标签。
      · 覆盖率 = 可检索行中「向量非空且 provenance 与目标一致」的比例。ok 仅当
        「零失败 且 覆盖率 == 1.0」；有失败或覆盖不足 → partial，一条都没写成 → error。
      · apply 前热备份（有待处理行时）；逐行独立提交，失败行不影响已成功行，重跑只
        处理未覆盖行（幂等重试）。迁移状态写 vector_model_state：applying/partial/
        error 期间检索闸门跳过**已知**旧模型向量，禁止静默混用。
      · dry-run 只读（仅探测嵌入 + 统计），不写向量、不写 provenance/state/log。

    batch_size 保留以兼容 CLI 调用；本实现逐行提交（中断续跑优先于批量吞吐）。
    """
    rows_by_kind = {kind: _fetch_retrievable(store, kind)
                    for kind in ("episodic", "semantic")}
    provenance = {kind: vector_provenance_map(store.conn, kind) for kind in rows_by_kind}
    target, target_error = _probe_embedding_target()
    split = {kind: _split_rows(rows, provenance[kind], target)
             for kind, rows in rows_by_kind.items()}
    totals = {kind: len(rows) for kind, rows in rows_by_kind.items()}
    total_rows = sum(totals.values())
    covered_rows = sum(split[kind]["current"] for kind in split)
    pending_rows = sum(len(split[kind]["pending"]) for kind in split)

    report = {
        "dry_run": dry_run,
        "status": "dry_run" if target is not None else "error",
        "error": target_error or None,
        "target_model": target["model"] if target else None,
        "target_dim": target["dim"] if target else None,
        "target_backend": target["backend"] if target else None,
        "target_fingerprint": target["fingerprint"] if target else None,
        "target_identity": _identity_label(target),
        "episodic_total": totals["episodic"],
        "semantic_total": totals["semantic"],
        "episodic_dims": _dim_stats([row.embedding for row in rows_by_kind["episodic"]]),
        "semantic_dims": _dim_stats([row.embedding for row in rows_by_kind["semantic"]]),
        "episodic_pending": len(split["episodic"]["pending"]),
        "semantic_pending": len(split["semantic"]["pending"]),
        "pending": pending_rows,
        "already_current": covered_rows,
        "stale": sum(split[kind]["stale"] for kind in split),
        "unknown": sum(split[kind]["unknown"] for kind in split),
        "no_vector": sum(split[kind]["no_vector"] for kind in split),
        "model_counts": {kind: split[kind]["model_counts"] for kind in split},
        "identity_counts": {kind: split[kind]["identity_counts"] for kind in split},
        "mixed_models": _mixed_state(split),
        "embedded": 0,
        "embedded_episodic": 0,
        "embedded_semantic": 0,
        "failed": [],
        "failed_count": 0,
        "coverage": (covered_rows / total_rows) if total_rows else 1.0,
        "coverage_by_kind": {kind: _coverage_entry(split[kind], totals[kind])
                             for kind in split},
        "backup_path": "",
        "migration_log_status": "",
        "retry_needed": pending_rows > 0,
        "clean": (target is not None and pending_rows == 0
                  and (covered_rows == total_rows)),
    }
    if dry_run:
        return report

    if target is None:
        # 目标身份都确定不了：一行都不写，逐行登记失败（明细限流），只写审计。
        failed: list[dict] = []
        for kind in ("episodic", "semantic"):
            for row in split[kind]["pending"]:
                if len(failed) < _FAILED_DETAIL_MAX:
                    failed.append({"kind": kind, "id": row.id, "error": target_error})
        report["failed"] = failed
        report["failed_count"] = pending_rows
        report["status"] = "error"
        report["migration_log_status"] = "error"
        report["retry_needed"] = True
        # CLI 的 apply 分支会无条件打印这些键：目标探测失败也必须给全，且不得报一致。
        rows_after = {kind: _fetch_retrievable(store, kind)
                      for kind in ("episodic", "semantic")}
        report["episodic_dims_after"] = _dim_stats(
            [row.embedding for row in rows_after["episodic"]])
        report["semantic_dims_after"] = _dim_stats(
            [row.embedding for row in rows_after["semantic"]])
        report["dims_single_valued"] = (
            len(report["episodic_dims_after"]) <= 1
            and len(report["semantic_dims_after"]) <= 1
            and 0 not in report["episodic_dims_after"]
            and 0 not in report["semantic_dims_after"])
        report["dim_consistent"] = False
        report["clean"] = False
        report["consistent"] = False
        store.log_migration(
            "reembed", "error", affected_rows=0, backup_path="",
            detail=json.dumps({"error": target_error, "target": None,
                               "pending": pending_rows,
                               "failed": pending_rows}, ensure_ascii=False))
        store.log("system", 0, "reembed",
                  f"status=error phase=identify error={str(target_error)[:120]}")
        return report

    if pending_rows:
        report["backup_path"] = store.backup("reembed")

    # 迁移开始即声明目标模型（status=applying）：检索闸门立即把已知旧模型向量排除出
    # 余弦比较；即使进程中断也停留在可识别的未收敛态，重跑可续。
    for kind in ("episodic", "semantic"):
        set_vector_model_state(store.conn, kind, target["model"], target["dim"],
                               target["fingerprint"], status="applying",
                               total=totals[kind], covered=split[kind]["current"])
    store.conn.commit()

    failures = {"episodic": 0, "semantic": 0}
    for kind in ("episodic", "semantic"):
        for row in split[kind]["pending"]:
            text = _embedding_text(kind, row)
            try:
                vector = _finite_embedding(llm.embed(text))
                if vector is None:
                    raise ValueError("嵌入服务返回空向量或非有限数值")
                if _is_hash_fallback(text, vector, llm.embed_backend()):
                    raise ValueError("嵌入服务返回哈希兜底向量（静默降级），拒绝写入")
                if len(vector) != target["dim"]:
                    raise ValueError(
                        f"向量维度 {len(vector)} 与目标维度 {target['dim']} 不一致")
                _write_embedding(store, kind, row.id, vector)
                record_vector_provenance(store.conn, kind, row.id, target["model"],
                                         target["dim"], target["fingerprint"])
                store.conn.commit()
                report["embedded"] += 1
                report["embedded_" + kind] += 1
            except Exception as exc:  # noqa: BLE001 - 单行失败不中断迁移
                try:
                    store.conn.rollback()
                except Exception:
                    pass
                failures[kind] += 1
                report["failed_count"] += 1
                if len(report["failed"]) < _FAILED_DETAIL_MAX:
                    report["failed"].append(
                        {"kind": kind, "id": row.id, "error": str(exc)})

    # 后态：重新取行 + 重算覆盖率（不信任计数器——迁移期间可能有并发写入）。
    rows_after = {kind: _fetch_retrievable(store, kind)
                  for kind in ("episodic", "semantic")}
    provenance_after = {kind: vector_provenance_map(store.conn, kind)
                        for kind in rows_after}
    split_after = {kind: _split_rows(rows, provenance_after[kind], target)
                   for kind, rows in rows_after.items()}
    coverage = {kind: _coverage_entry(split_after[kind], len(rows_after[kind]))
                for kind in rows_after}
    total_after = sum(item["total"] for item in coverage.values())
    covered_after = sum(item["covered"] for item in coverage.values())
    report["episodic_dims_after"] = _dim_stats(
        [row.embedding for row in rows_after["episodic"]])
    report["semantic_dims_after"] = _dim_stats(
        [row.embedding for row in rows_after["semantic"]])
    # 「维度一致」只在整体收敛（status=ok）时才成立：旧实现在 embedded=0/有失败时
    # 仍可能因 after 维度恰好单值而报 True，那个 True 正是 migration_log 误写 ok 的
    # 判据来源。dim_consistent 保留旧键（CLI 兼容），但不再单独代表迁移成功。
    dims_ok = (
        len(report["episodic_dims_after"]) <= 1
        and len(report["semantic_dims_after"]) <= 1
        and 0 not in report["episodic_dims_after"]
        and 0 not in report["semantic_dims_after"])
    report["dims_single_valued"] = dims_ok
    report["coverage_by_kind"] = coverage
    report["coverage"] = (covered_after / total_after) if total_after else 1.0
    report["already_current"] = covered_after
    report["stale"] = sum(item["stale"] for item in coverage.values())
    report["unknown"] = sum(item["unknown"] for item in coverage.values())
    report["no_vector"] = sum(item["no_vector"] for item in coverage.values())
    report["model_counts"] = {kind: split_after[kind]["model_counts"] for kind in split_after}
    report["identity_counts"] = {kind: split_after[kind]["identity_counts"]
                                 for kind in split_after}
    report["mixed_models"] = _mixed_state(split_after)
    report["retry_needed"] = report["coverage"] < 1.0

    # 失败或覆盖不足绝不写 ok：一条都没写成 = error，其余未收敛 = partial。
    if report["failed_count"] or report["coverage"] < 1.0:
        overall = "partial" if report["embedded"] else "error"
    else:
        overall = "ok"
    report["status"] = overall
    report["dim_consistent"] = dims_ok and overall == "ok"
    report["clean"] = overall == "ok" and report["coverage"] == 1.0
    report["consistent"] = report["clean"]
    report["migration_log_status"] = overall

    for kind in ("episodic", "semantic"):
        item = coverage[kind]
        if failures[kind] == 0 and item["coverage"] == 1.0:
            kind_status = "ok"
        elif report["embedded_" + kind] == 0 and failures[kind]:
            kind_status = "error"
        else:
            kind_status = "partial"
        set_vector_model_state(store.conn, kind, target["model"], target["dim"],
                               target["fingerprint"], status=kind_status,
                               total=item["total"], covered=item["covered"])
    store.conn.commit()

    store.log("system", 0, "reembed",
              f"model={target['model']} embed_dim={target['dim']} "
              f"embedded={report['embedded']} failed={report['failed_count']} "
              f"status={overall} coverage={report['coverage']:.3f}")
    detail = json.dumps({
        "target": _identity_label(target),
        "backend": target["backend"],
        "embedded": report["embedded"],
        "failed": report["failed_count"],
        "coverage": round(report["coverage"], 6),
        "status": overall,
        "mixed_models": report["mixed_models"],
        "model_counts": report["model_counts"],
        "failures": report["failed"][:20],
    }, ensure_ascii=False)
    store.log_migration("reembed", overall, affected_rows=report["embedded"],
                        backup_path=report["backup_path"], detail=detail)
    return report


def rebuild_fts(store: SqliteStore, dry_run: bool = True) -> dict:
    """Rebuild both indexes and record the migration in the same SQLite transaction."""
    statuses = tuple(settings.RETRIEVABLE_STATUSES)
    report = {"dry_run": dry_run, "statuses": list(statuses)}
    if dry_run:
        marks = ",".join("?" for _ in statuses)
        for table in full_text.COLUMNS:
            report[table] = store.conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE status IN ({marks})", statuses).fetchone()[0]
        return report

    backup_path = store.backup("rebuild-fts")
    with store.transaction():
        counts = full_text.rebuild(store.conn)
        store.log_migration("rebuild-fts", "ok", affected_rows=sum(counts.values()),
                            backup_path=backup_path)
    return {**report, **counts, "backup_path": backup_path}


def resolve_entities(store: SqliteStore, dry_run: bool = True) -> dict:
    """把库中未归一的实体/关系按当前规则与别名表归一（幂等，可重复执行）。

    raw_* 保留原值；合并后若出现完全同 (entity,relation,value) 的重复 active，
    保留小 id、多余者归档（同 upsert 去重语义）。同 (entity,relation) 不同 value
    的潜在冲突只统计不处理（B1 的冲突消解负责）。
    """
    aliases = store.aliases.as_map()
    facts = store.semantic.fetch(status="active", limit=10 ** 9)

    changes: list[dict] = []
    for fact in facts:
        new_entity = normalize_entity(fact.entity, aliases)
        new_relation = normalize_relation(fact.relation)
        if new_entity != fact.entity or new_relation != fact.relation:
            changes.append({"id": fact.id, "entity": fact.entity, "relation": fact.relation,
                            "new_entity": new_entity, "new_relation": new_relation})

    report = {"dry_run": dry_run, "aliases": len(aliases), "changes": changes,
              "affected": len(changes)}
    if dry_run:
        return report

    backup_path = store.backup("resolve-entities")
    for ch in changes:
        fact = store.semantic.get(ch["id"])
        if fact is None:
            continue
        store.semantic.update_entity(
            ch["id"], ch["new_entity"], ch["new_relation"],
            raw_entity=fact.raw_entity or fact.entity)

    # 归一可能产生的精确重复：保留小 id
    seen: dict[tuple, int] = {}
    merged = 0
    for fact in store.semantic.fetch(status="active", limit=10 ** 9):
        key = (fact.entity, fact.relation, fact.value)
        if key in seen:
            store.semantic.expire(fact.id, note=f"merged->{seen[key]}")
            merged += 1
        else:
            seen[key] = fact.id
    report["merged_duplicates"] = merged

    store.log_migration("resolve-entities", "ok", affected_rows=len(changes) + merged,
                        backup_path=backup_path, detail=f"merged={merged}")
    report["backup_path"] = backup_path
    return report


# P0-3 存量垃圾清理允许的动作键：plan 里出现之外的键一律报错（防手滑写错清单）。
_CLEANUP_ACTION_KEYS = ("archive_episodic", "fix_episodic_category",
                        "archive_semantic", "archive_procedural")


def _normalize_cleanup_plan(plan: dict) -> dict:
    """校验并归一清理清单：未知动作键、id 类型错误都清晰报错（宁炸不猜）。

    归一规则：
    - 三个归档键的 id 必须是 int（bool 也是 int 的子类，显式拒绝）；
    - fix_episodic_category 的键经 JSON 往来必是字符串（"25"），须能转 int；
      目标 category 必须是 str（''=普通层是合法目标）；
    - 列表内重复 id 去重保序（同一行归档两次只会审计一次，报告才诚实）。
    """
    if not isinstance(plan, dict):
        raise TypeError(f"plan 须为 dict 清单，收到 {type(plan).__name__}")
    unknown = sorted(set(plan) - set(_CLEANUP_ACTION_KEYS))
    if unknown:
        raise ValueError(f"plan 含未知动作键 {unknown}，允许的键: {list(_CLEANUP_ACTION_KEYS)}")

    normalized: dict = {}
    for key in ("archive_episodic", "archive_semantic", "archive_procedural"):
        ids = plan.get(key) or []
        if not isinstance(ids, (list, tuple)):
            raise TypeError(f"plan[{key!r}] 须为 id 列表，收到 {type(ids).__name__}: {ids!r}")
        clean: list[int] = []
        for i in ids:
            if isinstance(i, bool) or not isinstance(i, int):
                raise TypeError(f"plan[{key!r}] 含非整数 id: {i!r}")
            if i not in clean:
                clean.append(i)
        normalized[key] = clean

    fix = plan.get("fix_episodic_category") or {}
    if not isinstance(fix, dict):
        raise TypeError(f"plan['fix_episodic_category'] 须为 {{id: 目标category}} dict，"
                        f"收到 {type(fix).__name__}: {fix!r}")
    clean_fix: dict[int, str] = {}
    for k, v in fix.items():
        try:
            mem_id = int(k)
        except (TypeError, ValueError):
            raise ValueError(f"plan['fix_episodic_category'] 键须为可转整数的 id，收到 {k!r}") from None
        if not isinstance(v, str):
            raise TypeError(f"plan['fix_episodic_category'][{k!r}] 的目标 category 须为字符串，"
                            f"收到 {v!r}")
        clean_fix[mem_id] = v
    normalized["fix_episodic_category"] = clean_fix
    return normalized


def cleanup_garbage(store: SqliteStore, plan: dict, apply: bool = False) -> dict:
    """P0-3 存量垃圾清理：按显式清单归档误入库的垃圾行、修正情景 category。

    plan 是显式清单 dict（四个动作键全部可选；未知键 / id 类型错误直接报错）：
      archive_episodic:       [id...]              情景记忆 status -> archived
      fix_episodic_category:  {"id": 目标category}  情景 category 修正（JSON 键为字符串）
      archive_semantic:       [id...]              语义事实 status -> archived
      archive_procedural:     [id...]              技能 status -> archived

    dry-run（默认）只逐条核对目标行现状（id / 当前 status·category / 目标值），
    不写任何东西；行不存在或已处于目标状态 -> skipped 带原因，不算错误。
    apply=True 先 store.backup() 热备份一次（整个命令一次，只在确有变更时备，
    幂等重跑全 skipped 不产生无谓备份文件），再逐条执行；每条变更写审计
    （action=cleanup_garbage，detail 含 旧值->新值 + 计划来源 P0-3）。
    幂等：同一清单重复 apply，第二次全 skipped 零报错。

    归档走仓储 set_status，由数据库触发器在同一事务内移除全文索引条目。
    """
    plan = _normalize_cleanup_plan(plan)
    changes: list[dict] = []
    skipped: list[dict] = []

    # 阶段一（只读）：逐条核对现状，产出将执行的变更与 skipped 明细
    for mem_id in plan["archive_episodic"]:
        mem = store.episodic.get(mem_id)
        if mem is None:
            skipped.append({"kind": "episodic", "id": mem_id, "reason": "行不存在"})
        elif mem.status == "archived":
            skipped.append({"kind": "episodic", "id": mem_id, "reason": "已处于目标状态 archived"})
        else:
            changes.append({"kind": "episodic", "id": mem_id, "action": "archive",
                            "current_status": mem.status, "current_category": mem.category,
                            "target": "archived"})
    for mem_id, target_cat in plan["fix_episodic_category"].items():
        mem = store.episodic.get(mem_id)
        if mem is None:
            skipped.append({"kind": "episodic", "id": mem_id, "reason": "行不存在"})
        elif mem.category == target_cat:
            skipped.append({"kind": "episodic", "id": mem_id,
                            "reason": f"category 已为 {target_cat!r}，无需修正"})
        else:
            changes.append({"kind": "episodic", "id": mem_id, "action": "fix_category",
                            "current_status": mem.status, "current_category": mem.category,
                            "target": target_cat})
    for fact_id in plan["archive_semantic"]:
        fact = store.semantic.get(fact_id)
        if fact is None:
            skipped.append({"kind": "semantic", "id": fact_id, "reason": "行不存在"})
        elif fact.status == "archived":
            skipped.append({"kind": "semantic", "id": fact_id, "reason": "已处于目标状态 archived"})
        else:
            changes.append({"kind": "semantic", "id": fact_id, "action": "archive",
                            "current_status": fact.status, "target": "archived"})
    for skill_id in plan["archive_procedural"]:
        skill = store.procedural.get(skill_id)
        if skill is None:
            skipped.append({"kind": "procedural", "id": skill_id, "reason": "行不存在"})
        elif skill.status == "archived":
            skipped.append({"kind": "procedural", "id": skill_id, "reason": "已处于目标状态 archived"})
        else:
            changes.append({"kind": "procedural", "id": skill_id, "action": "archive",
                            "current_status": skill.status, "target": "archived"})

    report = {
        "dry_run": not apply,
        "changes": changes,
        "skipped": skipped,
        "archived": sum(1 for c in changes if c["action"] == "archive"),
        "fix_category": sum(1 for c in changes if c["action"] == "fix_category"),
        "skipped_count": len(skipped),
    }
    if not apply or not changes:
        return report

    # 阶段二：热备份一次（整个命令一次），再逐条执行。备份在阶段一之后、
    # 任何写入之前，捕获的是变更前的完整状态。
    backup_path = store.backup("cleanup-garbage")
    for ch in changes:
        if ch["action"] == "archive":
            repo = {"episodic": store.episodic, "semantic": store.semantic,
                    "procedural": store.procedural}[ch["kind"]]
            repo.set_status(ch["id"], "archived")
            store.log(ch["kind"], ch["id"], "cleanup_garbage",
                      f"status: {ch['current_status']}->archived（计划来源 P0-3）")
        else:  # fix_category：get 后改 category 再 update（update 内部幂等同步 FTS）
            mem = store.episodic.get(ch["id"])
            if mem is None:  # 理论不可达（changes 来自同调用内的现状核对），防御兜底
                continue
            mem.category = ch["target"]
            store.episodic.update(mem)
            store.log("episodic", ch["id"], "cleanup_garbage",
                      f"category: {ch['current_category']!r}->{ch['target']!r}（计划来源 P0-3）")
    report["backup_path"] = backup_path
    return report


def dedupe_facts(store: SqliteStore, dry_run: bool = True) -> dict:
    """存量语义事实跨键近重复合并（B1）：value 嵌入两两余弦 ≥ DEDUP_ABSORB_SIM 的
    active 事实按并查集归簇（复用 consolidation/cluster._DSU 的连通分量语义——
    传递相似归一簇，与巩固聚类同一把尺子），每组保留一份、其余并入。

    keeper 选择（evidence_count 降序 → confidence 降序 → id 升序）：证据最多者优先，
    同票取置信高者，再同票取最老（id 最小）——最老最稳者留。被并者走 expire 置
    superseded_by=keeper.id + status='superseded'（与冲突消解的取代路径同一出口，
    数据库触发器同步索引，不手动碰 FTS）；keeper.evidence_count 整体并入被吸收者
    各自的计数（每份记录都是一次独立真实观测，求和合理，evidence 进联想 base 有
    log 封顶）。pending 不参与（试用期事实不是平行堆积，由转正/遗忘通道管）。
    审计 dedupe_merge 带组摘要，dry-run 只出报告不改库。
    """
    facts = store.semantic.fetch(status="active", limit=10 ** 9)
    n = len(facts)
    dsu = _DSU(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = facts[i], facts[j]
            if a.embedding and b.embedding and \
                    cosine(a.embedding, b.embedding) >= settings.DEDUP_ABSORB_SIM:
                dsu.union(i, j)

    components: dict[int, list] = {}
    for i, f in enumerate(facts):
        components.setdefault(dsu.find(i), []).append(f)

    groups: list[dict] = []
    for members in components.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda f: (-f.evidence_count, -f.confidence, f.id))
        keeper, absorbed = members[0], members[1:]
        absorbed.sort(key=lambda f: f.id)  # 报告按 id 升序定序（证据求和与顺序无关）
        groups.append({
            "keeper": {"id": keeper.id, "entity": keeper.entity, "relation": keeper.relation,
                       "value": keeper.value, "evidence_count": keeper.evidence_count},
            "absorbed": [{"id": a.id, "entity": a.entity, "relation": a.relation,
                          "value": a.value, "evidence_count": a.evidence_count}
                         for a in absorbed],
        })
    affected = sum(len(g["absorbed"]) for g in groups)
    report = {"dry_run": dry_run, "total_active": n, "groups": groups, "affected": affected}
    if dry_run:
        return report

    backup_path = store.backup("dedupe-facts")
    for g in groups:
        keeper_id, merged_evidence = g["keeper"]["id"], 0
        for a in g["absorbed"]:
            store.semantic.expire(a["id"], note=f"deduped->{keeper_id}",
                                  superseded_by=keeper_id, status="superseded")
            merged_evidence += a["evidence_count"]
        store.semantic.bump_evidence(keeper_id, merged_evidence)
        store.log("semantic", keeper_id, "dedupe_merge",
                  f"组 keeper#{keeper_id} 并入 "
                  f"{[a['id'] for a in g['absorbed']]}，evidence+{merged_evidence}")
    store.log_migration("dedupe-facts", "ok", affected_rows=affected,
                        backup_path=backup_path,
                        detail=f"groups={len(groups)} keepers={[g['keeper']['id'] for g in groups]}")
    report["backup_path"] = backup_path
    return report
