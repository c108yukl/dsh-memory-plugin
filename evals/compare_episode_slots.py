"""Compare unconditional and evidence-qualified reservations on a frozen gold set."""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from memagent import settings
from memagent.adapters import llm
from memagent.retrieval import retrieve
from memagent.storage import SqliteStore


def accepted_ids(item):
    return set(item.get("accept_ids") or item.get("expect_ids") or [])


def run_queries(store, items):
    results = {}
    for item in items:
        accepted = accepted_ids(item)
        hits = retrieve(store, item["q"], top_k=5, boost_access=False)[:5]
        first_hit = next((rank for rank, hit in enumerate(hits, 1)
                          if hit.kind in ("semantic", "episodic") and hit.id in accepted), None)
        results[item["id"]] = (first_hit, [(hit.kind, hit.id) for hit in hits])
    return results


def summarize(items, results):
    positive = [results[item["id"]] for item in items]
    return {
        "hit_at_3": sum(rank is not None and rank <= 3 for rank, _ in positive),
        "hit_at_5": sum(rank is not None for rank, _ in positive),
        "mrr_at_5": round(sum(1 / rank for rank, _ in positive if rank is not None)
                          / len(positive), 4),
        "episodic_seats": sum(kind == "episodic" for _, hits in positive for kind, _ in hits),
    }


def control_summary(items, results):
    rows = [results[item["id"]][1] for item in items]
    episodic_rows = [sum(kind == "episodic" for kind, _ in hits) for hits in rows]
    return {
        "queries": len(items),
        "injected_queries": sum(count > 0 for count in episodic_rows),
        "injected_rows": sum(episodic_rows),
        "false_positive_ids": [item["id"] for item, count in zip(items, episodic_rows) if count],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", required=True, type=Path)
    parser.add_argument("--gold", default="_lab/gold60.json")
    parser.add_argument("--db", default="_lab/corpus.db")
    parser.add_argument("--qvec", default="R4_scaling/data/qvec.json")
    args = parser.parse_args()
    root = args.research_root.resolve()
    gold = json.loads((root / args.gold).read_text(encoding="utf-8"))
    vectors = json.loads((root / args.qvec).read_text(encoding="utf-8"))
    positive, control = gold["positive"], gold["control"]
    items = positive + control
    source_uri = (root / args.db).as_uri() + "?mode=ro&immutable=1"

    with closing(sqlite3.connect(source_uri, uri=True)) as frozen, closing(SqliteStore(":memory:")) as store:
        frozen.backup(store.conn)
        store.initialize_schema()
        store.conn.execute("PRAGMA query_only=ON")
        statuses = settings.RETRIEVABLE_STATUSES
        marks = ",".join("?" for _ in statuses)
        retrievable = {
            table: {row[0] for row in store.conn.execute(
                f"SELECT id FROM {table} WHERE status IN ({marks})", statuses)}
            for table in ("semantic", "episodic")
        }
        with patch.object(llm, "embed", vectors.__getitem__), patch.object(llm, "embed_backend", return_value="cloud"):
            # Every finite cosine score qualifies in the unconditional policy.
            with patch.object(settings, "INJECT_MIN_VEC_DENSE", -math.inf):
                unconditional = run_queries(store, items)
            qualified = run_queries(store, items)
            slot_sweeps = {}
            for slots in (0, 1, 2):
                with patch.object(settings, "EPISODIC_MIN_SLOTS", slots):
                    slot_positive = run_queries(store, positive)
                    slot_control = run_queries(store, control)
                slot_sweeps[str(slots)] = {
                    "positive": summarize(positive, slot_positive),
                    "control": control_summary(control, slot_control),
                }

    positive_episode_targets = sum(bool(retrievable["episodic"] & accepted_ids(item))
                                   for item in positive)
    print(json.dumps({
        "positive": len(positive),
        "control": len(control),
        "retrievable": {layer: len(ids) for layer, ids in retrievable.items()},
        "positive_with_retrievable_episodic_id": positive_episode_targets,
        "unconditional": summarize(positive, unconditional),
        "evidence_qualified": summarize(positive, qualified),
        "changed_top_5": sum(hits != qualified[item_id][1]
                             for item_id, (_, hits) in unconditional.items()),
        "gained_items": [item_id for item_id, (rank, _) in qualified.items()
                         if rank is not None and unconditional[item_id][0] is None],
        "lost_items": [item_id for item_id, (rank, _) in unconditional.items()
                       if rank is not None and qualified[item_id][0] is None],
        "control_metrics": control_summary(control, qualified),
        "slot_sweeps": slot_sweeps,
    }, indent=2))


if __name__ == "__main__":
    main()
