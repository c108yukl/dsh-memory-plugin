"""Offline retrieval timing with a fresh synthetic database and dense embeddings."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from memagent.adapters import llm
from memagent.core.domain import EpisodicMemory, SemanticFact
from memagent.retrieval.retriever import retrieve
from memagent.storage import SqliteStore

DIMENSIONS = 1024
SEMANTIC_ROWS = 417


def embedding(seed: int) -> list[float]:
    rand = random.Random(seed)
    return [round(rand.uniform(-1, 1), 7) for _ in range(DIMENSIONS)]


def seed_database(store: SqliteStore, episodic_rows: int) -> None:
    with store.conn:
        for mem_id in range(1, episodic_rows + 1):
            summary = f"项目{mem_id} 压测数据库切换后核对检索性能与回滚状态"
            store.conn.execute("INSERT INTO episodic(id, summary, created_at, embedding) VALUES (?, ?, ?, ?)",
                               (mem_id, summary, "2026-01-01", json.dumps(embedding(mem_id))))
        for fact_id in range(1, SEMANTIC_ROWS + 1):
            value = f"存储项目{fact_id}的验收指标是保留变更历史"
            store.conn.execute("INSERT INTO semantic(id, entity, relation, value, confidence, valid_from, "
                               "embedding) VALUES (?, ?, '约定', ?, 0.8, '2026-01-01', ?)",
                               (fact_id, f"项目{fact_id}", value, json.dumps(embedding(episodic_rows + fact_id))))


def benchmark(store: SqliteStore, rows: int, queries: int) -> dict:
    durations = []
    first_hit = False
    for turn in range(queries + 1):
        target_id = 1 + (rows - 1 - turn * 647) % rows
        vector = embedding(target_id)
        query = f"项目{target_id} 的检索与回滚怎么样？"
        with patch.object(llm, "embed", return_value=vector), patch.object(llm, "embed_backend", return_value="cloud"):
            start = time.perf_counter()
            hits = retrieve(store, query, top_k=5, boost_access=True)
            durations.append((time.perf_counter() - start) * 1000)
        if turn == 0:
            first_hit = any(hit.kind == "episodic" and hit.id == target_id for hit in hits)

    warm = durations[1:]
    return {
        "episodic_rows": rows,
        "semantic_rows": SEMANTIC_ROWS,
        "embedding_dimensions": DIMENSIONS,
        "cold_ms": round(durations[0], 1),
        "first_target_found": first_hit,
        "warm_queries": len(warm),
        "warm_p50_ms": round(statistics.median(warm), 1),
        "warm_p95_ms": round(sorted(warm)[math.ceil(len(warm) * 0.95) - 1], 1),
    }


def benchmark_writes(rows: int, samples: int = 100) -> dict:
    """Measure local repository writes after a representative database is present."""
    scratch = ROOT / ".tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="retrieval-write-", dir=scratch) as tmp:
        path = str(Path(tmp) / "memory.db")
        with closing(SqliteStore(path)) as store:
            seed_database(store, rows)
            episodic_ms = []
            semantic_ms = []
            for i in range(samples):
                started = time.perf_counter()
                store.episodic.add(EpisodicMemory(
                    summary=f"本地写入压测情景 {rows}-{i}", embedding=embedding(rows + i)))
                episodic_ms.append((time.perf_counter() - started) * 1000)
                started = time.perf_counter()
                store.semantic.upsert(SemanticFact(
                    entity=f"write-{rows}-{i}", relation="测试", value="本地写入",
                    confidence=0.8, embedding=embedding(rows + samples + i)))
                semantic_ms.append((time.perf_counter() - started) * 1000)
        percentile = lambda values: round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 2)
        return {"rows": rows, "samples": samples,
                "episodic_write_p95_ms": percentile(episodic_ms),
                "semantic_write_p95_ms": percentile(semantic_ms)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=18_000)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--writes", action="store_true", help="also measure local episodic/semantic writes")
    args = parser.parse_args()
    if args.rows < 1 or args.queries < 1:
        parser.error("--rows and --queries must be positive")
    scratch = ROOT / ".tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="retrieval-", dir=scratch) as tmp:
        path = str(Path(tmp) / "memory.db")
        with closing(SqliteStore(path)) as store:
            seed_database(store, args.rows)
        with closing(SqliteStore(path)) as store:
            result = benchmark(store, args.rows, args.queries)
        if args.writes:
            result["writes"] = [benchmark_writes(rows) for rows in (1200, 4000, 18000)]
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
