"""Local timing against deterministic synthetic databases and exact embeddings."""
from __future__ import annotations

import json
import math
import os
import random
import statistics
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from memagent import settings
from memagent.adapters import llm
from memagent.core.domain import EpisodicMemory, SemanticFact
from memagent.storage import SqliteStore
from memagent.memory import semantic
from memagent.retrieval.activation import build_entity_graph
from memagent.storage.vector_search import encode_embedding
from plugin_recall import recall


DEFAULT_SIZES = ((11, 450), (4_000, 450), (18_000, 450))
DIMENSIONS = 1024
FIXTURE_DATE = "2026-01-01T00:00:00+00:00"
QUERY_SEED = 473201
VECTOR_K = 50  # Same limit per table as the hybrid candidate collector.
TOP_K = 3
BUDGET = 2400
MIN_VEC = 0.55
MIN_SKILL = 0.3


def _embedding(seed: int) -> list[float]:
    rng = random.Random(seed)
    return [round(rng.uniform(-1.0, 1.0), 7) for _ in range(DIMENSIONS)]


def _summary(row_id: int) -> str:
    return f"批次 EP{row_id:05d} 完成检索回滚演练，校验备用数据库与快照恢复。"


def _value(row_id: int) -> str:
    return f"实例 SF{row_id:05d} 负责校验配置版本和服务一致性。"


def _seed_database(store: SqliteStore, episodes: int, facts: int) -> None:
    def episode_rows():
        for row_id in range(1, episodes + 1):
            vector = _embedding(row_id)
            yield row_id, _summary(row_id), FIXTURE_DATE, json.dumps(vector), encode_embedding(vector)

    def fact_rows():
        for row_id in range(1, facts + 1):
            vector = _embedding(episodes + row_id)
            yield (row_id, f"instance-{row_id:05d}", _value(row_id), FIXTURE_DATE, FIXTURE_DATE,
                   json.dumps(vector), encode_embedding(vector))

    with store.transaction():
        store.conn.executemany(
            "INSERT INTO episodic(id,summary,created_at,embedding,embedding_blob) VALUES(?,?,?,?,?)",
            episode_rows(),
        )
        store.conn.executemany(
            "INSERT INTO semantic(id,entity,relation,value,confidence,valid_from,last_verified_at,"
            "embedding,embedding_blob) VALUES(?,?,'负责',?,0.8,?,?,?,?)",
            fact_rows(),
        )


@dataclass(frozen=True)
class _Query:
    kind: str
    row_id: int
    text: str
    vector: list[float]


def _queries(episodes: int, facts: int, count: int) -> list[_Query]:
    rng = random.Random(QUERY_SEED)
    questions = []
    for index in range(count):
        if index % 2 == 0:
            row_id = rng.randint(1, episodes)
            questions.append(_Query("episodic", row_id, _summary(row_id), _embedding(row_id)))
        else:
            row_id = rng.randint(1, facts)
            questions.append(_Query("semantic", row_id, _value(row_id), _embedding(episodes + row_id)))
    return questions


def _stats(samples_ms: list[float]) -> dict:
    return {
        "samples": len(samples_ms),
        "p50_ms": round(statistics.median(samples_ms), 3),
        "p95_ms": round(sorted(samples_ms)[math.ceil(0.95 * len(samples_ms)) - 1], 3),
    }


def _vectors(store: SqliteStore, query: _Query) -> tuple[bool, tuple]:
    with store.read_snapshot():
        episodes = store.episodic.cosine_search(query.vector, limit=VECTOR_K)
        facts = store.semantic.cosine_search(query.vector, limit=VECTOR_K, exclude_disputed=True)
    relevant = episodes if query.kind == "episodic" else facts
    return bool(relevant and relevant[0][0] == query.row_id), (episodes, facts)


def _hybrid(store: SqliteStore, query: _Query) -> tuple[bool, int]:
    with patch.object(llm, "embed", return_value=query.vector):
        result = recall(store, query.text, top_k=TOP_K, max_chars=BUDGET,
                        min_vec=MIN_VEC, min_skill=MIN_SKILL, gate=True)
    found = any(hit["kind"] == query.kind and hit["id"] == query.row_id and hit["injected"]
                for hit in result["hits"])
    return found, len(result["context"])


def _cold(path: str, questions: list[_Query], run) -> dict:
    search_times, open_times = [], []
    found = 0
    for question in questions:
        started = time.perf_counter()
        with SqliteStore(path) as store:
            lookup_at = time.perf_counter()
            found += run(store, question)[0]
            search_times.append((time.perf_counter() - lookup_at) * 1000)
            open_times.append((lookup_at - started) * 1000)
    return {**_stats(search_times), "target_found": found, "connection_open": _stats(open_times)}


def _warm(path: str, questions: list[_Query], run) -> tuple[dict, list]:
    latencies, outputs = [], []
    found = 0
    with SqliteStore(path) as store:
        run(store, questions[0])
        previous_changes = store.conn.total_changes
        for question in questions:
            started = time.perf_counter()
            matched, output = run(store, question)
            latencies.append((time.perf_counter() - started) * 1000)
            found += matched
            outputs.append(output)
        cache = store.vector_cache_stats()
        writes = store.conn.total_changes - previous_changes
    return {**_stats(latencies), "target_found": found, "cache": cache, "sql_rows_changed": writes}, outputs


def _write_samples(path: str, count: int) -> dict:
    add_times, upsert_times = [], []
    with SqliteStore(path) as store:
        initial_wal = _physical_sizes(Path(path))["wal_bytes"]
        for index in range(count):
            embedding = _embedding(50_000 + index)
            episode = EpisodicMemory(summary=f"评测写入事件 {index}", embedding=embedding)
            fact = SemanticFact(entity=f"write-{index}", relation="label", value=f"测试 {index}",
                                confidence=0.8, embedding=embedding)
            started = time.perf_counter()
            with store.transaction():
                store.episodic.add(episode)
            add_times.append((time.perf_counter() - started) * 1000)
            started = time.perf_counter()
            with store.transaction():
                store.semantic.upsert(fact)
            upsert_times.append((time.perf_counter() - started) * 1000)
        final_wal = _physical_sizes(Path(path))["wal_bytes"]
    return {"episodic_add": _stats(add_times), "semantic_insert": _stats(upsert_times),
            "wal_bytes_before_writes": initial_wal, "wal_bytes_after_writes": final_wal}


def _physical_sizes(path: Path) -> dict:
    wal = path.with_name(path.name + "-wal")
    return {"db_bytes": path.stat().st_size, "wal_bytes": wal.stat().st_size if wal.exists() else 0}


def _benchmark_size(workdir: Path, episodes: int, facts: int, queries: int,
                    cold_samples: int, write_samples: int, cache_tradeoff_samples: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="perf-", dir=workdir) as tmp:
        path = Path(tmp) / "memory.db"
        with SqliteStore(str(path)) as store:
            _seed_database(store, episodes, facts)
            journal_mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
            synchronous = store.conn.execute("PRAGMA synchronous").fetchone()[0]
            vcs_enabled = store.vcs is not None
        db_before_writes = _physical_sizes(path)
        questions = _queries(episodes, facts, max(queries, cold_samples, cache_tradeoff_samples))
        vector_cold = _cold(str(path), questions[:cold_samples], _vectors)
        vector_warm, _ = _warm(str(path), questions[:queries], _vectors)
        hybrid_cold = _cold(str(path), questions[:cold_samples], _hybrid)
        hybrid_warm, hydrated_chars = _warm(str(path), questions[:queries], _hybrid)
        hybrid_warm["context_chars_p50"] = statistics.median(hydrated_chars)
        cache_tradeoff = None
        if cache_tradeoff_samples:
            subset = questions[:cache_tradeoff_samples]
            cached, expected = _warm(str(path), subset, _vectors)
            with patch.object(settings, "VECTOR_CACHE_MAX", 0):
                uncached, actual = _warm(str(path), subset, _vectors)
            cache_tradeoff = {"cache_enabled": cached, "cache_disabled": uncached,
                              "identical_ranks_and_scores": actual == expected}
        writes = _write_samples(str(path), write_samples)
        return {
            "episodic_rows": episodes, "semantic_rows": facts,
            "journal_mode": journal_mode, "synchronous": synchronous, "vcs_enabled": vcs_enabled,
            "disk_before_writes": db_before_writes, "disk_after_writes": _physical_sizes(path),
            "vector_only": {"cold": vector_cold, "warm": vector_warm},
            "hybrid_plugin_recall": {"cold": hybrid_cold, "warm": hybrid_warm},
            "cache_tradeoff": cache_tradeoff,
            "writes": writes,
        }


def run_performance(workdir: Path, queries: int = 30,
                    sizes: tuple[tuple[int, int], ...] = DEFAULT_SIZES, *,
                    write_samples: int = 20, cold_samples: int = 5,
                    cache_tradeoff_samples: int = 6) -> dict:
    """Measure seeded SQLite scans and Python plugin recall in disposable stores.

    A cold sample opens an SQLite connection with an empty decoded cache. The
    operating system's page cache is left intact. Timings exclude embedding I/O,
    fixture creation, JS and transport. Exact known-item queries are a workload
    guarantee, separate from the answer-quality evaluation.
    """
    if min(queries, write_samples, cold_samples) < 1 or cache_tradeoff_samples < 0:
        raise ValueError("sample counts must be positive, except the optional cache comparison")
    if not sizes or any(episodes < 1 or facts < 1 for episodes, facts in sizes):
        raise ValueError("each size needs positive episodic and semantic row counts")
    previous_vcs = os.environ.get("MEMAGENT_VCS")
    os.environ["MEMAGENT_VCS"] = "1"
    try:
        with patch.object(llm, "embed_backend", return_value="cloud"):
            rows = [_benchmark_size(workdir, episodes, facts, queries, cold_samples,
                                    write_samples, cache_tradeoff_samples) for episodes, facts in sizes]
    finally:
        # Replacing the whole environment drops inherited empty variables in Windows child processes.
        if previous_vcs is None:
            os.environ.pop("MEMAGENT_VCS", None)
        else:
            os.environ["MEMAGENT_VCS"] = previous_vcs
    return {
        "fixture": "dense-known-item-v1", "dimensions": DIMENSIONS, "query_seed": QUERY_SEED,
        "vector_k_per_table": VECTOR_K,
        "hybrid": {"top_k": TOP_K, "character_budget": BUDGET, "min_vec": MIN_VEC, "min_skill": MIN_SKILL},
        "cold_cache": "new connection and empty decoded-vector cache; OS page cache may be warm",
        "latency_scope": "SQLite and Python recall; excludes embedding I/O, JS and transport",
        "p95_method": "nearest rank",
        "cache_bytes_scope": "decoded numeric buffers; excludes object overhead and process RSS",
        "rows": rows,
    }


def run_graph_boundary(workdir: Path, samples: int = 5) -> dict:
    """Compare the production graph pool with complete coverage on this fixture."""
    if samples < 1:
        raise ValueError("samples must be positive")
    cap = semantic._DEFAULT_FETCH_LIMIT
    cases = []
    for total in sorted({450, cap, cap + 1, cap * 2}):
        with tempfile.TemporaryDirectory(prefix="graph-", dir=workdir) as tmp:
            with SqliteStore(str(Path(tmp) / "memory.db")) as store:
                with store.transaction():
                    add = "INSERT INTO semantic(entity,relation,value,valid_from) VALUES(?,'test',?,?)"
                    store.conn.execute(add, ("archivenorthstar", "紫铜档案编号 ZXQ-413", FIXTURE_DATE))
                    store.conn.executemany(add, ((f"distractor-{i:05d}", "无关节点", FIXTURE_DATE)
                                                 for i in range(total - 2)))
                    store.conn.execute(add, ("handoffanchor", "引用 archivenorthstar", FIXTURE_DATE))
                modes = {}
                for name, limit in (("production", cap), ("full_fixture", total)):
                    times = []
                    with patch.object(semantic, "_DEFAULT_FETCH_LIMIT", limit):
                        for _ in range(samples):
                            started = time.perf_counter()
                            graph = build_entity_graph(store, include_embedding=False)
                            linked = "archivenorthstar" in graph.activate({"handoffanchor": 1.0})
                            times.append((time.perf_counter() - started) * 1000)
                    modes[name] = {**_stats(times), "entities": len(graph.facts_by_entity),
                                   "old_fact_reachable": linked}
                old_in_fts = any(row_id == 1 for row_id, _ in store.semantic.search_fts("紫铜档案编号"))
                cases.append({"active_facts": total, "old_fact_direct_fts": old_in_fts, **modes})
    return {"fixture": "old-fact-link-v1", "production_fact_cap": cap, "rows": cases}
