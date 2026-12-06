from __future__ import annotations

import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest

from memagent import settings
from memagent.core import EpisodicMemory
from memagent.retrieval.retriever import collect_candidates
from memagent.storage import SqliteStore, vector_search
from memagent.storage.sqlite_repo import SCHEMA


@pytest.fixture
def store(tmp_path):
    with closing(SqliteStore(str(tmp_path / "memory.db"))) as store:
        yield store


def test_exact_search_includes_candidates_past_previous_scan_limit(store, monkeypatch):
    # Cache size controls memory use, independent of the number of rows searched.
    monkeypatch.setattr(settings, "VECTOR_CACHE_MAX", 2)
    old_scan_limit = 5000 * len(settings.RETRIEVABLE_STATUSES)
    with store.conn:
        store.conn.executemany(
            "INSERT INTO episodic(summary, created_at, embedding) VALUES ('noise', '2026-01-01', '[0,1]')",
            [()] * old_scan_limit,
        )
        target = store.episodic.add(EpisodicMemory(summary="earlier preference", embedding=[1, 0]))

    for _ in range(2):
        assert store.episodic.cosine_search([1, 0], limit=2) == [(target, 1.0), (1, 0.0)]


def test_legacy_rows_and_external_embedding_changes(tmp_path):
    legacy_path = tmp_path / "legacy.db"
    with closing(sqlite3.connect(legacy_path)) as legacy:
        legacy.executescript(SCHEMA)
        with legacy:
            legacy.execute("INSERT INTO semantic(entity, relation, value, valid_from, embedding) "
                           "VALUES ('project', 'uses', 'sqlite', '2026-01-01', '[1,0]')")
    with closing(SqliteStore(str(legacy_path))) as reader, closing(sqlite3.connect(legacy_path)) as writer:
        with patch.object(vector_search, "_decode", wraps=vector_search._decode) as decode:
            assert reader.semantic.cosine_search([1, 0]) == [(1, 1.0)]
            with writer:
                writer.execute("UPDATE semantic SET confidence=0.7 WHERE id=1")
            assert reader.semantic.cosine_search([1, 0]) == [(1, 1.0)]
            assert decode.call_count == 1
            with writer:
                writer.execute("UPDATE semantic SET embedding='[-1,0]' WHERE id=1")
            assert reader.semantic.cosine_search([1, 0]) == [(1, -1.0)]
            assert decode.call_count == 2


def test_transaction_rollback_does_not_reuse_cached_revision(store):
    mem_id = store.episodic.add(EpisodicMemory(summary="valid embedding", embedding=[1, 0]))
    store.conn.execute("UPDATE episodic SET embedding='[0,1]' WHERE id=?", (mem_id,))
    assert store.episodic.cosine_search([1, 0]) == [(mem_id, 0.0)]
    store.conn.rollback()
    with store.conn:
        store.conn.execute("UPDATE episodic SET embedding='[-1,0]' WHERE id=?", (mem_id,))
    assert store.episodic.cosine_search([1, 0]) == [(mem_id, -1.0)]


def test_blob_only_replacement_invalidates_cache_and_old_provenance(store):
    mem_id = store.episodic.add(EpisodicMemory(summary="indexed vector", embedding=[1, 0]))
    with store.conn:
        vector_search.record_vector_provenance(store.conn, "episodic", mem_id, "previous", 2)
    assert store.episodic.cosine_search([1, 0]) == [(mem_id, 1.0)]

    with closing(sqlite3.connect(store.db_path)) as writer, writer:
        writer.execute("UPDATE episodic SET embedding_blob=? WHERE id=?",
                       (vector_search.encode_embedding([-1, 0]), mem_id))

    assert store.episodic.cosine_search([1, 0]) == [(mem_id, -1.0)]
    assert vector_search.vector_provenance_map(store.conn, "episodic") == {}


def test_status_and_invalid_or_mismatched_vectors(store):
    with store.conn:
        store.conn.executemany(
            "INSERT INTO episodic(summary, created_at, status, embedding) VALUES ('same', '2026-01-01', ?, ?)",
            [("pending", "[1,0]"), ("active", "[1,0]"), ("active", "[1,0,0]"),
             ("active", "[NaN,0]"), ("active", "[0,0]"), ("active", "{}"), ("archived", "[1,0]")],
        )
    assert store.episodic.cosine_search([1, 0]) == [(1, 1.0), (2, 1.0)]
    assert store.episodic.cosine_search([1, 0, 0]) == [(3, 1.0)]
    store.episodic.set_status(1, "archived")
    store.episodic.set_status(7, "active")
    assert store.episodic.cosine_search([1, 0]) == [(2, 1.0), (7, 1.0)]


def test_invalid_query_and_non_numeric_stored_vectors_are_ignored(store):
    with store.conn:
        store.conn.execute(
            "INSERT INTO episodic(summary, created_at, status, embedding) "
            "VALUES ('bad', '2026-01-01', 'active', '[\"oops\", 1]')")
    assert store.episodic.cosine_search([float("nan"), 1.0]) == []
    assert store.episodic.cosine_search([1, 0]) == []


def test_hybrid_collection_searches_episodic_vectors_once(store):
    target = store.episodic.add(EpisodicMemory(summary="2026 preference", embedding=[1, 0]))
    repo = store.episodic
    with patch.object(repo, "cosine_search", wraps=repo.cosine_search) as cosine_search:
        candidates = collect_candidates(store, "preference", qvec=[1, 0])
    cosine_search.assert_called_once_with([1, 0], limit=50)
    assert [(mem.id, score, fts) for mem, score, fts in candidates.episodic] == [(target, 1.0, True)]
