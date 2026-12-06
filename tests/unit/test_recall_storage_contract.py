import sqlite3
from contextlib import closing

import pytest

from memagent.agent import advisory
from memagent.agent.injector import render_injection
from memagent.core import EpisodicMemory, RetrievalHit, SemanticFact
from memagent.core.vectors import cosine, dot_product, query_dot_product, unit_vector
from memagent.retrieval.retriever import collect_candidates, finalize_retrieval
from memagent.storage import SqliteStore, full_text
from memagent.storage.sqlite_repo import SCHEMA


def test_upgrade_rolls_back_both_indexes_and_retries(tmp_path, monkeypatch):
    path = str(tmp_path / "legacy.db")
    with closing(sqlite3.connect(path)) as legacy:
        legacy.executescript(SCHEMA)
        with legacy:
            for table, column in full_text.COLUMNS.items():
                legacy.execute(f"CREATE VIRTUAL TABLE {table}_fts USING fts5({column}, content='{table}', content_rowid='id')")
            legacy.execute("INSERT INTO episodic(summary,created_at) VALUES ('episode','now')")
            legacy.execute("INSERT INTO semantic(entity,relation,value,valid_from) VALUES ('a','b','fact','now')")
            legacy.execute("INSERT INTO episodic_fts(rowid,summary) VALUES (1,'episode')")

    tokenize = full_text.bigram

    def failing_tokenizer(text):
        if text == "fact":
            raise ValueError("migration interrupted")
        return tokenize(text)

    with monkeypatch.context() as patch:
        patch.setattr(full_text, "bigram", failing_tokenizer)
        with pytest.raises(ValueError, match="migration interrupted"):
            SqliteStore(path)
    with closing(sqlite3.connect(path)) as conn:
        assert not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='fts_pending'").fetchone()
        assert conn.execute("SELECT rowid FROM episodic_fts WHERE episodic_fts MATCH 'episode'").fetchall() == [(1,)]
    with closing(SqliteStore(path)) as store:
        assert store.episodic.search_fts("episode")[0][0] == 1
        assert store.semantic.search_fts("fact")[0][0] == 1


def test_external_writes_are_reconciled_and_snapshots_are_stable(tmp_path):
    path = str(tmp_path / "snapshot.db")
    with closing(SqliteStore(path)) as reader, closing(SqliteStore(path)) as writer:
        mid = writer.episodic.add(EpisodicMemory(summary="before"))
        with reader.read_snapshot():
            assert reader.episodic.search_fts("before")
            writer.episodic.set_status(mid, "archived")
            assert reader.episodic.search_fts("before")
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.conn.execute("UPDATE episodic SET summary='bad'")
        assert not reader.episodic.search_fts("before")
        assert reader.conn.execute("PRAGMA query_only").fetchone()[0] == 0
        with closing(sqlite3.connect(path)) as external, external:
            external.execute("UPDATE episodic SET status='active', summary='alpha' WHERE id=?", (mid,))
            external.execute("UPDATE episodic SET summary='zulu' WHERE id=?", (mid,))
        assert reader.conn.execute("SELECT count(*) FROM fts_pending").fetchone()[0] == 1
        with closing(SqliteStore(path)) as repaired:
            assert repaired.episodic.search_fts("zulu")[0][0] == mid
            assert not repaired.episodic.search_fts("alpha")
            assert not repaired.conn.execute("SELECT 1 FROM fts_pending").fetchone()


def test_conflicts_cannot_displace_eligible_candidates(tmp_path):
    with closing(SqliteStore(str(tmp_path / "conflict.db"))) as store, store.transaction():
        for i in range(55):
            fid, _ = store.semantic.upsert(SemanticFact(entity=str(i), relation="label", value="marker",
                                                        status="pending", embedding=[1, 0]))
            store.conn.execute("INSERT INTO memory_conflict(old_id,new_id,created_at) VALUES (0,?,'now')", (fid,))
        fid, _ = store.semantic.upsert(SemanticFact(entity="live", relation="label", value="marker",
                                                    status="pending", embedding=[0.8, 0.2]))
        assert [row[0] for row in store.semantic.search_fts("marker", limit=1)] == [fid]
        assert [fact.id for fact, *_ in collect_candidates(store, "unrelated", qvec=[1, 0]).semantic] == [fid]


@pytest.mark.parametrize("query", [[1e308, 1e308], [1e-308, 1e-308], [3, 0, 0, 0],
                                    [1, 0, 0, -2, 0, 0, 0, 0], [1, -2, 3, 4]])
def test_prepared_scores_match_dense_product(query):
    normalized = unit_vector(query)
    assert dot_product(normalized, normalized) == pytest.approx(1)
    assert cosine(query, query) == pytest.approx(1)
    vector = list(range(1, len(query) + 1))
    assert query_dot_product(normalized)(vector) == pytest.approx(dot_product(normalized, vector))


def test_failed_reinforcement_rolls_back_and_success_preserves_vector(tmp_path, monkeypatch):
    with closing(SqliteStore(str(tmp_path / "reinforce.db"))) as store:
        mid = store.episodic.add(EpisodicMemory(summary="same episode", embedding=[0.1, 0.2]))
        hit = RetrievalHit(kind="episodic", id=mid, text="same episode", score=1.0)

        def state():
            return tuple(store.conn.execute(
                "SELECT access_count, last_access_at, strength, embedding, embedding_blob, revision "
                "FROM episodic JOIN vector_revision ON kind='episodic' AND memory_id=id WHERE id=?",
                (mid,)).fetchone())

        before = state()

        def fail(*args):
            raise RuntimeError("audit unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(store, "log", fail)
            with pytest.raises(RuntimeError, match="audit unavailable"):
                finalize_retrieval(store, "same episode", [], [hit])
        assert state() == before
        finalize_retrieval(store, "same episode", [], [hit])
        after = state()
        assert after[0] == before[0] + 1
        assert after[3:] == before[3:]


def test_render_batches_provenance_and_counts_all_characters(tmp_path, monkeypatch):
    with closing(SqliteStore(str(tmp_path / "render.db"))) as store:
        episodes = [EpisodicMemory(summary=f"short episode {i}") for i in range(3)]
        hits = [RetrievalHit(kind="episodic", id=store.episodic.add(episode), text=episode.summary)
                for episode in episodes]
        ids = [store.semantic.upsert(SemanticFact(entity="team", relation="uses", value=value))[0]
               for value in ("build", "tests", "review")]
        hits += [RetrievalHit(kind="semantic", id=fid, text="short fact") for fid in ids]
        statements = []
        store.conn.set_trace_callback(statements.append)
        with monkeypatch.context() as patch:
            patch.setattr(advisory, "build_advisory", lambda *args, max_chars: "x" * max_chars)
            context, advisory_text, selected, info = render_injection(store, "q", hits, 300)
        store.conn.set_trace_callback(None)
        selects = [sql for sql in statements if sql.startswith("SELECT")]
        assert len(selects) == 2
        assert all("embedding" not in sql for sql in selects)
        assert info["chars"] == len(context) == 300
        assert context.endswith("\n\n" + advisory_text)
        assert selected == hits


def test_vcs_materialized_database_has_historical_keywords(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMAGENT_VCS", "1")
    path = str(tmp_path / "source.db")
    restored = str(tmp_path / "materialized.db")
    with closing(SqliteStore(path)) as store:
        fid, _ = store.semantic.upsert(SemanticFact(entity="team", relation="uses", value="mercury"))
        version = store.vcs.head()
        store.conn.execute("UPDATE semantic SET value='pluto' WHERE id=?", (fid,))
        store.conn.commit()
        store.vcs.materialize(version, restored)
        assert store.semantic.search_fts("pluto")[0][0] == fid
    with closing(sqlite3.connect(restored)) as conn:
        assert full_text.search(conn, "semantic", "mercury", 10)[0][0] == fid
        assert not full_text.search(conn, "semantic", "pluto", 10)
        assert not conn.execute("SELECT 1 FROM fts_pending").fetchone()
