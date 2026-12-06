"""Isolate project memory in one SQLite database per host-verified workspace."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager

from memagent.workspace_paths import workspace_path


@contextmanager
def open_workspace(store, key: str, *, create: bool = False):
    path = workspace_path(store.db_path, key)
    if not create and not path.is_file():
        yield None
        return
    from memagent.storage import SqliteStore
    with SqliteStore(str(path)) as workspace:
        yield workspace


def entry_key(session_id: str, identifier: str) -> str:
    return hashlib.sha256((session_id + "\0" + identifier).encode("utf-8")).hexdigest()


def initialize(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS workspace_receipt (
        key TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn INTEGER,
        status TEXT NOT NULL, result TEXT NOT NULL, updated_at TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS fact_origin (
        fact_id INTEGER NOT NULL, session_id TEXT NOT NULL, seq INTEGER NOT NULL,
        PRIMARY KEY(fact_id, session_id, seq)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS workspace_event (
        session_id TEXT NOT NULL, seq INTEGER NOT NULL, episode_id INTEGER NOT NULL,
        PRIMARY KEY(session_id, seq)
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS workspace_card (
        name TEXT PRIMARY KEY, body TEXT NOT NULL, updated_at TEXT NOT NULL
    )""")


def install_validity_history(conn):
    """Keep separate intervals when a fact is approved, archived or restored."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='semantic_validity_insert'").fetchone():
        return
    conn.execute("""CREATE TABLE IF NOT EXISTS semantic_validity (
        id INTEGER PRIMARY KEY, fact_id INTEGER NOT NULL, opened_at TEXT NOT NULL, closed_at TEXT
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS semantic_validity_fact ON semantic_validity(fact_id)")
    conn.execute("""INSERT INTO semantic_validity(fact_id,opened_at,closed_at)
        SELECT id, valid_from, NULLIF(valid_to,'') FROM semantic
        WHERE valid_from<>'' AND (status='active' OR (status IN ('archived','superseded') AND valid_to<>''))
          AND NOT EXISTS (SELECT 1 FROM memory_conflict WHERE new_id=semantic.id AND resolution='keep-old')""")
    conn.execute("""CREATE TRIGGER semantic_validity_insert AFTER INSERT ON semantic
        WHEN NEW.status='active'
          OR (NEW.status IN ('archived','superseded') AND NULLIF(NEW.valid_to,'') IS NOT NULL)
        BEGIN
          INSERT INTO semantic_validity(fact_id,opened_at,closed_at)
          VALUES(NEW.id,NEW.valid_from,NULLIF(NEW.valid_to,''));
        END""")
    conn.execute("""CREATE TRIGGER semantic_validity_transition AFTER UPDATE OF status ON semantic
        WHEN OLD.status<>NEW.status
        BEGIN
          UPDATE semantic_validity SET closed_at=COALESCE(NULLIF(NEW.valid_to,''),strftime('%Y-%m-%dT%H:%M:%fZ','now'))
          WHERE fact_id=NEW.id AND OLD.status='active'
            AND (closed_at IS NULL OR julianday(closed_at) >
                 julianday(COALESCE(NULLIF(NEW.valid_to,''),strftime('%Y-%m-%dT%H:%M:%fZ','now'))));
          INSERT INTO semantic_validity(fact_id,opened_at,closed_at)
          SELECT NEW.id,strftime('%Y-%m-%dT%H:%M:%fZ','now'),NULLIF(NEW.valid_to,'') WHERE NEW.status='active';
        END""")
