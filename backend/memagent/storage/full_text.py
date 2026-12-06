"""SQLite FTS5 indexes of the tokenized text used by keyword recall."""
from __future__ import annotations

import sqlite3

from memagent import settings
from memagent.core.text import bigram


COLUMNS = {"episodic": "summary", "semantic": "value"}

# All queries using this predicate alias the source table as memory.
UNDISPUTED = """(memory.status <> 'pending' OR NOT EXISTS (
    SELECT 1 FROM memory_conflict c WHERE c.new_id=memory.id AND c.status='pending'))"""


def eligible(table: str) -> tuple[str, tuple]:
    statuses = tuple(settings.RETRIEVABLE_STATUSES)
    where = "memory.status IN (" + ",".join("?" for _ in statuses) + ")"
    if table == "semantic":
        where += " AND " + UNDISPUTED
    return where, statuses


def search(conn: sqlite3.Connection, table: str, query: str, limit: int, *,
           disputed_only: bool = False) -> list[tuple[int, float]]:
    # Quoting keeps punctuation literal. Repeated OR terms add no matching capability.
    if table not in COLUMNS:
        raise ValueError(f"Unknown FTS table: {table}")
    index = f"{table}_fts"
    tokens = dict.fromkeys(token.replace('"', '') for token in bigram(query).split())
    expression = " OR ".join(f'"{token}"' for token in tokens if token)
    if not expression or limit <= 0:
        return []
    where, statuses = eligible(table)
    if disputed_only:
        if table != "semantic":
            raise ValueError("Only semantic facts can have disputed values")
        where, statuses = f"NOT {UNDISPUTED}", ()
    rows = conn.execute(
        f"SELECT {index}.rowid, {index}.rank FROM {index} "
        f"JOIN {table} memory ON memory.id={index}.rowid "
        f"WHERE {index} MATCH ? AND {where} ORDER BY {index}.rank, {index}.rowid LIMIT ?",
        (expression, *statuses, limit))
    return [(row[0], row[1]) for row in rows]


def needs_migration(conn: sqlite3.Connection) -> bool:
    # Internal-content FTS5 tables own a _content shadow table.
    names = conn.execute(
        "SELECT name FROM sqlite_schema WHERE type='table' "
        "AND name IN ('episodic_fts_content','semantic_fts_content','fts_pending')").fetchall()
    return len(names) != 3


def rebuild(conn: sqlite3.Connection) -> dict[str, int]:
    """Recreate derived indexes within the caller's write transaction."""
    if not conn.in_transaction:
        raise RuntimeError("FTS rebuild requires a write transaction")
    statuses = tuple(settings.RETRIEVABLE_STATUSES)
    marks = ",".join("?" for _ in statuses)
    conn.execute("""CREATE TABLE IF NOT EXISTS fts_pending (
        kind TEXT NOT NULL, memory_id INTEGER NOT NULL, PRIMARY KEY(kind, memory_id)
    ) WITHOUT ROWID""")
    counts = {}
    for table, column in COLUMNS.items():
        index = f"{table}_fts"
        conn.execute(f"DROP TABLE IF EXISTS {index}")
        conn.execute(f"CREATE VIRTUAL TABLE {index} USING fts5({column})")
        # A plain sqlite3 client can write without loading application functions.
        # Invalidate obsolete postings immediately and journal the ID in the same transaction.
        invalidate = f"DELETE FROM {index} WHERE rowid=OLD.id;"
        cancel = f"DELETE FROM fts_pending WHERE kind='{table}' AND memory_id=OLD.id;"
        enqueue = f"INSERT OR REPLACE INTO fts_pending VALUES ('{table}',NEW.id);"
        for event in ("insert", "update", "delete"):
            conn.execute(f"DROP TRIGGER IF EXISTS fts_{table}_{event}_source")
        conn.execute(f"""CREATE TRIGGER fts_{table}_insert_source AFTER INSERT ON {table}
            BEGIN DELETE FROM {index} WHERE rowid=NEW.id; {enqueue} END""")
        conn.execute(f"""CREATE TRIGGER fts_{table}_update_source
            AFTER UPDATE OF id,{column},status ON {table}
            WHEN OLD.id IS NOT NEW.id OR OLD.{column} IS NOT NEW.{column} OR OLD.status IS NOT NEW.status
            BEGIN {invalidate} DELETE FROM {index} WHERE OLD.id IS NOT NEW.id AND rowid=NEW.id;
                {cancel} {enqueue} END""")
        conn.execute(f"""CREATE TRIGGER fts_{table}_delete_source AFTER DELETE ON {table}
            BEGIN {invalidate} {cancel} END""")
        rows = conn.execute(f"SELECT id,{column} FROM {table} WHERE status IN ({marks})", statuses)
        cursor = conn.executemany(f"INSERT INTO {index}(rowid,{column}) VALUES (?,?)",
                                  ((row[0], bigram(row[1])) for row in rows))
        counts[table] = cursor.rowcount
    conn.execute("DELETE FROM fts_pending")
    return counts


def attach(conn: sqlite3.Connection) -> None:
    """Install per-connection tokenization and reconcile imports from plain SQLite clients."""
    conn.create_function("memory_bigram", 1, bigram, deterministic=True)
    conn.create_function("memory_searchable", 1, lambda status: status in settings.RETRIEVABLE_STATUSES)
    for table, column in COLUMNS.items():
        conn.execute(f"""CREATE TEMP TRIGGER IF NOT EXISTS fts_{table}_consume
            AFTER INSERT ON main.fts_pending WHEN NEW.kind='{table}' BEGIN
                INSERT OR REPLACE INTO {table}_fts(rowid,{column})
                    SELECT id,memory_bigram({column}) FROM {table}
                    WHERE id=NEW.memory_id AND memory_searchable(status);
                DELETE FROM fts_pending WHERE kind=NEW.kind AND memory_id=NEW.memory_id;
            END""")
    if conn.execute("SELECT 1 FROM fts_pending LIMIT 1").fetchone() is None:
        return
    for table, column in COLUMNS.items():
        # Replay only outstanding IDs. Reading and writing the queue in one SELECT
        # can revisit the same rows, so drain using a set-based join instead.
        conn.execute(f"""INSERT OR REPLACE INTO {table}_fts(rowid,{column})
            SELECT m.id,memory_bigram(m.{column}) FROM fts_pending p
            JOIN {table} m ON m.id=p.memory_id
            WHERE p.kind=? AND memory_searchable(m.status)""", (table,))
    conn.execute("DELETE FROM fts_pending")
