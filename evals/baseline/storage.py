"""Measure the SQLite upgrade and recovery path on disposable database copies."""
from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

from memagent import settings
from memagent.storage import SqliteStore, full_text
from memagent.storage.sqlite_repo import SCHEMA

_ROW_KEYS = {
    "episodic": "id", "semantic": "id", "procedural": "id",
    "entity_alias": "alias", "memory_conflict": "conflict_id", "meta": "id",
    "vector_revision": "kind, memory_id", "vector_provenance": "kind, memory_id",
    "vector_model_state": "kind", "vcs_commit": "id", "vcs_version": "id", "vcs_blob": "hash",
}
_MARKERS = {"episodic": "baselineepisode", "semantic": "baselinefact"}
_CREATED = "2026-01-01T00:00:00+00:00"


class _InterruptedRebuild(Exception):
    pass


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _read_only(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True, timeout=5)


def _file_bytes(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _size(conn: sqlite3.Connection, path: Path) -> dict:
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    return {
        "db_bytes": _file_bytes(path),
        "wal_bytes": _file_bytes(path.with_name(path.name + "-wal")),
        "allocated_page_bytes": pages * page_size,
        "free_page_bytes": conn.execute("PRAGMA freelist_count").fetchone()[0] * page_size,
        "journal_mode": conn.execute("PRAGMA journal_mode").fetchone()[0],
    }


def _counts(conn: sqlite3.Connection) -> dict:
    counts = {}
    for table in full_text.COLUMNS:
        total, active = conn.execute(
            f"SELECT COUNT(*), COUNT(CASE WHEN status='active' THEN 1 END) FROM {table}"
        ).fetchone()
        counts[table] = {"total": total, "active": active}
    return counts


def _original_columns(conn: sqlite3.Connection) -> dict[str, tuple[str, ...]]:
    return {
        table: cols for table in _ROW_KEYS
        if (cols := tuple(row[1] for row in conn.execute(f"PRAGMA table_info({table})")))
    }


def _row_digest(conn: sqlite3.Connection, columns: dict[str, tuple[str, ...]]) -> bytes:
    # Only compare data that existed before migration. Newly added columns can keep their defaults.
    digest = hashlib.sha256()
    for table, names in columns.items():
        quoted = ", ".join('"' + name.replace('"', '""') + '"' for name in names)
        digest.update(table.encode())
        for row in conn.execute(f"SELECT {quoted} FROM {table} ORDER BY {_ROW_KEYS[table]}"):
            digest.update(repr(tuple(row)).encode("utf-8", "surrogatepass") + b"\n")
    return digest.digest()


def _seed_legacy(path: Path) -> None:
    """Reproduce the former external-content FTS layout with retained historical postings."""
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA)
        with conn:
            conn.executemany(
                "INSERT INTO episodic(summary, created_at, status) VALUES (?, ?, ?)",
                ((f"storage baseline episode {i} {_MARKERS['episodic']}", _CREATED,
                  "active" if i < 11 else "archived") for i in range(86)),
            )
            conn.executemany(
                "INSERT INTO semantic(entity, relation, value, valid_from, status) VALUES (?, ?, ?, ?, ?)",
                ((f"storage-item-{i}", "configuration", f"storage baseline fact {i} {_MARKERS['semantic']}",
                  _CREATED, "active" if i < 450 else "superseded") for i in range(550)),
            )
            conn.execute(
                "INSERT INTO entity_alias(alias, canonical, created_at) VALUES ('sample', 'storage-item-0', ?)",
                (_CREATED,),
            )
            conn.execute(
                "INSERT INTO memory_conflict(old_id, new_id, created_at, status) VALUES (1, 2, ?, 'resolved')",
                (_CREATED,),
            )
            for table, column in full_text.COLUMNS.items():
                index = f"{table}_fts"
                conn.execute(
                    f"CREATE VIRTUAL TABLE {index} USING fts5({column}, content='{table}', content_rowid='id')"
                )
                source = conn.execute(f"SELECT id, {column} FROM {table}")
                conn.executemany(f"INSERT INTO {index}(rowid, {column}) VALUES (?, ?)",
                                 ((rid, full_text.bigram(text)) for rid, text in source))


@contextmanager
def _measure_open(path: Path):
    original_transaction = SqliteStore.transaction
    original_rebuild = full_text.rebuild
    timings = {"fts_rebuild_ms": None, "schema_write_lock_ms": None}

    @contextmanager
    def timed_transaction(store):
        with original_transaction(store) as transaction:
            acquired = time.perf_counter()
            yield transaction
        timings["schema_write_lock_ms"] = _elapsed_ms(acquired)

    def timed_rebuild(conn):
        started = time.perf_counter()
        counts = original_rebuild(conn)
        timings["fts_rebuild_ms"] = _elapsed_ms(started)
        return counts

    with patch.object(SqliteStore, "transaction", timed_transaction), patch.object(full_text, "rebuild", timed_rebuild):
        started = time.perf_counter()
        store = SqliteStore(str(path))
        timings["open_ms"] = _elapsed_ms(started)
    with store:
        yield store, timings


def _physical_integrity(conn: sqlite3.Connection) -> bool:
    return [row[0] for row in conn.execute("PRAGMA integrity_check")] == ["ok"]


def _fts_membership(conn: sqlite3.Connection) -> bool:
    # Pending raw SQLite writes are reconciled during startup. The FTS table stores all
    # retrievable statuses; unresolved conflicts are independently filtered at search time.
    statuses = tuple(settings.RETRIEVABLE_STATUSES)
    marks = ",".join("?" for _ in statuses)
    for table in full_text.COLUMNS:
        expected = {row[0] for row in conn.execute(
            f"SELECT id FROM {table} WHERE status IN ({marks})", statuses
        )}
        indexed = {row[0] for row in conn.execute(f"SELECT rowid FROM {table}_fts")}
        if expected != indexed:
            return False
    return not conn.execute("SELECT 1 FROM fts_pending LIMIT 1").fetchone()


def _fts_integrity(conn: sqlite3.Connection) -> bool:
    try:
        with conn:
            for table in full_text.COLUMNS:
                index = f"{table}_fts"
                conn.execute(f"INSERT INTO {index}({index}, rank) VALUES ('integrity-check', 1)")
    except sqlite3.DatabaseError:
        return False
    return True


def _backup(conn: sqlite3.Connection, destination: Path) -> float:
    deadline = time.perf_counter() + 30

    def check_deadline(_status, _remaining, _total):
        if time.perf_counter() > deadline:
            raise TimeoutError("SQLite online backup exceeded 30 seconds")

    with closing(sqlite3.connect(destination)) as copy:
        started = time.perf_counter()
        conn.backup(copy, pages=256, progress=check_deadline, sleep=0.010)
        copy.execute("PRAGMA journal_mode=DELETE").fetchone()
        return _elapsed_ms(started)


def _measure_copy(path: Path, directory: Path) -> dict:
    with closing(_read_only(path)) as before_conn:
        before = {**_size(before_conn, path), "counts": _counts(before_conn),
                  "migration_needed": full_text.needs_migration(before_conn)}
        columns = _original_columns(before_conn)
        digest = _row_digest(before_conn, columns)
        pre_integrity = _physical_integrity(before_conn)

    backup_path = directory / "restored.db"
    with _measure_open(path) as (store, first_open):
        conn = store.conn
        after = {**_size(conn, path), "counts": _counts(conn), "vcs_attached": store.vcs is not None}
        checks = {
            "integrity_before": pre_integrity,
            "integrity_after": _physical_integrity(conn),
            "original_rows_preserved": _row_digest(conn, columns) == digest,
            "fts_membership_matches_source": _fts_membership(conn),
            "fts_integrity": _fts_integrity(conn),
            "expected_rebuild": (first_open["fts_rebuild_ms"] is not None) == before["migration_needed"],
        }
        migrated_columns = _original_columns(conn)
        migrated_digest = _row_digest(conn, migrated_columns)
        copied_ms = _backup(conn, backup_path)

    with _measure_open(path) as (_store, reopen):
        checks["reopen_skips_rebuild"] = reopen["fts_rebuild_ms"] is None

    with _measure_open(backup_path) as (restored, restored_open):
        backup_restore = {
            "backup_ms": copied_ms,
            "backup_db_bytes": _file_bytes(backup_path),
            "restore_open_ms": restored_open["open_ms"],
            "original_rows_preserved": _row_digest(restored.conn, columns) == digest,
            "migrated_rows_preserved": _row_digest(restored.conn, migrated_columns) == migrated_digest,
            "integrity": _physical_integrity(restored.conn),
            "fts_membership_matches_source": _fts_membership(restored.conn),
        }
    checks["backup_restored"] = all(backup_restore[key] for key in (
        "original_rows_preserved", "migrated_rows_preserved", "integrity", "fts_membership_matches_source",
    ))
    return {"before": before, "after": after, "first_open": first_open, "reopen": reopen,
            "integrity_checks": checks, "backup_restore": backup_restore, "passed": all(checks.values())}


def _legacy_postings(conn: sqlite3.Connection) -> dict[str, list[int]]:
    return {
        table: [row[0] for row in conn.execute(
            f"SELECT rowid FROM {table}_fts WHERE {table}_fts MATCH ? ORDER BY rowid", (marker,)
        )]
        for table, marker in _MARKERS.items()
    }


def _exercise_rollback(path: Path) -> dict:
    with closing(_read_only(path)) as conn:
        columns = _original_columns(conn)
        digest = _row_digest(conn, columns)
        before = _legacy_postings(conn)

    original = full_text.bigram
    episodes_reindexed = 0

    def interrupt_second_index(text):
        nonlocal episodes_reindexed
        if _MARKERS["semantic"] in text:
            raise _InterruptedRebuild
        episodes_reindexed += 1
        return original(text)

    interrupted = False
    with patch.object(full_text, "bigram", interrupt_second_index):
        try:
            with SqliteStore(str(path)):
                pass
        except _InterruptedRebuild:
            interrupted = True

    with closing(_read_only(path)) as conn:
        rolled_back = (full_text.needs_migration(conn) and
                       not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='fts_pending'").fetchone() and
                       _legacy_postings(conn) == before and _row_digest(conn, columns) == digest)

    with _measure_open(path) as (store, timings):
        recovered = (not full_text.needs_migration(store.conn) and
                     _row_digest(store.conn, columns) == digest and _fts_membership(store.conn))
    return {"failure_in_second_index": interrupted and episodes_reindexed > 0,
            "first_index_rows_reindexed_before_failure": episodes_reindexed,
            "original_indexes_and_rows_restored": bool(rolled_back),
            "retry_succeeded": recovered, "retry_ms": timings["open_ms"]}


def run_storage(workdir: Path, source: Path | None = None) -> dict:
    """Use disposable scratch directories. Optional source is only opened with SQLite mode=ro."""
    with tempfile.TemporaryDirectory(prefix="storage-", dir=workdir) as tmp:
        directory = Path(tmp)
        legacy = directory / "legacy.db"
        _seed_legacy(legacy)
        rollback_db = directory / "rollback.db"
        with closing(_read_only(legacy)) as conn:
            _backup(conn, rollback_db)
        synthetic = _measure_copy(legacy, directory)
        rollback = _exercise_rollback(rollback_db)
        synthetic["rollback"] = rollback
        synthetic["passed"] &= all(rollback[key] for key in (
            "failure_in_second_index", "original_indexes_and_rows_restored", "retry_succeeded",
        ))
        result = {"synthetic": synthetic, "passed": synthetic["passed"]}
        if source is not None:
            target = directory / "snapshot"
            target.mkdir()
            snapshot = target / "snapshot.db"
            with closing(_read_only(source)) as conn:
                size = _size(conn, source.resolve())
                copied_ms = _backup(conn, snapshot)
            measured = _measure_copy(snapshot, target)
            measured["source_snapshot"] = {"source_open_mode": "sqlite_mode_ro",
                                           "size_at_backup_start": size, "backup_ms": copied_ms}
            result["snapshot"] = measured
            result["passed"] &= measured["passed"]
        return result
