"""The operational baseline observes realistic recovery without mutating its input."""
import hashlib
import json
import sqlite3
from contextlib import closing

from evals.baseline.storage import _seed_legacy, run_storage


def test_synthetic_baseline_measures_migration_and_recovery(tmp_path):
    report = run_storage(tmp_path)
    synthetic = report["synthetic"]
    assert report["passed"]
    assert synthetic["before"]["migration_needed"]
    assert synthetic["before"]["counts"] == synthetic["after"]["counts"]
    assert synthetic["first_open"]["fts_rebuild_ms"] is not None
    assert synthetic["reopen"]["fts_rebuild_ms"] is None
    assert synthetic["rollback"]["first_index_rows_reindexed_before_failure"] == 11
    assert synthetic["backup_restore"]["original_rows_preserved"]
    assert not list(tmp_path.iterdir())


def test_snapshot_includes_committed_wal_and_only_reports_aggregates(tmp_path):
    source = tmp_path / "only-source.db"
    _seed_legacy(source)
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        with writer:
            writer.execute(
                "INSERT INTO semantic(entity, relation, value, valid_from) VALUES ('CHECK_NO_SENSITIVE_TEXT',"
                "'name', 'CHECK_NO_SENSITIVE_TEXT', '2026-01-01')"
            )
        wal = source.with_name(source.name + "-wal")
        main_before = hashlib.sha256(source.read_bytes()).digest()
        wal_before = hashlib.sha256(wal.read_bytes()).digest()

        report = run_storage(tmp_path, source)

        assert report["passed"]
        assert report["snapshot"]["before"]["counts"]["semantic"]["active"] == 451
        serialized = json.dumps(report)
        assert "CHECK_NO_SENSITIVE_TEXT" not in serialized
        assert source.name not in serialized
        assert hashlib.sha256(source.read_bytes()).digest() == main_before
        assert hashlib.sha256(wal.read_bytes()).digest() == wal_before
