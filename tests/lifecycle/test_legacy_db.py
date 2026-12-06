"""老库兼容：缺 last_verified_at / 旧向量元数据的库，打开、检索、备份恢复不崩。

验收要点（task-12 第 3 项）：
1. 建库：SqliteStore 打开旧结构库时补列/补表/补触发器，幂等且不丢数据。
2. 检索：旧向量只有 embedding(JSON)、没有 embedding_blob / vector_revision /
   vector_provenance / vector_model_state，检索照常走 JSON 向量，不崩。
3. 备份/恢复：旧库热备份 -> 恢复空目录 -> 事实仍可查。
4. 不伪造验证时间：缺 last_verified_at 的存量行读出空串（未知），绝不用
   valid_from（生效时间）冒充「最后一次独立确认时间」。
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest import mock

from memagent import backup, settings
from memagent.core.vectors import hash_embed
from memagent.storage import SqliteStore
from memagent.storage.vector_search import (
    get_vector_model_state,
    vector_provenance_map,
)

from tests.lifecycle._support import (
    active_values,
    restore_backup,
    retrievable_hits,
    verify_manifest,
)

# task-7/8 之前的结构：只有 embedding(JSON)，没有 blob/版本表/来源表；
# semantic 缺 last_verified_at / validity_context / raw_* / superseded_by /
# evidence_count / source_event_ids / hit_count；episodic 缺 P0/P2 加的那批列。
_LEGACY_SCHEMA = """
CREATE TABLE episodic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL,
    context TEXT DEFAULT '',
    action TEXT DEFAULT '',
    outcome TEXT DEFAULT '',
    importance REAL DEFAULT 0,
    created_at TEXT NOT NULL,
    access_count INTEGER DEFAULT 0,
    last_access_at TEXT DEFAULT '',
    strength REAL DEFAULT 0,
    status TEXT DEFAULT 'active',
    embedding TEXT DEFAULT '[]'
);
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL,
    relation TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL DEFAULT 0,
    valid_from TEXT NOT NULL,
    valid_to TEXT DEFAULT '',
    conflict_note TEXT DEFAULT '',
    embedding TEXT DEFAULT '[]',
    status TEXT DEFAULT 'active'
);
"""

_EPISODE_TEXT = "我的编辑器主题一直是蓝色，用了很多年。"
_FACT_TEXT = "我的编辑器主题是蓝色。"


class TestLegacyDatabase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mem-life-legacy-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.backup_dir = os.path.join(self.tmp, "backups")
        self._patch = mock.patch.object(settings, "BACKUP_DIR", self.backup_dir)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def _create_legacy_db(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        con = sqlite3.connect(path)
        try:
            con.executescript(_LEGACY_SCHEMA)
            con.execute(
                "INSERT INTO episodic(summary, importance, created_at, strength, embedding)"
                " VALUES (?,?,?,?,?)",
                (_EPISODE_TEXT, 0.6, "2026-01-01T08:00:00+00:00", 0.5,
                 json.dumps(hash_embed(_EPISODE_TEXT, settings.EMBED_FALLBACK_DIM))))
            con.execute(
                "INSERT INTO semantic(entity, relation, value, confidence, valid_from, embedding)"
                " VALUES (?,?,?,?,?,?)",
                ("user", "prefers_theme", "蓝色", 0.9, "2026-01-01T08:00:00+00:00",
                 json.dumps(hash_embed(_FACT_TEXT, settings.EMBED_FALLBACK_DIM))))
            con.commit()
        finally:
            con.close()

    # ---------- 1) + 2) 打开旧库：补结构、旧向量可检索 ----------
    def test_open_legacy_db_upgrades_schema_and_keeps_old_vectors(self):
        path = os.path.join(self.tmp, "legacy", "memory.db")
        self._create_legacy_db(path)
        store = SqliteStore(path)
        self.addCleanup(store.close)

        columns = {row["name"] for row in store.conn.execute("PRAGMA table_info(semantic)")}
        for column in ("last_verified_at", "validity_context", "embedding_blob",
                       "superseded_by", "evidence_count", "source_event_ids",
                       "raw_entity", "raw_value", "hit_count"):
            self.assertIn(column, columns, f"旧库应补建 semantic.{column}")

        tables = {row[0] for row in store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("vector_revision", "vector_provenance", "vector_model_state"):
            self.assertIn(table, tables, f"旧库应补建 {table}")
        self.assertEqual(vector_provenance_map(store.conn, "semantic"), {},
                         "旧库没有来源记录：必须保持未知，而不是伪造")
        self.assertIsNone(get_vector_model_state(store.conn, "semantic"))

        # 4) 未知验证时间不被伪造：空串 = 未知，不能用 valid_from 冒充。
        fact = store.semantic.get(1)
        self.assertEqual(fact.value, "蓝色")
        self.assertEqual(fact.last_verified_at, "")
        self.assertNotEqual(fact.last_verified_at, fact.valid_from)
        self.assertEqual(fact.validity_context, "")

        # 2) 检索不崩，且旧 JSON 向量仍能召回这条事实（向量表建了但空）。
        hits = retrievable_hits(store, "编辑器主题是什么颜色？")
        self.assertIn(("semantic", 1), hits)
        revisions = store.conn.execute(
            "SELECT COUNT(*) FROM vector_revision").fetchone()[0]
        self.assertEqual(revisions, 0, "旧行没有版本记录也应可读（缺版本=首次读取）")

    # ---------- 3) 旧库备份 + 恢复 ----------
    def test_legacy_db_backup_restore_roundtrip(self):
        path = os.path.join(self.tmp, "legacy2", "memory.db")
        self._create_legacy_db(path)
        store = SqliteStore(path)
        self.addCleanup(store.close)

        manifest = backup.create_backup(store, tag="legacy", keep=5,
                                        include_sessions=False)
        verify_manifest(self, manifest)
        memory_file = next(f for f in manifest["files"] if f["name"] == "memory")
        self.assertEqual(memory_file["counts"]["semantic"], 1)
        self.assertEqual(memory_file["counts"]["episodic"], 1)

        restored = restore_backup(manifest, os.path.join(self.tmp, "restored"))
        store2 = SqliteStore(restored["memory"])
        self.addCleanup(store2.close)
        self.assertEqual(active_values(store2), ["蓝色"])
        self.assertEqual(store2.semantic.get(1).last_verified_at, "",
                         "恢复不能把未知验证时间补成 valid_from")
        self.assertIn(("semantic", 1), retrievable_hits(store2, "编辑器主题颜色"))

        # 旧库没有 FTS 索引内容：ext-content 表是空的，向量通道仍可用；
        # rebuild-fts 是给需要关键词通道的旧库准备的补建命令（这里只验证调用不崩）。
        from memagent.maintenance import rebuild_fts
        report = rebuild_fts(store2, dry_run=True)
        self.assertEqual(report["semantic"], 1)
        self.assertEqual(report["episodic"], 1)


if __name__ == "__main__":
    unittest.main()
