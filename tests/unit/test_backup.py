"""备份模块测试：在线热备份、完整性校验、清单、轮转。

与 test_maintenance.TestBackupAndMigrationLog 的分工：那边测的是
`SqliteStore.backup()`（迁移命令的内部前置，只管拷一份），这边测的是运维侧的
memagent/backup.py（校验 + 清单 + 保留策略）。
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from memagent import backup, settings
from memagent.core import EpisodicMemory
from memagent.storage import SqliteStore


class TestBackup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bdir = os.path.join(self.tmp, "backups")
        self._patch = mock.patch.object(settings, "BACKUP_DIR", self.bdir)
        self._patch.start()
        self.store = SqliteStore(os.path.join(self.tmp, "memory.db"))

    def tearDown(self):
        self.store.close()
        self._patch.stop()

    def test_create_backup_verifies_and_writes_manifest(self):
        self.store.episodic.add(EpisodicMemory(summary="一条会被备份的记忆", strength=0.9))
        rep = backup.create_backup(self.store, tag="t1", keep=5, include_sessions=False)

        self.assertEqual(len(rep["files"]), 1)
        f = rep["files"][0]
        self.assertTrue(os.path.isfile(f["path"]))
        self.assertEqual(f["integrity"], "ok")
        self.assertEqual(f["counts"]["episodic"], 1)
        self.assertEqual(len(f["sha256"]), 64)
        self.assertTrue(os.path.isfile(rep["manifest_path"]))

        with open(rep["manifest_path"], encoding="utf-8") as fh:
            m = json.load(fh)
        self.assertEqual(m["tag"], "t1")
        self.assertEqual(m["files"][0]["sha256"], f["sha256"])

    def test_prune_keeps_newest_groups(self):
        self.store.episodic.add(EpisodicMemory(summary="x", strength=0.9))
        for _ in range(3):
            backup.create_backup(self.store, tag="t", keep=2, include_sessions=False)
        # 每次建完立即按 keep=2 轮转，最终只应剩 2 组
        groups = backup.list_backups()["groups"]
        self.assertEqual(len(groups), 2)
        memory_files = [fn for fn in os.listdir(self.bdir) if fn.startswith("memory.")]
        self.assertEqual(len(memory_files), 2)

    def test_list_reports_groups_and_legacy(self):
        self.store.episodic.add(EpisodicMemory(summary="x", strength=0.9))
        backup.create_backup(self.store, tag="t", keep=5, include_sessions=False)
        open(os.path.join(self.bdir, "memory.db.legacy.20260101T000000Z.bak"), "w").close()
        rep = backup.list_backups()
        self.assertEqual(len(rep["groups"]), 1)
        self.assertEqual(len(rep["legacy"]), 1)
        self.assertGreater(rep["keep"], 0)


if __name__ == "__main__":
    unittest.main()
