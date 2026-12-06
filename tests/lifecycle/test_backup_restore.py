"""备份生命周期：热备份 -> 清单校验 -> 恢复空目录 -> 关键事实仍可查。

这是 task-12 的第 1 项验收：证明「备份完整性」与「恢复后事实可查」，并明确
区分 **当前视图** 与 **时间点副本** 两件事：
- 备份 = 创建那一刻的完整快照（含当前值、VCS 历史、审计）；
- 恢复旧备份 = 时间机器：备份之后发生的撤回/取代会一起消失，旧值重新 active。
  这是备份的固有语义（不是 bug），安全流程见 docs/MEMORY-LIFECYCLE.md。
- 恢复「撤回后」的备份：被取代/已删除的记忆仍在库里（历史副本），但 status
  决定它们不冒充现状——active 视图与检索都不返回它们。
"""
from __future__ import annotations

import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest import mock

from memagent import backup, settings
from memagent.storage import SessionStore, SqliteStore

from tests.lifecycle._support import (
    active_values,
    restore_backup,
    retrievable_hits,
    sha256_file,
    verify_manifest,
    write_episode,
    write_fact,
)


class TestBackupRestoreLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mem-life-backup-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = os.path.join(self.tmp, "src")
        os.makedirs(self.src)
        self.backup_dir = os.path.join(self.tmp, "backups")
        self._patch = mock.patch.object(settings, "BACKUP_DIR", self.backup_dir)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        self.store = SqliteStore(os.path.join(self.src, "memory.db"))
        self.addCleanup(self.store.close)

    # ---------- 正常往返 ----------
    def test_manifest_integrity_and_restore_roundtrip(self):
        theme = write_fact(self.store, "user", "prefers_theme", "蓝色",
                           episode_text="我的编辑器主题一直是蓝色，看着舒服。")
        city = write_fact(self.store, "user", "home_city", "杭州",
                          episode_text="我住在杭州，周末常去西湖。")
        manifest = backup.create_backup(self.store, tag="life", keep=5,
                                        include_sessions=False)

        verify_manifest(self, manifest)
        memory_file = next(f for f in manifest["files"] if f["name"] == "memory")
        self.assertEqual(memory_file["counts"]["semantic"], 2)
        self.assertEqual(memory_file["counts"]["episodic"], 2)

        restored = restore_backup(manifest, os.path.join(self.tmp, "restored"))
        # 备份产物必须是单文件可独立打开的归档件（journal_mode=DELETE），
        # 不能依赖原库的 -wal/-shm。
        with sqlite3.connect(restored["memory"]) as con:
            self.assertEqual(
                con.execute("PRAGMA journal_mode").fetchone()[0].lower(), "delete")
        store = SqliteStore(restored["memory"])
        self.addCleanup(store.close)

        self.assertEqual(sorted(active_values(store)), sorted(["蓝色", "杭州"]))
        hits = retrievable_hits(store, "编辑器主题是什么颜色？")
        self.assertIn(("semantic", theme["fact_id"]), hits)
        # 恢复出来的库是可写的：后续写入不应报错（不是只读备份）
        write_fact(store, "user", "home_city", "苏州", episode_text="我搬到苏州了。")
        self.assertEqual(sorted(active_values(store)), sorted(["蓝色", "苏州"]))
        self.assertIsNotNone(store.semantic.get(city["fact_id"]))  # 旧版仍在历史里

    # ---------- 恢复后的「现状」口径 ----------
    def test_restored_backup_does_not_pose_superseded_or_deleted_as_current(self):
        blue = write_fact(self.store, "user", "prefers_theme", "蓝色",
                          episode_text="我的编辑器主题一直是蓝色。")
        green = write_fact(self.store, "user", "prefers_theme", "绿色",
                           episode_text="我改主意了，编辑器主题以后用绿色。")
        self.assertEqual(green["action"], "superseded")
        self.assertIn(blue["fact_id"], green["superseded"])
        junk_episode = write_episode(self.store, "一条马上要被软删除的临时情景。")
        self.store.episodic.set_status(junk_episode, "deleted")

        manifest = backup.create_backup(self.store, tag="post-retract", keep=5,
                                        include_sessions=False)
        verify_manifest(self, manifest)
        restored = restore_backup(manifest, os.path.join(self.tmp, "restored-post"))
        store = SqliteStore(restored["memory"])
        self.addCleanup(store.close)

        # 1) active 视图只有新值；旧值仍在库里，但 status=superseded 且指向新版。
        self.assertEqual(active_values(store), ["绿色"])
        old = store.semantic.get(blue["fact_id"])
        self.assertIsNotNone(old)
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.superseded_by, green["fact_id"])
        # 2) 检索不把旧值当作可用的现状事实返回。
        semantic_hits = [hit for hit in retrievable_hits(store, "我的编辑器主题颜色")
                         if hit[0] == "semantic"]
        self.assertNotIn(("semantic", blue["fact_id"]), semantic_hits)
        self.assertIn(("semantic", green["fact_id"]), semantic_hits)
        # 3) 软删除的情景不进入 active 视图/检索，但历史行还在（可审计、可恢复）。
        self.assertNotIn(junk_episode,
                         [m.id for m in store.episodic.fetch(status="active", limit=10 ** 9)])
        self.assertIn(junk_episode,
                      [m.id for m in store.episodic.fetch(status="deleted", limit=10 ** 9)])
        self.assertNotIn(("episodic", junk_episode),
                         retrievable_hits(store, "马上要被软删除的临时情景"))

    # ---------- 旧备份会让旧内容回来（本次要证明的事实） ----------
    def test_restoring_pre_retraction_backup_revives_old_value(self):
        blue = write_fact(self.store, "user", "prefers_theme", "蓝色",
                          episode_text="我的编辑器主题一直是蓝色。")
        head_pre = self.store.vcs.head("main")
        manifest_pre = backup.create_backup(self.store, tag="pre", keep=5,
                                            include_sessions=False)
        green = write_fact(self.store, "user", "prefers_theme", "绿色",
                           episode_text="我改主意了，编辑器主题以后用绿色。")
        head_post = self.store.vcs.head("main")
        self.assertNotEqual(head_pre, head_post)
        manifest_post = backup.create_backup(self.store, tag="post", keep=5,
                                             include_sessions=False)

        # 恢复「撤回后」的备份：现状是新值，旧值只是历史。
        store_post = SqliteStore(
            restore_backup(manifest_post, os.path.join(self.tmp, "post"))["memory"])
        self.addCleanup(store_post.close)
        self.assertEqual(active_values(store_post), ["绿色"])
        self.assertEqual(store_post.vcs.head("main"), head_post)

        # 恢复「撤回前」的备份：旧值重新变成 active，新版整段消失——
        # 备份是时间点副本，恢复它不是「合并」，也无法只恢复某一条记忆。
        store_pre = SqliteStore(
            restore_backup(manifest_pre, os.path.join(self.tmp, "pre"))["memory"])
        self.addCleanup(store_pre.close)
        self.assertEqual(active_values(store_pre), ["蓝色"])
        self.assertIsNone(store_pre.semantic.get(green["fact_id"]))
        self.assertEqual(store_pre.semantic.get(blue["fact_id"]).status, "active")
        self.assertEqual(store_pre.vcs.head("main"), head_pre)
        # 新增 commit（绿色那次取代）随旧快照一起消失：备份恢复会回滚历史本身。
        self.assertNotIn(green["fact_id"],
                         [int(r[0]) for r in store_pre.conn.execute(
                             "SELECT id FROM semantic")])

    # ---------- sessions.db 是独立产物 ----------
    def test_backup_includes_sessions_as_separate_artifact(self):
        session_store = SessionStore(os.path.join(self.src, "sessions.db"))
        self.addCleanup(session_store.close)
        session_store.append("s-1", "user", "我对花生过敏，别给我点花生。")

        manifest = backup.create_backup(self.store, tag="with-sessions", keep=5,
                                        include_sessions=True)
        verify_manifest(self, manifest)
        self.assertEqual({f["name"] for f in manifest["files"]}, {"memory", "sessions"})
        sessions_file = next(f for f in manifest["files"] if f["name"] == "sessions")
        self.assertEqual(sessions_file["counts"]["session"], 1)
        self.assertEqual(sessions_file["counts"]["session_message"], 1)

        restored = restore_backup(manifest, os.path.join(self.tmp, "restored-sessions"))
        self.assertTrue(restored["sessions"])
        restored_sessions = SessionStore(restored["sessions"])
        self.addCleanup(restored_sessions.close)
        messages = restored_sessions.messages("s-1")
        self.assertEqual([m["content"] for m in messages],
                         ["我对花生过敏，别给我点花生。"])

    # ---------- 篡改/截断检测 ----------
    def test_manifest_detects_tampered_and_truncated_backup(self):
        write_fact(self.store, "user", "prefers_theme", "蓝色",
                   episode_text="我的编辑器主题一直是蓝色。")
        manifest = backup.create_backup(self.store, tag="tamper", keep=5,
                                        include_sessions=False)
        original = manifest["files"][0]["path"]
        expected_sha = manifest["files"][0]["sha256"]

        tampered = os.path.join(self.tmp, "tampered.db")
        shutil.copy2(original, tampered)
        with open(tampered, "ab") as fh:
            fh.write(b"tampered-after-backup")
        self.assertNotEqual(sha256_file(tampered), expected_sha,
                            "清单 sha256 必须能发现备份文件被改写")

        truncated = os.path.join(self.tmp, "truncated.db")
        shutil.copy2(original, truncated)
        with open(truncated, "r+b") as fh:
            fh.truncate(256)
        with self.assertRaises(sqlite3.DatabaseError):
            backup.inspect_db(truncated)


if __name__ == "__main__":
    unittest.main()
