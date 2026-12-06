"""「忘掉」的范围：当前值 / VCS 历史 / 审计 / 备份 / 会话缓存是不同副本。

本文件的结论就是 docs/MEMORY-LIFECYCLE.md 的验收依据：
1. 产品支持的「撤回」= 状态失效（superseded / archived / deleted），不是物理删除；
   当前视图与检索立刻不再把旧值当现状，但其他副本（VCS、审计、备份、会话）原样保留。
2. 物理 DELETE 一行，只能删掉「当前值」这一份；VCS 历史与审计仍有旧内容，
   旧备份也还能整库恢复——所以「忘掉」从来不是删一行能完成的。
3. 备份文件可以删（轮转/手工），但**只要还有任何一份副本，恢复它就会让旧值复活**。
   安全流程必须最后验证「剩余备份里没有撤回前的快照」。
4. 不实现无法撤销的硬删：本文件所有"物理删除"只发生在临时库的测试夹具里，
   用来证明历史副本的存在，不是产品功能。
"""
from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from unittest import mock

from memagent import backup, settings
from memagent.forgetting import run_forgetting
from memagent.storage import SessionStore, SqliteStore

from tests.lifecycle._support import (
    active_values,
    fact_audit_rows,
    restore_backup,
    retrievable_hits,
    verify_manifest,
    vcs_payload_values,
    write_episode,
    write_fact,
)


class TestForgetScope(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mem-life-forget-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = os.path.join(self.tmp, "src")
        os.makedirs(self.src)
        self.backup_dir = os.path.join(self.tmp, "backups")
        self._patch = mock.patch.object(settings, "BACKUP_DIR", self.backup_dir)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        self.store = SqliteStore(os.path.join(self.src, "memory.db"))
        self.addCleanup(self.store.close)

    def _retract_theme(self):
        """写蓝色 -> 备份 -> 改绿色（撤回蓝色），返回 (blue, green, pre_manifest)。"""
        blue = write_fact(self.store, "user", "prefers_theme", "蓝色",
                          episode_text="我的编辑器主题一直是蓝色。")
        manifest = backup.create_backup(self.store, tag="pre-retract", keep=5,
                                        include_sessions=False)
        green = write_fact(self.store, "user", "prefers_theme", "绿色",
                           episode_text="我改主意了，编辑器主题以后用绿色。")
        return blue, green, manifest

    # ---------- 1) 撤回只改当前状态 ----------
    def test_retraction_is_soft_and_other_copies_survive(self):
        blue, green, pre_manifest = self._retract_theme()
        self.assertIn(blue["fact_id"], green["superseded"])
        self.assertEqual(active_values(self.store), ["绿色"])

        # 当前值这一份：旧行还在，status 决定它不冒充现状。
        old = self.store.semantic.get(blue["fact_id"])
        self.assertIsNotNone(old)
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.superseded_by, green["fact_id"])
        self.assertEqual(self.store.semantic.count(None), 2, "撤回不是物理删除")

        # VCS 历史：旧 value 仍在版本流里（before/after 两侧）。
        self.assertIn("蓝色", vcs_payload_values(self.store))
        # 审计：create/superseded 两条都在，detail 里仍有旧值。
        actions = [action for action, _ in fact_audit_rows(self.store, blue["fact_id"])]
        self.assertIn("create", actions)
        self.assertIn("superseded", actions)
        self.assertTrue(any("蓝色" in detail for _, detail in
                            fact_audit_rows(self.store, blue["fact_id"])))
        # 备份：撤回不影响已存在的备份文件，它仍是一份完整旧快照。
        verify_manifest(self, pre_manifest)
        self.assertTrue(os.path.isfile(pre_manifest["files"][0]["path"]))

        # 检索：旧值不在 semantic 命中里，新值可被检索。
        semantic_hits = [hit for hit in retrievable_hits(self.store, "编辑器主题颜色")
                         if hit[0] == "semantic"]
        self.assertNotIn(("semantic", blue["fact_id"]), semantic_hits)
        self.assertIn(("semantic", green["fact_id"]), semantic_hits)

    # ---------- 2) 物理删一行只删掉「当前值」副本 ----------
    def test_physical_delete_keeps_vcs_and_audit_copies(self):
        blue = write_fact(self.store, "user", "prefers_theme", "蓝色",
                          episode_text="我的编辑器主题一直是蓝色。")
        head_before_delete = self.store.vcs.head("main")
        audit_before = fact_audit_rows(self.store, blue["fact_id"])

        # 只有测试夹具会直接 DELETE；产品没有这个入口（见 docs/MEMORY-LIFECYCLE.md）。
        self.store.conn.execute("DELETE FROM semantic WHERE id=?", (blue["fact_id"],))
        self.store.conn.commit()

        self.assertIsNone(self.store.semantic.get(blue["fact_id"]))
        self.assertEqual(self.store.semantic.count(None), 0)
        # 删除动作本身被 VCS 捕获，且 before_json 仍带着被删内容。
        delete_rows = self.store.conn.execute(
            "SELECT before_json FROM vcs_version WHERE table_name='semantic'"
            " AND row_id=? AND op='delete'", (blue["fact_id"],)).fetchall()
        self.assertEqual(len(delete_rows), 1)
        self.assertIn("蓝色", delete_rows[0]["before_json"])
        # 删除前的快照仍能完整重放这一行。
        snapshot = self.store.vcs.snapshot(head_before_delete)
        self.assertIn(blue["fact_id"], snapshot["semantic"])
        self.assertEqual(snapshot["semantic"][blue["fact_id"]]["value"], "蓝色")
        # 审计不受当前行删除影响（meta 不参与版本化，也不会级联删除）。
        self.assertEqual(fact_audit_rows(self.store, blue["fact_id"]), audit_before)
        self.assertTrue(self.store.vcs.verify()["ok"])

    # ---------- 3) 文件层面：备份能删，但副本不灭就会复活 ----------
    def test_pruning_backups_only_works_when_no_other_copy_remains(self):
        blue = write_fact(self.store, "user", "prefers_theme", "蓝色",
                          episode_text="我的编辑器主题一直是蓝色。")
        pre_manifest = backup.create_backup(self.store, tag="pre", keep=5,
                                            include_sessions=False)
        pre_db = pre_manifest["files"][0]["path"]
        # 轮转之外还有一份副本（例如用户手工另存/异机备份）——这里显式模拟。
        saved_copy = os.path.join(self.tmp, "saved-pre-retract.db")
        shutil.copy2(pre_db, saved_copy)

        green = write_fact(self.store, "user", "prefers_theme", "绿色",
                           episode_text="我改主意了，编辑器主题以后用绿色。")
        post_manifest = backup.create_backup(self.store, tag="post", keep=1,
                                             include_sessions=False)
        verify_manifest(self, post_manifest)
        # 备份轮转（keep=1）删掉了撤回前的备份组：文件层面它确实"没了"。
        self.assertFalse(os.path.exists(pre_db))
        self.assertEqual(len(backup.list_backups()["groups"]), 1)

        # 恢复保留的那份备份：旧值不冒充现状（撤回后的快照是安全的）。
        store_post = SqliteStore(
            restore_backup(post_manifest, os.path.join(self.tmp, "post"))["memory"])
        self.addCleanup(store_post.close)
        self.assertEqual(active_values(store_post), ["绿色"])
        self.assertNotIn(("semantic", blue["fact_id"]),
                         [hit for hit in retrievable_hits(store_post, "编辑器主题颜色")
                          if hit[0] == "semantic"])

        # 但轮转外的那份副本还在：恢复它，旧值立刻复活。
        # 这就是安全流程「最后验证恢复不会复活」的必要性：只删 data/backups/
        # 里的文件不等于所有副本都没了（异机/云盘/历史拷贝不在程序视野内）。
        store_saved = SqliteStore(
            restore_backup({"files": [{"name": "memory", "path": saved_copy}]},
                           os.path.join(self.tmp, "saved"))["memory"])
        self.addCleanup(store_saved.close)
        self.assertEqual(active_values(store_saved), ["蓝色"])
        self.assertEqual(store_saved.semantic.get(blue["fact_id"]).status, "active")

    # ---------- 4) 会话缓存是独立副本，可单独删除 ----------
    def test_session_cache_is_a_separate_copy_and_deletable(self):
        sessions = SessionStore(os.path.join(self.src, "sessions.db"))
        self.addCleanup(sessions.close)
        old_text = "我的编辑器主题一直是蓝色，不要给我推荐深色以外的配色。"
        sessions.append("s-1", "user", old_text)

        blue, green, _ = self._retract_theme()
        # 记忆撤回后，会话缓存原文仍在（这是第四份副本，不会被记忆状态影响）。
        self.assertIn(old_text, [m["content"] for m in sessions.messages("s-1")])

        # 撤回后做的备份把会话缓存也打包了：恢复它会把会话原文一起带回来，
        # 但记忆的现状口径仍由 memory.db 的 status 决定。
        manifest = backup.create_backup(self.store, tag="post-retract-sessions",
                                        keep=5, include_sessions=True)
        verify_manifest(self, manifest)
        restored = restore_backup(manifest, os.path.join(self.tmp, "restored"))
        restored_sessions = SessionStore(restored["sessions"])
        self.addCleanup(restored_sessions.close)
        self.assertIn(old_text, [m["content"] for m in restored_sessions.messages("s-1")])
        store = SqliteStore(restored["memory"])
        self.addCleanup(store.close)
        self.assertEqual(active_values(store), ["绿色"])
        self.assertEqual(store.semantic.get(blue["fact_id"]).status, "superseded")

        # 会话缓存可以单独硬删（SessionStore.delete 是产品支持的入口）：
        # 删了它不会改变记忆库，反之撤回记忆也不会改变 session 原文。
        self.assertTrue(sessions.delete("s-1"))
        self.assertEqual(sessions.messages("s-1"), [])
        self.assertEqual(self.store.semantic.get(blue["fact_id"]).status, "superseded")

    # ---------- 5) 遗忘命令也是状态变更，不是物理删除 ----------
    def test_forgetting_marks_status_instead_of_physically_deleting(self):
        episode_id = write_episode(self.store, "很久以前的一条低价值情景。",
                                   importance=0.0, strength=0.0)
        self.store.conn.execute(
            "UPDATE episodic SET created_at='2020-01-01T00:00:00+00:00' WHERE id=?",
            (episode_id,))
        self.store.conn.commit()
        rows_before = self.store.conn.execute(
            "SELECT COUNT(*) FROM episodic").fetchone()[0]

        first = run_forgetting(self.store)
        second = run_forgetting(self.store)
        # 同一遍里「先归档、再把归档中沉底的降级」是既有编排（policies.py）：
        # 归档后立刻重新取 archived 列表，强度够低就进删除候选。
        self.assertEqual(first["archived"], 1)
        self.assertEqual(first["deleted"], 1)
        self.assertEqual(second["archived"], 0)
        self.assertEqual(second["deleted"], 0)

        rows_after = self.store.conn.execute(
            "SELECT COUNT(*) FROM episodic").fetchone()[0]
        self.assertEqual(rows_before, rows_after, "run_forgetting 不做物理 DELETE")
        mem = self.store.episodic.get(episode_id)
        self.assertIsNotNone(mem)
        self.assertEqual(mem.status, "deleted")
        self.assertNotIn(("episodic", episode_id),
                         retrievable_hits(self.store, "很久以前的一条低价值情景"))


if __name__ == "__main__":
    unittest.main()
