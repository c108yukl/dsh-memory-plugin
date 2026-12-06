"""Keyword recall, transactional index maintenance and database upgrades."""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent import settings
from memagent.core import EpisodicMemory, SemanticFact
from memagent.maintenance import rebuild_fts
from memagent.retrieval.retriever import retrieve
from memagent.storage import SqliteStore

# 一个独特的中文词，避免与其他测试的记忆串味
TOKEN = "硼硅酸盐"


def _store(tmpdir, name="fts.db"):
    return SqliteStore(os.path.join(tmpdir, name))


def _mem(summary: str, status: str = "active") -> EpisodicMemory:
    return EpisodicMemory(summary=summary, importance=0.8, strength=0.8, status=status)


class TestFtsStatusConsistency(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = _store(self.tmp)

    def tearDown(self):
        self.store.close()

    def _add(self, n: int, status: str, tag: str) -> list[int]:
        ids = []
        for i in range(n):
            ids.append(self.store.episodic.add(_mem(f"{tag}{TOKEN}条目{i}", status)))
        return ids

    def _fts_ids(self, limit: int) -> list[int]:
        return [rid for rid, _ in self.store.episodic.search_fts(TOKEN, limit=limit)]

    # ---------- 基线行为 ----------

    def test_active_is_indexed(self):
        ids = self._add(3, "active", "活跃")
        got = set(self._fts_ids(50))
        self.assertTrue(set(ids) <= got, "可检索状态的记忆必须能被 FTS 召回")

    def test_non_retrievable_not_returned_by_retriever(self):
        """失效记忆即使仍在索引里，也不该出现在检索结果中（retriever 侧 status 过滤）。"""
        self._add(3, "active", "活跃")
        dead = self._add(3, "archived", "失效")
        hits = retrieve(self.store, TOKEN, top_k=20)
        dead_texts = {f"失效{TOKEN}条目{i}" for i in range(3)}
        self.assertTrue(dead)  # 确实创建了失效记忆
        for h in hits:
            self.assertNotIn(h.text, dead_texts)

    def test_status_round_trip_reindexes(self):
        """archived -> active 后必须重新可被检索（set_status 触发 INSERT 回表取值）。"""
        self._add(2, "active", "活跃")
        mid = self.store.episodic.add(_mem(f"复活{TOKEN}记忆", "archived"))

        self.store.episodic.set_status(mid, "archived")
        before = retrieve(self.store, "复活", top_k=20)
        self.assertNotIn(mid, [h.id for h in before if h.kind == "episodic"])

        self.store.episodic.set_status(mid, "active")
        after = retrieve(self.store, "复活", top_k=20)
        self.assertIn(mid, [h.id for h in after if h.kind == "episodic"])

    def test_update_refreshes_indexed_content(self):
        """改内容后，新词应可被检索（INSERT 回表取当前值刷新索引）。"""
        mid = self.store.episodic.add(_mem(f"{TOKEN}原始内容"))
        mem = self.store.episodic.get(mid)
        mem.summary = "更新后的锆石内容"
        self.store.episodic.update(mem)
        hits = retrieve(self.store, "锆石", top_k=10)
        self.assertIn(mid, [h.id for h in hits if h.kind == "episodic"])

    # ---------- 核心验收：候选池放大抵消失效条目占位 ----------

    def _age_out(self, n_live: int = 10, n_stale: int = 30):
        """真实老化路径：全部先入库（都进索引），再把前 n_stale 条遗忘。

        注意不能「一创建就是 archived」——那样压根不会进索引，模拟不出条目残留。
        """
        ids = self._add(n_live + n_stale, "active", "记忆")
        stale, live = ids[:n_stale], ids[n_stale:]
        for mid in stale:
            self.store.episodic.set_status(mid, "archived")
        return live, stale

    def test_archived_rows_never_consume_top_k(self):
        live, stale = self._age_out(n_live=10, n_stale=75)
        self.assertEqual(set(self._fts_ids(10)), set(live))
        self.assertFalse(set(self._fts_ids(1000)) & set(stale))

    def test_retrieve_finds_active_among_many_stale(self):
        """端到端：大量失效记忆围困下，有效记忆仍能被检索到。"""
        live, _stale = self._age_out(n_live=5, n_stale=30)
        hits = retrieve(self.store, TOKEN, top_k=10)
        got = {h.id for h in hits if h.kind == "episodic"}
        self.assertTrue(got & set(live), "有效记忆不应被失效记忆挤出检索结果")

    # ---------- rebuild-fts ----------

    def test_rebuild_drops_stale_entries(self):
        """重建索引后，失效记忆不再出现在 FTS 候选里（索引比平时更干净）。"""
        self._add(2, "active", "活跃")
        dead = self._add(2, "archived", "失效")
        rebuild_fts(self.store, dry_run=False)
        got = set(self._fts_ids(100))
        self.assertTrue(set(dead).isdisjoint(got), "重建后失效记忆不应留在索引里")

    def test_rebuild_is_idempotent(self):
        """连跑两次 rebuild-fts 必须安全且结果一致（幂等）。

        守护的是既有缺陷：「DELETE FROM <fts> 全表清空」在主表存在无索引条目的行时
        会损坏索引，此处用「部分行无索引条目 + 重复重建」把它钉死。
        """
        self._add(4, "active", "活跃")
        self._add(4, "archived", "失效")  # 这 4 条从未进索引 -> 触发缺陷场景
        rebuild_fts(self.store, dry_run=False)
        first = sorted(self._fts_ids(200))
        rebuild_fts(self.store, dry_run=False)
        second = sorted(self._fts_ids(200))
        self.assertEqual(first, second)

    def test_rebuild_dry_run_changes_nothing(self):
        self._add(3, "active", "活跃")
        before = sorted(self._fts_ids(200))
        rebuild_fts(self.store, dry_run=True)
        self.assertEqual(sorted(self._fts_ids(200)), before)

    # ---------- 语义侧对称验证 ----------

    def test_semantic_status_sync(self):
        f = SemanticFact(entity="user", relation="prefers", value=f"{TOKEN}玻璃器皿",
                         confidence=0.9, status="active")
        fid, created = self.store.semantic.upsert(f)
        self.assertTrue(created)
        self.assertIn(fid, [rid for rid, _ in self.store.semantic.search_fts(TOKEN, limit=50)])

        self.store.semantic.set_status(fid, "superseded")
        self.assertNotIn(fid, [h.id for h in retrieve(self.store, TOKEN, top_k=20)
                               if h.kind == "semantic"])

        self.store.semantic.set_status(fid, "active")
        self.assertIn(fid, [h.id for h in retrieve(self.store, TOKEN, top_k=20)
                            if h.kind == "semantic"])

    def test_rebuild_semantic_uses_bigram_and_retrievable_only(self):
        """rebuild-fts 必须按 bigram 重建，且只索引 RETRIEVABLE_STATUSES。

        旧脚本用 external-content 表的 raw 'rebuild'，会按主表原值整串建 token，
        中文 2-gram 查询失效，还会把 archived/folded 重新写进索引。
        """
        active_value = "用户偏好硼硅酸盐玻璃器皿"
        archived_value = "归档的锆石旧记录"
        f_active = SemanticFact(entity="user", relation="prefers", value=active_value,
                                confidence=0.9, status="active")
        f_archived = SemanticFact(entity="user", relation="prefers", value=archived_value,
                                  confidence=0.9, status="archived")
        active_id, _ = self.store.semantic.upsert(f_active)
        archived_id, _ = self.store.semantic.upsert(f_archived)

        rebuild_fts(self.store, dry_run=False)

        mid = active_value[(len(active_value) - 2) // 2:(len(active_value) - 2) // 2 + 2]
        rows = self.store.conn.execute(
            "SELECT rowid FROM semantic_fts WHERE semantic_fts MATCH ?",
            ('"' + mid.replace('"', '""') + '"',)).fetchall()
        got = {r["rowid"] for r in rows}
        self.assertIn(active_id, got, f"bigram {mid!r} 应命中 active 事实")
        self.assertNotIn(archived_id, got, "rebuild 后 archived 不应留在索引里")
        self.assertEqual(
            self.store.conn.execute("SELECT COUNT(*) c FROM semantic_fts_docsize").fetchone()["c"],
            len(self.store.semantic.fetch(status="active")) + len(self.store.semantic.fetch(status="pending")),
            "semantic_fts 行数必须等于可检索事实数")

    def test_scripts_do_not_use_raw_fts_rebuild(self):
        """守护：维护脚本不得再出现 FTS external-content 的 raw 'rebuild'。"""
        for rel in ("scripts/cleanup_memory.py", "scripts/finalize_memory.py"):
            path = os.path.join(settings.BASE_DIR, rel)
            with open(path, encoding="utf-8") as fh:
                src = fh.read()
            self.assertNotIn("VALUES('rebuild')", src, f"{rel} 仍含 raw FTS rebuild")
            self.assertNotIn('VALUES("rebuild")', src, f"{rel} 仍含 raw FTS rebuild")

    def test_changed_summary_removes_obsolete_postings(self):
        mid = self.store.episodic.add(_mem("硼硅酸盐"))
        mem = self.store.episodic.get(mid)
        mem.summary = "升级锆石"
        self.store.episodic.update(mem)
        self.assertEqual(self._fts_ids(10), [])
        self.assertEqual([i for i, _ in self.store.episodic.search_fts("锆石")], [mid])


if __name__ == "__main__":
    unittest.main()
