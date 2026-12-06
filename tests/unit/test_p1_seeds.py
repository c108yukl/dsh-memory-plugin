"""P1-3 联想种子扩展测试：别名直启 + episodic 实体锚（两路新种子）+ 零写回契约。

背景（真实事故）：用户说「我打算换个云厂商」，库里雨云相关记忆唤不醒——查询
措辞与实体名/事实值零词汇重叠时 semantic 双路全灭，而 E4 种子只来自 semantic
直接命中，`if seeds:` 门槛不过，联想整体熄火；episodic 命中从不喂实体图。
P1-3 补两路种子（全部离线确定性）：
  ① 别名直启：查询含别名 → 规范实体作种子（ACTIVATION_SEED_DEFAULT=0.5），
    计入 `if seeds:` 门槛——零 semantic 直接命中也能点火；
  ② episodic 实体锚：episodic「真命中」（fts 或 vec≥ACTIVATION_VEC_DIRECT_BAR）
    的 summary 含已知实体名 → 该实体作种子（检索时现算，零 schema 变更）。
零写回承诺专项断言：三路种子带出的联想命中一律只读（不进 top、不 _reinforce、
不 RIF、不 touch_usage）。
全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件再自包裹兜底）。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.core import EpisodicMemory, SemanticFact, clock
from memagent.core.vectors import hash_embed
from memagent.encoding.entity_resolver import resolve_fact
from tests._stubs import offline_mode
from memagent.retrieval.retriever import _semantic_evidence_component
from memagent.retrieval import retrieve
from memagent.storage import SqliteStore

INCIDENT_QUERY = "我打算换个云厂商"  # 真实事故查询：与雨云事实零词汇重叠


class SeedTestCase(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 种入辅助 ----------
    def _add_fact(self, entity: str, relation: str, value: str,
                  confidence: float = 0.9, normalize: bool = True) -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence,
                            embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM))
        if normalize:
            resolve_fact(fact, self.store.aliases.as_map())
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def _add_episodic(self, summary: str, source: str = "user") -> int:
        return self.store.episodic.add(EpisodicMemory(
            summary=summary, importance=0.5, strength=0.5, status="active",
            created_at="2026-09-01T00:00:00+00:00", source=source,
            embedding=hash_embed(summary, settings.EMBED_FALLBACK_DIM)))

    # ---------- 断言辅助 ----------
    @staticmethod
    def _assoc(hits):
        return [h for h in hits if h.meta.get("associated")]

    @staticmethod
    def _direct_sem(hits):
        return [h for h in hits if h.kind == "semantic" and not h.meta.get("associated")]


class TestAliasSeed(SeedTestCase):
    """路一扩展：别名直启种子（「换云厂商」事故的解法）。"""

    def _seed_rainyun(self) -> tuple[int, int]:
        # 用户教过系统：「云厂商」指的就是 rainyun（CLI alias add 维护的词典）
        self.store.aliases.add("云厂商", "rainyun", source="test")
        f1 = self._add_fact("rainyun", "backup", "雨云服务器每周自动备份一次")
        f2 = self._add_fact("rainyun", "price", "账单按流量计费")
        return f1, f2

    def test_alias_seed_fires_association_without_direct_hit(self):
        f1, f2 = self._seed_rainyun()
        self.assertEqual(settings.ACTIVATION_SEED_DEFAULT, 0.5)  # 新常量按任务取值
        hits = retrieve(self.store, INCIDENT_QUERY, boost_access=False)
        # 前置：零 semantic 直接命中（查询与事实值零词汇重叠，semantic 双路全灭）
        self.assertEqual(self._direct_sem(hits), [])
        # 别名种子计入 `if seeds:` 门槛：联想点火，带出该实体下 active 事实
        assoc = self._assoc(hits)
        self.assertTrue(any("雨云" in h.text for h in assoc),
                        f"别名命中未能唤醒雨云记忆: {[h.text for h in hits]}")
        self.assertEqual({h.id for h in assoc}, {f1, f2})
        self.assertTrue(all(h.meta.get("alias_seed") for h in assoc),
                        f"别名带出的联想命中须打 alias_seed 标: {[h.meta for h in assoc]}")
        # 激活值 = ACTIVATION_SEED_DEFAULT（种子值即同实体联想命中的分数）
        self.assertTrue(all(h.score == settings.ACTIVATION_SEED_DEFAULT for h in assoc))

    def test_alias_and_direct_hit_same_entity_takes_max_not_sum(self):
        # 查询同时 FTS 直接命中 f1（含「雨云」）并命中别名「云厂商」——
        # 同实体两路种子取 max 不叠加：种子值分别在两头验证（补丁值高于/低于直接分）
        f1, f2 = self._seed_rainyun()
        q = "雨云的备份怎么样，我打算换个云厂商"
        qvec = hash_embed(q, settings.EMBED_FALLBACK_DIM)
        vec1 = dict(self.store.semantic.cosine_search(qvec, 50)).get(f1, 0.0)
        fact1 = self.store.semantic.get(f1)
        # P1-1 三项式复算 f1 的直接命中分（种子取 min(1.0, 该分)，与 e4 测试同款）
        raw1 = round(settings.SEMANTIC_VECTOR_WEIGHT * vec1
                     + settings.SEMANTIC_CONF_WEIGHT * fact1.confidence
                     + settings.SEMANTIC_EVIDENCE_WEIGHT
                     * _semantic_evidence_component(fact1.evidence_count), 4)
        self.assertGreater(raw1, 0.05)   # 直接分恒高于下档补丁值（conf 项 0.225 兜底）
        self.assertLess(raw1, 0.99)      # 且恒低于上档补丁值（三项式上界 0.875）
        with mock.patch.object(settings, "ACTIVATION_SEED_DEFAULT", 0.05):
            low = retrieve(self.store, q, boost_access=False)
        with mock.patch.object(settings, "ACTIVATION_SEED_DEFAULT", 0.99):
            high = retrieve(self.store, q, boost_access=False)
        # 直接分 > 0.05：max 取直接分（若被别名值覆盖/顶掉则不等）
        assoc_low = next(h for h in self._assoc(low) if h.id == f2)
        self.assertEqual(assoc_low.score, raw1)
        # 别名值 0.99 > 直接分：max 取别名值（若是求和叠加则 min(1, ·) 会顶到 1.0）
        assoc_high = next(h for h in self._assoc(high) if h.id == f2)
        self.assertEqual(assoc_high.score, 0.99)
        self.assertTrue(assoc_high.meta.get("alias_seed"))

    def test_ascii_alias_case_insensitive(self):
        # ASCII 别名大小写归一后比对：表里存「RainYun」，查询小写「rainyun」也命中
        self.store.aliases.add("RainYun", "rainyun", source="test")
        f1 = self._add_fact("rainyun", "backup", "雨云服务器每周自动备份一次")
        hits = retrieve(self.store, "rainyun 值得买吗", boost_access=False)
        self.assertEqual(self._direct_sem(hits), [])  # 前置：零直接命中
        assoc = self._assoc(hits)
        self.assertTrue(any(h.id == f1 for h in assoc))
        self.assertTrue(all(h.meta.get("alias_seed") for h in assoc))


class TestEpisodicAnchor(SeedTestCase):
    """路二扩展：episodic 实体锚（检索时现算，不加列）。"""

    def _seed_anchor_scene(self) -> tuple[int, int]:
        f3 = self._add_fact("postgres", "version", "PostgreSQL 15 已上线")
        f4 = self._add_fact("postgres", "owner", "由值班同学负责维护")
        self._add_episodic("用户提到 postgres 数据迁移完成了")  # summary 含已知实体名
        return f3, f4

    def test_episodic_true_hit_anchors_entity_and_noise_does_not(self):
        f3, f4 = self._seed_anchor_scene()
        f5 = self._add_fact("王阿姨", "pet", "王阿姨家的狗每周洗澡")
        noise_id = self._add_episodic("王阿姨送来一篮西红柿")  # 含实体名但属噪声级候选
        q = "那次数据迁移的细节是什么"
        hits = retrieve(self.store, q, boost_access=False)
        # 前置：postgres 两事实零直接命中（王阿姨的噪声级直接命中不算——
        # 它的实体未被激活，按既有语义留在直接命中里）
        self.assertEqual([h for h in self._direct_sem(hits) if h.id != f5], [])
        # 正面：episodic 真命中（FTS 关键词证据）的 summary 含实体名 postgres →
        # 该实体被激活、其事实被联想带出，激活值 = episodic 命中分（min(1.0, score)）
        epi = next(h for h in hits if h.kind == "episodic" and h.meta.get("fts"))
        assoc = self._assoc(hits)
        self.assertEqual({h.id for h in assoc}, {f3, f4})
        self.assertTrue(all(h.meta.get("episodic_anchor") for h in assoc))
        self.assertTrue(all(h.score == epi.score for h in assoc))
        # 反面：噪声级情景候选（无 FTS 且 vec 低于真命中噪声线）不构成种子——
        # 王阿姨未被激活，其实体事实不经联想带出（留在噪声级直接命中里）
        noise = next(h for h in hits if h.kind == "episodic" and h.id == noise_id)
        self.assertFalse(noise.meta.get("fts"))
        self.assertLess(noise.meta.get("vec", 1.0), settings.ACTIVATION_VEC_DIRECT_BAR)
        self.assertNotIn(f5, {h.id for h in assoc})
        self.assertFalse(any("王阿姨家的狗" in h.text for h in assoc))


class TestSeedZeroWriteback(SeedTestCase):
    """零写回承诺（红线 3）：三路种子带出的联想命中一律只读。

    按查询窗口隔离断言：同一事实在别的查询里作为噪声级「直接命中」进 top 被
    再巩固是 E4/E6 的既有合法行为（它在那里是被查询够到的，不是被联想带出的）；
    本测试只锁「联想通道零写回」——每个查询里带 meta.associated 的命中，
    其 confidence/hit_count/evidence、RIF/SM-2/检索审计一律不动。
    """

    def test_associated_hits_read_only_across_all_seed_routes(self):
        from memagent.learning.spaced_repetition import SpacedRepetition
        SpacedRepetition(self.store.conn)  # 确保 repetition 表存在（检索 enroll 时才建）
        # 路一：别名种子（rainyun 两事实，均经联想带出）
        self.store.aliases.add("云厂商", "rainyun", source="test")
        f1 = self._add_fact("rainyun", "backup", "雨云服务器每周自动备份一次")
        f2 = self._add_fact("rainyun", "price", "账单按流量计费")
        # 路二：episodic 锚（postgres 两事实，均经联想带出）
        f3 = self._add_fact("postgres", "version", "PostgreSQL 15 已上线")
        f4 = self._add_fact("postgres", "owner", "由值班同学负责维护")
        self._add_episodic("用户提到 postgres 数据迁移完成了")
        # 路三（对照）：semantic 直接命中（E4 原种子，正常再巩固路径不受影响）
        self._add_fact("user", "owns_pet", "家里养了一只猫")
        allergy = self._add_fact("user", "has_allergy", "猫毛过敏")

        def snapshot():
            return {f.id: (f.confidence, f.hit_count, f.evidence_count)
                    for f in self.store.semantic.fetch()}

        def audit_count(fid: int, action: str | None = None) -> int:
            sql = "SELECT COUNT(*) FROM meta WHERE memory_type='semantic' AND memory_id=?"
            if action:
                sql += f" AND action='{action}'"
            return self.store.conn.execute(sql, (fid,)).fetchone()[0]

        queries = ("我打算换个云厂商",            # 别名种子点火
                   "那次数据迁移的细节是什么",      # episodic 锚点火
                   "家里养的猫健康上要注意什么")     # 直接命中种子（对照）
        for q in queries:
            before, rep_before = snapshot(), self.store.conn.execute(
                "SELECT COUNT(*) FROM repetition").fetchone()[0]
            rif_before = {fid: audit_count(fid, "rif_suppress")
                          for fid in (f1, f2, f3, f4, allergy)}
            audit_before = {fid: audit_count(fid)
                            for fid in (f1, f2, f3, f4, allergy)}
            hits = retrieve(self.store, q, boost_access=True)  # 含写回的完整检索路径
            assoc = self._assoc(hits)
            self.assertTrue(assoc, f"{q!r} 应有联想带出（种子通道熄火）")
            after = snapshot()
            for h in assoc:
                self.assertIn(h.id, (f1, f2, f3, f4, allergy))
                self.assertEqual(after[h.id], before[h.id],
                                 f"{q!r} 联想命中 #{h.id} 被写回（confidence/hit_count/evidence）")
                # 无 RIF 抑制、未 enroll 进 SM-2、无新增检索审计行（未写回；计数取
                # 窗口增量——该事实在别的查询里作为噪声级直接命中被写审计是合法的）
                self.assertEqual(audit_count(h.id, "rif_suppress"), rif_before[h.id])
                self.assertEqual(self.store.conn.execute(
                    "SELECT COUNT(*) FROM repetition WHERE memory_id=?",
                    (h.id,)).fetchone()[0], 0)
                self.assertEqual(audit_count(h.id), audit_before[h.id])
            self.assertEqual(self.store.conn.execute(
                "SELECT COUNT(*) FROM repetition").fetchone()[0], rep_before)
            # 对照：直接命中照常再巩固（写回通道本身未被误伤）——每轮至少一条直接命中被 +0.02
            direct = [h for h in hits if h.kind == "semantic" and not h.meta.get("associated")]
            if direct:
                self.assertGreater(after[direct[0].id][0], before[direct[0].id][0])


class TestSeedDeterminism(SeedTestCase):
    """确定性：同输入两次检索结果逐位一致（boost_access=False，读侧纯函数）。"""

    def test_same_input_identical_results(self):
        self.store.aliases.add("云厂商", "rainyun", source="test")
        self._add_fact("rainyun", "backup", "雨云服务器每周自动备份一次")
        self._add_fact("rainyun", "price", "账单按流量计费")
        self._add_fact("postgres", "version", "PostgreSQL 15 已上线")
        self._add_fact("postgres", "owner", "由值班同学负责维护")
        self._add_episodic("用户提到 postgres 数据迁移完成了")
        self._add_fact("user", "owns_pet", "家里养了一只猫")
        self._add_fact("user", "has_allergy", "猫毛过敏")
        for q in ("我打算换个云厂商", "那次数据迁移的细节是什么",
                  "家里养的猫健康上要注意什么"):
            first = retrieve(self.store, q, boost_access=False)
            second = retrieve(self.store, q, boost_access=False)
            sig = lambda hs: [(h.kind, h.id, h.text, h.score, h.strength,
                               sorted(h.meta.items())) for h in hs]
            self.assertEqual(sig(first), sig(second), f"查询 {q!r} 两次结果不一致")


if __name__ == "__main__":
    unittest.main()
