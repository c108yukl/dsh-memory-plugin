"""E6 干扰论遗忘测试：提取诱发遗忘（RIF）+ 线索过载 + 检索路径 evidence 去自增强。

E6 属「提上限」波次，无新红灯指标——验收 = 竞争者抑制等新机制单元测试 +
全部既有指标与测试不降（八项评测保持 100%）。
全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件再自包裹兜底）。
"""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.core import SemanticFact, clock
from memagent.core.vectors import hash_embed
from memagent.consolidation.conflict_resolver import store_fact_with_conflict_check
from tests._stubs import offline_mode
from memagent.retrieval import retrieve
from memagent.retrieval.activation import build_entity_graph
from memagent.storage import SqliteStore


class TestInterferenceForgetting(unittest.TestCase):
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
    def _add_fact(self, entity: str, relation: str, value: str, confidence: float = 0.9,
                  status: str = "active", valid_from: str | None = None) -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence, status=status, valid_from=valid_from,
                            embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM))
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def _rif_count(self, fact_id: int | None = None) -> int:
        sql = "SELECT COUNT(*) FROM meta WHERE action='rif_suppress'"
        args: tuple = ()
        if fact_id is not None:
            sql += " AND memory_id=?"
            args = (fact_id,)
        return self.store.conn.execute(sql, args).fetchone()[0]

    def _cue_count(self) -> int:
        return self.store.conn.execute(
            "SELECT COUNT(*) FROM meta WHERE action='cue_overload'").fetchone()[0]

    @staticmethod
    def _no_association_channel():
        """压高 ACTIVATION_MIN 关掉联想外送：RIF 单测隔离 E4 通道（被联想带出者
        按 E4 零写回承诺不抑制——两者交互另由专门测试背书），量纯 RIF 机制本身。"""
        return mock.patch.object(settings, "ACTIVATION_MIN", 2.0)

    # ---------- 提取诱发遗忘（验收核心） ----------
    @mock.patch.object(settings, "RIF_ENABLED", True)
    def test_competitor_suppression_core(self):
        a = self._add_fact("user", "works_at", "公司在浦东软件园三号楼")
        b = self._add_fact("user", "todo", "路由器固件要升级")
        c = self._add_fact("cat", "care", "疫苗每年一针")          # 异实体对照组

        with self._no_association_channel():
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)

        self.assertAlmostEqual(self.store.semantic.get(b).confidence, 0.88, places=6)  # 两次各 -0.01
        self.assertGreaterEqual(self.store.semantic.get(b).confidence, settings.RIF_CONF_FLOOR)
        self.assertEqual(self.store.semantic.get(c).confidence, 0.9)                  # 对照组纹丝不动
        self.assertGreater(self.store.semantic.get(a).confidence, 0.9)               # 被回忆者 +0.02 继续
        self.assertGreaterEqual(self._rif_count(b), 1)                                # 抑制可溯源
        self.assertEqual(self._rif_count(c), 0)

        # 纯读模式（boost_access=False）不抑制：读侧对比不能有写副作用
        conf_b = self.store.semantic.get(b).confidence
        with self._no_association_channel():
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1, boost_access=False)
        self.assertEqual(self.store.semantic.get(b).confidence, conf_b)

    @mock.patch.object(settings, "RIF_ENABLED", True)
    def test_suppression_respects_floor(self):
        a = self._add_fact("user", "works_at", "公司在浦东软件园三号楼")
        b = self._add_fact("user", "todo", "路由器固件要升级", confidence=0.11)
        with self._no_association_channel():
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)   # 0.11 -> 0.10
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)   # 已在下限：不再动作
        fact = self.store.semantic.get(b)
        self.assertAlmostEqual(fact.confidence, settings.RIF_CONF_FLOOR, places=6)  # 不许降穿
        self.assertEqual(self._rif_count(b), 1)                                     # 第二次无审计（幂等）
        self.assertGreater(self.store.semantic.get(a).confidence, 0.9)

    @mock.patch.object(settings, "RIF_ENABLED", True)
    def test_suppression_reversible_by_new_observation(self):
        a = self._add_fact("user", "works_at", "公司在浦东软件园三号楼")
        b = self._add_fact("user", "todo", "路由器固件要升级")
        with self._no_association_channel():
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)
        self.assertAlmostEqual(self.store.semantic.get(b).confidence, 0.88, places=6)

        # 再次写入观测（renew 续证）：confidence 恢复上行、evidence+1——抑制可被新证据反转
        renew = SemanticFact(entity="user", relation="todo", value="路由器固件要升级",
                             confidence=0.9,
                             embedding=hash_embed("路由器固件要升级", settings.EMBED_FALLBACK_DIM))
        store_fact_with_conflict_check(self.store, renew, source="model")
        recovered = self.store.semantic.get(b)
        self.assertAlmostEqual(recovered.confidence, 0.9, places=6)
        self.assertEqual(recovered.evidence_count, 2)

    @mock.patch.object(settings, "RIF_ENABLED", True)
    def test_rif_scope_pending_superseded_and_other_entities(self):
        a = self._add_fact("user", "works_at", "公司在浦东软件园三号楼")
        b = self._add_fact("user", "todo", "路由器固件要升级")
        p = self._add_fact("user", "todo_backup", "备用待办", confidence=0.8, status="pending")
        s = self._add_fact("user", "old_office", "旧办公地址在徐家汇", confidence=0.8)
        self.store.semantic.expire(s, note="superseded", status="superseded")
        c = self._add_fact("cat", "care", "疫苗每年一针")

        with self._no_association_channel():
            retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)

        self.assertLess(self.store.semantic.get(b).confidence, 0.9)                  # 唯一被抑制者
        for fid, conf in [(p, 0.8), (s, 0.8), (c, 0.9)]:
            self.assertEqual(self.store.semantic.get(fid).confidence, conf)          # 边界外不波及
            self.assertEqual(self._rif_count(fid), 0)

    @mock.patch.object(settings, "RIF_ENABLED", True)
    def test_working_hit_does_not_trigger_rif(self):
        # working 无实体语义：仅命中 working 的检索不构成 RIF 种子（对照语义事实纹丝不动）
        b1 = self._add_fact("user", "todo1", "路由器固件要升级")
        b2 = self._add_fact("user", "todo2", "花盆该换土了")
        self.store.working.add("这轮对话在整理季度周报", importance=0.9)
        hits = retrieve(self.store, "季度周报的素材整理到哪一步了", top_k=1)
        self.assertTrue(hits and hits[0].kind == "working", "前提：working 命中置顶")
        self.assertEqual(self._rif_count(), 0)
        self.assertEqual(self.store.semantic.get(b1).confidence, 0.9)
        self.assertEqual(self.store.semantic.get(b2).confidence, 0.9)

    @mock.patch.object(settings, "RIF_ENABLED", True)
    def test_associated_hits_not_suppressed_keeps_e4_read_only(self):
        # E4 红线：联想带出的事实零写回——本次被联想外送的竞争者不吃 RIF 抑制
        pet = self._add_fact("user", "owns_pet", "家里养了一只猫")
        allergy = self._add_fact("user", "has_allergy", "猫毛过敏")
        hits = retrieve(self.store, "家里养的猫健康上要注意什么")
        self.assertTrue(any(h.meta.get("associated") and h.id == allergy for h in hits))
        self.assertEqual(self.store.semantic.get(allergy).confidence, 0.9)   # 置信度不动
        self.assertEqual(self.store.semantic.get(allergy).evidence_count, 1)
        self.assertEqual(self._rif_count(), 0)                                # 无抑制审计
        self.assertGreater(self.store.semantic.get(pet).confidence, 0.9)     # 直接命中照常再巩固

    @mock.patch.object(settings, "RIF_ENABLED", True)
    def test_overflow_competitor_suppressed_without_channel_isolation(self):
        # 使用完整联想通道：同实体 4 个竞争者只有 3 个能被联想带出（ACTIVATION_TOP_N=3），
        # 溢出者（未被任何通道够到）被抑制——RIF 与联想通道的真实交互
        a = self._add_fact("user", "owns_pet", "家里养了一只猫")
        competitors = [self._add_fact("user", f"todo{i}", v) for i, v in enumerate(
            ["路由器固件要升级", "花盆该换土了", "牙医预约改期", "护照快过期了"])]
        hits = retrieve(self.store, "家里养的猫健康上要注意什么")
        associated_ids = {h.id for h in hits if h.meta.get("associated")}
        self.assertEqual(len(associated_ids), settings.ACTIVATION_TOP_N)     # 3 个被带出
        suppressed = [fid for fid in competitors
                      if self.store.semantic.get(fid).confidence < 0.9]
        emitted = [fid for fid in competitors if fid in associated_ids]
        self.assertFalse(set(suppressed) & set(emitted))                     # 被带出者不抑制
        self.assertEqual(len(suppressed), 1)                                 # 恰好溢出者被抑制
        self.assertGreaterEqual(self._rif_count(), 1)

    # ---------- 检索路径 evidence 去自增强 ----------
    def test_retrieval_does_not_accumulate_evidence(self):
        a = self._add_fact("user", "works_at", "公司在浦东软件园三号楼")
        self._add_fact("cat", "care", "疫苗每年一针")                        # 异实体对照
        for _ in range(5):
            with self._no_association_channel():
                retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)
        fact = self.store.semantic.get(a)
        self.assertEqual(fact.evidence_count, 1, "检索不应累积证据——evidence 只由真实观测累积")
        self.assertAlmostEqual(fact.confidence, 1.0, places=6)               # confidence 路径不受影响

        renew = SemanticFact(entity="user", relation="works_at", value="公司在浦东软件园三号楼",
                             confidence=0.9,
                             embedding=hash_embed("公司在浦东软件园三号楼",
                                                  settings.EMBED_FALLBACK_DIM))
        store_fact_with_conflict_check(self.store, renew, source="model")
        self.assertEqual(self.store.semantic.get(a).evidence_count, 2, "写入观测续证才 +1")

    def test_activation_base_evidence_log_saturated(self):
        # evidence 对 base 的贡献 log 饱和：evidence 2 vs 101 的 base 差远小于线性
        few = self._add_fact("few", "r", "少量证据事实")
        many = self._add_fact("many", "r", "大量证据事实")
        self.store.conn.execute("UPDATE semantic SET evidence_count=2 WHERE id=?", (few,))
        self.store.conn.execute("UPDATE semantic SET evidence_count=101 WHERE id=?", (many,))
        base = build_entity_graph(self.store).base
        diff = base["many"] - base["few"]
        self.assertAlmostEqual(diff, 0.05 * (math.log1p(100) - math.log1p(1)), places=6)
        linear = 0.05 * (100 - 1)
        self.assertLess(diff, linear / 10, "log 饱和：差值应远小于线性（无界证据自增强）")
        self.assertLessEqual(base["many"], 1.0)                              # 仍封顶
        self.assertGreater(diff, 0)                                          # 证据仍有正贡献

    # ---------- 线索过载 ----------
    def _seed_entity_facts(self, n: int) -> list[int]:
        ids = []
        for i in range(n):
            value = f"待办事项编号{i}的内容"
            fact = SemanticFact(entity="user", relation=f"todo{i}", value=value,
                                confidence=0.9,
                                embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM),
                                valid_from=f"2024-01-{i + 1:02d}T00:00:00+00:00")
            ids.append(store_fact_with_conflict_check(self.store, fact)["fact_id"])
        return ids

    def test_default_policy_preserves_unrelated_facts_of_the_same_entity(self):
        siblings = self._seed_entity_facts(settings.CUE_OVERLOAD_N + 1)
        matched = self._add_fact("user", "works_at", "公司在浦东软件园三号楼")

        with self._no_association_channel():
            for _ in range(5):
                hits = retrieve(self.store, "公司在浦东软件园几号楼", top_k=1)
                self.assertEqual(hits[0].id, matched)

        self.assertEqual(len(set(siblings)), settings.CUE_OVERLOAD_N + 1)
        self.assertTrue(all(self.store.semantic.get(fid).confidence == 0.9 for fid in siblings))
        self.assertGreater(self.store.semantic.get(matched).confidence, 0.9)
        self.assertEqual(self._rif_count(), 0)
        self.assertEqual(self._cue_count(), 0)

    @mock.patch.object(settings, "CUE_OVERLOAD_ENABLED", True)
    def test_cue_overload_demotes_oldest(self):
        ids = self._seed_entity_facts(settings.CUE_OVERLOAD_N + 1)           # 9 条 > 8
        facts = {f.id: f for f in self.store.semantic.fetch(status="active")}
        oldest = min(ids, key=lambda i: facts[i].valid_from)
        self.assertAlmostEqual(facts[oldest].confidence, 0.9 - settings.CUE_OVERLOAD_PENALTY,
                               places=6)
        for fid in ids:
            if fid != oldest:
                self.assertEqual(facts[fid].confidence, 0.9, "其余事实不动")
        self.assertGreaterEqual(self._cue_count(), 1)                        # 审计可溯源
        self.assertEqual(facts[oldest].status, "active")                     # 只降权：不改状态不删行

    @mock.patch.object(settings, "CUE_OVERLOAD_ENABLED", True)
    def test_cue_overload_below_threshold_no_op(self):
        ids = self._seed_entity_facts(settings.CUE_OVERLOAD_N)               # 恰好 8 条：不触发
        for f in self.store.semantic.fetch(status="active"):
            self.assertEqual(f.confidence, 0.9)
        self.assertEqual(self._cue_count(), 0)

    @mock.patch.object(settings, "CUE_OVERLOAD_ENABLED", True)
    def test_cue_overload_each_excess_demotes_one(self):
        # 10 条（超 2）：第 9 条入时降最旧一次，第 10 条入时降最旧两次+次旧一次——
        # 任意时刻累计降权次数 == 超额数，压力始终压在最旧者身上
        ids = self._seed_entity_facts(settings.CUE_OVERLOAD_N + 2)
        facts = {f.id: f for f in self.store.semantic.fetch(status="active")}
        oldest, second = sorted(ids, key=lambda i: facts[i].valid_from)[:2]
        self.assertAlmostEqual(facts[oldest].confidence,
                               0.9 - 2 * settings.CUE_OVERLOAD_PENALTY, places=6)
        self.assertAlmostEqual(facts[second].confidence,
                               0.9 - settings.CUE_OVERLOAD_PENALTY, places=6)
        for fid in ids:
            if fid not in (oldest, second):
                self.assertEqual(facts[fid].confidence, 0.9)


if __name__ == "__main__":
    unittest.main()
