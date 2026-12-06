"""P1-1 检索融合去 confidence 偏置测试：分池保底名额（第一段）+ 权重微调（第二段）。

背景（真实事故）：查询「雨云服务器备份怎么样」，vec 0.612 的相关情景记忆进不了
top-5——semantic 融合分的 confidence 项（旧口径 0.4×conf）让 conf 1.0 的跨主题
噪声事实白拿 0.4 分、融合 0.68+，而相关 episodic 的融合仅 ~0.52。修复两段式：
  第一段（结构）：有直接证据的 episodic 保留 EPISODIC_MIN_SLOTS 个非 working
  名额。配额只定成员资格，最终仍按分数降序。
  第二段（权重，评测护航后执行）：semantic 融合改三项式
  VECTOR_WEIGHT×vec + SEMANTIC_CONF_WEIGHT×confidence
  + SEMANTIC_EVIDENCE_WEIGHT×evidence_component（log 饱和）。

测试全部用受控向量构造（查询向量固定为 e1，候选按目标余弦造单位向量），
融合分可手工精算，不受哈希嵌入偶然性影响。联想/加成通道用 patch 钉死
（ACTIVATION_MIN=2.0 关联想外送与噪声认领、ACTIVATION_BOOST=0 关排序加成）
——本文件只量「候选融合 + top 组装」本身，不混入 E4 语义。检索一律
boost_access=False（只读，隔离再巩固/SM-2/RIF 写回）。
"""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.core import EpisodicMemory, SemanticFact
from memagent.core.vectors import cosine
from tests._stubs import offline_mode
from memagent.retrieval import retrieve
from memagent.retrieval.retriever import _semantic_evidence_component
from memagent.storage import SqliteStore

_DIM = settings.EMBED_FALLBACK_DIM
QVEC = [1.0] + [0.0] * (_DIM - 1)          # 查询向量固定为 e1：候选余弦 = 第一分量


def _vec_at(cos_q: float) -> list[float]:
    """与 QVEC 余弦恰为 cos_q 的单位向量：[cos_q, √(1-cos²), 0, ...]。"""
    return [cos_q, math.sqrt(max(0.0, 1.0 - cos_q * cos_q))] + [0.0] * (_DIM - 2)


class TestP1Fusion(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 离线确定性：embed_backend="hash"（阈值取 0.30 档）
        self._offline.__enter__()
        # 受控查询向量：盖过 offline_mode 的 hash_embed（嵌套 patch 后生效者优先）
        self._embed = mock.patch.object(llm, "embed", lambda t: list(QVEC))
        self._embed.__enter__()
        # 钉死联想通道：本文件只量融合与组装，不让激活加成/噪声认领搅局
        self._boost = mock.patch.object(settings, "ACTIVATION_BOOST", 0.0)
        self._boost.__enter__()
        self._assoc = mock.patch.object(settings, "ACTIVATION_MIN", 2.0)
        self._assoc.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.store.close()
        self._assoc.__exit__(None, None, None)
        self._boost.__exit__(None, None, None)
        self._embed.__exit__(None, None, None)
        self._offline.__exit__(None, None, None)

    # ---------- 种入辅助 ----------
    def _episodic(self, summary: str, vec_cos: float, importance: float = 0.0,
                  strength: float = 0.0) -> int:
        # created_at 由仓储自动补 now -> recency 项 ≈ 0.1（同一测试内各 episodic 的
        # 常量偏移，不影响池内相对序）；融合分 = 0.6×vec + 0.15×FTS_WEIGHT×min(1,
        # importance) + 0.2×strength + 0.1×recency。
        mem = EpisodicMemory(summary=summary, importance=importance, strength=strength,
                             embedding=_vec_at(vec_cos))
        return self.store.episodic.add(mem)

    def _fact(self, entity: str, value: str, confidence: float, vec_cos: float,
              status: str = "active") -> int:
        fact = SemanticFact(entity=entity, relation="fact", value=value,
                            confidence=confidence, status=status,
                            embedding=_vec_at(vec_cos))
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def _retrieve(self, query: str, top_k: int) -> list:
        return retrieve(self.store, query, top_k=top_k, boost_access=False)

    @staticmethod
    def _sig(hits: list) -> list[tuple[str, int, float]]:
        return [(h.kind, h.id, h.score) for h in hits]


class TestEpisodicMinSlots(TestP1Fusion):
    """第一段核心：保底名额在 episodic 被高 conf 噪声挤出预算线时生效。"""

    def setUp(self):
        super().setUp()
        # 4 条高 conf 噪声语义事实（conf=1.0，vec 0.46~0.55 递减）：
        # 旧口径融合 = 0.6×vec + 0.4×conf ∈ [0.676, 0.73]，全线压过 episodic
        # （0.6×vec，importance/strength/recency 全零）。新口径（第二段）下噪声
        # 仍高于 episodic——本组断言在两段公式下都必须成立。
        self.noise_ids = [
            self._fact(f"nz{i}", f"噪声事实{i}号", 1.0, v)
            for i, v in enumerate([0.55, 0.52, 0.49, 0.46])
        ]
        self.e_hi = self._episodic("相关的情景记忆一", 0.72)   # fused = 0.432
        self.e_lo = self._episodic("相关的情景记忆二", 0.70)   # fused = 0.42

    def test_quota_binds_at_top_k_3(self):
        # 旧算法 top-3 = 3 条噪声；保底后 episodic 两条全部入选，只挤掉分最低的噪声
        hits = self._retrieve("一个完全无关的查询", top_k=3)
        self.assertEqual([h.kind for h in hits], ["semantic", "episodic", "episodic"],
                         f"保底名额未生效：{self._sig(hits)}")
        self.assertEqual([h.id for h in hits[1:]], [self.e_hi, self.e_lo],
                         "池内相对序不变：vec 更高的情景记忆在前")
        self.assertEqual(hits[0].id, self.noise_ids[0],
                         "名额只补成员：全局最高分的噪声仍是第一名")

    def test_quota_binds_at_top_k_5(self):
        # 6 候选取 5：旧算法挤掉 episodic 低分者（e_lo）；保底后挤掉的换成分最低噪声。
        # 这是「名额改变成员资格」的最锐利断言——旧算法下断言必然反向。
        hits = self._retrieve("一个完全无关的查询", top_k=5)
        kinds = [h.kind for h in hits]
        self.assertEqual(kinds.count("episodic"), settings.EPISODIC_MIN_SLOTS,
                         f"top-5 应保底 2 条 episodic：{self._sig(hits)}")
        self.assertIn(self.e_lo, [h.id for h in hits], "低分情景记忆经保底进入 top-5")
        self.assertNotIn(self.noise_ids[3], [h.id for h in hits],
                         "分最低的噪声被名额挤出（旧算法挤掉的是 e_lo）")

    def test_quota_capped_by_pool_size(self):
        # episodic 池只有 1 条：保底 min(2, 池大小, 预算) = 1，不得凭空凑数
        store2 = SqliteStore(os.path.join(self.tmp, "one.db"))
        try:
            self.store, saved = store2, self.store
            try:
                eid = self._episodic("仅有的情景记忆", 0.7)
                for i, v in enumerate([0.55, 0.52, 0.49]):
                    self._fact(f"solo{i}", f"噪声{i}", 1.0, v)
                hits = self._retrieve("一个完全无关的查询", top_k=5)
                self.assertEqual([h.kind for h in hits].count("episodic"), 1)
                self.assertIn(eid, [h.id for h in hits])
            finally:
                self.store = saved
        finally:
            store2.close()


class TestEvidenceQualifiedEpisodeSlots(TestP1Fusion):
    QUERY = "什么型号配件"

    def setUp(self):
        super().setUp()
        self.semantic_ids = [
            self._fact(f"配件{i}", f"型号是 BX-{i}", 0.95, score)
            for i, score in enumerate((0.94, 0.90, 0.86, 0.82, 0.78))
        ]
        self.stopword_match_id = self._episodic("遇到什么问题都先记下来", 0.60)
        self.vector_noise_id = self._episodic("蓝色纸箱放在门边", 0.58)

    @mock.patch.object(llm, "embed_backend", return_value="cloud")
    def test_weak_episodes_do_not_displace_relevant_semantic_candidates(self, _backend):
        full = self._retrieve(self.QUERY, top_k=10)
        episodes = {hit.id: hit for hit in full if hit.kind == "episodic"}
        self.assertTrue(episodes[self.stopword_match_id].meta["fts"])
        self.assertFalse(episodes[self.vector_noise_id].meta.get("fts"))

        hits = self._retrieve(self.QUERY, top_k=5)
        self.assertEqual([(hit.kind, hit.id) for hit in hits],
                         [("semantic", fid) for fid in self.semantic_ids])

    @mock.patch.object(llm, "embed_backend", return_value="cloud")
    def test_direct_lexical_and_vector_evidence_still_reserve_episodic_seats(self, _backend):
        lexical = self._episodic("转接头型号记作 BX-78", 0.10)
        vector = self._episodic("转接器选了蓝色装箱", 0.68)

        hits = self._retrieve(self.QUERY, top_k=5)
        self.assertEqual([(hit.kind, hit.id) for hit in hits[:3]],
                         [("semantic", fid) for fid in self.semantic_ids[:3]])
        self.assertEqual([(hit.kind, hit.id) for hit in hits[3:]],
                         [("episodic", vector), ("episodic", lexical)])
        self.assertFalse(hits[3].meta.get("fts"))
        self.assertTrue(hits[4].meta["fts"])


class TestQuotaIdempotence(TestP1Fusion):
    """幂等性：名额不 binding 时，新组装与「全局排序 + 截断」逐位一致。

    参照系取 top_k ≥ 候选总数的检索——此时预算容纳全部候选，输出即全局分数序
    （保底名额在全员入选时不可能改变成员与次序），再验证 top_k 截断版与其
    前缀完全一致。写回被 boost_access=False 隔离，两次检索分数稳定可比。
    """

    def _seed_naturally_strong_episodic(self):
        # episodic 带满 importance/strength 项：0.6×0.95 + 0.15×0.4×0.9 + 0.2×0.8 = 0.784，
        # 天然压过 semantic（旧口径 0.6×0.4+0.36=0.60）——保底名额不 binding
        self.e1 = self._episodic("强势情景记忆一", 0.95, importance=0.9, strength=0.8)
        self.e2 = self._episodic("强势情景记忆二", 0.90, importance=0.9, strength=0.8)
        self.s1 = self._fact("sa", "语义事实一", 0.9, 0.4)
        self.s2 = self._fact("sb", "语义事实二", 0.9, 0.3)
        self.s3 = self._fact("sc", "语义事实三", 0.9, 0.2)

    def test_nonbinding_quota_matches_global_truncation(self):
        self._seed_naturally_strong_episodic()
        full = self._retrieve("一个完全无关的查询", top_k=10)
        self.assertEqual([h.kind for h in full[:2]], ["episodic", "episodic"],
                         "前提：episodic 天然占据前列（名额不 binding）")
        truncated = self._retrieve("一个完全无关的查询", top_k=4)
        self.assertEqual(self._sig(truncated), self._sig(full)[:4],
                         "名额不 binding 时必须与全局排序截断逐位一致")

    def test_empty_episodic_pool_matches_global_truncation(self):
        for i, v in enumerate([0.5, 0.4, 0.3]):
            self._fact(f"only{i}", f"纯语义{i}", 0.9, v)
        full = self._retrieve("一个完全无关的查询", top_k=10)
        truncated = self._retrieve("一个完全无关的查询", top_k=2)
        self.assertFalse(any(h.kind == "episodic" for h in full), "前提：episodic 池为空")
        self.assertEqual(self._sig(truncated), self._sig(full)[:2],
                         "episodic 池为空时结果与旧算法逐位一致")


class TestWorkingBudgetInteraction(TestP1Fusion):
    """working 挤占边界：保底名额只在非 working 预算内分配，预算耗尽即失效。"""

    def _seed_working(self, n: int):
        for i in range(n):
            self.store.working.add(f"当下的工作记忆{i}", importance=0.9, arousal=0.0,
                                   embedding=list(QVEC))  # sim=1.0，必被置顶带出

    def test_budget_clamped_by_working_hits(self):
        eid = self._episodic("相关的情景记忆", 0.7)            # fused = 0.42
        s_hi = self._fact("whi", "高分噪声", 1.0, 0.5)          # 旧口径 0.70
        s_lo = self._fact("wlo", "低分噪声", 1.0, 0.45)         # 旧口径 0.67
        self._seed_working(3)
        # top_k=4：budget = 4-3 = 1，episodic_slots = min(2, 1, 1) = 1——
        # 唯一的非 working 名额被保底拿走（旧算法会给 s_hi）
        hits = self._retrieve("一个完全无关的查询", top_k=4)
        self.assertEqual([h.kind for h in hits], ["working", "working", "working", "episodic"],
                         f"working 占满 3 席后保底拿走仅剩名额：{self._sig(hits)}")
        self.assertEqual(hits[3].id, eid)
        # top_k=3：budget = 0，episodic_slots = 0——保底不得越过 working 置顶
        hits3 = self._retrieve("一个完全无关的查询", top_k=3)
        self.assertEqual([h.kind for h in hits3], ["working", "working", "working"])
        self.assertTrue(all(h.meta.get("working") for h in hits3))

    def test_single_slot_takes_best_episodic_only(self):
        e_hi = self._episodic("情景记忆较高分", 0.7)            # 0.42
        e_lo = self._episodic("情景记忆较低分", 0.6)            # 0.36
        self._fact("wb", "高分噪声", 1.0, 0.5)
        self._seed_working(3)
        hits = self._retrieve("一个完全无关的查询", top_k=4)
        epis = [h for h in hits if h.kind == "episodic"]
        self.assertEqual([h.id for h in epis], [e_hi],
                         "预算只剩 1 席时保底取池内最高分者，低分者不入选")
        # 注意 working 与 episodic 两表 id 各自计数，断言必须按 kind 过滤
        self.assertNotIn(e_lo, [h.id for h in hits if h.kind == "episodic"])


class TestDeterminism(TestP1Fusion):
    """同输入两次检索（boost_access=False）结果逐位一致——组装必须是纯函数。"""

    def test_same_input_same_output(self):
        self._episodic("情景记忆甲", 0.8, importance=0.5, strength=0.5)
        self._episodic("情景记忆乙", 0.6)
        for i, v in enumerate([0.55, 0.4]):
            self._fact(f"det{i}", f"语义事实{i}", 0.9, v)
        first = self._retrieve("一个完全无关的查询", top_k=5)
        second = self._retrieve("一个完全无关的查询", top_k=5)
        self.assertEqual(self._sig(first), self._sig(second))
        self.assertEqual([h.text for h in first], [h.text for h in second])
        self.assertEqual([h.meta for h in first], [h.meta for h in second])


class TestSemanticFusionWeights(TestP1Fusion):
    """第二段：semantic 融合三项式的纯数学行为（权重、证据项 log 饱和）。"""

    def test_three_term_fusion_exact_value(self):
        # vec=0.5, conf=0.9, evidence=1：
        # fused = 0.725×0.5 + 0.125×0.9 + 0.05×(log1p(1)/log1p(5)) = 0.520...
        # （无 recency/FTS/强度项；ACTIVATION_BOOST=0 已在基类钉死，boost 不扰）
        fid = self._fact("math", "精确分值事实", 0.9, 0.5)
        hits = self._retrieve("一个完全无关的查询", top_k=5)
        hit = next(h for h in hits if h.id == fid and h.kind == "semantic")
        expected = (settings.SEMANTIC_VECTOR_WEIGHT * 0.5
                    + settings.SEMANTIC_CONF_WEIGHT * 0.9
                    + settings.SEMANTIC_EVIDENCE_WEIGHT
                    * _semantic_evidence_component(1))
        self.assertAlmostEqual(hit.score, round(expected, 4), places=4,
                               msg="融合分必须精确等于三项式（检索器四舍五入到 4 位）")

    def test_confidence_downweight_reduces_noise_bonus(self):
        # 修复的事故形态本身：conf=1.0 的噪声在旧口径（0.4×conf）下白拿 0.4 分，
        # 新口径降到 0.25——同一条事实分数必须恰好下降 0.15×conf + 证据项差
        fid = self._fact("noise", "高置信噪声事实", 1.0, 0.4)
        hits = self._retrieve("一个完全无关的查询", top_k=5)
        hit = next(h for h in hits if h.id == fid)
        old_bonus = 0.4 * 1.0
        new_bonus = (settings.SEMANTIC_CONF_WEIGHT * 1.0
                     + settings.SEMANTIC_EVIDENCE_WEIGHT
                     * _semantic_evidence_component(1))
        self.assertAlmostEqual(hit.score,
                               round(settings.SEMANTIC_VECTOR_WEIGHT * 0.4 + new_bonus, 4),
                               places=4)
        self.assertLess(new_bonus, old_bonus,
                        "conf 降权 + 证据项必须少于旧的 0.4×conf 白送份额")

    def test_evidence_component_log_saturates(self):
        # 纯数学：comp(1)=log1p(1)/log1p(5)≈0.387 < 1；comp(5) 恰满格 1.0；
        # comp(10)=comp(5)=1.0（饱和：5 次真实观测之后证据不再加价——
        # 与 strength 频率项/激活 base 的证据加成同一取舍，防自增强回路）
        self.assertAlmostEqual(_semantic_evidence_component(1),
                               math.log1p(1) / math.log1p(5), places=6)
        self.assertAlmostEqual(_semantic_evidence_component(5), 1.0, places=6)
        self.assertAlmostEqual(_semantic_evidence_component(10), 1.0, places=6)
        self.assertLess(_semantic_evidence_component(1), _semantic_evidence_component(2))
        # 行为面：evidence 1 vs 10 的命中分差 = 0.05×(1−0.387)——远小于线性
        fid1 = self._fact("ev1", "单证据事实", 0.6, 0.5)
        fid10 = self._fact("ev10", "多证据事实", 0.6, 0.5)
        self.store.conn.execute("UPDATE semantic SET evidence_count=10 WHERE id=?", (fid10,))
        self.store.conn.commit()
        hits = self._retrieve("一个完全无关的查询", top_k=5)
        s1 = next(h for h in hits if h.id == fid1).score
        s10 = next(h for h in hits if h.id == fid10).score
        self.assertAlmostEqual(s10 - s1,
                               round(settings.SEMANTIC_EVIDENCE_WEIGHT
                                     * (1.0 - _semantic_evidence_component(1)), 4),
                               places=4)


if __name__ == "__main__":
    unittest.main()
