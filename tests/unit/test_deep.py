"""P1-4 深搜（Deep Recall）测试：多路召回合并 / 最强证据 / 三断路器 / 静默降级 /
快搜不变性金样 / CLI --deep / memory_search deep 参数 / /deep 会话开关。

三断路器（红线，逐条有专项断言）：
  1. 不入库——深搜前后 DB 文件字节级一致 + 全表 count 不变（含空检索不写
     retrieval_gap 审计，对照组证明快搜会写）；
  2. 条目必有库内 id——结果全部来自 collect_candidates 取出的库内真行，
     线索文本只出现在 meta.deep.via，绝不凭线索造条目；
  3. 只读探索——deep_retrieve 全程 boost_access=False：strength/confidence/
     access_count/hit_count/usage_count 零变化、无 rif/retrieve/SM-2 审计行
     （对照组：同库快搜 boost_access=True 确实写回，证明断言不恒真）。

快搜金样采集于 P1-4 重构前。固定语料覆盖 FTS、向量、联想、别名、技能、working、
配额、uncertain、再巩固和 SM-2。读侧测试列出证据配额预期改变的候选成员，写侧测试
仍锁定库态增量（时间量取 4 位舍入）。

全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件再自包裹兜底；
llm.embed 用「文本 → 受控向量」映射盖过，行向量分组落维保证跨组余弦为 0）。
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.core import EpisodicMemory, SemanticFact
from memagent.core.domain import ProceduralSkill
from tests._stubs import offline_mode
from memagent.learning.spaced_repetition import SpacedRepetition
from memagent.retrieval import retrieve
from memagent.retrieval.deep import _expand, _validate_cues, deep_retrieve
from memagent.retrieval.retriever import collect_candidates
from memagent.storage import SqliteStore

_DIM = settings.EMBED_FALLBACK_DIM
CREATED = "2020-01-01T00:00:00+00:00"  # 远古时间戳：recency 项下溢为 ~0，跨日运行稳定


def vec_pair(dim: int, c: float) -> list[float]:
    """第 dim 维上与「基准查询向量」余弦恰为 c 的单位向量（其余维为零，跨组正交）。"""
    v = [0.0] * _DIM
    v[dim - 1] = c
    v[dim] = math.sqrt(max(0.0, 1.0 - c * c))
    return v


def qvec_dim(dim: int) -> list[float]:
    v = [0.0] * _DIM
    v[dim - 1] = 1.0
    return v


# ---------- 金样固定记忆集（与采集脚本逐行一致，勿改动——改了金样即失效） ----------
Q1 = "雨云的备份情况如何"
Q2 = "帮我导出报表"
Q3 = "一个完全无关的查询"
Q4 = "你好呀"
Q5 = "我想换个云厂商试试"
EMBED_MAP = {Q1: qvec_dim(1), Q2: qvec_dim(1), Q3: qvec_dim(3),
             Q4: qvec_dim(3), Q5: qvec_dim(3)}
WORKING_TEXT = "正在讨论雨云服务器的事"


def build_fixture(store: SqliteStore) -> dict:
    ids = {}
    ids["e1"] = store.episodic.add(EpisodicMemory(
        summary="雨云服务器每周自动备份一次", importance=0.5, strength=0.5,
        status="active", created_at=CREATED, source="user",
        embedding=vec_pair(1, 0.72)))
    ids["e2"] = store.episodic.add(EpisodicMemory(
        summary="王阿姨家的狗每周洗澡", importance=0.3, strength=0.4,
        status="active", created_at=CREATED, source="user",
        embedding=vec_pair(2, 0.10)))
    ids["e3"] = store.episodic.add(EpisodicMemory(
        summary="用户提到 rainyun 数据迁移完成了", importance=0.6, strength=0.55,
        status="active", created_at=CREATED, source="user",
        embedding=vec_pair(1, 0.30)))
    ids["f1"], _ = store.semantic.upsert(SemanticFact(
        entity="rainyun", relation="backup", value="雨云服务器自动备份",
        confidence=0.85, status="active", embedding=vec_pair(1, 0.65)))
    ids["f2"], _ = store.semantic.upsert(SemanticFact(
        entity="rainyun", relation="price", value="按流量计费",
        confidence=0.8, status="active", embedding=vec_pair(1, 0.35)))
    ids["f4"], _ = store.semantic.upsert(SemanticFact(
        entity="rainyun", relation="migration", value="数据迁移要提工单",
        confidence=0.9, status="active", embedding=vec_pair(1, 0.05)))
    ids["f3"], _ = store.semantic.upsert(SemanticFact(
        entity="user", relation="prefers", value="回答要分点列举",
        confidence=0.9, status="active", embedding=vec_pair(2, 0.25)))
    ids["n1"], _ = store.semantic.upsert(SemanticFact(
        entity="nz", relation="other", value="噪声事实甲乙丙",
        confidence=1.0, status="active", embedding=vec_pair(2, 0.55)))
    ids["n2"], _ = store.semantic.upsert(SemanticFact(
        entity="nz", relation="other", value="噪声事实丁戊己",
        confidence=1.0, status="active", embedding=vec_pair(2, 0.50)))
    ids["n3"], _ = store.semantic.upsert(SemanticFact(
        entity="nz", relation="other", value="噪声事实庚辛壬",
        confidence=0.7, status="active", embedding=vec_pair(2, 0.15)))
    ids["n4"], _ = store.semantic.upsert(SemanticFact(
        entity="nz", relation="other", value="噪声事实子丑寅",
        confidence=0.6, status="active", embedding=vec_pair(2, 0.10)))
    store.aliases.add("云厂商", "rainyun", source="test")
    ids["skill"] = store.procedural.add(ProceduralSkill(
        name="报表导出", trigger="导出 报表", policy="先 dry-run 预览再导出",
        success_count=9, failure_count=1, usage_count=10, success_rate=0.9))
    store.working.add(WORKING_TEXT, importance=0.9, arousal=0.0, embedding=qvec_dim(1))
    return ids


def sig(hits) -> list:
    return [(h.kind, h.id, h.text, h.score, h.strength, sorted(h.meta.items()))
            for h in hits]


def db_state(store: SqliteStore) -> dict:
    """库态快照（金样 write 段与只读断路器共用）：时间演化量取 4 位舍入。"""
    epi = {m.id: (round(m.strength, 4), m.access_count)
           for m in store.episodic.fetch(status="active", limit=10 ** 9)}
    sem = {f.id: (round(f.confidence, 4), f.hit_count, f.evidence_count)
           for f in store.semantic.fetch(limit=10 ** 9)}
    rep = [(r["memory_id"], r["interval_days"], round(r["ease"], 4))
           for r in store.conn.execute("SELECT * FROM repetition").fetchall()]
    audit = store.conn.execute(
        "SELECT memory_type, memory_id, action, COUNT(*) n FROM meta "
        "GROUP BY memory_type, memory_id, action").fetchall()
    return {"episodic": epi, "semantic": sem, "repetition": rep,
            "audit": sorted((r["memory_type"], r["memory_id"], r["action"], r["n"])
                            for r in audit)}


# 业务表清单（FTS 影子表除外）——断路器一的全表 count 口径
_BUSINESS_TABLES = ("episodic", "semantic", "procedural", "meta",
                    "migration_log", "entity_alias", "memory_conflict", "repetition")


def table_counts(store: SqliteStore) -> dict:
    # repetition 表按需创建（SpacedRepetition 实例化才建）——只数已存在的表
    existing = {r["name"] for r in store.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    return {t: store.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in _BUSINESS_TABLES if t in existing}


class DeepTestCase(unittest.TestCase):
    """公共基座：离线确定性 + 临时库。"""

    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.store.close()
        self._offline.__exit__(None, None, None)

    def _patch_embed(self, extra_map: dict | None = None):
        """llm.embed → 受控向量映射（未知文本落 dim9：与全部行向量正交）。"""
        table = dict(EMBED_MAP)
        if extra_map:
            table.update(extra_map)
        p = mock.patch.object(llm, "embed", lambda t: list(table.get(t, qvec_dim(9))))
        p.__enter__()
        self.addCleanup(p.__exit__, None, None, None)


class TestDeepMerge(DeepTestCase):
    """多路召回合并：线索各够到不同记忆 → 合并去重 + via 留痕 + 条目必有库内 id。"""

    def test_multi_cue_merge_and_via(self):
        self._patch_embed({
            # 查询「我打算换个云厂商」：与 eA/eB 零词汇重叠、零向量相似（dim9），
            # 但 FTS 够到 eC（原查询自身的词汇证据）
            "我打算换个云厂商": qvec_dim(9),
            # 线索一够到 eA（FTS 同词 + 向量 0.95），线索二够到 eB
            "服务器自动备份策略": vec_pair(1, 0.9),
            "数据库迁移方案评审": vec_pair(3, 0.9),
        })
        e_a = self.store.episodic.add(EpisodicMemory(
            summary="雨云服务器每周自动备份一次", importance=0.5, strength=0.5,
            status="active", created_at=CREATED, source="user",
            embedding=vec_pair(1, 0.72)))
        e_b = self.store.episodic.add(EpisodicMemory(
            summary="postgres 数据库迁移完成了", importance=0.6, strength=0.55,
            status="active", created_at=CREATED, source="user",
            embedding=vec_pair(3, 0.68)))
        e_c = self.store.episodic.add(EpisodicMemory(
            summary="用户提过云厂商的选择标准", importance=0.5, strength=0.5,
            status="active", created_at=CREATED, source="user",
            embedding=vec_pair(11, 0.3)))  # dim11：与查询向量(dim9)正交，vec=0
        q = "我打算换个云厂商"
        # 前置：快搜唤不醒（三条记忆都是 vec=0、无 FTS 的噪声级候选）
        quick = retrieve(self.store, q, boost_access=False)
        quick_a = next(h for h in quick if h.kind == "episodic" and h.id == e_a)
        self.assertEqual(quick_a.meta.get("vec"), 0.0)
        self.assertNotIn("fts", quick_a.meta)
        self.assertTrue(quick_a.meta.get("uncertain"), "快搜只给噪声级候选（标 uncertain）")

        hits = deep_retrieve(self.store, q, expand_fn=lambda _q:
                             ["服务器自动备份策略", "数据库迁移方案评审"])
        by_id = {(h.kind, h.id): h for h in hits}
        hit_a, hit_b, hit_c = (by_id[("episodic", e_a)], by_id[("episodic", e_b)],
                               by_id[("episodic", e_c)])
        # 深搜把 eA/eB 作为「真命中」带出：FTS 证据 + 高向量分，不再是噪声
        self.assertTrue(hit_a.meta.get("fts") and hit_b.meta.get("fts"))
        self.assertGreater(hit_a.meta["vec"], 0.9)
        self.assertGreater(hit_b.meta["vec"], 0.9)
        self.assertFalse(hit_a.meta.get("uncertain"))
        # via 留痕：记证据最强的命中线索——eA/eB 由展开线索够到，eC 由原查询
        # 的 FTS 词汇证据够到（「若原查询本身就够到则 via=原查询」）
        self.assertEqual(hit_a.meta["deep"]["via"], "服务器自动备份策略")
        self.assertEqual(hit_b.meta["deep"]["via"], "数据库迁移方案评审")
        self.assertEqual(hit_c.meta["deep"]["via"], q)
        # 断路器二：结果条目全部是库内真行（id 存在），线索文本绝不成为条目
        for h in hits:
            if h.kind == "episodic":
                self.assertIsNotNone(self.store.episodic.get(h.id))
            elif h.kind == "semantic":
                self.assertIsNotNone(self.store.semantic.get(h.id))
        self.assertNotIn("服务器自动备份策略", [h.text for h in hits])
        self.assertNotIn("数据库迁移方案评审", [h.text for h in hits])


class TestStrongestEvidence(DeepTestCase):
    """同一候选被多条线索命中：vec 取 max、fts 取并、via=首条命中线索。"""

    def test_same_candidate_takes_strongest_evidence(self):
        self._patch_embed({
            "我打算换个云厂商": qvec_dim(9),
            # 弱线索：向量够到 eA（0.694）但与 eA 零词汇重叠（无 FTS）
            "王阿姨家的狗洗澡": vec_pair(1, 0.0),
            # 强线索：向量更近（0.95）且有 FTS 同词
            "服务器自动备份策略": vec_pair(1, 0.9),
        })
        e_a = self.store.episodic.add(EpisodicMemory(
            summary="雨云服务器每周自动备份一次", importance=0.5, strength=0.5,
            status="active", created_at=CREATED, source="user",
            embedding=vec_pair(1, 0.72)))
        q = "我打算换个云厂商"
        weak, strong = "王阿姨家的狗洗澡", "服务器自动备份策略"
        # 用公共收集原语取各线索的独立证据（白盒基准：与快搜同一口径）
        cands_weak = collect_candidates(self.store, weak, qvec=vec_pair(1, 0.0))
        cands_strong = collect_candidates(self.store, strong, qvec=vec_pair(1, 0.9))
        vec_weak = next(v for m, v, _f in cands_weak.episodic if m.id == e_a)
        vec_strong, strong_fts = next((v, f) for m, v, f in cands_strong.episodic
                                      if m.id == e_a)
        self.assertGreater(vec_strong, vec_weak, "前提：强线索的向量证据更高")
        self.assertTrue(strong_fts, "前提：强线索自带 FTS 证据")
        self.assertFalse(any(f for _m, _v, f in cands_weak.episodic),
                         "前提：弱线索对任何候选都无 FTS 证据")

        hits = deep_retrieve(self.store, q, expand_fn=lambda _q: [weak, strong])
        hit_a = next(h for h in hits if h.kind == "episodic" and h.id == e_a)
        expected_vec = max(vec_weak, vec_strong)
        self.assertEqual(hit_a.meta["vec"], expected_vec, "向量证据取各线索最大值")
        self.assertTrue(hit_a.meta.get("fts"), "FTS 证据任一线索命中即为真（并集）")
        # 融合分与「用最强证据按快搜同款公式重建」逐位一致
        mem = self.store.episodic.get(e_a)
        from memagent.retrieval.retriever import _episodic_hit
        self.assertEqual(hit_a.score, _episodic_hit(mem, expected_vec, True).score)
        # via = 证据最强的线索（强线索 vec 更高——噪声级的原查询与弱线索都让位）
        self.assertEqual(hit_a.meta["deep"]["via"], strong)


class TestBreakerNoWrite(DeepTestCase):
    """断路器一：深搜绝不入库——DB 字节级一致 + 全表 count 不变。"""

    def test_deep_search_leaves_db_byte_identical(self):
        self._patch_embed()
        build_fixture(self.store)
        db_path = os.path.join(self.tmp, "t.db")
        with open(db_path, "rb") as f:
            before_bytes = f.read()
        before_counts = table_counts(self.store)
        deep_retrieve(self.store, Q1, expand_fn=lambda _q:
                      ["服务器备份方案", "云主机数据迁移评估"])
        with open(db_path, "rb") as f:
            after_bytes = f.read()
        self.assertEqual(after_bytes, before_bytes, "深搜前后 DB 文件必须字节级一致")
        self.assertEqual(table_counts(self.store), before_counts)

    def test_total_miss_writes_no_audit(self):
        """深搜和只读快搜落空时均不写库，诊断仍可显式记录空缺。"""
        self._patch_embed()
        empty = SqliteStore(os.path.join(self.tmp, "empty.db"))
        try:
            before = table_counts(empty)
            hits = deep_retrieve(empty, "无稽之谈的查询", expand_fn=lambda _q:
                                 ["风马牛不相及", "子虚乌有"])
            self.assertEqual(hits, [])
            self.assertEqual(table_counts(empty), before, "深搜落空不留任何痕迹")
            hits = retrieve(empty, "无稽之谈的查询", boost_access=False)
            self.assertEqual(hits, [])
            self.assertEqual(table_counts(empty), before, "只读快搜落空不留任何痕迹")

            retrieve(empty, "无稽之谈的查询", boost_access=False, audit_gap=True)
            after = table_counts(empty)
            self.assertEqual(after["meta"], before["meta"] + 1)
        finally:
            empty.close()


class TestBreakerReadOnly(DeepTestCase):
    """断路器三：深搜全程 boost_access=False——记忆数据与统计零变化。"""

    def test_deep_read_only_and_contrast(self):
        self._patch_embed()
        build_fixture(self.store)
        SpacedRepetition(self.store.conn)  # 预建 repetition 表（检索 enroll 时才建）

        def memory_state():
            epi = {m.id: (m.strength, m.access_count, m.last_access_at)
                   for m in self.store.episodic.fetch(status="active", limit=10 ** 9)}
            sem = {f.id: (f.confidence, f.evidence_count, f.hit_count)
                   for f in self.store.semantic.fetch(limit=10 ** 9)}
            pro = {s.id: (s.usage_count, s.success_rate)
                   for s in self.store.procedural.fetch()}
            reps = self.store.conn.execute("SELECT COUNT(*) FROM repetition").fetchone()[0]
            audits = self.store.conn.execute(
                "SELECT action, COUNT(*) FROM meta WHERE action IN "
                "('retrieve','rif_suppress','implicit_review','probation_hit','use') "
                "GROUP BY action").fetchall()
            return epi, sem, pro, reps, dict(audits)

        before = memory_state()
        deep_retrieve(self.store, Q1, expand_fn=lambda _q:
                      ["服务器备份方案", "云主机数据迁移评估"])
        self.assertEqual(memory_state(), before,
                         "深搜不得 _reinforce / RIF / touch_usage / SM-2（只读探索）")

        # 对照组：同库快搜（boost_access=True）确实写回——证明上面的断言不恒真
        retrieve(self.store, Q1, boost_access=True)
        after_epi, after_sem, _pro, after_reps, after_audits = memory_state()
        self.assertEqual(after_sem[1][0], before[1][1][0] + 0.02, "f1 置信度 +0.02（再巩固）")
        self.assertEqual(after_epi[1][1], before[0][1][1] + 1, "e1 访问数 +1")
        self.assertGreater(after_reps, before[3], "高分语义命中走 SM-2 隐式复习")
        self.assertGreater(after_audits.get("retrieve", 0), 0, "检索写回留审计")


class TestDegradation(DeepTestCase):
    """静默降级：LLM 任何失败形态 → 线索退化为 [query]，行为与快搜逐位一致。"""

    def _quick_sig(self, q="我打算换个云厂商"):
        return sig(retrieve(self.store, q, top_k=5, boost_access=False))

    def test_llm_failure_modes_degrade_to_quick(self):
        self._patch_embed()
        e_a = self.store.episodic.add(EpisodicMemory(
            summary="雨云服务器每周自动备份一次", importance=0.5, strength=0.5,
            status="active", created_at=CREATED, source="user",
            embedding=vec_pair(1, 0.72)))
        q = "我打算换个云厂商"
        expected = self._quick_sig(q)
        chat_none = mock.patch.object(llm, "chat", return_value=None)
        chat_raise = mock.patch.object(llm, "chat", side_effect=RuntimeError("网络炸了"))
        chat_prose = mock.patch.object(
            llm, "chat", return_value="抱歉，我无法输出 JSON 格式的内容。")
        chat_empty = mock.patch.object(llm, "chat", return_value="[]")
        chat_object = mock.patch.object(
            llm, "chat", return_value='{"cues": ["服务器备份方案"]}')
        expand_empty = mock.patch.object(llm, "chat", return_value="x")
        cases = [
            ("chat 返回 None（离线/不可用）", chat_none, None),
            ("chat 抛异常（超时/网络）", chat_raise, None),
            ("chat 输出非 JSON", chat_prose, None),
            ("chat 输出空数组", chat_empty, None),
            ("chat 输出对象而非数组", chat_object, None),
            ("expand_fn 返回空列表", expand_empty, lambda _q: []),
            ("expand_fn 返回非列表", expand_empty, lambda _q: 42),
        ]
        for label, patcher, fn in cases:
            with patcher:
                hits = (deep_retrieve(self.store, q, top_k=5, expand_fn=fn)
                        if fn is not None
                        else deep_retrieve(self.store, q, top_k=5))
            self.assertEqual(sig(hits), expected, f"降级形态「{label}」必须等价快搜")
        # 深搜结果与快搜同样包含该记忆（作为噪声级候选），且不带 deep 标记
        hit_a = next(h for h in hits if h.kind == "episodic" and h.id == e_a)
        self.assertNotIn("deep", hit_a.meta, "降级路径走的就是快搜，无深搜标记")

    def test_expand_fn_and_llm_output_validation(self):
        self._patch_embed()
        q = "我打算换个云厂商"
        expected = self._quick_sig(q)
        # expand_fn 给出合格线索才走深搜；全部不合格则降级
        with mock.patch.object(llm, "chat", return_value="x"):
            hits = deep_retrieve(self.store, q, top_k=5,
                                 expand_fn=lambda _q: ["  ", 123, None, ""])
        self.assertEqual(sig(hits), expected, "无一条合格线索 → 降级快搜")
        # 校验器行为：strip、去重（含与原查询同文）、超长丢弃、截断到 DEEP_EXPANSIONS
        self.assertEqual(settings.DEEP_EXPANSIONS, 2, "常量按任务取值")
        cues = _validate_cues([" 服务器备份 ", "服务器备份", q, "x" * 41, "云主机迁移", "第三条"],
                              q)
        self.assertEqual(cues, ["服务器备份", "云主机迁移"], "去重/超长丢弃/截断到 2 条")
        self.assertEqual(_validate_cues("不是列表", q), [])
        self.assertEqual(_validate_cues([42, None], q), [])
        # 内置展开器：整段 JSON / 带说明文字的 JSON 都解析得动，超 2 条截断
        for raw, want in (
                ('["服务器备份方案", "云主机迁移"]', ["服务器备份方案", "云主机迁移"]),
                ('好的：["服务器备份", "数据迁移"] 以上。', ["服务器备份", "数据迁移"]),
                ('["第一条", "第二条", "第三条会被截断"]', ["第一条", "第二条"])):
            with mock.patch.object(llm, "chat", return_value=raw):
                self.assertEqual(_expand("任意查询"), want, f"解析失败: {raw!r}")


class TestQuickSearchUnchanged(DeepTestCase):
    """用 P1-4 重构前采集的金样守住快搜契约，明确列出新配额改变的成员。"""

    def setUp(self):
        super().setUp()
        self._patch_embed()

    def test_read_path_with_evidence_qualified_episodic_slots(self):
        build_fixture(self.store)
        expected_ids = {
            Q1: [('working', 1), ('semantic', 1), ('episodic', 1), ('semantic', 2),
                 ('episodic', 3), ('semantic', 3)],
            Q2: [('working', 1), ('semantic', 1), ('episodic', 1), ('semantic', 2),
                 ('episodic', 3), ('semantic', 3), ('procedural', 1)],
            Q3: [('working', 1), ('semantic', 4), ('semantic', 7), ('semantic', 8),
                 ('episodic', 2)],
            Q4: [('working', 1), ('semantic', 4), ('semantic', 7), ('semantic', 8),
                 ('episodic', 2)],
            Q5: [('working', 1), ('semantic', 4), ('semantic', 7), ('semantic', 8),
                 ('episodic', 2), ('semantic', 3), ('semantic', 1), ('semantic', 2)],
        }
        for q in (Q1, Q2, Q3, Q4, Q5):
            hits = retrieve(self.store, q, boost_access=False)
            self.assertEqual([(hit.kind, hit.id) for hit in hits], expected_ids[q],
                             f"快搜读路径成员契约失配: {q!r}")
        self.assertEqual([(hit.kind, hit.id) for hit in retrieve(self.store, Q1, top_k=3, boost_access=False)],
                         [('working', 1), ('episodic', 1), ('episodic', 3), ('semantic', 3)],
                         "top_k=3 的分池组装成员契约失配")

    def _v06_golden(self):
        path = os.path.join(os.path.dirname(__file__), "data", "deep_v06_golden.json")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _jsonable(hits):
        # sig() 的 meta 是 tuple；JSON 金样是 list。按 JSON 往返归一，
        # 既保留逐位值，也保留可读的 diff。
        return json.loads(json.dumps(sig(hits), ensure_ascii=False))

    def test_read_path_full_score_signature_v06(self):
        """R-09：至少一个查询的完整签名，分数/文本/strength/meta 逐位锁定。"""
        build_fixture(self.store)
        golden = self._v06_golden()
        self.assertEqual(self._jsonable(retrieve(self.store, Q1, boost_access=False)),
                         golden["read:Q1"], "Q1 读路径完整签名漂移")
        self.assertEqual(self._jsonable(retrieve(self.store, Q1, top_k=3, boost_access=False)),
                         golden["read:Q1@3"], "Q1@3 完整签名漂移")

    def test_write_path_full_score_signature_v06(self):
        """R-09：写回路径同样保留分数签名，而不是只比成员。"""
        SpacedRepetition(self.store.conn)
        build_fixture(self.store)
        golden = self._v06_golden()
        self.assertEqual(self._jsonable(retrieve(self.store, Q1, boost_access=True)),
                         golden["write:Q1"], "Q1 写路径完整签名漂移")

    def test_write_path_bit_identical(self):
        SpacedRepetition(self.store.conn)
        build_fixture(self.store)
        before = db_state(self.store)
        hits = retrieve(self.store, Q1, boost_access=True)
        after = db_state(self.store)
        self.assertEqual([(hit.kind, hit.id) for hit in hits],
                         [('working', 1), ('semantic', 1), ('episodic', 1), ('semantic', 2),
                          ('episodic', 3), ('semantic', 3)])
        self.assertEqual(before, GOLDEN["write:before"])
        self.assertEqual(after, GOLDEN["write:after"],
                         "再巩固/SM-2/审计的写回增量与重构前不一致")


class TestCliAndTool(unittest.TestCase):
    """入口接线：CLI --deep 旗标与分发；memory_search 工具 deep 参数。"""

    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.store.close()
        self._offline.__exit__(None, None, None)

    def test_cli_deep_flag_and_dispatch(self):
        import main
        parser = main._build_parser()
        args = parser.parse_args(["retrieve", "雨云备份怎么样", "--deep"])
        self.assertTrue(args.deep)
        self.assertEqual(args.top_k, settings.RETRIEVE_TOP_K)
        self.assertFalse(parser.parse_args(["retrieve", "问题"]).deep,
                         "默认关闭：不带 --deep 不深搜")
        # 分发：--deep 走 deep_retrieve 且不点快搜；反之亦然
        # （stdout 重定向：cmd_retrieve 的空结果提示不应污染测试输出）
        import contextlib
        import io
        with mock.patch.object(main, "deep_retrieve", return_value=[]) as md, \
                mock.patch.object(main, "retrieve", return_value=[]) as mq, \
                contextlib.redirect_stdout(io.StringIO()):
            rc = main.cmd_retrieve(self.store, SimpleNamespace(
                query="雨云备份怎么样", top_k=3, deep=True))
            self.assertEqual(rc, 0)
            md.assert_called_once_with(self.store, "雨云备份怎么样", top_k=3)
            mq.assert_not_called()
        with mock.patch.object(main, "deep_retrieve", return_value=[]) as md, \
                mock.patch.object(main, "retrieve", return_value=[]) as mq, \
                contextlib.redirect_stdout(io.StringIO()):
            main.cmd_retrieve(self.store, SimpleNamespace(
                query="雨云备份怎么样", top_k=3, deep=False))
            mq.assert_called_once_with(self.store, "雨云备份怎么样", top_k=3)
            md.assert_not_called()

    def test_tool_deep_param(self):
        from memagent.agent import toolkit
        ctx = toolkit.ToolContext(store=self.store)
        call = lambda extra: toolkit.ToolCall("memory_search", {"query": "雨云备份", **extra})
        with mock.patch.object(toolkit, "deep_retrieve", return_value=[]) as md, \
                mock.patch.object(toolkit, "retrieve", return_value=[]) as mq:
            res = toolkit.execute_tool(self.store, call({"deep": True}), ctx)
            self.assertTrue(res.ok)
            md.assert_called_once_with(self.store, "雨云备份", top_k=settings.AGENT_INJECT_TOP_K)
            mq.assert_not_called()
        with mock.patch.object(toolkit, "deep_retrieve", return_value=[]) as md, \
                mock.patch.object(toolkit, "retrieve", return_value=[]) as mq:
            # 字符串 "false" 按布尔防呆解析为关（直接 bool() 会误判为真）
            toolkit.execute_tool(self.store, call({"deep": "false"}), ctx)
            mq.assert_called_once()
            md.assert_not_called()
            # 缺省不带 deep：快搜（现状不变）
            toolkit.execute_tool(self.store, call({}), ctx)
            self.assertEqual(mq.call_count, 2)
            md.assert_not_called()


class TestLoopDeepToggle(DeepTestCase):
    """/deep 会话级开关：翻转 + 回显 + 命令轮零副作用；深搜轮注入走 deep_retrieve。"""

    def _make_loop(self, deep: bool = False):
        from memagent.agent import AgentLoop
        return AgentLoop(self.store, use_llm=False, deep=deep,
                         responder=lambda _p: "答")

    def test_toggle_flip_echo_and_routing(self):
        from memagent.agent import loop as loop_module
        loop = self._make_loop()
        self.assertFalse(loop.deep, "默认关闭")
        before = table_counts(self.store)
        t1 = loop.turn("/deep")
        self.assertTrue(loop.deep)
        self.assertIn("开启", t1.assistant_text)
        # 命令轮 record 为空是显示层契约：CLI --debug 曾假设每轮都有双侧录入，
        # 对 /deep 轮取 turn.record['user'] 直接 KeyError（用户实测翻车）
        self.assertEqual(t1.record, {})
        t2 = loop.turn("/deep")
        self.assertFalse(loop.deep)
        self.assertIn("关闭", t2.assistant_text)
        # 命令轮不是对话内容：不注入、不录入、不计轮次、不进历史、不写库
        self.assertTrue(t1.injection.empty and t2.injection.empty)
        self.assertEqual(loop.stats["turns"], 0)
        self.assertEqual(loop.history, [])
        self.assertEqual(table_counts(self.store), before)
        # 开启后注入改走 deep_retrieve（只读多路召回）；默认关闭时不点深搜
        loop_on = self._make_loop(deep=True)
        with mock.patch.object(loop_module, "deep_retrieve", return_value=[]) as md:
            turn = loop_on.turn("我打算换个云厂商")
            md.assert_called_once()
            self.assertEqual(md.call_args[0], (self.store, "我打算换个云厂商"))
            self.assertEqual(md.call_args.kwargs,
                             {"top_k": settings.AGENT_INJECT_TOP_K})
        self.assertEqual(turn.assistant_text, "答")
        loop_default = self._make_loop()
        with mock.patch.object(loop_module, "deep_retrieve") as md2:
            loop_default.turn("随便聊聊")
            md2.assert_not_called()



GOLDEN = {'read:雨云的备份情况如何': [('working', 1, '正在讨论雨云服务器的事', 1.0, 0.0, [('arousal', 0.0), ('importance', 0.9), ('working', True)]), ('semantic', 1, '[rainyun] backup 雨云服务器自动备份', 0.6529, 0.85, [('entity', 'rainyun'), ('fts', True), ('vec', 0.65)]), ('episodic', 1, '雨云服务器每周自动备份一次', 0.562, 0.5, [('created_at', '2020-01-01T00:00:00+00:00'), ('fts', True), ('importance', 0.5), ('source', 'user'), ('vec', 0.72)]), ('semantic', 2, '[rainyun] price 按流量计费', 0.4604, 0.8, [('entity', 'rainyun'), ('vec', 0.35)]), ('episodic', 3, '用户提到 rainyun 数据迁移完成了', 0.326, 0.55, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.6), ('source', 'user'), ('vec', 0.3)]), ('semantic', 3, '[rainyun] migration 数据迁移要提工单', 0.6218, 0.9, [('associated', True), ('entity', 'rainyun'), ('episodic_anchor', True)])], 'read:帮我导出报表': [('working', 1, '正在讨论雨云服务器的事', 1.0, 0.0, [('arousal', 0.0), ('importance', 0.9), ('working', True)]), ('semantic', 1, '[rainyun] backup 雨云服务器自动备份', 0.6529, 0.85, [('entity', 'rainyun'), ('vec', 0.65)]), ('episodic', 1, '雨云服务器每周自动备份一次', 0.562, 0.5, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.5), ('source', 'user'), ('vec', 0.72)]), ('semantic', 2, '[rainyun] price 按流量计费', 0.4604, 0.8, [('entity', 'rainyun'), ('vec', 0.35)]), ('episodic', 3, '用户提到 rainyun 数据迁移完成了', 0.326, 0.55, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.6), ('source', 'user'), ('vec', 0.3)]), ('semantic', 3, '[rainyun] migration 数据迁移要提工单', 0.6218, 0.9, [('associated', True), ('entity', 'rainyun'), ('episodic_anchor', True)]), ('procedural', 1, '报表导出｜先 dry-run 预览再导出', 0.56, 0.9, [('skill', True), ('success_rate', 0.9), ('trigger', '导出 报表'), ('usage', 10)])], 'read:一个完全无关的查询': [('working', 1, '正在讨论雨云服务器的事', 0.0, 0.0, [('arousal', 0.0), ('importance', 0.9), ('working', True)]), ('semantic', 4, '[user] prefers 回答要分点列举', 0.8666, 0.9, [('entity', 'user'), ('vec', 0.9682458365518543)]), ('semantic', 6, '[nz] other 噪声事实丁戊己', 0.8285, 1.0, [('entity', 'nz'), ('vec', 0.8660254037844387)]), ('episodic', 2, '王阿姨家的狗每周洗澡', 0.695, 0.4, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.3), ('source', 'user'), ('vec', 0.99498743710662)]), ('episodic', 3, '用户提到 rainyun 数据迁移完成了', 0.146, 0.55, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.6), ('source', 'user'), ('vec', 0.0)])], 'read:你好呀': [('working', 1, '正在讨论雨云服务器的事', 0.0, 0.0, [('arousal', 0.0), ('importance', 0.9), ('working', True)]), ('semantic', 4, '[user] prefers 回答要分点列举', 0.8666, 0.9, [('entity', 'user'), ('vec', 0.9682458365518543)]), ('semantic', 6, '[nz] other 噪声事实丁戊己', 0.8285, 1.0, [('entity', 'nz'), ('vec', 0.8660254037844387)]), ('episodic', 2, '王阿姨家的狗每周洗澡', 0.695, 0.4, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.3), ('source', 'user'), ('vec', 0.99498743710662)]), ('episodic', 3, '用户提到 rainyun 数据迁移完成了', 0.146, 0.55, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.6), ('source', 'user'), ('vec', 0.0)])], 'read:我想换个云厂商试试': [('working', 1, '正在讨论雨云服务器的事', 0.0, 0.0, [('arousal', 0.0), ('importance', 0.9), ('working', True)]), ('semantic', 4, '[user] prefers 回答要分点列举', 0.8666, 0.9, [('entity', 'user'), ('vec', 0.9682458365518543)]), ('semantic', 6, '[nz] other 噪声事实丁戊己', 0.8285, 1.0, [('entity', 'nz'), ('vec', 0.8660254037844387)]), ('episodic', 2, '王阿姨家的狗每周洗澡', 0.695, 0.4, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.3), ('source', 'user'), ('vec', 0.99498743710662)]), ('episodic', 3, '用户提到 rainyun 数据迁移完成了', 0.146, 0.55, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.6), ('source', 'user'), ('vec', 0.0)]), ('semantic', 3, '[rainyun] migration 数据迁移要提工单', 0.5, 0.9, [('alias_seed', True), ('associated', True), ('entity', 'rainyun')]), ('semantic', 1, '[rainyun] backup 雨云服务器自动备份', 0.5, 0.85, [('alias_seed', True), ('associated', True), ('entity', 'rainyun')]), ('semantic', 2, '[rainyun] price 按流量计费', 0.5, 0.8, [('alias_seed', True), ('associated', True), ('entity', 'rainyun')])], 'read:Q1@3': [('working', 1, '正在讨论雨云服务器的事', 1.0, 0.0, [('arousal', 0.0), ('importance', 0.9), ('working', True)]), ('episodic', 1, '雨云服务器每周自动备份一次', 0.562, 0.5, [('created_at', '2020-01-01T00:00:00+00:00'), ('fts', True), ('importance', 0.5), ('source', 'user'), ('vec', 0.72)]), ('episodic', 3, '用户提到 rainyun 数据迁移完成了', 0.326, 0.55, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.6), ('source', 'user'), ('vec', 0.3)]), ('semantic', 3, '[rainyun] migration 数据迁移要提工单', 0.6218, 0.9, [('associated', True), ('entity', 'rainyun'), ('episodic_anchor', True)])], 'write:Q1': [('working', 1, '正在讨论雨云服务器的事', 1.0, 0.0, [('arousal', 0.0), ('importance', 0.9), ('working', True)]), ('semantic', 1, '[rainyun] backup 雨云服务器自动备份', 0.6529, 0.85, [('entity', 'rainyun'), ('fts', True), ('vec', 0.65)]), ('episodic', 1, '雨云服务器每周自动备份一次', 0.562, 0.5, [('created_at', '2020-01-01T00:00:00+00:00'), ('fts', True), ('importance', 0.5), ('source', 'user'), ('vec', 0.72)]), ('semantic', 2, '[rainyun] price 按流量计费', 0.4604, 0.8, [('entity', 'rainyun'), ('vec', 0.35)]), ('episodic', 3, '用户提到 rainyun 数据迁移完成了', 0.326, 0.55, [('created_at', '2020-01-01T00:00:00+00:00'), ('importance', 0.6), ('source', 'user'), ('vec', 0.3)]), ('semantic', 3, '[rainyun] migration 数据迁移要提工单', 0.6218, 0.9, [('associated', True), ('entity', 'rainyun'), ('episodic_anchor', True)])], 'write:before': {'episodic': {3: (0.55, 0), 2: (0.4, 0), 1: (0.5, 0)}, 'semantic': {8: (0.6, 0, 1), 7: (0.7, 0, 1), 6: (1.0, 0, 1), 5: (1.0, 0, 1), 4: (0.9, 0, 1), 3: (0.9, 0, 1), 2: (0.8, 0, 1), 1: (0.85, 0, 1)}, 'repetition': [], 'audit': [('alias', 0, 'add', 1), ('episodic', 1, 'create', 1), ('episodic', 2, 'create', 1), ('episodic', 3, 'create', 1), ('procedural', 1, 'create', 1), ('semantic', 1, 'create', 1), ('semantic', 2, 'create', 1), ('semantic', 3, 'create', 1), ('semantic', 4, 'create', 1), ('semantic', 5, 'create', 1), ('semantic', 6, 'create', 1), ('semantic', 7, 'create', 1), ('semantic', 8, 'create', 1)]}, 'write:after': {'episodic': {3: (0.6293, 1), 2: (0.4, 0), 1: (0.5693, 1)}, 'semantic': {8: (0.6, 0, 1), 7: (0.7, 0, 1), 6: (1.0, 0, 1), 5: (1.0, 0, 1), 4: (0.9, 0, 1), 3: (0.9, 0, 1), 2: (0.82, 0, 1), 1: (0.87, 0, 1)}, 'repetition': [(1, 1, 2.36)], 'audit': [('alias', 0, 'add', 1), ('episodic', 1, 'create', 1), ('episodic', 1, 'retrieve', 1), ('episodic', 2, 'create', 1), ('episodic', 3, 'create', 1), ('episodic', 3, 'retrieve', 1), ('procedural', 1, 'create', 1), ('semantic', 1, 'create', 1), ('semantic', 1, 'implicit_review', 1), ('semantic', 1, 'retrieve', 1), ('semantic', 2, 'create', 1), ('semantic', 2, 'retrieve', 1), ('semantic', 3, 'create', 1), ('semantic', 4, 'create', 1), ('semantic', 5, 'create', 1), ('semantic', 6, 'create', 1), ('semantic', 7, 'create', 1), ('semantic', 8, 'create', 1)]}}  # 重构前采集的快搜金样（勿手工编辑；采集脚本见交付报告）


if __name__ == "__main__":
    unittest.main()
