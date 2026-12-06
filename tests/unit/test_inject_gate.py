"""B3 注入相关性门槛测试（memagent/agent/injector，读侧）。

覆盖点（对应验收清单）：
  1. 直接命中保留条件：FTS 关键词命中绕过向量门槛（显式词汇证据）；vec 达标
     保留、不达标丢弃；档位值真实约束注入（settings 可 patch 验证）；
  2. working / procedural 绕过门槛（当下上下文永远相关 / 技能带出跟随触发词）；
  3. 寒暄降级：零直接命中过门槛 → 联想连坐丢弃，注入只剩 working；
     有锚点时联想照旧保留（E4 语义不变）；
  4. 正向防误杀：相关提问（FTS 命中）的事实照常注入；
  5. 后端双档：hash 取 INJECT_MIN_VEC_HASH，local/cloud 取 INJECT_MIN_VEC_DENSE，
     reset_probes 后探测槽清空、保守回落哈希档（与 E7 confident_bar 同口径）；
  6. P1-5 来源过滤（防复发纵深）：assistant 来源的经验层情景不自动注入
     （retrieve 可见），tool 来源照常注入、存量无 source 不受影响；
  7. P1-5 连坐豁免：带 meta.alias_seed 的联想命中自带词汇证据（查询含其实体
     别名），零锚点也放行；episodic_anchor 不豁免（连坐原样）。

全部离线确定性（tests/__init__ 包级已 mock LLM 三通道并钉死 embed_backend="hash"；
本文件再自包裹兜底；档位边界用 mock.patch.object(settings, ...) 钉死）。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.agent import AgentLoop, inject
from memagent.agent.injector import _drop_assistant_echo, _inject_vec_floor, _relevance_gate
from memagent.consolidation.conflict_resolver import store_fact_with_conflict_check
from memagent.core import clock
from memagent.core import EpisodicMemory, SemanticFact
from memagent.core.domain import RetrievalHit
from memagent.core.vectors import hash_embed
from memagent.encoding.entity_resolver import resolve_fact
from tests._stubs import offline_mode
from memagent.retrieval import retrieve
from memagent.storage import SqliteStore

FACT = "我的回答都要用分点列举"
GREETING = "你好呀，今天天气不错"  # 与 FACT 无词汇重叠、向量相似度 ~0.08（实测）


class InjectGateTestCase(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 辅助 ----------
    def _seed_preference(self, user: str = f"请记住：{FACT}") -> AgentLoop:
        """经完整循环存一条显式偏好（与线上同路径：情景 + 语义 + working）。"""
        loop = AgentLoop(self.store, use_llm=False)
        loop.turn(user, assistant_text="好的，我记住了。")
        return loop

    def _seed_second_fact(self) -> None:
        """再存一条同实体事实（联想通道的作用对象）。不用「windows 11」：
        它与寒暄句的哈希碰撞实测恰好 0.30（正压噪声底上限），会撞穿 vec 门槛
        变成假直接命中；「ffmpeg 版本 6.0」实测 -0.08，余量充足，保证「不直接
        命中」前置确定性。"""
        fact = SemanticFact(entity="user", relation="uses", value="ffmpeg 版本 6.0",
                            confidence=0.9, status="active",
                            embedding=hash_embed("ffmpeg 版本 6.0",
                                                 settings.EMBED_FALLBACK_DIM))
        resolve_fact(fact, self.store.aliases.as_map())
        store_fact_with_conflict_check(self.store, fact, source="test")

    def _semantic_hits(self, inj) -> list[RetrievalHit]:
        return [h for h in inj.hits if h.kind == "semantic"]


class TestGreetingDowngrade(InjectGateTestCase):
    """寒暄降级：零直接命中过门槛 → 长期记忆全部不注入，注入只剩 working。"""

    def test_greeting_injects_no_long_term_memory(self):
        self._seed_preference()
        inj = inject(self.store, GREETING)
        leaked = [h for h in inj.hits if h.kind in ("semantic", "episodic")]
        self.assertEqual(leaked, [],
                         f"寒暄轮不得注入长期记忆（挤占上下文窗口）：{leaked}")

    def test_greeting_injection_is_working_only(self):
        self._seed_preference()
        inj = inject(self.store, GREETING)
        self.assertTrue(inj.hits, "working 命中绕过门槛：当下上下文永远相关")
        self.assertTrue(all(h.kind == "working" for h in inj.hits),
                        f"寒暄降级后注入应只剩 working：{[h.kind for h in inj.hits]}")

    def test_associated_dropped_with_no_anchor_end_to_end(self):
        # 库里有同实体事实，但寒暄查询连直接命中都过不了门槛 → 无锚点，
        # 联想通道整体不外送（没有相关锚点就没有联想的意义）
        self._seed_preference()
        self._seed_second_fact()
        inj = inject(self.store, GREETING)
        self.assertFalse(any(h.meta.get("associated") for h in inj.hits),
                         "零锚点时联想命中必须连坐丢弃（hub 成员不得搭车）")
        self.assertFalse(any(h.kind in ("semantic", "episodic") for h in inj.hits),
                         "寒暄轮任何长期记忆（直接或联想）都不得注入")
        self.assertTrue(all(h.kind == "working" for h in inj.hits))

    def test_relevant_query_still_injects_fact(self):
        # 正向防误杀：相关提问照常注入（FTS 关键词通道兜底，门槛不杀同题事实）
        self._seed_preference()
        inj = inject(self.store, "我的回答格式偏好是什么")
        self.assertTrue(any("分点列举" in h.text for h in inj.hits),
                        f"相关查询的事实被门槛误杀：{[h.text for h in inj.hits]}")


class TestDirectHitFloor(InjectGateTestCase):
    """直接命中的保留条件：FTS 绕过、vec 达标保留 / 不达标丢弃。"""

    def test_fts_hit_bypasses_vec_floor(self):
        # 「回答格式」与事实向量相似度实测 ~0.0（哈希 2-gram 无重叠），
        # 注入完全靠 FTS 关键词命中——显式词汇证据必须绕过向量门槛
        self._seed_preference()
        inj = inject(self.store, "回答格式")
        sem = self._semantic_hits(inj)
        self.assertTrue(sem and all(h.meta.get("fts") for h in sem),
                        "前置：本轮事实应为 FTS 命中")
        self.assertLess(sem[0].meta.get("vec", 1.0), settings.INJECT_MIN_VEC_HASH,
                        "前置：向量相似度须低于门槛，绕过才成立")
        self.assertTrue(sem, "FTS 命中的事实不得被向量门槛误杀")

    def test_floor_value_really_binds_injection(self):
        # 把哈希档拉到不可能的高度：vec 通道全灭，只剩 FTS / working 存活——
        # 证明注入确实消费该档位（而不是摆设）
        self._seed_preference()
        with mock.patch.object(settings, "INJECT_MIN_VEC_HASH", 0.99):
            inj = inject(self.store, "回答格式")
        self.assertTrue(any(h.kind == "semantic" and h.meta.get("fts")
                            for h in inj.hits), "FTS 命中不受档位影响")
        self.assertFalse(any(h.kind == "semantic" and not h.meta.get("fts")
                             for h in inj.hits), "vec 通道应被 0.99 档全灭")

    def test_hit_meta_carries_channel_evidence(self):
        # 门槛判定依据（D1 读侧 meta）：直接命中带 vec / fts 通道证据，
        # 注入不改写它们——评的与用的同口径
        self._seed_preference()
        inj = inject(self.store, "回答格式")
        for h in self._semantic_hits(inj):
            self.assertIn("vec", h.meta)
            self.assertTrue(h.meta.get("fts"))


class TestAssociationAnchoring(InjectGateTestCase):
    """联想通道：有锚点照旧保留（E4 语义不变），无锚点连坐丢弃（alias_seed 豁免）。"""

    def test_associated_kept_when_direct_hit_passes(self):
        self._seed_preference()
        self._seed_second_fact()
        inj = inject(self.store, "回答格式")  # FTS 直接命中偏好事实 → 锚点成立
        assoc = [h for h in inj.hits if h.meta.get("associated")]
        self.assertTrue(assoc, f"有锚点时联想照旧注入（E4 语义不变）：{inj.hits}")
        self.assertTrue(any("ffmpeg" in h.text for h in assoc))

    def test_alias_association_injected_without_direct_hit(self):
        # P1-5 连坐豁免·端到端（「换云厂商」事故形态）：查询与事实值零词汇重叠
        # → 零直接命中过门槛，但查询含实体别名 → 联想命中自带词汇证据，豁免注入
        self.store.aliases.add("云厂商", "rainyun", source="test")
        fact = SemanticFact(entity="rainyun", relation="backup",
                            value="雨云服务器每周自动备份一次",
                            confidence=0.9, status="active",
                            embedding=hash_embed("雨云服务器每周自动备份一次",
                                                 settings.EMBED_FALLBACK_DIM))
        resolve_fact(fact, self.store.aliases.as_map())
        store_fact_with_conflict_check(self.store, fact, source="test")
        raw = retrieve(self.store, "我打算换个云厂商", boost_access=False)
        self.assertEqual([h for h in raw if h.kind == "semantic"
                          and not h.meta.get("associated")], [],
                         "前置：本轮须零 semantic 直接命中（否则豁免语义未被验证）")
        inj = inject(self.store, "我打算换个云厂商")
        assoc = [h for h in inj.hits if h.meta.get("associated")]
        self.assertTrue(assoc, "别名联想命中在零直接命中时须豁免连坐照常注入")
        self.assertTrue(all(h.meta.get("alias_seed") for h in assoc))
        self.assertTrue(any("雨云" in h.text for h in assoc))


class TestAssistantEchoFilter(InjectGateTestCase):
    """P1-5 来源过滤：assistant 来源的经验层情景不自动注入（防复发纵深）。

    P0 写入侧纪律（助手未点名内容零长期入库）是第一道闸；本过滤假设它未来可能
    失守（助手回答意外沉淀为 experience）——即使入库也不自动回到模型眼前形成
    自引用。memory_remember 写入的 experience 走 source="tool"，不受影响。
    """

    def _seed_experience(self, source: str) -> int:
        summary = "识图前先把图片压到 1MB 以内再传 base64"
        return self.store.episodic.add(EpisodicMemory(
            summary=summary, importance=0.6, strength=0.8, status="active",
            created_at="2026-09-01T00:00:00+00:00",
            category="experience", source=source,
            embedding=hash_embed(summary, settings.EMBED_FALLBACK_DIM)))

    def test_assistant_experience_not_injected_but_retrievable(self):
        mid = self._seed_experience("assistant")
        q = "识图大图要怎么处理"
        # retrieve 可见（过滤只落在注入，不进检索——CLI/工具显式查询照常可达）
        raw = retrieve(self.store, q, boost_access=False)
        epi = [h for h in raw if h.kind == "episodic" and h.id == mid]
        self.assertTrue(epi and epi[0].meta.get("green")
                        and epi[0].meta.get("source") == "assistant",
                        f"前置：检索应带 green + source 标记: {epi and epi[0].meta}")
        self.assertTrue(epi[0].meta.get("fts"),
                        "前置：FTS 命中（否则会被向量门槛丢弃，测不到本过滤）")
        inj = inject(self.store, q)
        self.assertFalse(any(h.kind == "episodic" for h in inj.hits),
                         f"assistant 来源的经验层不得自动注入: {inj.hits}")
        self.assertTrue(inj.empty)

    def test_tool_source_experience_still_injected(self):
        # memory_remember 的合法通路：source="tool" 不受过滤影响
        mid = self._seed_experience("tool")
        inj = inject(self.store, "识图大图要怎么处理")
        epi = [h for h in inj.hits if h.kind == "episodic" and h.id == mid]
        self.assertTrue(epi and epi[0].meta.get("injected"),
                        f"tool 来源的经验层照常注入: {inj.hits}")
        # 过滤条件宁窄勿宽（_drop_assistant_echo 纯函数边界，合成命中验证）：
        # 三条件（episodic + source=assistant + green）缺一不拦
        def hit(id, kind="episodic", meta=None):
            return RetrievalHit(kind=kind, id=id, text="t", score=0.5,
                                strength=1.0, meta=meta or {})
        keep_no_green = hit(1, meta={"source": "assistant"})          # 普通情景不拦
        keep_unknown = hit(2, meta={"green": True})                   # 存量无 source 不拦
        keep_tool = hit(3, meta={"source": "tool", "green": True})    # 点名通路不拦
        keep_semantic = hit(4, kind="semantic",
                            meta={"source": "assistant", "green": True})  # 只拦 episodic
        drop = hit(5, meta={"source": "assistant", "green": True})
        self.assertEqual(
            _drop_assistant_echo([keep_no_green, keep_unknown, keep_tool,
                                  keep_semantic, drop]),
            [keep_no_green, keep_unknown, keep_tool, keep_semantic])


class TestRelevanceGateUnit(unittest.TestCase):
    """_relevance_gate 纯函数行为（合成命中，覆盖 hash 档无法构造的边界）。"""

    @staticmethod
    def _hit(kind="semantic", id=1, text="t", meta=None) -> RetrievalHit:
        return RetrievalHit(kind=kind, id=id, text=text, score=0.5,
                            strength=1.0, meta={} if meta is None else meta)

    def test_vec_at_floor_kept_without_fts(self):
        hits = [self._hit(meta={"vec": settings.INJECT_MIN_VEC_HASH})]
        self.assertEqual(_relevance_gate(hits), hits, "恰达档位值的直接命中保留")

    def test_vec_below_floor_dropped(self):
        self.assertEqual(_relevance_gate([self._hit(meta={"vec": 0.1})]), [])

    def test_fts_bypasses_floor(self):
        hits = [self._hit(meta={"vec": 0.0, "fts": True})]
        self.assertEqual(_relevance_gate(hits), hits)

    def test_working_and_procedural_bypass(self):
        hits = [self._hit(kind="working", meta={"working": True}),
                self._hit(kind="procedural", id=2, meta={"skill": True})]
        self.assertEqual(_relevance_gate(hits), hits,
                         "working 绕过（当下上下文）；procedural 绕过（跟随触发词）")

    def test_associated_dropped_without_anchor(self):
        hits = [self._hit(meta={"vec": 0.1}),
                self._hit(id=2, meta={"associated": True, "entity": "user"})]
        self.assertEqual(_relevance_gate(hits), [],
                         "直接命中不达标丢弃 + 零锚点联想连坐丢弃 → 注入为空")

    def test_associated_kept_with_anchor(self):
        hits = [self._hit(meta={"fts": True}),
                self._hit(id=2, meta={"associated": True, "entity": "user"})]
        self.assertEqual(_relevance_gate(hits), hits)

    def test_associated_alone_is_dropped(self):
        hits = [self._hit(meta={"associated": True, "entity": "user"})]
        self.assertEqual(_relevance_gate(hits), [],
                         "联想命中自身不构成锚点（激活值不是相关度）")

    def test_association_exemption_matrix(self):
        # P1-5 连坐语义矩阵（合成命中，覆盖 hash 档无法构造的边界）：
        # 纯联想零锚点丢弃（连坐原样）；episodic_anchor 不豁免（另一条记忆的
        # 措辞不构成对本查询的词汇证据）；alias_seed 单独豁免（查询含其实体
        # 别名=字面重叠，证据等价 FTS 命中，不看 anchored）。
        def assoc_hit(id, **extra):
            meta = {"associated": True, "entity": "user"}
            meta.update(extra)
            return self._hit(id=id, meta=meta)
        self.assertEqual(_relevance_gate([assoc_hit(2)]), [],
                         "纯联想（无别名）零锚点连坐丢弃——原样")
        self.assertEqual(_relevance_gate([assoc_hit(3, episodic_anchor=True)]), [],
                         "episodic_anchor 不参与豁免——连坐原样")
        alias_only = [assoc_hit(4, alias_seed=True)]
        self.assertEqual(_relevance_gate(alias_only), alias_only,
                         "alias_seed 联想命中零锚点豁免照常注入")

    def test_episodic_direct_hit_can_anchor(self):
        hits = [self._hit(kind="episodic", meta={"vec": 0.5}),
                self._hit(meta={"associated": True, "entity": "user"})]
        self.assertEqual(_relevance_gate(hits), hits)

    def test_order_preserved(self):
        hits = [self._hit(kind="working", id=9, meta={"working": True}),
                self._hit(id=1, meta={"vec": 0.9}),
                self._hit(id=2, meta={"associated": True, "entity": "user"}),
                self._hit(kind="procedural", id=3, meta={"skill": True})]
        self.assertEqual(_relevance_gate(hits), hits, "保持入参顺序（渲染次序不变）")


class TestVecFloorTiers(unittest.TestCase):
    """门槛双档按 embed_backend 分档（mock，零网络；仿 confident_bar 双档）。"""

    def test_hash_backend_uses_hash_tier(self):
        with mock.patch.object(llm, "embed_backend", return_value="hash"):
            self.assertEqual(_inject_vec_floor(), settings.INJECT_MIN_VEC_HASH)

    def test_local_and_cloud_use_dense_tier(self):
        for backend in ("local", "cloud"):
            with mock.patch.object(llm, "embed_backend", return_value=backend):
                self.assertEqual(_inject_vec_floor(), settings.INJECT_MIN_VEC_DENSE,
                                 f"{backend} 后端须取稠密档")

    def test_dense_tier_above_hash_tier(self):
        self.assertGreater(settings.INJECT_MIN_VEC_DENSE,
                           settings.INJECT_MIN_VEC_HASH,
                           "稠密嵌入噪声底更高，档位须高于哈希档")

    def test_reset_probes_falls_back_to_conservative_hash_tier(self):
        # TUI 改设置 → reset_probes：探测槽清回未探测态（_backend_of 契约：
        # 未探测/过期 → 保守值 "hash"），门槛必须随之回落哈希档
        with mock.patch.object(llm, "embed_backend", return_value="cloud"):
            self.assertEqual(_inject_vec_floor(), settings.INJECT_MIN_VEC_DENSE)
        llm.reset_probes()  # 纯内存操作（清探测缓存与熔断计数），零网络
        self.assertEqual(llm._backend_of(llm._cache["embed"]), "hash",
                         "reset 后探测槽未探测，保守值应为 hash")
        self.assertEqual(_inject_vec_floor(), settings.INJECT_MIN_VEC_HASH)


class TestProfileInjection(InjectGateTestCase):
    """元记忆提问（「你记得我什么」）直接取 entity=user 画像，不靠相似度碰运气。

    真实翻车形态（2026-10-22 百炼档实测）：库里已有学校/专业/年级/技术栈
    7 条事实，问「请说明你记得我哪些信息」，5 条候选的 vec 只有 0.00~0.12，
    全部被 0.30 门槛挡掉，Agent 回答「我不记得你」。画像提问与画像事实本就没有
    词汇重叠，必须走 intent 直取。
    """

    def _seed_profile(self):
        for relation, value in (("就读学校", "浙江大学"), ("专业", "计算机专业"),
                                ("偏好", "回答保持简洁、分点")):
            self.store.semantic.upsert(SemanticFact(
                entity="user", relation=relation, value=value, confidence=0.9,
                embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM)))

    def test_meta_question_injects_user_profile(self):
        self._seed_profile()
        inj = inject(self.store, "请用一句话说明你记得我哪些信息。", top_k=5)
        profile = [h for h in inj.hits if h.meta.get("profile")]
        self.assertTrue(profile, "画像提问未注入 entity=user 事实")
        self.assertTrue(any("浙江大学" in t or "计算机专业" in t
                            for t in inj.injected_texts),
                        f"画像事实未进入上下文: {inj.injected_texts}")

    def test_specific_profile_question_injects(self):
        """「我的学校是什么」也算画像提问——不只「记得我什么」这一种措辞。"""
        self._seed_profile()
        inj = inject(self.store, "我的学校是什么", top_k=5)
        self.assertTrue([h for h in inj.hits if h.meta.get("profile")])

    def test_name_question_injects_profile(self):
        self._seed_profile()
        inj = inject(self.store, "我叫什么名字", top_k=5)
        self.assertTrue([h for h in inj.hits if h.meta.get("profile")])

    def test_normal_query_does_not_force_profile(self):
        self._seed_profile()
        inj = inject(self.store, "怎么转码文件", top_k=5)
        self.assertFalse([h for h in inj.hits if h.meta.get("profile")],
                         "非元记忆提问不应强行注入整份画像")

    def test_first_person_statement_is_not_meta_question(self):
        """"我记得…"是陈述不是提问，不能触发画像注入。"""
        self._seed_profile()
        inj = inject(self.store, "我记得你上次说过要分点", top_k=5)
        self.assertFalse([h for h in inj.hits if h.meta.get("profile")])


if __name__ == "__main__":
    unittest.main()
