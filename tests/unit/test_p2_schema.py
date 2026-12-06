"""P2-1 图式归纳（Schema Consolidator）测试：睡眠巩固第四阶段把跨时间的相似情景
提炼为 relation="rule" 的高阶规律，配归纳断路器（数量 / 时间跨度 / LLM 合法性 /
证据链机械等值）。

断路器四向（红线 3）：
  1. 数量：≥RULE_MIN_EPISODES 条情景背书才产 rule；
  2. 跨度：组内情景 created_at 跨度 ≥RULE_MIN_SPAN_DAYS——单次事件、同期巧合一律不产；
  3. LLM：maintenance 不可用整段跳过（零写零候选）；输出坏/键约束违反只统计不写；
  4. 证据链：rule.source_event_ids 机械地等于参与归纳的情景 id 全集。

保守落库（红线 4）：rule 一律 pending、confidence ≤RULE_MAX_CONFIDENCE、走
store_fact_with_conflict_check(source="consolidation")——同键旧 rule 冲突时挂
memory_conflict 待裁，绝不自动取代；原始情景零改动（rule 与 episode 并存）。
检索与渲染：pending rule 天然进检索（零改动），试用期转正通道自动转正；
build_context 对 rule 命中用 [规律] 前缀 + (规律·基于N起经历) 渲染。

全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件再自包裹兜底；
maintenance LLM 用 mock.patch.object(llm, ...) 按提示词标记路由打桩）。
"""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.consolidation import consolidate
from memagent.consolidation.summarizer import _parse_rule
from memagent.core import EpisodicMemory, SemanticFact, clock
from memagent.core.vectors import hash_embed
from memagent.encoding.entity_resolver import normalize_value, resolve_fact
from tests._stubs import offline_mode
from memagent.retrieval import build_context, retrieve
from memagent.storage import SqliteStore

RULE_VALUE = "选VPS厂商先验证备份机制与客服响应"
RULE_JSON = '{"entity": "云服务", "value": "%s", "confidence": 0.6}' % RULE_VALUE
# 入库前 resolve_fact 会做 normalize_value（空白/全半角/大小写归一，既有行为），
# 断言一律比对归一后的值
NORM_RULE = normalize_value(RULE_VALUE)


def _angle_embed(deg: float, dim: int = settings.EMBED_FALLBACK_DIM) -> list[float]:
    """单位向量（角度制）：精确控制两条情景的余弦（同角 = 同类经历）。"""
    r = math.radians(deg)
    return [round(math.cos(r), 12), round(math.sin(r), 12)] + [0.0] * (dim - 2)


def _route_maint(rule_payload):
    """按提示词标记路由的 maintenance_chat 替身（后打的补丁优先于包级打桩）：

    - 图式归纳（RULE_INDUCE_PROMPT，标记「跨事件归纳」）→ rule_payload（可为 None）；
    - REM 裁决（标记「记忆1」）→ "[]"（不产联想事实）；
    - 簇摘要（标记「归纳成一句通用事实」）→ ""（空串 = 不触发摘要替代，保住原始情景）；
    - NREM 蒸馏等其余梳理 → "[]"（不产扁平三元组，隔离被测阶段）。
    """
    def fake(prompt, *a, **k):
        if "跨事件归纳" in prompt:
            return rule_payload
        if "记忆1" in prompt:
            return "[]"
        if "归纳成一句通用事实" in prompt:
            return ""
        return "[]"
    return fake


class TestP2SchemaInduction(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self._store_seq = 0
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 数据辅助 ----------
    def _episode(self, summary: str, embedding: list[float], created_at: str,
                 arousal: float = 0.0) -> EpisodicMemory:
        ep = EpisodicMemory(summary=summary, importance=0.6, created_at=created_at,
                            strength=0.5, status="active", embedding=embedding,
                            arousal=arousal)
        ep.id = self.store.episodic.add(ep)
        return ep

    def _spanning_pair(self, summary_a="雨云备份又失败了", summary_b="华云客服三天不回复"):
        """同嵌入（必然同簇）且 created_at 跨度 9 天（≥RULE_MIN_SPAN_DAYS）的情景对。"""
        a = self._episode(summary_a, _angle_embed(5), "2026-06-01T08:00:00+00:00", arousal=0.8)
        b = self._episode(summary_b, _angle_embed(5), "2026-06-10T08:00:00+00:00", arousal=0.4)
        return a, b

    def _semantic_rows(self) -> int:
        return self.store.conn.execute("SELECT COUNT(*) FROM semantic").fetchone()[0]

    def _reset_store(self) -> None:
        """subTest 间换新库：每个失败形态都从零开始，互不污染。"""
        self.store.close()
        self._store_seq += 1
        self.store = SqliteStore(os.path.join(self.tmp, f"t{self._store_seq}.db"))

    def _rules(self, status: str) -> list[SemanticFact]:
        return [f for f in self.store.semantic.fetch(status=status, limit=10 ** 9)
                if f.relation == "rule"]

    # ---------- 断路器 1：数量（≥2 条情景背书）----------
    def test_rule_induced_from_two_spanning_episodes(self):
        e1, e2 = self._spanning_pair()
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        # 报告键：合格组数含被 LLM 拒绝者，本夜写入 1 条
        self.assertEqual(report["rule_candidates"], 1)
        self.assertEqual(report["rules_induced"], 1)
        # 保守落库：pending + 置信度钳在上限内 + 证据链 = 参与归纳的情景 id 全集
        rules = self._rules("pending")
        self.assertEqual(len(rules), 1)
        rule = rules[0]
        self.assertEqual(rule.entity, "云服务")
        self.assertEqual(rule.value, NORM_RULE)
        self.assertLessEqual(rule.confidence, settings.RULE_MAX_CONFIDENCE)
        self.assertEqual(rule.source_event_ids, sorted([e1.id, e2.id]))
        self.assertTrue(rule.valid_from)
        self.assertTrue(rule.embedding, "rule 必须带嵌入（检索向量通道依赖它）")
        self.assertEqual(self._rules("active"), [], "rule 一律 pending，绝不直接 active")

    # ---------- 断路器 2：单事件不成规律 ----------
    def test_rule_breaker_single_episode(self):
        self._episode("雨云备份又失败了", _angle_embed(5), "2026-06-01T08:00:00+00:00")
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        self.assertEqual(report["rule_candidates"], 0)
        self.assertEqual(report["rules_induced"], 0)
        self.assertEqual(self._semantic_rows(), 0)

    # ---------- 断路器 3：同期巧合成不了跨事件规律 ----------
    def test_rule_breaker_same_period(self):
        # 两条同嵌入情景，但 created_at 只差 1 天（< RULE_MIN_SPAN_DAYS）
        self._episode("雨云备份失败了", _angle_embed(5), "2026-06-01T08:00:00+00:00")
        self._episode("雨云备份又失败了", _angle_embed(5), "2026-06-02T08:00:00+00:00")
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        self.assertEqual(report["rule_candidates"], 0)
        self.assertEqual(report["rules_induced"], 0)
        self.assertEqual(self._semantic_rows(), 0)

    def test_rule_breaker_missing_created_at(self):
        # created_at 残缺的组无法证明「跨时间」——保守跳过（不许拿 0 时间戳凑出假跨度）。
        # 仓储 add 会给空 created_at 兜底 now_iso()，故用例直接把一行改残缺（临时库）。
        b = self._episode("华云客服慢", _angle_embed(5), "2026-06-10T08:00:00+00:00")
        self._episode("雨云备份失败了", _angle_embed(5), "2026-06-01T08:00:00+00:00")
        self.store.conn.execute("UPDATE episodic SET created_at='' WHERE id=?", (b.id,))
        self.store.conn.commit()
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        self.assertEqual(report["rule_candidates"], 0)
        self.assertEqual(self._semantic_rows(), 0)

    # ---------- 断路器 4：LLM 失败/格式坏只统计不写 ----------
    def test_rule_breaker_llm_failures_zero_write(self):
        bad_payloads = [
            None,                                                   # 通道返回 None
            "（这段经历无法归纳出规律）",                            # 非 JSON
            '{"entity": "user", "value": "选厂商先验证备份", "confidence": 0.6}',  # entity=user
            '{"entity": "云服务", "value": "", "confidence": 0.6}',  # 空 value
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                self._reset_store()
                self._episode("雨云备份失败了", _angle_embed(5), "2026-06-01T08:00:00+00:00")
                self._episode("华云客服三天不回复", _angle_embed(5), "2026-06-10T08:00:00+00:00")
                with mock.patch.object(llm, "maintenance_available", return_value=True), \
                     mock.patch.object(llm, "maintenance_chat",
                                       side_effect=_route_maint(payload)):
                    report = consolidate(self.store)
                self.assertEqual(report["rule_candidates"], 1,
                                 "合格组数照计（含被 LLM 拒绝的）")
                self.assertEqual(report["rules_induced"], 0, "失败只统计不写")
                self.assertEqual(self._semantic_rows(), 0)

    # ---------- 断路器 e（B5-c 防抖·一）：二手概括行不成归纳原料 ----------
    def test_rule_breaker_summary_rows(self):
        """组内混入二手概括行则整组跳过（规律的规律防线）。两个识别面：
        形态一 is_summary=True（B4 摘要降级行）；形态二 "[综合] " 前缀的 E5 keeper 行
        ——它 is_summary 恒为 0（巩固只改写 summary 不改标记），实测只能靠前缀认出。"""
        # 形态一：降级摘要行与原始情景同簇（同嵌入）跨 11 天——数量/跨度断路器全过，
        # 唯独组员是二手概括 -> 不算合格组
        self._episode("雨云备份失败了", _angle_embed(5), "2026-06-01T08:00:00+00:00")
        summary_row = EpisodicMemory(
            summary="[摘要] 2026-06-01~06-10，2 条相关记忆：备份常失败且客服响应慢",
            importance=0.05, created_at="2026-06-12T08:00:00+00:00",
            strength=0.2, status="active", embedding=_angle_embed(5),
            is_summary=True, source_ids=[901, 902])
        summary_row.id = self.store.episodic.add(summary_row)
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        self.assertEqual(self._semantic_rows(), 0)
        self.assertEqual(report["rule_candidates"], 0, "含二手概括成员的组不是合格组")
        self.assertEqual(report["rules_induced"], 0)

        self._reset_store()
        # 形态二：E5 keeper 行（is_summary=False，"[综合] " 前缀）与原始情景同簇跨 9 天
        self._episode("[综合] 备份与客服的教训", _angle_embed(5), "2026-06-01T08:00:00+00:00")
        self._episode("华云客服三天不回复", _angle_embed(5), "2026-06-10T08:00:00+00:00")
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        self.assertEqual(self._semantic_rows(), 0)
        self.assertEqual(report["rule_candidates"], 0)
        self.assertEqual(report["rules_induced"], 0)

    # ---------- 断路器 f（B5-c 防抖·二）：单夜 rule 写入上限 ----------
    def test_rule_max_per_night_cap(self):
        """单夜写入 rule 数达 RULE_MAX_PER_NIGHT 后，剩余合格组只统计不写：
        rule_candidates 照计 4 组、只落前 3 条（防连续多簇连环产规律刷库）。"""
        topics = ((5, "雨云备份又失败了", "华云客服三天不回复"),
                  (95, "容器升级炸了线上", "镜像标签被覆盖了"),
                  (185, "数据库主从延迟告警", "慢查询拖垮了线上"),
                  (275, "域名证书过期了", "监控没配到期提醒"))
        for deg, a, b in topics:
            self._episode(a, _angle_embed(deg), "2026-06-01T08:00:00+00:00")
            self._episode(b, _angle_embed(deg), "2026-06-10T08:00:00+00:00")
        payloads = [
            '{"entity": "云服务", "value": "选厂商先验证备份机制与客服响应", "confidence": 0.6}',
            '{"entity": "容器", "value": "升级前先看发行注记里的破坏性变更", "confidence": 0.6}',
            '{"entity": "数据库", "value": "改表结构前先在影子库演练回滚", "confidence": 0.6}',
            '{"entity": "域名", "value": "证书到期前七天就要续期并验证链", "confidence": 0.6}',
        ]
        calls = {"rule": 0}

        def fake(prompt, *a, **k):
            if "跨事件归纳" in prompt:
                calls["rule"] += 1
                return payloads[calls["rule"] - 1] if calls["rule"] <= len(payloads) else "[]"
            return ""   # 蒸馏/摘要/REM 一律空，隔离被测阶段

        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=fake):
            report = consolidate(self.store)
        self.assertEqual(report["rule_candidates"], 4, "四组全部合格（含超限未写的）")
        self.assertEqual(report["rules_induced"], settings.RULE_MAX_PER_NIGHT)
        self.assertEqual(len(self._rules("pending")), settings.RULE_MAX_PER_NIGHT)
        self.assertEqual(self._rules("active"), [])
        # 超限后不再请求 LLM（第 4 组只统计不写、不发调用）
        self.assertEqual(calls["rule"], settings.RULE_MAX_PER_NIGHT)

    def test_parse_rule_validation_and_clamp(self):
        # 合法 + 置信度钳到 RULE_MAX_CONFIDENCE；缺省 0.5
        self.assertEqual(_parse_rule('{"entity": "VPS", "value": "先看备份与客服", "confidence": 0.95}'),
                         {"entity": "VPS", "value": "先看备份与客服",
                          "confidence": settings.RULE_MAX_CONFIDENCE})
        self.assertEqual(_parse_rule('{"entity": "VPS", "value": "先看备份与客服"}'),
                         {"entity": "VPS", "value": "先看备份与客服", "confidence": 0.5})
        self.assertEqual(_parse_rule('懒得说话 {"entity": "VPS", "value": "先看备份", "confidence": -1} 赘语'),
                         {"entity": "VPS", "value": "先看备份", "confidence": 0.0})
        # 键约束与格式损坏 -> None（调用方只统计候选不写）
        self.assertIsNone(_parse_rule(None))
        self.assertIsNone(_parse_rule("不是 JSON"))
        self.assertIsNone(_parse_rule('[["数组"]]'))
        self.assertIsNone(_parse_rule('{"entity": "User", "value": "x", "confidence": 0.5}'))
        self.assertIsNone(_parse_rule('{"entity": "", "value": "x"}'))
        self.assertIsNone(_parse_rule('{"entity": "VPS", "value": "   "}'))
        self.assertIsNone(_parse_rule('{"entity": "VPS", "value": "x", "confidence": "高"}'))

    # ---------- 检索可见性：试用期转正通道对 rule 通用（检索零改动）----------
    def _seed_pending_rule_with_active_twin(self) -> tuple[int, int]:
        """pending rule + 同值不同实体的 active twin（等嵌入、高置信）：
        打折进场有确定的对照物（对照物必然分更高），与 evals 场景同一构造法。"""
        emb = hash_embed(RULE_VALUE, settings.EMBED_FALLBACK_DIM)
        twin = SemanticFact(entity="对照甲", relation="rule", value=RULE_VALUE,
                            confidence=0.9, embedding=emb)
        resolve_fact(twin, self.store.aliases.as_map())
        twin_id, _ = self.store.semantic.upsert(twin)
        rule = SemanticFact(entity="云服务", relation="rule", value=RULE_VALUE,
                            confidence=0.6, status="pending", embedding=emb,
                            source_event_ids=[101, 102])
        resolve_fact(rule, self.store.aliases.as_map())
        rule_id, _ = self.store.semantic.upsert(rule)
        return rule_id, twin_id

    def test_pending_rule_retrieved_three_times_promotes(self):
        rule_id, twin_id = self._seed_pending_rule_with_active_twin()
        # 第 1 次检索：pending rule 可见（打折进场，meta.probation 标记 + 低于 active 对照）
        hits = retrieve(self.store, RULE_VALUE)
        rule_hit = next(h for h in hits if h.kind == "semantic" and h.id == rule_id)
        self.assertTrue(rule_hit.meta.get("probation"), "试用期 rule 应带 meta.probation")
        self.assertEqual(rule_hit.meta.get("hit_count"), 0)
        twin_hit = next(h for h in hits if h.kind == "semantic" and h.id == twin_id)
        self.assertGreater(twin_hit.score, rule_hit.score, "打折进场：分数须低于同值 active 对照")
        self.assertFalse(twin_hit.meta.get("probation"))
        # 第 2 次检索：仍未达转正门槛，留在试用期
        retrieve(self.store, RULE_VALUE)
        fact = self.store.semantic.get(rule_id)
        self.assertEqual(fact.status, "pending")
        self.assertEqual(fact.hit_count, 2)
        self.assertEqual(fact.evidence_count, 1, "E6 分账：检索是「被想起」，不续 evidence")
        # 第 3 次检索：hit_count 达 PROMOTE_MIN_HITS，自动转 active
        retrieve(self.store, RULE_VALUE)
        fact = self.store.semantic.get(rule_id)
        self.assertEqual(fact.status, "active")
        self.assertEqual(fact.hit_count, settings.PROMOTE_MIN_HITS)
        # 转正后照常可检索，probation 标记消失
        hits = retrieve(self.store, RULE_VALUE)
        rule_hit = next(h for h in hits if h.kind == "semantic" and h.id == rule_id)
        self.assertFalse(rule_hit.meta.get("probation"))

    # ---------- 同键冲突：pending 待裁，绝不自动取代 ----------
    def test_rule_key_conflict_goes_pending_never_supersedes(self):
        old_value = "换厂商前先验证备份与客服"
        old = SemanticFact(entity="云服务", relation="rule", value=old_value, confidence=0.9,
                           embedding=hash_embed(f"云服务 rule {old_value}",
                                                settings.EMBED_FALLBACK_DIM))
        resolve_fact(old, self.store.aliases.as_map())
        old_id, _ = self.store.semantic.upsert(old)
        self._spanning_pair()  # 同簇跨 9 天的情景对 -> 归纳原料
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        self.assertEqual(report["rules_induced"], 1)
        rules = self._rules("pending")
        self.assertEqual(len(rules), 1)
        rule = rules[0]
        # 新 rule 进 pending 并挂 memory_conflict 待裁
        self.assertEqual(rule.value, NORM_RULE)
        conflicts = [c for c in self.store.conflicts.fetch_all(status="pending")
                     if c["new_id"] == rule.id]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0]["old_id"], old_id)
        # 旧 active rule 原样：不被取代、置信度不动
        old_fact = self.store.semantic.get(old_id)
        self.assertEqual(old_fact.status, "active")
        self.assertEqual(old_fact.value, old_value)
        self.assertEqual(old_fact.confidence, 0.9)

    # ---------- 渲染：[规律] 前缀 + (规律·基于N起经历) ----------
    def test_build_context_renders_rule_prefix_and_evidence(self):
        rule_id, _twin_id = self._seed_pending_rule_with_active_twin()
        other = SemanticFact(entity="user", relation="prefers", value="要点式回答",
                             confidence=0.9,
                             embedding=hash_embed("要点式回答", settings.EMBED_FALLBACK_DIM))
        resolve_fact(other, self.store.aliases.as_map())
        self.store.semantic.upsert(other)
        # rule 命中：[规律] 前缀 + 规律原文 + 证据后缀（N=len(source_event_ids)=2），
        # 常规三元组形态（[entity] rule value）被替换
        ctx = build_context(retrieve(self.store, RULE_VALUE, boost_access=False),
                            store=self.store)
        self.assertIn("[规律]", ctx)
        self.assertIn("(规律·基于2起经历)", ctx)
        self.assertIn(NORM_RULE, ctx)
        self.assertNotIn("] rule ", ctx)
        # 普通语义事实照旧三元组渲染（小库噪声候选照常返回——同上下文里两种形态并存，
        # 恰好证明渲染替换只作用于 rule 命中、不波及其他语义事实）
        ctx_pref = build_context(retrieve(self.store, "要点式回答", boost_access=False),
                                 store=self.store)
        self.assertIn("[user] prefers 要点式回答", ctx_pref)
        self.assertNotIn("[规律]", ctx_pref.split("[user] prefers")[0])
        # 无 store（无 provenance 注入）时保持原样：向后兼容（TUI 自有排版同此口径）
        ctx_plain = build_context(retrieve(self.store, RULE_VALUE, boost_access=False))
        self.assertIn("] rule ", ctx_plain)

    def test_rule_injection_recognized_by_restatement_guard(self):
        """注入器对 rule 命中的「真注入」判定必须对齐渲染文本（P2-1 验收轮修）：

        rule 在 context 里是 [规律] 值 的特例渲染，与 hit.text（三元组形态）不同——
        旧判定用 hit.text 比对恒 False：injected 标记被撤、injected_texts 缺规律
        原文，模型复述规律时复述拦截认不出（自增强口子）。修后：injected_texts
        含 rule_value、meta.injected 不被撤、整句复述被 restatement_skipped。"""
        from memagent.agent.recorder import is_restatement
        from memagent.agent.injector import inject
        self._seed_pending_rule_with_active_twin()
        inj = inject(self.store, RULE_VALUE)
        self.assertIn(NORM_RULE, inj.context, "rule 应真的出现在注入上下文里")
        self.assertTrue(any(NORM_RULE in t for t in inj.injected_texts),
                          "injected_texts 必须含规律原文（复述拦截的参照系）")
        rule_hit = next(h for h in inj.hits if h.meta.get("rule"))
        self.assertTrue(rule_hit.meta.get("injected"),
                        "在场的 rule 命中不得被误标为被预算裁掉")
        self.assertTrue(is_restatement(RULE_VALUE, inj.injected_texts),
                        "模型逐字复述规律必须被复述拦截识别")

    # ---------- 离线跳过：整段零写零候选，既有统计键原样 ----------
    def test_offline_skips_rule_induction_entirely(self):
        self._spanning_pair()
        report = consolidate(self.store)  # 包级默认离线：maintenance_available=False
        self.assertEqual(report["rules_induced"], 0)
        self.assertEqual(report["rule_candidates"], 0, "离线整段跳过：零候选统计")
        self.assertEqual(self._semantic_rows(), 0)
        # NREM/REM 既有行为与统计键与从前一致
        for key in ("clusters", "distilled_facts", "skills", "expired_conflicts",
                    "summarized", "nrem_rounds", "rem_associations", "rem_facts",
                    "due_reviews", "rules_induced", "rule_candidates"):
            self.assertIn(key, report)
        self.assertEqual(report["nrem_rounds"], settings.NREM_ROUNDS)
        self.assertEqual(report["distilled_facts"], 0)
        self.assertEqual(report["rem_facts"], 0)
        self.assertEqual(report["rem_associations"], [])

    def test_offline_report_keys_present_for_empty_store(self):
        report = consolidate(self.store)  # 空库也要带新键（报告键向后兼容）
        self.assertEqual(report["rules_induced"], 0)
        self.assertEqual(report["rule_candidates"], 0)

    # ---------- 原始情景不降权：rule 与 episode 并存 ----------
    def test_original_episodes_not_downweighted_by_induction(self):
        e1, e2 = self._spanning_pair()
        before = {ep.id: (ep.strength, ep.status, ep.summary, ep.access_count)
                  for ep in (e1, e2)}
        with mock.patch.object(llm, "maintenance_available", return_value=True), \
             mock.patch.object(llm, "maintenance_chat", side_effect=_route_maint(RULE_JSON)):
            report = consolidate(self.store)
        self.assertEqual(report["rules_induced"], 1, "前提：归纳确实发生了")
        for ep_id, snapshot in before.items():
            mem = self.store.episodic.get(ep_id)
            got = (mem.strength, mem.status, mem.summary, mem.access_count)
            self.assertEqual(got, snapshot,
                             f"情景 #{ep_id} 被归纳动作改动（降权/归档/改写）: {got} != {snapshot}")


if __name__ == "__main__":
    unittest.main()
