"""P2-3 信念分级自动修正测试（bounded belief revision）。

分级设计（D4-a，方案 §5 P2-3）：
  L1 用户显式声明同键取代      —— 既有机制，本文件不重复（见 test_conflict_*）
  L2 用户显式反驳降权          —— corrects=True 显式参数 + cosine≥DEDUP_ABSORB_SIM
                                  的 top-1 active 事实降 BELIEF_REVISE_STEP；
                                  最多 1 条、只降置信不改状态、审计 belief_revised(user)
  L3 工具结果步进与双次失败翻转 —— source="tool"+outcome 特有组合：同任务域 active
                                  lesson 全体 ±BELIEF_REVISE_STEP（成功封顶 1.0 /
                                  失败下限 RIF_CONF_FLOOR）；连续 2 次失败 → 全域
                                  lesson 转 pending（信念收回待重证，检索命中
                                  PROMOTE_MIN_HITS 次可挣回）；审计
                                  belief_revised(tool) / belief_flipped(tool)
  L4 纯模型推演不改写          —— model 来源低置信冲突照旧 pending（既有冲突测试
                                  覆盖：test_conflict_dedup/test_promotion）

L2 的测试构造注意（断线子代理的调试结论，此处沿用）：命中路径用 type="observation"
+ 门控达标文本（我是→身份 +0.35、密码→敏感 +0.25 = 0.60 ≥ WRITE_THRESHOLD）——
observation 离线不产语义事实，避开 B1 跨键吸收把目标行吞并、排除集误保护的干扰。
record_turn 集成测试只验证信号→参数的传递契约（mock pipeline.ingest_event）。

全部离线确定性（offline_mode 自包裹兜底 + hash 嵌入同文余弦 1.0 构造相似目标）。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.core import SemanticFact
from memagent.core.vectors import hash_embed
from memagent.encoding.entity_resolver import resolve_fact
from tests._stubs import offline_mode
from memagent.pipeline import ingest_event
from memagent.storage import SqliteStore

CORR = "我是运维，密码策略不对，其实是 90 天轮换一次"


class BeliefTestCase(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 辅助 ----------
    def _seed_active(self, value: str, entity: str = "雨云", relation: str = "lesson",
                     confidence: float = 0.9) -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence,
                            embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM))
        resolve_fact(fact, self.store.aliases.as_map())
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def _audit(self, action: str) -> int:
        return self.store.conn.execute(
            "SELECT COUNT(*) FROM meta WHERE action=?", (action,)).fetchone()[0]

    def _conf(self, fid: int) -> float:
        return self.store.semantic.get(fid).confidence

    def _status(self, fid: int) -> str:
        return self.store.semantic.get(fid).status

    def _tool_result(self, task_context: str, text: str, outcome: str) -> dict:
        return ingest_event(self.store, text, source="tool", type="experience",
                            task_context=task_context, outcome=outcome,
                            use_llm=False)


class TestL2UserCorrection(BeliefTestCase):
    """L2：纠正信号显式传参 + top-1 相似 active 事实降权一步。"""

    def test_correction_demotes_similar_active_fact(self):
        fid = self._seed_active(CORR, confidence=0.9)
        r = ingest_event(self.store, CORR, type="observation", corrects=True,
                         use_llm=False)
        self.assertEqual(r["belief_revised"], [fid])
        self.assertAlmostEqual(self._conf(fid), 0.7, places=6,
                               msg="0.9 - 0.2 = 0.7（D4-a 步进）")
        self.assertEqual(self._audit("belief_revised"), 1)
        self.assertEqual(self._status(fid), "active", "L2 只降置信不改状态")

    def test_no_candidate_is_noop(self):
        r = ingest_event(self.store, CORR, type="observation", corrects=True,
                         use_llm=False)
        self.assertEqual(r["belief_revised"], [])
        self.assertEqual(self._audit("belief_revised"), 0)

    def test_explicit_param_only(self):
        # corrects 缺省 False：同样的文本不走 L2（信号由调用方下发，非文本再猜）
        fid = self._seed_active(CORR, confidence=0.9)
        r = ingest_event(self.store, CORR, type="observation", use_llm=False)
        self.assertEqual(r["belief_revised"], [])
        self.assertEqual(self._conf(fid), 0.9)

    def test_excludes_just_written_or_absorbed(self):
        # 绿色类型写入会产 (任务域, lesson) 新事实，且 B1 跨键吸收会把新事实并入
        # 同文的既有行（keeper）——排除集必须保护「本次写入涉及的全部 id」，
        # 否则刚被吸收的 keeper 因「与纠正原文最像」被误伤（重复惩罚）。
        fid = self._seed_active(CORR, entity="目标域", confidence=0.9)
        r = ingest_event(self.store, CORR, source="tool", type="experience",
                         task_context="目标域", outcome="success", corrects=True,
                         use_llm=False)
        self.assertNotIn(fid, r["belief_revised"],
                         "吸收 keeper 在排除集内，L2 不得误伤")
        self.assertEqual(r["belief_revised"], [])
        self.assertEqual(r["belief_stepped"], [fid],
                         "L3 步进 keeper 是合法动作（与 L2 排除正交）")

    def test_floor_not_breached_and_idempotent(self):
        fid = self._seed_active(CORR, confidence=0.15)
        ingest_event(self.store, CORR, type="observation", corrects=True,
                     use_llm=False)
        self.assertAlmostEqual(self._conf(fid), settings.RIF_CONF_FLOOR, places=6,
                               msg="下限不许降穿（0.15 → 钳到 0.10）")
        ingest_event(self.store, CORR, type="observation", corrects=True,
                     use_llm=False)
        self.assertAlmostEqual(self._conf(fid), settings.RIF_CONF_FLOOR, places=6)
        self.assertEqual(self._audit("belief_revised"), 1,
                         "已在下限：不动作不审计（幂等，同 RIF 惯例）")

    def test_recorder_passes_correction_signal(self):
        """信号→参数的传递契约（recorder L5 → pipeline L4 显式传参，不分层越界）："""
        from memagent.agent.recorder import record_turn
        # 纠正文本避开身份/偏好词（信号按优先级取第一个：identity > instruction >
        # correction），否则 sig.kind 轮不到 correction
        corr = "记错了，密码其实是 90 天轮换一次"
        with mock.patch("memagent.agent.recorder.ingest_event",
                        wraps=ingest_event) as m:
            record_turn(self.store, user_text=corr, use_llm=False)
            self.assertTrue(m.call_args.kwargs.get("corrects"),
                            "纠正信号 → corrects=True")
            m.reset_mock()
            record_turn(self.store, user_text="以后我的回答都要分点列举",
                        use_llm=False)
            self.assertFalse(m.call_args.kwargs.get("corrects"),
                             "普通指令 → corrects 缺省 False")


class TestL3ToolOutcome(BeliefTestCase):
    """L3：source=tool + outcome 的步进与双次失败翻转（沙箱特有组合）。"""

    def test_failure_demotes_lesson(self):
        r1 = self._tool_result("部署域", "部署脚本失败退出码1：连接超时", "failure")
        fid = r1["facts"][0]["fact_id"]
        self.assertEqual(r1["belief_stepped"], [fid])
        self.assertAlmostEqual(self._conf(fid), 0.8 - settings.BELIEF_REVISE_STEP,
                               places=6)
        self.assertEqual(self._audit("belief_revised"), 1)
        self.assertEqual(self._audit("tool_outcome"), 1, "连续性凭证先行落库")

    def test_success_bumps_and_caps(self):
        r1 = self._tool_result("部署域", "部署脚本跑通退出码0", "success")
        fid = r1["facts"][0]["fact_id"]
        self.assertAlmostEqual(self._conf(fid), 0.8 + settings.BELIEF_REVISE_STEP,
                               places=6)
        # 封顶：独立任务域 + 同值续证（同键不同值会走 explicit 取代链顶掉旧行，
        # 无法共存——封顶分支改用 renew 场景验证）
        top = SemanticFact(entity="封顶域", relation="lesson", value="顶格经验",
                           confidence=1.0,
                           embedding=hash_embed("顶格经验", settings.EMBED_FALLBACK_DIM))
        resolve_fact(top, self.store.aliases.as_map())
        top_id, _ = self.store.semantic.upsert(top)
        r2 = self._tool_result("封顶域", "顶格经验", "success")
        self.assertIn(top_id, r2["belief_stepped"], "顶格事实也在步进面内")
        self.assertEqual(self._conf(top_id), 1.0, "封顶 1.0 不越界")

    def test_double_failure_flips_and_earns_back(self):
        r1 = self._tool_result("部署域", "部署脚本失败退出码1：连接超时", "failure")
        fid1 = r1["facts"][0]["fact_id"]
        r2 = self._tool_result("部署域", "部署脚本又失败退出码2：权限拒绝", "failure")
        fid2 = r2["facts"][0]["fact_id"]
        self.assertEqual(self._status(fid2), "pending", "双次失败 → 信念收回待重证")
        self.assertEqual(self._audit("belief_flipped"), 1)
        self.assertIn(fid2, r2["belief_flipped"])
        # 挣回路径：检索直接命中 3 次 → P1 转正通道恢复 active（零新机制）
        from memagent.retrieval import retrieve
        for _ in range(settings.PROMOTE_MIN_HITS):
            retrieve(self.store, "部署脚本又失败退出码2")
        self.assertEqual(self._status(fid2), "active", "试用期挣回")
        self.assertEqual(self._status(fid1), "superseded", "L1 取代链不受翻转影响")

    def test_success_resets_streak(self):
        self._tool_result("部署域", "部署脚本失败退出码1", "failure")
        self._tool_result("部署域", "部署脚本又失败退出码2", "failure")
        r3 = self._tool_result("部署域", "部署脚本恢复跑通退出码0", "success")
        fid3 = r3["facts"][0]["fact_id"]
        self.assertEqual(self._status(fid3), "active", "成功清零连续计数")
        r4 = self._tool_result("部署域", "部署脚本单次失败退出码3", "failure")
        self.assertEqual(r4["belief_flipped"], [], "单次失败不翻转（计数已被成功清零）")
        self.assertEqual(self._status(r4["facts"][0]["fact_id"]), "active")

    def test_source_isolation(self):
        # user/assistant 来源带 outcome（显式 add --outcome）不触发 L3 步进
        fid = self._seed_active("部署域的经验", entity="部署域")
        r = ingest_event(self.store, "部署域的显式经验记录", source="user",
                         type="experience", task_context="部署域", outcome="failure",
                         use_llm=False)
        self.assertEqual(r["belief_stepped"], [], "非 tool 来源零步进")
        self.assertEqual(self._conf(fid), 0.9, "既有事实置信度不动")
        self.assertEqual(self._audit("tool_outcome"), 0, "连续性审计只认 tool 来源")

    def test_other_domain_unaffected(self):
        fid = self._seed_active("部署域的经验", entity="部署域")
        r = self._tool_result("测试域", "测试脚本失败退出码1", "failure")
        self.assertEqual(r["belief_stepped"], [r["facts"][0]["fact_id"]],
                         "步进只落在本次写入的任务域")
        self.assertEqual(self._conf(fid), 0.9, "其他任务域零波及")


class TestEnvInt(BeliefTestCase):
    """settings._env_int：.env 是人手编辑的，坏值回落安全值并钳位。"""

    def test_parse_matrix(self):
        from memagent.settings import _env_int
        # 只手动存取这一个键，**不用** `mock.patch.dict(os.environ, ...)`：
        # mock 无论 clear 与否都会把整个 environ 复制一份、退出时逐个写回，而 Windows
        # 对单个环境变量有 32767 字符上限——IDE 注入的 `ACC_PRODUCT_CONFIG_V3`（实测近
        # 50 万字符）一写回就抛 ValueError，报错点落在 mock 的还原阶段、与用例内容毫无
        # 关系（同一个坑在 test_profile 也踩过，那边改用 _clean_env 助手）。
        KEY = "MEMAGENT_TOOL_MAX_ROUNDS"
        saved = os.environ.get(KEY)
        try:
            os.environ.pop(KEY, None)
            self.assertEqual(_env_int(KEY, 3, 0, 20), 3, "未设置 → 默认")
            os.environ[KEY] = "8"
            self.assertEqual(_env_int(KEY, 3, 0, 20), 8)
            os.environ[KEY] = "abc"
            self.assertEqual(_env_int(KEY, 3, 0, 20), 3, "格式坏 → 默认")
            os.environ[KEY] = "-5"
            self.assertEqual(_env_int(KEY, 3, 0, 20), 0, "越下界 → 钳 0")
            os.environ[KEY] = "99"
            self.assertEqual(_env_int(KEY, 3, 0, 20), 20, "越上界 → 钳 20")
        finally:
            if saved is None:
                os.environ.pop(KEY, None)
            else:
                os.environ[KEY] = saved


if __name__ == "__main__":
    unittest.main()
