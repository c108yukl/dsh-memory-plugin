"""SystemOne 决策通道的单测（零网络：只测载荷校验、解析与门控分流）。

覆盖三类真实坑：
1. criteria 形态（choice/noul=dict、score=list）错会被服务端 400 拒绝；
2. confidence 低于门槛时必须降级，不能拿 probabilities 当把握度；
3. 决策模型判 working 时不能直接采信（实测它区分不了长期/会话），
   必须交回主模型——否则明确偏好会被挡在长期记忆外。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters.llm import DecisionAnswer, DecisionClient
from memagent.attention.decision import decide_event, score_by_decision
from memagent.attention.gate import attention_gate
from memagent.core.domain import Event
from memagent.pipeline import ingest_event
from memagent.storage import SqliteStore


class DecisionClientParsingTest(unittest.TestCase):
    def _client(self) -> DecisionClient:
        return DecisionClient(url="https://example.test/v1", api_key="k",
                              model="decision-model-preview", timeout=5)

    def test_choice_response_parsed(self):
        client = self._client()
        fixture = {
            "answers": {"q": {"type": "choice", "choice": "drop",
                              "confidence": 0.81,
                              "probabilities": {"store": 0.09, "drop": 0.91}}},
            "usage": {"input_tokens": 12}, "latency_ms": 42.0,
        }
        with mock.patch.object(client, "_request", return_value=fixture):
            got = client.ask({"content": "hi"}, "choice", "instr",
                             {"store": "值", "drop": "不值"})
        self.assertIsNotNone(got)
        self.assertEqual("drop", got.value)
        self.assertEqual(0.81, got.confidence)
        self.assertEqual({"store": 0.09, "drop": 0.91}, got.probabilities)
        self.assertEqual(12, got.input_tokens)
        self.assertEqual(42.0, got.latency_ms)

    def test_score_response_is_zero_based_expectation(self):
        client = self._client()
        fixture = {"answers": {"q": {"type": "score", "score": 2.4,
                                     "legend": {"0": "低", "1": "中", "2": "高"},
                                     "confidence": 0.7, "probabilities": {"0": 0.1}}}}
        with mock.patch.object(client, "_request", return_value=fixture):
            got = client.ask({"content": "x"}, "score", "instr", ["低", "中", "高"])
        self.assertAlmostEqual(2.4, got.value)
        self.assertEqual(["低", "中", "高"], got.legend)

    def test_noul_response_has_no_confidence(self):
        client = self._client()
        fixture = {"answers": {"q": {"type": "noul", "noul": 0.84}}}
        with mock.patch.object(client, "_request", return_value=fixture):
            got = client.ask({"content": "x"}, "noul", "instr",
                             {"true": "值得", "false": "不值得"})
        self.assertAlmostEqual(0.84, got.value)
        self.assertIsNone(got.confidence)

    def test_wrong_criteria_shape_rejected_without_request(self):
        client = self._client()
        with mock.patch.object(client, "_request") as request:
            got = client.ask({"content": "x"}, "score", "instr",
                             {"a": "b"})  # score 必须是 list
        self.assertIsNone(got)
        request.assert_not_called()

    def test_noul_criteria_keys_must_be_true_false(self):
        client = self._client()
        with mock.patch.object(client, "_request") as request:
            got = client.ask({"content": "x"}, "noul", "instr",
                             {"yes": "值得", "no": "不值得"})
        self.assertIsNone(got)
        request.assert_not_called()


class DecisionGateTest(unittest.TestCase):
    def setUp(self):
        self._patches = [
            mock.patch.object(settings, "DECISION_ENABLED", True),
            mock.patch.object(settings, "DECISION_DROP_THRESHOLD", 0.10),
            mock.patch.object(settings, "DECISION_MAX_DROP_CHARS", 80),
        ]
        for p in self._patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self._patches])

    def _answer(self, probability: float) -> DecisionAnswer:
        return DecisionAnswer(kind="noul", value=probability)

    def test_low_noul_probability_is_used_as_drop(self):
        with mock.patch("memagent.attention.decision.llm.decide",
                        return_value=self._answer(0.02)):
            got = decide_event(Event(content="哈哈，谢谢你"))
        self.assertIsNotNone(got)
        self.assertAlmostEqual(0.02, got["noul"])
        self.assertLess(got["importance"], settings.WORKING_THRESHOLD)

    def test_high_noul_probability_is_not_auto_promoted(self):
        """noul 高只说明"值得记"，但本模块绝不反向提拔：交回主模型。"""
        with mock.patch("memagent.attention.decision.llm.decide",
                        return_value=self._answer(0.90)):
            self.assertIsNone(decide_event(Event(content="一条普通观察")))

    def test_mid_probability_falls_back(self):
        with mock.patch("memagent.attention.decision.llm.decide",
                        return_value=self._answer(0.50)):
            self.assertIsNone(decide_event(Event(content="以后回答请保持简洁")))

    def test_just_above_threshold_falls_back(self):
        with mock.patch("memagent.attention.decision.llm.decide",
                        return_value=self._answer(0.11)):
            self.assertIsNone(decide_event(Event(content="今天天气不错")))

    def test_explicit_type_never_calls_decision(self):
        with mock.patch("memagent.attention.decision.llm.decide") as call:
            self.assertIsNone(decide_event(
                Event(content="以后请分点回答", type="preference_statement")))
        call.assert_not_called()

    def test_explicit_wording_is_protected_even_if_noul_is_low(self):
        """显式措辞一律短路：即便模型给 0.01 也不许 drop 明确偏好。"""
        with mock.patch("memagent.attention.decision.llm.decide") as call:
            self.assertIsNone(decide_event(
                Event(content="以后回答请保持简洁、分点")))
        call.assert_not_called()

    def test_constraint_wording_is_protected(self):
        """项目约定/硬约束同样不许被外部模型一票否决。"""
        with mock.patch("memagent.attention.decision.llm.decide") as call:
            self.assertIsNone(decide_event(
                Event(content="项目约定：只使用标准库，数据存 todos.json")))
        call.assert_not_called()

    def test_long_text_is_never_auto_dropped(self):
        """长文本即便 noul 很低也不自动 drop（实测 100 字项目约定被判 0.04）。"""
        with mock.patch("memagent.attention.decision.llm.decide") as call:
            self.assertIsNone(decide_event(
                Event(content="我在维护一个待办工具。" * 20)))
        call.assert_not_called()

    def test_rule_confident_input_skips_decision(self):
        # 规则分已达 WRITE_THRESHOLD，不该再花一次外部判定
        with mock.patch("memagent.attention.decision.llm.decide") as call:
            self.assertEqual(-1.0, score_by_decision(
                Event(content="以后请记住：回答要分点")))
        call.assert_not_called()

    def test_gate_uses_decision_instead_of_main_model(self):
        with mock.patch("memagent.attention.gate.score_by_decision", return_value=0.9), \
             mock.patch("memagent.attention.gate.score_by_llm") as main_model:
            event = attention_gate(Event(content="一条普通观察"), use_llm=True)
        self.assertEqual(0.9, event.importance)
        main_model.assert_not_called()

    def test_gate_falls_back_to_main_model_when_decision_abstains(self):
        from memagent.attention.scorers import score_by_rules
        event = Event(content="一条普通观察")
        rules = score_by_rules(event)
        with mock.patch("memagent.attention.gate.score_by_decision", return_value=-1.0), \
             mock.patch("memagent.attention.gate.score_by_llm", return_value=0.8) as main_model:
            event = attention_gate(event, use_llm=True)
        main_model.assert_called_once()
        self.assertAlmostEqual(round(0.8 * 0.7 + rules * 0.3, 4), event.importance, places=4)


class CloudEmbedSwitchTest(unittest.TestCase):
    def test_cloud_embed_switch_off_removes_cloud_candidate(self):
        from memagent.adapters import llm
        with mock.patch.object(settings, "CLOUD_EMBED_ENABLED", False), \
             mock.patch.object(settings, "LOCAL_EMBED", False):
            self.assertEqual([], llm._embed_candidates())

    def test_cloud_embed_switch_on_keeps_cloud_candidate(self):
        from memagent.adapters import llm
        with mock.patch.object(settings, "CLOUD_EMBED_ENABLED", True), \
             mock.patch.object(settings, "LOCAL_EMBED", False), \
             mock.patch.object(settings, "CLOUD_EMBED_API_KEY", "sk-embed"):
            cands = llm._embed_candidates()
        self.assertEqual(1, len(cands))


class PipelineEmotionTest(unittest.TestCase):
    """门控已 drop 的事件不再为主模型情感打分——否则决策预筛省下的调用又花回去。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = SqliteStore(os.path.join(self._tmp.name, "t.db"))
        self.addCleanup(self.store.close)

    def test_dropped_event_uses_rule_emotion(self):
        with mock.patch.object(settings, "DECISION_ENABLED", False), \
             mock.patch("memagent.pipeline.llm.chat", return_value="0.0"), \
             mock.patch("memagent.pipeline.llm.embed", return_value=[0.0] * 64), \
             mock.patch("memagent.pipeline.analyze_emotion",
                        return_value=(0.0, 0.0)) as emotion:
            result = ingest_event(self.store, "嗯嗯", use_llm=True)
        self.assertEqual("dropped", result["reason"])
        self.assertFalse(emotion.call_args.kwargs["use_llm"])

    def test_kept_event_still_uses_llm_emotion(self):
        with mock.patch.object(settings, "DECISION_ENABLED", False), \
             mock.patch("memagent.pipeline.llm.chat", return_value="0.9"), \
             mock.patch("memagent.pipeline.llm.embed", return_value=[0.0] * 64), \
             mock.patch("memagent.pipeline.analyze_emotion",
                        return_value=(0.0, 0.0)) as emotion:
            ingest_event(self.store, "记录一条重要事实", use_llm=True)
        self.assertTrue(emotion.call_args.kwargs["use_llm"])


if __name__ == "__main__":
    unittest.main()