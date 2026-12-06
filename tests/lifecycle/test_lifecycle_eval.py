"""对照评测夹具的 CI 守门：baseline 指标漂移 = 检索/注入/门控行为变了。

baseline_metrics.json 是「确定性离线夹具」的聚合指标快照。它**不是模型质量基线**：
夹具用主题向量桩 + 记忆优先答题桩（见 evals/lifecycle/README.md）。本测试的作用：
- 改动检索/注入/门控/场景后，指标变化必须显式刷新 baseline 才能过 CI——
  防止「没人发现评测行为悄悄变了」；
- 同时锁定三项指标的结构与方向性断言（完整记忆的答对率应高于仅最近对话，
  关闭记忆无长期记忆通道故干扰率恒 0）。
"""
from __future__ import annotations

import json
import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_EVAL_DIR = os.path.join(_ROOT, "evals", "lifecycle")
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

import run_modes  # noqa: E402  （evals/lifecycle/run_modes.py）


class TestLifecycleEvalFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 每个测试类只跑一次夹具（4 场景 × 3 模式，秒级）。
        cls.result = run_modes.run_all()
        with open(run_modes.BASELINE_PATH, encoding="utf-8") as handle:
            cls.baseline = json.load(handle)

    def test_metrics_match_baseline(self):
        current = run_modes.baseline_view(self.result)
        self.assertEqual(
            current, self.baseline,
            "对照评测指标漂移。若这是有意的行为变更，运行 "
            "python evals/lifecycle/run_modes.py --update-baseline 并 review diff；"
            "若无意，说明检索/注入/门控回归了。")

    def test_three_modes_and_metric_shape(self):
        self.assertEqual(set(self.result["modes"]), set(run_modes.MODES))
        for mode, metrics in self.result["modes"].items():
            for key in ("accuracy", "stale_misuse_rate",
                        "irrelevant_memory_interference_rate",
                        "answerable", "unrelated_questions"):
                self.assertIn(key, metrics, f"{mode} 缺少指标 {key}")
            self.assertEqual(metrics["questions"], 13)
        for scenario in self.result["meta"]["scenarios"]:
            for mode in run_modes.MODES:
                self.assertIn(scenario, self.result["scenarios"][mode])

    def test_directional_sanity(self):
        metrics = self.result["modes"]
        # 长期记忆能答出「最近对话窗口之外」的事实；仅最近对话不能。
        self.assertGreater(metrics["full_memory"]["accuracy"],
                           metrics["recent_only"]["accuracy"])
        self.assertGreaterEqual(metrics["recent_only"]["accuracy"],
                                metrics["memory_off"]["accuracy"])
        # 关闭记忆/仅最近对话没有长期记忆检索通道，记忆注入数必须为 0。
        self.assertEqual(metrics["memory_off"]["memory_interference"], 0)
        self.assertEqual(metrics["recent_only"]["memory_interference"], 0)
        # 完整记忆存在「无关问题被记忆注入」的真实风险（当前夹具为 1/6），
        # 不要求它为 0——它就是这项指标要持续观测的东西。
        self.assertGreaterEqual(metrics["full_memory"]["memory_interference"], 1)

    def test_baseline_is_explicitly_not_model_quality(self):
        warning = self.baseline["meta"]["warning"]
        self.assertIn("模型质量", warning)
        self.assertEqual(self.baseline["meta"]["embedding"],
                         "deterministic topic-vector stub (not a real embedding model)")
        self.assertEqual(self.baseline["meta"]["answerer"],
                         "deterministic memory-first stub (not a real LLM)")

    def test_answerer_priority_is_documented_memory_first(self):
        """锁定夹具的关键口径：记忆里的旧值会压过对话里的新更正。

        这是「错用旧事实率」的度量方式；如果未来改成「对话优先」，这个测试
        会失败，提醒改动者同步更新 README/文档里的指标解释与 baseline。
        """
        question = {"expected": "苏州", "stale": ["杭州"]}
        memory_first = run_modes._answer(question, "记忆: 用户住在杭州", ["用户说：我现在住在苏州"])
        self.assertEqual(memory_first["answer"], "杭州")
        self.assertTrue(memory_first["stale_misuse"])
        self.assertEqual(memory_first["source"], "memory")

        dialog_fallback = run_modes._answer(question, "", ["用户说：我现在住在苏州"])
        self.assertEqual(dialog_fallback["answer"], "苏州")
        self.assertTrue(dialog_fallback["correct"])
        self.assertEqual(dialog_fallback["source"], "dialog")

    def test_runner_is_deterministic_across_runs(self):
        second = run_modes.run_all()
        self.assertEqual(second["modes"], self.result["modes"])
        self.assertEqual(second["scenarios"], self.result["scenarios"])


if __name__ == "__main__":
    unittest.main()
