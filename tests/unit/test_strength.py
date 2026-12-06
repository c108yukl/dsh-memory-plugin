"""B3 强度模型单元测试：可复现、饱和、半衰、惩罚、可解释。"""
from __future__ import annotations

import math
import unittest

from memagent import settings
from memagent.learning.strength import (
    compute_strength,
    frequency_component,
    recency_component,
)


class TestStrength(unittest.TestCase):
    def test_deterministic(self):
        a = compute_strength(0.8, 0.9, 3, 1_000_000.0, now=1_000_000.0)
        b = compute_strength(0.8, 0.9, 3, 1_000_000.0, now=1_000_000.0)
        self.assertEqual(a, b)

    def test_frequency_saturates(self):
        # 访问越多频率项越高，但封顶后不再增长（防自我强化）
        self.assertEqual(frequency_component(0), 0.0)
        self.assertLess(frequency_component(1), frequency_component(5))
        self.assertAlmostEqual(frequency_component(7), frequency_component(100))
        self.assertAlmostEqual(frequency_component(1000), 1.0)  # 分项是 0~1 归一值

    def test_recency_half_life(self):
        now = 1_700_000_000.0
        fresh = recency_component(now, half_life_days=30, now=now)
        old = recency_component(now - 30 * 86400, half_life_days=30, now=now)
        self.assertAlmostEqual(fresh, 1.0)
        self.assertAlmostEqual(old, 0.5, places=6)  # 一个半衰期正好减半
        self.assertEqual(recency_component(0), 0.0)

    def test_conflict_penalty(self):
        base = compute_strength(0.9, 0.9, 2, 1_700_000_000.0, now=1_700_000_000.0)
        conflicted = compute_strength(0.9, 0.9, 2, 1_700_000_000.0, has_conflict=True,
                                      now=1_700_000_000.0)
        self.assertAlmostEqual(conflicted.score, base.score * (1 - settings.CONFLICT_PENALTY_FACTOR),
                               places=3)
        self.assertEqual(conflicted.conflict_penalty, settings.CONFLICT_PENALTY_FACTOR)

    def test_explainable_parts_sum(self):
        res = compute_strength(0.7, 0.5, 3, 1_700_000_000.0, now=1_700_000_000.0)
        parts = (res.importance_part + res.confidence_part
                 + res.frequency_part + res.recency_part)
        self.assertAlmostEqual(res.score, parts, places=3)
        self.assertLessEqual(res.score, 1.0)
        self.assertAlmostEqual(res.importance_part, settings.W_IMPORTANCE * 0.7, places=4)

    def test_bounds(self):
        self.assertGreaterEqual(compute_strength(0, 0, 0, 0).score, 0.0)
        self.assertLessEqual(compute_strength(1, 1, 100, 1e18, now=1e18).score, 1.0)
        self.assertGreaterEqual(compute_strength(2, -1, -5, -1).score, 0.0)  # 越界输入截断


if __name__ == "__main__":
    unittest.main()
