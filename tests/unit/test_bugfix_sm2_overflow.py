# -*- coding: utf-8 -*-
"""Bug 猎人：SM-2 无上界间隔溢出 datetime 的回归测试。

真实崩溃路径：retrieve → _reinforce → SpacedRepetition.review，
interval=round(interval×ease) 几何增长且无上界，ease≈2.5 时约第 16 次成功回忆后
now+timedelta(days=interval) 抛出 OverflowError: date value out of range
（datetime 年 9999 上限 ≈365 万天；实测库中出现过 interval_days=2270500 的脏行）。
修复：SM2_MAX_INTERVAL / SM2_EASE_MAX 双上限 + 读侧钳制自愈历史越界行。
"""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent import settings
from memagent.learning.spaced_repetition import SpacedRepetition
from memagent.storage import SqliteStore


class TestSm2OverflowFix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        self.sr = SpacedRepetition(self.store.conn)

    def tearDown(self):
        self.store.close()

    def test_long_review_streak_stays_in_range(self):
        """连续 30 次完美回忆（ease 增速最快的路径）不得溢出，且封顶在最大间隔。"""
        prev = 0
        for _ in range(30):
            r = self.sr.review(1, quality=5)  # 旧代码约第 16 次即 OverflowError
            self.assertLessEqual(r["interval_days"], settings.SM2_MAX_INTERVAL,
                                 f"间隔不得超过上限: {r}")
            self.assertLessEqual(r["ease"], settings.SM2_EASE_MAX, f"ease 不得超过上限: {r}")
            self.assertGreaterEqual(r["interval_days"], prev, "成功回忆间隔应单调（封顶后持平）")
            prev = r["interval_days"]
        self.assertEqual(prev, settings.SM2_MAX_INTERVAL, "长连击后应封顶在最大间隔")

    def test_corrupt_row_self_heals_on_read(self):
        """直接植入越界脏数据（模拟历史无上限 SM-2 产物），复习时读侧钳制自愈。"""
        fid = 424242
        self.store.conn.execute(
            "INSERT INTO repetition (memory_id, ease, interval_days, repetitions,"
            " due_at, last_review) VALUES (?,?,?,?,?,?)",
            (fid, 99.0, 2_270_500, 16, "", ""))
        self.store.conn.commit()

        r = self.sr.review(fid, quality=5)  # 不得抛 OverflowError
        self.assertLessEqual(r["interval_days"], settings.SM2_MAX_INTERVAL)
        self.assertLessEqual(r["ease"], settings.SM2_EASE_MAX)

        row = self.sr.status_row(fid)
        self.assertLessEqual(row["interval_days"], settings.SM2_MAX_INTERVAL)
        self.assertLessEqual(row["ease"], settings.SM2_EASE_MAX)

    def test_failure_path_still_resets(self):
        """失败路径（quality<3）应照旧重置，且间隔保持在上限内。"""
        self.sr.review(1, quality=5)
        r = self.sr.review(1, quality=0)
        self.assertEqual(r["repetitions"], 0)
        self.assertEqual(r["interval_days"], settings.SM2_MIN_INTERVAL)


if __name__ == "__main__":
    unittest.main()
