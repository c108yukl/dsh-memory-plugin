"""E1 SM-2 闭环测试：检索命中即隐式复习 + 巩固期消费到期队列（今日回忆清单）。

验收对应 evals/scenarios/repetition.jsonl：红灯基线 1/2 -> 机制落地后 3/3。
全部离线确定性（tests/__init__ 包级已 mock LLM 三通道）。
"""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent.core import clock
from memagent.consolidation import consolidate
from tests._stubs import offline_mode
from memagent.learning.spaced_repetition import SpacedRepetition
from memagent.pipeline import ingest_event
from memagent.reports import build_health_report
from memagent.retrieval import retrieve
from memagent.storage import SqliteStore


class TestImplicitReview(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    def _fact_id(self, value_part: str) -> int:
        for f in self.store.semantic.fetch(status="active"):
            if value_part in f.value:
                return f.id
        raise AssertionError(f"未找到含 {value_part!r} 的事实")

    def test_retrieval_hit_enrolls_and_grows_interval(self):
        ingest_event(self.store, "请记住：回答前先给结论", type="preference_statement",
                     use_llm=False)
        fid = self._fact_id("回答前先给结论")
        hits = retrieve(self.store, "请记住：回答前先给结论")
        sr = SpacedRepetition(self.store.conn)
        row = sr.status_row(fid)
        self.assertIsNotNone(row, "高分检索命中应 enroll 进 SM-2")
        self.assertGreaterEqual(row["repetitions"], 1)

        clock.set_offset(days=3)  # 间隔至少 1 天，时间推进后再回忆
        retrieve(self.store, "请记住：回答前先给结论")
        row2 = sr.status_row(fid)
        self.assertGreater(row2["interval_days"], row["interval_days"],
                           "第二次成功回忆后间隔应单调增长")
        self.assertGreaterEqual(row2["repetitions"], 2)
        self.assertTrue(any(h.kind == "semantic" and h.id == fid for h in hits))

    def test_low_score_hit_does_not_enroll(self):
        ingest_event(self.store, "请记住：我喜欢要点式的简洁回答", type="preference_statement",
                     use_llm=False)
        fid = self._fact_id("要点式的简洁回答")
        hits = retrieve(self.store, "代码注释语言偏好")  # 主题无关查询，命中分低于阈值
        hit = next((h for h in hits if h.kind == "semantic" and h.id == fid), None)
        self.assertIsNotNone(hit, "小库时零/低相关候选仍会进入结果（无相关度下限），前提成立")
        self.assertLess(hit.score, 0.6)
        self.assertIsNone(SpacedRepetition(self.store.conn).status_row(fid),
                          "低于隐式复习阈值的命中不应 enroll")

    def test_consolidate_replays_due_facts(self):
        ingest_event(self.store, "请记住：回答前先给结论", type="preference_statement",
                     use_llm=False)
        fid = self._fact_id("回答前先给结论")
        retrieve(self.store, "请记住：回答前先给结论")  # enroll，间隔 1 天

        clock.set_offset(days=5)  # 推进到到期之后
        text_before = build_health_report(self.store)
        self.assertIn("回答前先给结论", text_before, "到期事实应出现在今日回忆清单")

        report = consolidate(self.store)
        due = [d for d in report["due_reviews"] if d["fact_id"] == fid]
        self.assertEqual(len(due), 1, "到期事实应进入今日回忆清单")
        self.assertTrue(due[0]["recalled"], "自提示重演应能唤回（cue 含事实原文）")
        self.assertGreaterEqual(due[0]["interval_days"], 6, "唤回后间隔应增长（reps=2 -> 6 天）")

        text_after = build_health_report(self.store)
        self.assertIn("今日回忆清单: 0 条到期", text_after, "巩固消费后清单清空")

    def test_clock_offset_scopes_all_time_sources(self):
        from datetime import datetime, timedelta, timezone

        real = datetime.now(timezone.utc)
        clock.set_offset(days=3, hours=4)
        shifted = datetime.fromisoformat(clock.now_iso())
        delta = shifted - real
        expected = timedelta(days=3, hours=4)
        self.assertTrue(abs(delta - expected) < timedelta(seconds=5),
                        f"now_iso 偏移量异常: {delta}")
        ts_delta = clock.now_ts() - real.timestamp()
        self.assertAlmostEqual(ts_delta, expected.total_seconds(), delta=5)
        clock.clear_offset()
        self.assertLess(abs(clock.now_ts() - datetime.now(timezone.utc).timestamp()), 5)


if __name__ == "__main__":
    unittest.main()
