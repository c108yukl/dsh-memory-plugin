"""P0-1 灰度：无信号用户轮次的原文捕获开关。"""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent import settings
from memagent.agent.recorder import record_turn
from tests._stubs import offline_mode
from memagent.storage import SqliteStore

HARD_FACTS = [
    "我住在杭州西湖区，住了三年了。",
    "我养了一只猫，叫豆豆，三岁了。",
    "我的笔记本是 thinkpad x1，2023 款的。",
    "我每天骑自行车上班，大概二十分钟。",
    "我妹妹在读高三，明年要高考。",
    "我们团队用飞书写文档，用 jira 管需求。",
    "我上一份工作在银行做风控，做了四年。",
    "我对花生过敏，吃了会起疹子。",
    "我的车是一辆白色高尔夫，2019 年买的。",
    "我周末去体育馆打羽毛球。",
]


class TestP01Capture(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "p01.db"))
        self._old = settings.P0_1_CAPTURE_ALL

    def tearDown(self):
        settings.P0_1_CAPTURE_ALL = self._old
        self.store.close()
        self._offline.__exit__(None, None, None)

    def test_default_off_keeps_signal_free_turns_out_of_long_term(self):
        settings.P0_1_CAPTURE_ALL = False
        for text in HARD_FACTS:
            record_turn(self.store, user_text=text, use_llm=False)
        self.assertEqual(0, self.store.episodic.count("active"))

    def test_capture_all_stores_ten_hard_facts_verbatim(self):
        settings.P0_1_CAPTURE_ALL = True
        for text in HARD_FACTS:
            rec = record_turn(self.store, user_text=text, use_llm=False)
            self.assertEqual("raw_captured", rec["user"]["action"])
        rows = self.store.episodic.fetch(status="active", limit=100)
        self.assertEqual(10, len(rows))
        self.assertEqual(set(HARD_FACTS), {r.summary for r in rows})


if __name__ == "__main__":
    unittest.main()
