"""P0-2 注入通道：FTS 内容 bigram 下限 + 技能行独立上限。"""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent.agent.injector import _content_bigram_overlap, inject
from memagent.core.domain import RetrievalHit
from tests._stubs import offline_mode
from memagent.storage import SqliteStore


class TestP02Injection(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "p02.db"))

    def tearDown(self):
        self.store.close()
        self._offline.__exit__(None, None, None)

    def test_stopword_only_fts_hit_is_dropped(self):
        hit = RetrievalHit(kind="semantic", id=1, text="我是谁", score=0.5,
                           meta={"fts": True, "vec": 0.10})
        inj = inject(self.store, "2024 年诺贝尔文学奖得主是谁",
                     retriever_fn=lambda *a, **k: [hit])
        self.assertEqual([], [h for h in inj.hits if h.kind == "semantic"])
        self.assertEqual(0, _content_bigram_overlap(
            "2024 年诺贝尔文学奖得主是谁", "我是谁"))

    def test_content_bigram_fts_hit_is_kept(self):
        hit = RetrievalHit(kind="episodic", id=2,
                           text="识图前先把图片压到 1MB 以内再传 base64",
                           score=0.5, meta={"fts": True, "vec": 0.30})
        inj = inject(self.store, "识图大图要怎么处理",
                     retriever_fn=lambda *a, **k: [hit])
        self.assertTrue([h for h in inj.hits if h.kind == "episodic"])

    def test_skill_hits_are_capped_and_reported_separately(self):
        hits = [RetrievalHit(kind="procedural", id=i, text=f"技能{i}", score=0.5,
                             meta={"skill": True})
                for i in range(4)]
        inj = inject(self.store, "随便问一句", retriever_fn=lambda *a, **k: hits)
        self.assertEqual(2, len(inj.skill_hits))
        self.assertEqual(2, len([h for h in inj.hits if h.kind == "procedural"]))
        self.assertFalse([h for h in inj.hits if h.kind != "procedural"])


if __name__ == "__main__":
    unittest.main()
