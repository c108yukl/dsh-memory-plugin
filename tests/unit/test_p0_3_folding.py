"""P0-3 折叠止血测试：原文保留、摘要分离、folded 可检索、情景遮蔽提示。

背景：R3 实测旧折叠（keeper.summary 覆盖为 [综合]、成员 archived 不可检索）
在 110 个探针上摘要保真仅 2.7%，原文 99.1%。P0-3 的第一性要求是「先不丢」：
摘要写 digest、summary 保留原文、成员进 folded；P0-3a 先不把 folded 放进可检索集合。
"""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent import settings
from memagent.consolidation import consolidate
from memagent.core import EpisodicMemory, RetrievalHit, SemanticFact
from memagent.core.clock import now_iso
from memagent.core.vectors import hash_embed
from tests._stubs import offline_mode
from memagent.retrieval.ranker import build_context
from memagent.storage import SqliteStore


class TestP03Folding(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "p03.db"))

    def tearDown(self):
        self.store.close()

    def _episode(self, text: str, arousal: float = 0.5) -> EpisodicMemory:
        ep = EpisodicMemory(
            summary=text, importance=0.7, created_at=now_iso(), strength=0.5,
            embedding=hash_embed(text, settings.EMBED_FALLBACK_DIM), arousal=arousal)
        self.store.episodic.add(ep)
        return ep

    def test_fold_keeps_original_summary_and_writes_digest(self):
        first = self._episode("用户多次反馈项目延期问题")
        second = self._episode("用户多次反馈项目延期问题")
        report = consolidate(self.store)
        self.assertEqual(report["summarized"], 1)
        # 同唤醒度时按 id 降序稳定排序：后写入者是簇代表
        keeper = self.store.episodic.get(second.id)
        self.assertEqual(keeper.summary, "用户多次反馈项目延期问题")
        self.assertTrue(keeper.digest)  # 离线摘要退化为代表原文，但字段已分离
        folded = self.store.episodic.get(first.id)
        self.assertEqual(folded.status, "folded")
        self.assertEqual(folded.summarized_by, keeper.id)
        self.assertEqual(folded.summary, first.summary)

    def test_folded_status_is_not_retrievable_in_p0_3a(self):
        # P0-3a：先止血不检索。folded 原文仍在主表，但 FTS/向量两路都不把它
        # 当候选；等 P0-2 注入通道修好后再打开 P0-3b。
        self.assertNotIn("folded", settings.RETRIEVABLE_STATUSES)
        ep = self._episode("折叠后的原文先不参与检索")
        self.store.episodic.set_status(ep.id, "folded")
        hits = self.store.episodic.cosine_search(
            hash_embed("折叠后的原文先不参与检索", settings.EMBED_FALLBACK_DIM))
        self.assertNotIn(ep.id, [i for i, _ in hits])

    def test_folded_status_can_be_enabled_for_p0_3b(self):
        old = settings.RETRIEVABLE_STATUSES
        settings.RETRIEVABLE_STATUSES = old + ("folded",)
        try:
            ep = self._episode("P0-3b 打开后折叠原文可被检索")
            self.store.episodic.set_status(ep.id, "folded")
            hits = self.store.episodic.cosine_search(
                hash_embed("P0-3b 打开后折叠原文可被检索", settings.EMBED_FALLBACK_DIM))
            self.assertIn(ep.id, [i for i, _ in hits])
        finally:
            settings.RETRIEVABLE_STATUSES = old

    def test_shadowed_values_roundtrip(self):
        ep = self._episode("回答保持简洁，不要长篇大论")
        ep.shadowed_values = ["回答风格=简洁"]
        self.store.episodic.update(ep)
        got = self.store.episodic.get(ep.id)
        self.assertEqual(got.shadowed_values, ["回答风格=简洁"])

    def test_build_context_appends_shadow_note(self):
        hit = RetrievalHit(kind="episodic", id=1, text="回答保持简洁",
                           score=0.71, meta={"shadowed_values": ["回答风格=简洁"]})
        ctx = build_context([hit], max_chars=800)
        self.assertIn("回答保持简洁", ctx)
        self.assertIn("记录已被后续更新取代", ctx)

    def test_supersede_marks_folded_episode_superseded_when_no_valid_facts_left(self):
        ep = self._episode("我喜欢简洁回答")
        self.store.episodic.set_status(ep.id, "folded")
        fact = SemanticFact(entity="user", relation="prefers", value="简洁回答",
                            valid_from=now_iso(), source_event_ids=[ep.id])
        fid, _ = self.store.semantic.upsert(fact)
        self.store.semantic.expire(fid, note="superseded->详细回答", status="superseded")
        self.assertEqual(self.store.episodic.get(ep.id).status, "superseded")

    def test_supersede_keeps_active_episode_history(self):
        ep = self._episode("我喜欢简洁回答")
        fact = SemanticFact(entity="user", relation="prefers", value="简洁回答",
                            valid_from=now_iso(), source_event_ids=[ep.id])
        fid, _ = self.store.semantic.upsert(fact)
        self.store.semantic.expire(fid, note="superseded->详细回答", status="superseded")
        got = self.store.episodic.get(ep.id)
        self.assertEqual(got.status, "active")   # active 事件流不因偏好更新被抹掉
        self.assertTrue(any("简洁回答" in x for x in got.shadowed_values))

    def test_supersede_keeps_episode_and_marks_shadow_when_other_facts_valid(self):
        ep = self._episode("回答要简洁，但代码评审要关注边界条件")
        base = {"entity": "user", "relation": "prefers", "valid_from": now_iso(),
                "source_event_ids": [ep.id]}
        f1, _ = self.store.semantic.upsert(SemanticFact(value="简洁回答", **base))
        self.store.semantic.upsert(SemanticFact(entity="代码评审", relation="关注",
                                                value="边界条件", valid_from=now_iso(),
                                                source_event_ids=[ep.id]))
        self.store.semantic.expire(f1, note="superseded->详细回答", status="superseded")
        got = self.store.episodic.get(ep.id)
        self.assertEqual(got.status, "active")
        self.assertTrue(any("简洁回答" in x for x in got.shadowed_values))

    def test_no_shadow_no_note(self):
        hit = RetrievalHit(kind="episodic", id=2, text="普通情景", score=0.6, meta={})
        ctx = build_context([hit], max_chars=800)
        self.assertNotIn("已被后续更新取代", ctx)


if __name__ == "__main__":
    unittest.main()
