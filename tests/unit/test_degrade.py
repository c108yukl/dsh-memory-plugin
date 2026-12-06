"""B4 摘要降级测试：溯源完整、失败回退、落单硬删、importance 取 max。"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.core import EpisodicMemory
from memagent.core.vectors import hash_embed
from memagent.forgetting import run_forgetting
from memagent.storage import SqliteStore


def _old_mem(summary, importance=0.05, days_ago_created="2020-01-01T00:00:00+00:00"):
    # 低重要度 + 长期未访问 -> 强度低于硬删阈值，成为降级/删除候选
    return EpisodicMemory(summary=summary, importance=importance,
                          created_at=days_ago_created, strength=0.01,
                          embedding=hash_embed(summary, settings.EMBED_FALLBACK_DIM))


class TestDegrade(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.store.close()

    def _seed_archived(self, *mems):
        for m in mems:
            m.status = "archived"
            self.store.episodic.add(m)

    def test_cluster_summarized_with_traceability(self):
        """相似簇被摘要降级：原始记忆保留为 summarized，双向可溯，importance 取 max。"""
        self._seed_archived(
            _old_mem("用户喜欢简洁的回答", importance=0.05),
            _old_mem("用户喜欢简洁的回答风格", importance=0.08),  # 与上一条余弦≈0.8，必成簇
        )
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", return_value="用户多次表达简洁偏好"), \
             mock.patch.object(llm, "embed",
                               side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)):
            report = run_forgetting(self.store)

        self.assertEqual(report["summarized"], 2)
        self.assertEqual(report["deleted"], 0)
        summaries = [m for m in self.store.episodic.fetch(status="active") if m.is_summary]
        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        # 溯源与时间范围
        self.assertEqual(summary.source_ids, [1, 2])
        self.assertIn("[摘要]", summary.summary)
        self.assertIn("2020-01-01", summary.summary)
        self.assertEqual(summary.importance, 0.08)  # max 不取均值
        # 原始记忆保留且指向摘要
        for mid in (1, 2):
            m = self.store.episodic.get(mid)
            self.assertEqual(m.status, "summarized")
            self.assertEqual(m.summarized_by, summary.id)

    def test_llm_unavailable_falls_back_to_delete(self):
        """离线模式维持旧行为：直接硬删。"""
        self._seed_archived(_old_mem("很久以前的一条琐碎记录"))
        with mock.patch.object(llm, "llm_available", return_value=False):
            report = run_forgetting(self.store)
        self.assertEqual(report["deleted"], 1)
        self.assertEqual(self.store.episodic.get(1).status, "deleted")

    def test_summary_failure_keeps_archived(self):
        """LLM 摘要失败：绝不写半成品，保持 archived 原状。"""
        self._seed_archived(
            _old_mem("用户喜欢简洁的回答"),
            _old_mem("用户喜欢简洁的回答风格"),
        )
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", return_value=None):
            report = run_forgetting(self.store)
        self.assertEqual(report["summarized"], 0)
        self.assertEqual(report["deleted"], 0)
        for mid in (1, 2):
            self.assertEqual(self.store.episodic.get(mid).status, "archived")

    def test_singleton_hard_deleted_online(self):
        """在线模式下落单的候选（无相似簇）硬删。"""
        self._seed_archived(_old_mem("孤立的一条旧记录", importance=0.05))
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", return_value="x"):
            report = run_forgetting(self.store)
        self.assertEqual(report["deleted"], 1)
        self.assertEqual(report["summarized"], 0)

    def test_no_partial_summary_on_exception(self):
        """摘要过程中 LLM 异常：簇保持原状，无半成品摘要记忆。"""
        self._seed_archived(
            _old_mem("用户喜欢简洁的回答"),
            _old_mem("用户喜欢简洁的回答风格"),
        )
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", side_effect=RuntimeError("网络断")):
            report = run_forgetting(self.store)
        self.assertEqual(report["summarized"], 0)
        actives = self.store.episodic.fetch(status="active")
        self.assertFalse(any(m.is_summary for m in actives))


if __name__ == "__main__":
    unittest.main()
