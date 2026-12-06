"""迁移回归快照测试（Phase A）。

在强制禁用 LLM（哈希嵌入 + 规则打分）的确定性条件下，
走完整管线：门控 -> 编码 -> 冲突消解 -> 检索 -> 再巩固 -> 遗忘，
与 V0.1 平铺结构迁移前记录的黄金值比对，保证重构行为不变。

黄金值捕获于 V0.2 结构重组时；分数带新近度项，允许千分位级误差。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.core.vectors import hash_embed

GATE_IMPORTANCE = 0.7           # "以后请记住：回答保持正式、结构化" 的规则打分
EPISODIC_STRENGTH = 0.62        # B3 强度模型：0.35*0.7 + 0.25*0.7 + 0.2(新近满格)
# 检索排序快照（V0.8/E4 起含联想激活 boost：semantic 直接命中所挂实体 user 被激活，
# +0.05×min(1, 激活值)≈0.0203 使其反超 episodic——机制有意行为，非回归）。
# P1-1 第二段有意更新：semantic 使用 0.725×vec + 0.125×confidence + 证据项，
# 相关性由向量主导，episodic 相关度更高时保持在前列。
# 0.4262 里 0.36 是 conf 白送份额（conf=0.9），正是本任务要去掉的偏置；排序翻转
# 是权重纠偏的直接结果，非机制回归（episodic 相关度更高本就该在前）。
HITS = [("episodic", 1, 0.416), ("semantic", 1, 0.1967)]
REINFORCED_STRENGTH = 0.6893    # 检索后重算：频率项 log(2)/2 加入
FORGET_REPORT = {"archived": 0, "deleted": 0, "episodic_active": 1, "summarized": 0}


class TestMigrationRegression(unittest.TestCase):
    def test_full_pipeline_snapshot(self):
        with mock.patch.object(llm, "llm_available", return_value=False), \
             mock.patch.object(llm, "chat", return_value=None), \
             mock.patch.object(llm, "embed",
                               side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)):
            from memagent.attention import attention_gate
            from memagent.consolidation.conflict_resolver import store_fact_with_conflict_check
            from memagent.core import Event, SemanticFact
            from memagent.core.clock import now_iso
            from memagent.encoding import encode_episodic
            from memagent.forgetting import run_forgetting
            from memagent.retrieval import retrieve
            from memagent.storage import SqliteStore

            tmp = tempfile.mkdtemp()
            store = SqliteStore(os.path.join(tmp, "reg.db"))
            try:
                ev = attention_gate(Event(content="以后请记住：回答保持正式、结构化"), use_llm=True)
                self.assertEqual(ev.importance, GATE_IMPORTANCE)

                mem = encode_episodic(ev)
                mem_id = store.episodic.add(mem)
                self.assertEqual(mem.strength, EPISODIC_STRENGTH)

                newf = SemanticFact(entity="user", relation="prefers", value="回答保持正式、结构化",
                                    confidence=0.9, valid_from=now_iso(),
                                    embedding=hash_embed("user prefers 正式"))
                outcome = store_fact_with_conflict_check(store, newf)
                self.assertEqual(outcome["action"], "created")
                active = store.semantic.fetch()
                self.assertEqual([(f.id, f.value, f.status) for f in active],
                                 [(1, "回答保持正式、结构化", "active")])

                hits = retrieve(store, "回答风格偏好是什么", top_k=5)
                # 行为等价断言：排序不变、状态正常、分数在千分位内吻合
                self.assertEqual([(h.kind, h.id) for h in hits],
                                 [(k, i) for k, i, _ in HITS])
                for h, (k, i, s) in zip(hits, HITS):
                    self.assertAlmostEqual(h.score, s, places=3)

                self.assertEqual(store.episodic.get(mem_id).access_count, 1)
                self.assertAlmostEqual(store.episodic.get(mem_id).strength,
                                       REINFORCED_STRENGTH, places=3)

                self.assertEqual(run_forgetting(store), FORGET_REPORT)
                # 遗忘后状态不变（高强度记忆不被误伤）
                self.assertEqual(store.episodic.get(mem_id).status, "active")
                self.assertEqual(store.semantic.get(outcome["fact_id"]).status, "active")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
