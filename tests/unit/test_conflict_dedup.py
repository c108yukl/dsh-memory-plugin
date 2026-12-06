# -*- coding: utf-8 -*-
"""V1.6.2 冲突重复产生修复轮测试：renew 不建冲突 / 相似度预去重 / explicit 不被吞。

对应真实库三类根因：
- A（renew 重复建冲突）：同键 both 裁决后，再次蒸馏同值事实命中 upsert 的 renew
  分支（created=False），旧代码照样对冲突方建 memory_conflict——真实库冲突 #6 在
  #5 裁决 both 后 5 分钟重新出现即此路径。
- B（缺相似度去重）：近义不同措辞（#47"整理和分类表情包" vs #56"整理特定表情包
  到固定位置"）按字符串不等直接挂冲突；修复后嵌入余弦 >= FACT_DEDUP_SIMILARITY
  视为同一事实的措辞变体，续证（renew_variant）旧事实。
- C 由 DISTILL_PROMPT 键约束在提示词层处理（本文件集成测覆盖蒸馏产物路径）。

全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件再自包裹兜底）。
"""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.consolidation import consolidate
from memagent.consolidation.conflict_resolver import (
    resolve_conflict,
    store_fact_with_conflict_check,
)
from memagent.core import SemanticFact
from memagent.core.clock import now_iso
from memagent.core.vectors import cosine, hash_embed
from tests._stubs import offline_mode
from memagent.storage import SqliteStore


def _angle_embed(deg: float, dim: int = settings.EMBED_FALLBACK_DIM) -> list[float]:
    """单位向量（角度制）：可精确控制两两余弦（0°/90° 正交 = 相似度 0）。"""
    r = math.radians(deg)
    return [round(math.cos(r), 12), round(math.sin(r), 12)] + [0.0] * (dim - 2)


class ConflictDedupTest(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 数据辅助 ----------
    def _fact(self, value: str, embedding: list[float], confidence: float = 0.6,
              entity: str = "user", relation: str = "prefers") -> SemanticFact:
        return SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence, valid_from=now_iso(),
                            embedding=embedding, source_event_ids=[])

    def _conflict_count(self, status: str | None = None) -> int:
        return len(self.store.conflicts.fetch_all(status=status))

    def _semantic_rows(self) -> int:
        return self.store.conn.execute("SELECT COUNT(*) FROM semantic").fetchone()[0]

    # ---- 1. renew 不建冲突（根因 A：复现 both 裁决后同值重蒸馏场景）----
    def test_renew_after_both_resolution_creates_no_conflict(self):
        # 事实 A：用户显式声明，active（正交嵌入，确保与 B 相似度为 0 不进变体分支）
        vec_a, vec_b = _angle_embed(0), _angle_embed(90)
        self.assertEqual(cosine(vec_a, vec_b), 0.0)
        r1 = store_fact_with_conflict_check(
            self.store, self._fact("收藏小鱼的表情包", vec_a, confidence=0.9), source="explicit")
        self.assertEqual(r1["action"], "created")
        # 事实 B：低置信 model 来源 -> pending + 一条待裁冲突（旧行为正常成立）
        r2 = store_fact_with_conflict_check(
            self.store, self._fact("将特定表情包存于指定文件夹", vec_b, confidence=0.6), source="model")
        self.assertEqual(r2["action"], "pending")
        self.assertEqual(len(r2["conflict_ids"]), 1)
        conflict_id = r2["conflict_ids"][0]
        # 用户裁决 both：B 转 active，与 A 共存
        self.assertIsNotNone(resolve_conflict(self.store, conflict_id, "both"))
        self.assertEqual(self._conflict_count("pending"), 0)
        rows_before = self._conflict_count()

        # 场景重放：巩固蒸馏再次产出与 B 完全同值的事实 -> upsert 走 renew 分支
        r3 = store_fact_with_conflict_check(
            self.store, self._fact("将特定表情包存于指定文件夹", vec_b, confidence=0.6), source="model")
        self.assertIn(r3["action"], ("renewed", "renewed_variant"))
        self.assertEqual(r3["conflict_ids"], [], "续证不是新事实，不得对冲突方建 memory_conflict")
        self.assertEqual(self._conflict_count(), rows_before, "冲突行数不得增长（根因 A）")
        self.assertEqual(self._conflict_count("pending"), 0)
        self.assertEqual(self.store.semantic.get(r3["fact_id"]).evidence_count, 2)

    # ---- 2. 相似度去重：同义措辞变体续证旧事实（根因 B）----
    def test_near_synonym_variant_renews_old_fact(self):
        vec = _angle_embed(10)
        old = self._fact("整理和分类表情包", vec, confidence=0.8, relation="习惯")
        fid_old, _ = self.store.semantic.upsert(old)
        rows_before = self._semantic_rows()
        self.assertEqual(self._conflict_count(), 0)

        # 新事实：value 措辞不同但嵌入与旧事实相同（余弦 1.0 >= 0.75）-> 续证而非挂冲突
        new = self._fact("整理特定表情包到固定位置", vec, confidence=0.7, relation="习惯")
        r = store_fact_with_conflict_check(self.store, new, source="model")
        self.assertEqual(r["action"], "renewed_variant")
        self.assertEqual(r["fact_id"], fid_old, "变体续证旧事实，返回旧 id")
        self.assertEqual(r["conflict_ids"], [])
        self.assertEqual(self._conflict_count(), 0, "近义变体不得产生冲突行")
        self.assertEqual(self._semantic_rows(), rows_before, "不得新建语义行")
        renewed = self.store.semantic.get(fid_old)
        self.assertEqual(renewed.evidence_count, 2)
        self.assertEqual(renewed.value, "整理和分类表情包", "旧表达继续代表该事实")
        self.assertGreaterEqual(renewed.confidence, 0.8)  # confidence 取 max
        # 审计可溯源：action=renew_variant 且 detail 含相似度
        audit = self.store.conn.execute(
            "SELECT detail FROM meta WHERE memory_type='semantic' AND memory_id=? "
            "AND action='renew_variant' ORDER BY id DESC LIMIT 1", (fid_old,)).fetchone()
        self.assertIsNotNone(audit)
        self.assertIn("sim=1.000", audit["detail"])

    # ---- 3. 低相似仍正常 pending（原有行为不回归）----
    def test_low_similarity_still_goes_pending(self):
        # 离线哈希嵌入的噪声底实测：无关对不同内容余弦 << 0.3（角度向量则精确为 0）
        self.assertLess(cosine(hash_embed("收藏小鱼的表情包", 64),
                               hash_embed("将特定表情包存于指定文件夹", 64)), 0.3)
        vec_a, vec_b = _angle_embed(0), _angle_embed(90)
        self.assertLess(cosine(vec_a, vec_b), settings.FACT_DEDUP_SIMILARITY)
        store_fact_with_conflict_check(
            self.store, self._fact("回答用中文", vec_a, confidence=0.9), source="explicit")

        r = store_fact_with_conflict_check(
            self.store, self._fact("英文回复", vec_b, confidence=0.6), source="model")
        self.assertEqual(r["action"], "pending", "不相似的取值仍走挂起待裁决")
        self.assertEqual(len(r["conflict_ids"]), 1)
        self.assertEqual(self._conflict_count("pending"), 1)
        self.assertEqual(self.store.semantic.get(r["fact_id"]).status, "pending")

    # ---- 4. explicit 不被相似度吞掉：仍走取代语义 ----
    def test_explicit_supersedes_despite_identical_embedding(self):
        vec = _angle_embed(20)
        r_old = store_fact_with_conflict_check(
            self.store, self._fact("请记住：回答保持简洁", vec, confidence=0.7), source="model")
        self.assertEqual(r_old["action"], "created")

        # 用户显式声明新取值：嵌入与旧事实相同（1.0 >= 0.75）也必须取代，不能续证吞掉
        r = store_fact_with_conflict_check(
            self.store, self._fact("请记住：回答要详细完整", vec, confidence=0.9), source="explicit")
        self.assertEqual(r["action"], "superseded", "explicit 原话按取代语义处理")
        self.assertEqual(r["conflict_ids"], [])
        old = self.store.semantic.get(r_old["fact_id"])
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.superseded_by, r["fact_id"])
        self.assertEqual(self.store.semantic.get(r["fact_id"]).status, "active")
        self.assertEqual(self._conflict_count(), 0)

    # ---- 5. 跨夜重复蒸馏集成测：两次 consolidate 冲突不增长、证据递增 ----
    def test_double_consolidate_no_conflict_growth(self):
        # 两条同嵌入情景成簇（NREM 蒸馏原料）；旧 active 事实与新蒸馏产物近义不同措辞
        from memagent.core import EpisodicMemory
        for i in range(2):
            ep = EpisodicMemory(summary=f"表情包整理经历{i}", importance=0.6,
                                created_at=now_iso(), strength=0.5, status="active",
                                embedding=_angle_embed(5))
            self.store.episodic.add(ep)
        vec_old = _angle_embed(0)
        fact_old = self._fact("收藏小鱼的表情包", vec_old, confidence=0.9)
        fid_old, _ = self.store.semantic.upsert(fact_old)
        # 蒸馏产出：relation 多样化的两条事实——近义变体（同 user/prefers 键）+ 独立键经验
        # （value 均取 ≥DISTILL_MIN_VALUE_CHARS 的正常长度，B5-b 守门之上只锁冲突语义）
        fixed = ('[{"entity": "user", "relation": "prefers", "value": "收藏小鱼主题表情包", "confidence": 0.7},'
                 ' {"entity": "ffmpeg", "relation": "lesson",'
                 ' "value": "内容一致性校验时需先归一化行尾", "confidence": 0.8}]')

        def fake_maint(prompt, *a, **k):
            return fixed if "抽取" in prompt else ""  # 蒸馏给固定 JSON，摘要/REM 一律空

        def fake_embed(text, *a, **k):
            if "收藏小鱼主题表情包" in text:  # 蒸馏近义变体的嵌入与旧事实同向量（余弦 1.0）
                return vec_old
            return hash_embed(text, settings.EMBED_FALLBACK_DIM)

        def _run() -> dict:
            with mock.patch.object(llm, "maintenance_available", return_value=True), \
                 mock.patch.object(llm, "maintenance_chat", side_effect=fake_maint), \
                 mock.patch.object(llm, "embed_many",
                                   side_effect=lambda texts: [fake_embed(t) for t in texts]):
                return consolidate(self.store)

        report1 = _run()
        self.assertEqual(report1["distilled_facts"], 2)
        self.assertEqual(self._conflict_count(), 0,
                         "近义变体续证旧事实，第一夜即不得挂冲突（旧代码此处产生 pending 冲突）")
        self.assertEqual(self.store.semantic.get(fid_old).evidence_count, 2)
        rows_after_night1 = self._semantic_rows()
        self.assertEqual(rows_after_night1, 2)  # 旧事实 + ffmpeg 经验，无新增行

        report2 = _run()  # 第二夜：蒸馏产物完全相同
        self.assertEqual(report2["distilled_facts"], 2)
        self.assertEqual(self._conflict_count(), 0, "第二夜冲突行数不得增长（根因 A/B 集成验证）")
        self.assertEqual(self._conflict_count("pending"), 0)
        self.assertEqual(self._semantic_rows(), rows_after_night1, "同值/变体重蒸馏不建新行")
        self.assertEqual(self.store.semantic.get(fid_old).evidence_count, 3,
                         "变体续证：证据随每夜蒸馏递增")
        lesson = [f for f in self.store.semantic.fetch()
                  if (f.entity, f.relation) == ("ffmpeg", "lesson")]
        self.assertEqual(len(lesson), 1)
        self.assertEqual(lesson[0].evidence_count, 2, "同值重蒸馏走 renew：证据+1")


if __name__ == "__main__":
    unittest.main()
