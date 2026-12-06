"""B1 时序事实集成测试：偏好变更、版本链不变量、pending 裁决（全程离线确定性）。"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.consolidation.conflict_resolver import (
    dedupe_same_key,
    resolve_conflict,
    store_fact_with_conflict_check,
)
from memagent.core import SemanticFact
from memagent.core.vectors import hash_embed
from memagent.retrieval import retrieve
from memagent.storage import SqliteStore


def _fact(value, confidence=0.9, event_ids=(1,), relation="prefers"):
    return SemanticFact(entity="user", relation=relation, value=value,
                        confidence=confidence, source_event_ids=list(event_ids),
                        embedding=hash_embed(f"user {relation} {value}"))


def _check_invariants(test: unittest.TestCase, store: SqliteStore):
    """版本链不变量：无环、同键至多一条 active（both 裁决的共存对除外）、
    superseded 的 valid_to 非空、history 有序。

    both 裁决（误报共存）是唯一许可的同键多 active 例外：互补事实经人工判定
    不互斥，共存对必须能从 memory_conflict 表里找到 resolved='both' 的链接，
    未注册的重复 active 仍是违规。
    """
    rows = [dict(r) for r in store.conn.execute("SELECT * FROM semantic").fetchall()]
    # 1) 同 (entity, relation) 至多一条 active——except 经 both 裁决注册的共存对
    coexist_pairs = {
        frozenset((r["old_id"], r["new_id"]))
        for r in store.conn.execute(
            "SELECT old_id, new_id FROM memory_conflict "
            "WHERE status='resolved' AND resolution='both'").fetchall()
    }
    from collections import Counter
    by_key: dict[tuple, list[int]] = {}
    for r in rows:
        if r["status"] == "active":
            by_key.setdefault((r["entity"], r["relation"]), []).append(r["id"])
    for key, ids in by_key.items():
        if len(ids) <= 1:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                test.assertIn(frozenset((ids[i], ids[j])), coexist_pairs,
                              f"active 重复且非 both 共存对: {key} {ids}")
    # 2) superseded 必有 valid_to 与 superseded_by
    for r in rows:
        if r["status"] == "superseded":
            test.assertTrue(r["valid_to"], f"#{r['id']} superseded 但无 valid_to")
            test.assertTrue(r["superseded_by"], f"#{r['id']} superseded 但无 superseded_by")
    # 3) superseded_by 无环且指向存在的记录
    ids = {r["id"] for r in rows}
    for r in rows:
        seen, cur = set(), r
        while cur and cur["superseded_by"]:
            test.assertNotIn(cur["superseded_by"], seen, "版本链成环")
            seen.add(cur["superseded_by"])
            test.assertIn(cur["superseded_by"], ids, "superseded_by 指向不存在的记录")
            cur = next((x for x in rows if x["id"] == cur["superseded_by"]), None)
    # 4) history 时间有序
    for entity in {r["entity"] for r in rows}:
        history = store.semantic.fetch_history(entity)
        times = [f.valid_from for f in history]
        test.assertEqual(times, sorted(times))


class TestTemporalFacts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        self.patchers = [
            mock.patch.object(llm, "llm_available", return_value=False),
            mock.patch.object(llm, "chat", return_value=None),
            mock.patch.object(llm, "embed",
                              side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self):
        for p in self.patchers:
            p.stop()
        self.store.close()

    def test_explicit_preference_change_supersedes(self):
        """显式偏好 A -> 显式偏好 B：B 生效，A 进版本链且被指向。"""
        out_a = store_fact_with_conflict_check(self.store, _fact("正式风格"), source="explicit")
        out_b = store_fact_with_conflict_check(self.store, _fact("轻松风格"), source="explicit")
        self.assertEqual(out_a["action"], "created")
        self.assertEqual(out_b["action"], "superseded")
        self.assertEqual(out_b["superseded"], [out_a["fact_id"]])

        old = self.store.semantic.get(out_a["fact_id"])
        new = self.store.semantic.get(out_b["fact_id"])
        self.assertEqual(old.status, "superseded")
        self.assertEqual(old.superseded_by, new.id)
        self.assertTrue(old.valid_to)

        # 检索只见新版本
        hits = retrieve(self.store, "用户喜欢什么风格", top_k=5)
        semantic_hits = [h for h in hits if h.kind == "semantic"]
        self.assertEqual([h.id for h in semantic_hits], [new.id])

        # history 呈现两个版本
        history = self.store.semantic.fetch_history("user", "prefers")
        self.assertEqual([f.value for f in history], ["正式风格", "轻松风格"])
        _check_invariants(self, self.store)

    def _assert_conflicting_model_fact_goes_pending(self):
        """低置信模型抽取与旧事实矛盾：不覆盖，新版 pending 且不参与检索。"""
        store_fact_with_conflict_check(self.store, _fact("正式风格"), source="explicit")
        out = store_fact_with_conflict_check(
            self.store, _fact("轻松风格", confidence=0.6), source="model")
        self.assertEqual(out["action"], "pending")
        self.assertEqual(len(out["conflict_ids"]), 1)

        pending_fact = self.store.semantic.get(out["fact_id"])
        self.assertEqual(pending_fact.status, "pending")
        # 检索仍返回旧版（错不如旧）
        hits = retrieve(self.store, "用户喜欢什么风格", top_k=5)
        semantic_hits = [h for h in hits if h.kind == "semantic"]
        self.assertEqual(len(semantic_hits), 1)
        self.assertNotEqual(semantic_hits[0].id, pending_fact.id)
        _check_invariants(self, self.store)
        return out

    def test_low_confidence_model_fact_goes_pending(self):
        self._assert_conflicting_model_fact_goes_pending()

    def test_resolve_accept_new(self):
        out = self._assert_conflicting_model_fact_goes_pending()
        conflict_id = out["conflict_ids"][0]
        row = resolve_conflict(self.store, conflict_id, "accept-new")
        self.assertIsNotNone(row)
        self.assertEqual(self.store.semantic.get(out["fact_id"]).status, "active")
        conflicts = self.store.conflicts.fetch_all(status="pending")
        self.assertEqual(len(conflicts), 0)
        # 裁决后检索切到新版本
        hits = retrieve(self.store, "用户喜欢什么风格", top_k=5)
        semantic_hits = [h.id for h in hits if h.kind == "semantic"]
        self.assertEqual(semantic_hits, [out["fact_id"]])
        _check_invariants(self, self.store)

    def test_resolve_keep_old(self):
        out = self._assert_conflicting_model_fact_goes_pending()
        resolve_conflict(self.store, out["conflict_ids"][0], "keep-old")
        self.assertEqual(self.store.semantic.get(out["fact_id"]).status, "archived")
        # 旧版仍是唯一 active
        actives = self.store.semantic.fetch(status="active")
        self.assertEqual(len(actives), 1)
        _check_invariants(self, self.store)

    def test_resolve_keep_old_restores_archived_old(self):
        """旧版被迁移/整理归档后，keep-old 仍应让「继续使用旧事实」成立。"""
        out = self._assert_conflicting_model_fact_goes_pending()
        conflict_id = out["conflict_ids"][0]
        row = self.store.conflicts.get(conflict_id)
        self.store.semantic.set_status(row["old_id"], "archived")
        resolve_conflict(self.store, conflict_id, "keep-old")
        self.assertEqual(self.store.semantic.get(row["new_id"]).status, "archived")
        self.assertEqual(self.store.semantic.get(row["old_id"]).status, "active")

    def test_same_value_accumulates_evidence(self):
        """同值重复观测：不产生冲突，证据计数与溯源事件累积。"""
        store_fact_with_conflict_check(self.store, _fact("正式风格", event_ids=[1]), source="model")
        out = store_fact_with_conflict_check(
            self.store, _fact("正式风格", confidence=0.95, event_ids=[2]), source="model")
        self.assertEqual(out["action"], "renewed")
        self.assertEqual(out["fact_id"], self.store.semantic.fetch()[0].id)
        fact = self.store.semantic.get(out["fact_id"])
        self.assertEqual(fact.evidence_count, 2)
        self.assertEqual(fact.source_event_ids, [1, 2])
        self.assertEqual(len(self.store.conflicts.fetch_all()), 0)
        _check_invariants(self, self.store)

    def test_consolidation_source_never_auto_supersedes(self):
        """巩固期蒸馏即使高置信也只挂起待裁。"""
        store_fact_with_conflict_check(self.store, _fact("正式风格"), source="explicit")
        out = store_fact_with_conflict_check(
            self.store, _fact("轻松风格", confidence=0.99), source="consolidation")
        self.assertEqual(out["action"], "pending")

    def test_dedupe_same_key_keeps_multi_value_alternatives(self):
        """同事件多值（SET_RELATIONS）全部保留：多值关系不是互斥格子。

        task-7：旧行为按 (entity, relation) 只留最高置信一条，「我喜欢猫和狗」
        同事件抽出的两条事实会丢一条——去重误删多值。多值关系不同取值/不同条件
        天然共存，必须全部保留；真正的重复（同值同条件）才去重。
        """
        kept, skipped = dedupe_same_key([
            _fact("详细完整的回答", confidence=0.85),
            _fact("不用再追求简洁", confidence=0.7),   # 同为 prefers：多值，保留
            SemanticFact(entity="user", relation="dislikes", value="口语化", confidence=0.5,
                         embedding=hash_embed("x")),  # 不同键，保留
            _fact("不用再追求简洁", confidence=0.9),   # 同值重复：只留最高置信
        ])
        self.assertEqual([f.value for f in kept],
                         ["详细完整的回答", "口语化", "不用再追求简洁"])
        self.assertEqual([(f.value, f.confidence) for f in skipped], [("不用再追求简洁", 0.7)])

    def test_dedupe_same_key_single_value_keeps_highest_confidence(self):
        """对照：单值关系同事件不同取值仍只留最高置信一条（防自我取代链）。"""
        kept, skipped = dedupe_same_key([
            _fact("公司在浦东软件园", confidence=0.7, relation="works_at"),
            _fact("公司在张江", confidence=0.9, relation="works_at"),
        ])
        self.assertEqual([f.value for f in kept], ["公司在张江"])
        self.assertEqual([f.value for f in skipped], ["公司在浦东软件园"])


if __name__ == "__main__":
    unittest.main()


class TestBothResolution(unittest.TestCase):
    """both 裁决（误报共存）：互补偏好被粗粒度键误配时的第三种选择。

    场景即真实库案例：收藏什么（内容偏好）vs 怎么存放（工作流偏好）——
    两条同时为真，accept-new 错杀旧版、keep-old 冻死新版，both 才是对的。
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        self.patchers = [
            mock.patch.object(llm, "llm_available", return_value=False),
            mock.patch.object(llm, "chat", return_value=None),
            mock.patch.object(llm, "embed",
                              side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self):
        for p in self.patchers:
            p.stop()
        self.store.close()

    def _make_pending_conflict(self):
        old_out = store_fact_with_conflict_check(
            self.store, _fact("收藏小鱼的表情包"), source="explicit")
        new_out = store_fact_with_conflict_check(
            self.store, _fact("表情包存指定文件夹", confidence=0.6), source="model")
        assert new_out["action"] == "pending"
        return old_out, new_out

    def test_both_activates_new_without_superseding_old(self):
        old_out, new_out = self._make_pending_conflict()
        row = resolve_conflict(self.store, new_out["conflict_ids"][0], "both")
        self.assertIsNotNone(row)
        new_fact = self.store.semantic.get(new_out["fact_id"])
        old_fact = self.store.semantic.get(old_out["fact_id"])
        self.assertEqual(new_fact.status, "active")       # 新版生效
        self.assertEqual(old_fact.status, "active")       # 旧版不被取代
        self.assertEqual(old_fact.superseded_by, 0)       # 版本链零触碰
        self.assertEqual(old_fact.valid_to, "")
        # 冲突已消、审计可溯
        self.assertEqual(
            self.store.conflicts.get(new_out["conflict_ids"][0])["status"], "resolved")
        _check_invariants(self, self.store)               # 共存对是注册过的例外

    def test_both_then_retrieval_surfaces_both_facts(self):
        old_out, new_out = self._make_pending_conflict()
        resolve_conflict(self.store, new_out["conflict_ids"][0], "both")
        hits = retrieve(self.store, "表情包怎么处理", top_k=5, boost_access=False)
        semantic_ids = {h.id for h in hits if h.kind == "semantic"}
        self.assertIn(old_out["fact_id"], semantic_ids)   # 两条都能被召回
        self.assertIn(new_out["fact_id"], semantic_ids)

    def test_both_then_explicit_write_supersedes_both(self):
        """共存不是法外之地：同键再来一条显式声明，两条 active 都正常参与取代。"""
        old_out, new_out = self._make_pending_conflict()
        resolve_conflict(self.store, new_out["conflict_ids"][0], "both")
        out_c = store_fact_with_conflict_check(
            self.store, _fact("现在只用文字回复"), source="explicit")
        self.assertEqual(out_c["action"], "superseded")
        self.assertEqual(sorted(out_c["superseded"]),
                         sorted([old_out["fact_id"], new_out["fact_id"]]))
        _check_invariants(self, self.store)

    def test_unknown_resolution_rejected(self):
        _, new_out = self._make_pending_conflict()
        with self.assertRaises(ValueError):
            resolve_conflict(self.store, new_out["conflict_ids"][0], "maybe")
