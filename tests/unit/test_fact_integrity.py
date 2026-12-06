# -*- coding: utf-8 -*-
"""task-7 事实写入一致性回归：幂等证据 / 实体隔离 / 原子版本切换 / 验证时间 / 单值多值与条件。

每个用例都用临时 SQLite 库走**真实写入入口**（store_fact_with_conflict_check /
resolve_conflict / semantic.upsert），不碰生产库、不联网、不依赖 LLM：

1. 同源重放：同一 source_event_id 的重放不增加 evidence_count，只有新增
   source_event_id 才算一次独立观测（联想激活 base 读 evidence，放大一次会被反复放大）；
   无来源信息（空 source_event_ids）的存量路径保持旧口径 +1——这是刻意的兼容边界。
2. 跨实体误吸收：_find_absorb_keeper 默认只吸收同 entity 的既有事实；不同 entity
   仅凭向量相同绝不合并，只有 entity_alias 显式登记同义才允许跨实体吸收。
3. 更新原子性：新版写入 / 旧版失效 / 冲突登记 / 审计 在同一事务；注入异常必须
   整体回滚，库里永远只有一个 active。
4. 验证时间：last_verified_at 与 valid_from 分离——生效时间不是验证时间；旧库存量
   行按「未知」处理，绝不拿 valid_from 回填冒充。
5. 单值/多值/条件：同事件去重不误删多值（SET_RELATIONS 关系不同取值全部保留），
   单值关系仍只留最高置信；不同 validity_context 的条件分支不被粗暴覆盖/吸收。
"""
from __future__ import annotations

import math
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import mock

from memagent import settings
from memagent.consolidation.conflict_resolver import (
    _find_absorb_keeper,
    dedupe_same_key,
    resolve_conflict,
    store_fact_with_conflict_check,
)
from memagent.core import ProceduralSkill, SemanticFact
from memagent.core import clock
from memagent.core.clock import iso_to_ts, now_ts
from memagent.pipeline import ingest_event
from memagent.storage import SqliteStore
from tests._stubs import offline_mode


def _angle_embed(deg: float, dim: int | None = None) -> list[float]:
    """单位向量（角度制）：可精确控制两两余弦（0° 相同、90° 正交）。"""
    dim = dim or settings.EMBED_FALLBACK_DIM
    r = math.radians(deg)
    return [round(math.cos(r), 12), round(math.sin(r), 12)] + [0.0] * (dim - 2)


def _fact(value: str, *, entity: str = "user", relation: str = "prefers",
          confidence: float = 0.9, source_event_ids: list[int] | None = None,
          embedding: list[float] | None = None, valid_from: str = "",
          validity_context: str = "", status: str = "active") -> SemanticFact:
    return SemanticFact(
        entity=entity, relation=relation, value=value, confidence=confidence,
        valid_from=valid_from, embedding=embedding or [],
        source_event_ids=list(source_event_ids or []),
        validity_context=validity_context, status=status)


class _StoreCase(unittest.TestCase):
    """临时库基类：每个用例一个独立库，离线确定性，退出清时钟偏移。"""

    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 断言辅助 ----------
    def _rows(self, where: str = "", args: tuple = ()) -> list[dict]:
        sql = "SELECT * FROM semantic" + ((" WHERE " + where) if where else "")
        return [dict(r) for r in self.store.conn.execute(sql, args)]

    def _active(self) -> list[dict]:
        return self._rows("status='active'")

    def _audit(self, action: str | None = None) -> int:
        if action is None:
            sql, args = "SELECT COUNT(*) FROM meta", ()
        else:
            sql, args = "SELECT COUNT(*) FROM meta WHERE action=?", (action,)
        return int(self.store.conn.execute(sql, args).fetchone()[0])

    def _write(self, fact: SemanticFact, source: str = "model") -> dict:
        return store_fact_with_conflict_check(self.store, fact, source=source)


class TestIngestTransaction(_StoreCase):
    def test_failed_skill_write_rolls_back_event_fact_fts_and_audit(self):
        old = self._write(_fact("sqlite", entity="project", relation="storage"))["fact_id"]
        audit_count = self._audit()
        commits = self.store.conn.execute("SELECT COUNT(*) FROM vcs_commit").fetchone()[0]
        semantic_before = self.store.semantic.search_fts("postgresql")

        def prepare_skills(_event):
            self.assertFalse(self.store.conn.in_transaction)
            return [ProceduralSkill(name="migrate")]

        def fail_skill_write(_skill):
            self.assertEqual(self.store.episodic.count(), 1)
            self.assertEqual(self.store.semantic.get(old).status, "superseded")
            self.assertNotEqual(self.store.semantic.search_fts("postgresql"), semantic_before)
            raise RuntimeError("write failed")

        with mock.patch("memagent.pipeline.extract_semantic_facts", return_value=[
                _fact("postgresql", entity="project", relation="storage")]), \
             mock.patch("memagent.pipeline.extract_skills", side_effect=prepare_skills), \
             mock.patch.object(self.store.procedural, "add", side_effect=fail_skill_write):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                ingest_event(self.store, "本次迁移将存储换为 PostgreSQL",
                             type="env_statement", use_llm=False)

        self.assertEqual(self.store.episodic.count(), 0)
        self.assertEqual(self.store.episodic.search_fts("PostgreSQL"), [])
        self.assertEqual([row["id"] for row in self._active()], [old])
        self.assertEqual(self.store.semantic.search_fts("postgresql"), semantic_before)
        self.assertEqual(self._audit(), audit_count)
        self.assertEqual(self.store.conn.execute("SELECT COUNT(*) FROM vcs_commit").fetchone()[0], commits)
        self.assertFalse(self.store.conn.in_transaction)

    def test_alias_normalization_deduplicates_before_writing_versions(self):
        self.store.aliases.add("workspace", "project")
        facts = [_fact("sqlite", entity="project", relation="storage", confidence=0.9),
                 _fact("redis", entity="workspace", relation="storage", confidence=0.6)]
        with mock.patch("memagent.pipeline.extract_semantic_facts", return_value=facts):
            outcome = ingest_event(self.store, "记住项目的数据库配置",
                                   type="env_statement", use_llm=False)

        self.assertEqual([(row["value"], row["status"]) for row in self._rows()], [("sqlite", "active")])
        self.assertEqual(outcome["skipped_facts"], [{"value": "redis", "confidence": 0.6}])

    def test_concurrent_resolution_only_applies_first_decision(self):
        old = self._write(_fact("sqlite", relation="storage"))["fact_id"]
        pending = self._write(_fact("postgresql", relation="storage", confidence=0.4))
        conflict_id, = pending["conflict_ids"]
        started = Event()
        with SqliteStore(self.store.db_path) as contender, ThreadPoolExecutor(max_workers=1) as workers:
            transaction = contender.transaction

            def start_transaction():
                started.set()
                return transaction()

            with mock.patch.object(contender, "transaction", side_effect=start_transaction):
                with self.store.transaction():
                    self.assertIsNotNone(resolve_conflict(self.store, conflict_id, "accept-new"))
                    later = workers.submit(resolve_conflict, contender, conflict_id, "keep-old")
                    self.assertTrue(started.wait(5))
                self.assertIsNone(later.result(timeout=5))

        self.assertEqual(self.store.conflicts.get(conflict_id)["resolution"], "accept-new")
        self.assertEqual(self.store.semantic.get(old).status, "superseded")
        self.assertEqual(self.store.semantic.get(pending["fact_id"]).status, "active")


# ===========================================================================
# 1. 同源重放：evidence 只统计独立观测
# ===========================================================================
class TestEvidenceIdempotency(_StoreCase):
    def test_replay_same_source_event_does_not_increment_evidence(self):
        """同一 source_event_id 重放：action=renewed 但证据/验证时间都不动。"""
        first = self._write(_fact("回答保持简洁", source_event_ids=[101],
                                  embedding=_angle_embed(0)))
        self.assertEqual(first["action"], "created")
        before = self.store.semantic.get(first["fact_id"])
        self.assertEqual(before.evidence_count, 1)
        self.assertTrue(before.last_verified_at)

        replay = self._write(_fact("回答保持简洁", source_event_ids=[101],
                                   embedding=_angle_embed(0)))
        self.assertEqual(replay["action"], "renewed", "同值重复写入仍走续证分支")
        after = self.store.semantic.get(first["fact_id"])
        self.assertEqual(after.evidence_count, 1, "同一来源事件重放不得把证据 ×2")
        self.assertEqual(after.source_event_ids, [101])
        self.assertEqual(after.last_verified_at, before.last_verified_at,
                         "重放不是新的验证，不得刷新验证时间")
        self.assertEqual(self._audit("renew_replay"), 1, "重放必须留可审计的痕")
        self.assertEqual(self._audit("renew"), 0)

    def test_new_source_event_is_independent_evidence(self):
        """新增 source_event_id = 一次独立观测：证据 +1、来源并集、验证时间刷新。"""
        first = self._write(_fact("回答保持简洁", source_event_ids=[101],
                                  embedding=_angle_embed(0)))
        before = self.store.semantic.get(first["fact_id"])
        clock.set_offset(days=1)  # 时间旅行保证 last_verified_at 严格变大（秒级精度）
        try:
            second = self._write(_fact("回答保持简洁", confidence=0.95,
                                       source_event_ids=[102],
                                       embedding=_angle_embed(0)))
        finally:
            clock.clear_offset()
        self.assertEqual(second["action"], "renewed")
        after = self.store.semantic.get(first["fact_id"])
        self.assertEqual(after.evidence_count, 2, "新增来源才算第二次独立证据")
        self.assertEqual(after.source_event_ids, [101, 102], "来源取并集")
        self.assertGreater(after.last_verified_at, before.last_verified_at,
                           "新观测刷新最后验证时间")
        self.assertEqual(after.valid_from, before.valid_from,
                         "续证不得改动 valid_from（生效时间不是验证时间）")
        self.assertEqual(self._audit("renew"), 1)

    def test_renew_variant_same_event_replay_does_not_increment_evidence(self):
        """近义变体续证同样按来源事件幂等：同事件换措辞不是第二次观测。"""
        old = self._write(_fact("整理和分类表情包", relation="习惯", confidence=0.8,
                                source_event_ids=[201],
                                embedding=_angle_embed(10)))
        self.assertEqual(old["action"], "created")
        # 低置信 model（< 自动取代阈值且不触发 pending 之前的取代），同向量 -> 变体续证
        replay = self._write(_fact("整理特定表情包到固定位置", relation="习惯",
                                   confidence=0.6, source_event_ids=[201],
                                   embedding=_angle_embed(10)))
        self.assertEqual(replay["action"], "renewed_variant")
        self.assertEqual(self.store.semantic.get(old["fact_id"]).evidence_count, 1,
                         "同一来源事件的措辞变体不增加独立证据")
        fresh = self._write(_fact("整理特定表情包到固定位置", relation="习惯",
                                  confidence=0.6, source_event_ids=[202],
                                  embedding=_angle_embed(10)))
        self.assertEqual(fresh["action"], "renewed_variant")
        self.assertEqual(self.store.semantic.get(old["fact_id"]).evidence_count, 2,
                         "新来源事件的变体才是新证据")

    def test_absorb_same_event_replay_does_not_increment_evidence(self):
        """跨键吸收同样幂等：重放不涨证据，新事件才涨，且来源并入 keeper。"""
        keeper = self._write(_fact("用 MySQL 8", entity="项目甲", relation="技术栈",
                                   source_event_ids=[301],
                                   embedding=_angle_embed(20)))
        self.assertEqual(keeper["action"], "created")
        incoming = _fact("数据库用 MySQL 8", entity="项目甲", relation="部署",
                         source_event_ids=[301], embedding=_angle_embed(20))
        first = self._write(incoming)
        self.assertEqual(first["action"], "dedupe_absorbed")
        row = self.store.semantic.get(keeper["fact_id"])
        self.assertEqual(row.evidence_count, 1, "同源重放吸收不算独立证据")
        self.assertEqual(row.source_event_ids, [301])
        second = self._write(_fact("数据库用 MySQL 8", entity="项目甲", relation="部署",
                                   source_event_ids=[302],
                                   embedding=_angle_embed(20)))
        self.assertEqual(second["action"], "dedupe_absorbed")
        row = self.store.semantic.get(keeper["fact_id"])
        self.assertEqual(row.evidence_count, 2)
        self.assertEqual(row.source_event_ids, [301, 302],
                         "吸收必须把来值来源并入 keeper（此前只加数字，来源链断裂）")

    def test_unknown_provenance_keeps_legacy_increment(self):
        """兼容边界：无来源信息（空 source_event_ids）无法证明是重放，沿用旧 +1。

        真实写入入口（pipeline）恒带 [episodic_id]，不受此边界影响；存量/蒸馏路径
        与全部既有契约测试依赖旧口径，任务要求「保持向后兼容」。
        """
        first = self._write(_fact("喜欢安静的环境"))
        second = self._write(_fact("喜欢安静的环境"))
        self.assertEqual(second["action"], "renewed")
        self.assertEqual(self.store.semantic.get(first["fact_id"]).evidence_count, 2,
                         "空来源 = 未知，无法区分重放，不静默改变存量语义")


# ===========================================================================
# 2. 跨实体误吸收：默认同 entity，显式 alias 才允许
# ===========================================================================
class TestEntityIsolation(_StoreCase):
    def test_identical_vectors_of_different_entities_are_not_merged(self):
        """相同向量的项目 A/B 是两条事实：不得仅凭向量合并。"""
        vec = _angle_embed(0)
        a = self._write(_fact("用 MySQL 8", entity="项目甲", relation="技术栈",
                              source_event_ids=[1], embedding=vec))
        b = self._write(_fact("用 MySQL 8", entity="项目乙", relation="技术栈",
                              source_event_ids=[2], embedding=vec))
        self.assertEqual(a["action"], "created")
        self.assertEqual(b["action"], "created", "默认不得跨 entity 吸收")
        self.assertNotEqual(a["fact_id"], b["fact_id"])
        active = self._active()
        self.assertEqual(len(active), 2, "两个项目的同一技术选型各自独立 active")
        self.assertEqual({r["entity"] for r in active}, {"项目甲", "项目乙"})
        self.assertEqual(self._audit("dedupe_absorb"), 0)

    def test_find_absorb_keeper_respects_entity_and_alias(self):
        """_find_absorb_keeper：无别名返回 None，显式别名后才返回另一实体的 keeper。"""
        vec = _angle_embed(0)
        a = self._write(_fact("用 MySQL 8", entity="项目甲", relation="技术栈",
                              source_event_ids=[1], embedding=vec))
        incoming = _fact("部署脚本在 infra 目录", entity="项目乙", relation="部署",
                         source_event_ids=[2], embedding=vec)
        self.assertIsNone(_find_absorb_keeper(self.store, incoming),
                          "无别名时不得跨实体给出 keeper")
        self.store.aliases.add("项目乙", "项目甲")
        keeper = _find_absorb_keeper(self.store, incoming)
        self.assertIsNotNone(keeper, "显式 alias 登记后才允许跨实体")
        self.assertEqual(keeper.id, a["fact_id"])

    def test_explicit_alias_allows_cross_entity_absorb_with_provenance(self):
        """显式 alias = 用户声明同义：吸收成立，证据与来源并入 canonical 实体。"""
        vec = _angle_embed(30)
        a = self._write(_fact("用 MySQL 8", entity="项目甲", relation="技术栈",
                              source_event_ids=[1], embedding=vec))
        self.store.aliases.add("项目乙", "项目甲")
        out = self._write(_fact("部署脚本在 infra 目录", entity="项目乙", relation="部署",
                                source_event_ids=[3], embedding=vec))
        self.assertEqual(out["action"], "dedupe_absorbed")
        self.assertEqual(out["fact_id"], a["fact_id"])
        keeper = self.store.semantic.get(a["fact_id"])
        self.assertEqual(keeper.evidence_count, 2)
        self.assertEqual(keeper.source_event_ids, [1, 3])
        self.assertEqual(len(self._rows()), 1, "显式同义实体不产生平行行")

    def test_same_entity_different_relation_still_absorbed(self):
        """B1 跨键吸收的原有价值保留：同 entity、不同 relation 的近重复仍吸收。"""
        vec = _angle_embed(45)
        first = self._write(_fact("跑 python 前先设 PYTHONIOENCODING", entity="python",
                                  relation="lesson", source_event_ids=[1], embedding=vec))
        second = self._write(_fact("运行 python 前先设 PYTHONIOENCODING", entity="python",
                                   relation="practice", source_event_ids=[2], embedding=vec))
        self.assertEqual(second["action"], "dedupe_absorbed")
        self.assertEqual(len(self._rows()), 1)
        self.assertEqual(self.store.semantic.get(first["fact_id"]).evidence_count, 2)


# ===========================================================================
# 3. 更新原子性：写入 / 失效 / 冲突 / 审计同事务，异常整体回滚
# ===========================================================================
class TestAtomicVersionSwitch(_StoreCase):
    def _seed_old(self) -> dict:
        out = self._write(_fact("正式风格", relation="回答风格", source_event_ids=[1],
                                embedding=_angle_embed(0)), source="explicit")
        self.assertEqual(out["action"], "created")
        return out

    def test_failure_between_new_write_and_old_expire_rolls_back(self):
        """复现：写入新版后中断 -> 旧版还 active -> 两个 active。现在必须整体回滚。"""
        old = self._seed_old()
        with mock.patch.object(type(self.store.semantic), "expire",
                               side_effect=RuntimeError("模拟中断")):
            with self.assertRaises(RuntimeError):
                self._write(_fact("轻松风格", relation="回答风格",
                                  source_event_ids=[2], embedding=_angle_embed(90)),
                            source="explicit")

        rows = self._rows()
        self.assertEqual(len(rows), 1, "新版行必须被回滚，不得留下半截写入")
        self.assertEqual(rows[0]["id"], old["fact_id"])
        self.assertEqual(rows[0]["status"], "active", "旧版仍在生效（事务前状态）")
        self.assertEqual(len(self._active()), 1, "任一时刻只有一个 active")
        self.assertEqual(self.store.conflicts.count(), 0, "冲突登记也在事务内")
        self.assertEqual(self._audit(), 1, "只保留事务前的 create 审计，无半截审计")
        self.assertEqual(self.store.semantic.search_fts("轻松"), [], "FTS 同步随事务回滚")

        # 故障排除后重放：原子完成取代，仍只有一个 active
        out = self._write(_fact("轻松风格", relation="回答风格",
                                source_event_ids=[2], embedding=_angle_embed(90)),
                          source="explicit")
        self.assertEqual(out["action"], "superseded")
        self.assertEqual(sorted(out["superseded"]), [old["fact_id"]])
        rows = self._rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(self._active()), 1)
        old_row = next(r for r in rows if r["id"] == old["fact_id"])
        new_row = next(r for r in rows if r["id"] == out["fact_id"])
        self.assertEqual(old_row["status"], "superseded")
        self.assertTrue(old_row["valid_to"])
        self.assertEqual(old_row["superseded_by"], out["fact_id"])
        self.assertEqual(new_row["status"], "active")

    def test_failure_creating_conflict_row_rolls_back_pending_fact(self):
        """冲突登记失败：待裁事实、冲突行、审计必须一起回滚。"""
        old = self._seed_old()
        with mock.patch.object(self.store.conflicts, "create",
                               side_effect=RuntimeError("冲突表写入失败")):
            with self.assertRaises(RuntimeError):
                self._write(_fact("轻松风格", relation="回答风格", confidence=0.6,
                                  source_event_ids=[2], embedding=_angle_embed(90)))
        self.assertEqual([r["id"] for r in self._rows()], [old["fact_id"]],
                         "pending 新版行必须回滚")
        self.assertEqual(self.store.conflicts.count(), 0)
        self.assertEqual(len(self._active()), 1)
        self.assertEqual(self._audit(), 1)

    def test_failure_writing_audit_rolls_back_data(self):
        """审计写入失败：不得留下「无审计的事实」（审计是写入的一部分，不是旁路）。"""
        with mock.patch.object(self.store.semantic, "audit",
                               side_effect=RuntimeError("审计写入失败")):
            with self.assertRaises(RuntimeError):
                self._write(_fact("不接受口头需求变更", relation="要求",
                                  source_event_ids=[1], embedding=_angle_embed(0)),
                            source="explicit")
        self.assertEqual(self._rows(), [], "审计失败 -> 事实行整体回滚")
        self.assertEqual(self._audit(), 0)
        self.assertEqual(self.store.semantic.search_fts("口头"), [],
                         "FTS 索引行也在事务内，必须一起回滚")

    def test_resolve_conflict_is_atomic(self):
        """裁决失败回滚：新版本不转正、旧版不失效、冲突仍 pending。"""
        self._seed_old()
        pending = self._write(_fact("轻松风格", relation="回答风格", confidence=0.6,
                                    source_event_ids=[2], embedding=_angle_embed(90)))
        self.assertEqual(pending["action"], "pending")
        cid = pending["conflict_ids"][0]
        with mock.patch.object(self.store.conflicts, "mark_resolved",
                               side_effect=RuntimeError("裁决落库失败")):
            with self.assertRaises(RuntimeError):
                resolve_conflict(self.store, cid, "accept-new")
        self.assertEqual(self.store.semantic.get(pending["fact_id"]).status, "pending")
        self.assertEqual(len(self._active()), 1, "旧版不得在回滚后失效")
        self.assertEqual(self.store.conflicts.get(cid)["status"], "pending")
        self.assertEqual(self._audit("resolve"), 0)

        resolve_conflict(self.store, cid, "accept-new")
        self.assertEqual(self.store.semantic.get(pending["fact_id"]).status, "active")
        self.assertEqual(len(self._active()), 1)
        self.assertEqual(self.store.conflicts.get(cid)["status"], "resolved")


# ===========================================================================
# 4. valid_from 不是最后验证时间
# ===========================================================================
_LEGACY_SEMANTIC_DDL = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL,
    relation TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL DEFAULT 0,
    valid_from TEXT NOT NULL,
    valid_to TEXT DEFAULT '',
    conflict_note TEXT DEFAULT '',
    embedding TEXT DEFAULT '[]',
    embedding_blob BLOB DEFAULT X'',
    status TEXT DEFAULT 'active',
    raw_entity TEXT DEFAULT '',
    raw_value TEXT DEFAULT '',
    superseded_by INTEGER DEFAULT 0,
    evidence_count INTEGER DEFAULT 1
);
"""


class TestVerificationTime(_StoreCase):
    def test_valid_from_and_last_verified_are_separate_columns(self):
        """历史生效的事实今天被写入：valid_from 保留历史，验证时间是现在。"""
        out = self._write(_fact("雨云 VPS 在香港", relation="配置",
                                source_event_ids=[1], embedding=_angle_embed(0),
                                valid_from="2020-01-01T00:00:00+00:00"),
                          source="explicit")
        fact = self.store.semantic.get(out["fact_id"])
        self.assertEqual(fact.valid_from, "2020-01-01T00:00:00+00:00")
        self.assertTrue(fact.last_verified_at)
        self.assertNotEqual(fact.last_verified_at, fact.valid_from,
                            "不得用 valid_from 冒充验证时间")
        self.assertLess(abs(now_ts() - iso_to_ts(fact.last_verified_at)), 300,
                        "新建写入的验证时间就是现在")

    def test_renew_refreshes_verification_but_never_valid_from(self):
        out = self._write(_fact("雨云 VPS 在香港", relation="配置",
                                source_event_ids=[1], embedding=_angle_embed(0),
                                valid_from="2020-01-01T00:00:00+00:00"))
        before = self.store.semantic.get(out["fact_id"])
        clock.set_offset(days=2)
        try:
            self._write(_fact("雨云 VPS 在香港", relation="配置",
                              source_event_ids=[2], embedding=_angle_embed(0)))
        finally:
            clock.clear_offset()
        after = self.store.semantic.get(out["fact_id"])
        self.assertGreater(after.last_verified_at, before.last_verified_at,
                           "新观测刷新验证时间")
        self.assertEqual(after.valid_from, "2020-01-01T00:00:00+00:00",
                         "valid_from 是版本链起点，续证不得改")
        self.assertEqual(self._write(_fact("雨云 VPS 在香港", relation="配置",
                                           source_event_ids=[2],
                                           embedding=_angle_embed(0)))["action"],
                         "renewed")

    def test_legacy_rows_do_not_fabricate_verification_time(self):
        """旧库升级：列自动补上，存量行验证时间 = 空串（未知），绝不回填 valid_from。"""
        db = os.path.join(self.tmp, "legacy.db")
        conn = sqlite3.connect(db)
        conn.executescript(_LEGACY_SEMANTIC_DDL)
        conn.execute(
            "INSERT INTO semantic (entity, relation, value, confidence, valid_from) "
            "VALUES ('雨云', '可靠性', '不稳定', 0.8, '2020-01-01T00:00:00+00:00')")
        conn.commit()
        conn.close()

        store = SqliteStore(db)
        try:
            cols = {r["name"] for r in store.conn.execute("PRAGMA table_info(semantic)")}
            self.assertIn("last_verified_at", cols, "旧库打开即幂等补列")
            legacy = store.semantic.get(1)
            self.assertEqual(legacy.valid_from, "2020-01-01T00:00:00+00:00")
            self.assertEqual(legacy.last_verified_at, "",
                             "存量行验证时间未知：不虚构、不拿 valid_from 冒充")
            # 升级后的新写入正常携带验证时间
            fid, _ = store.semantic.upsert(SemanticFact(
                entity="雨云", relation="备份", value="未配置异地备份",
                confidence=0.9, source_event_ids=[9]))
            self.assertTrue(store.semantic.get(fid).last_verified_at)
        finally:
            store.close()


# ===========================================================================
# 5. 单值 / 多值 / 条件上下文
# ===========================================================================
class TestMultiValueAndConditions(_StoreCase):
    def test_same_event_multi_value_facts_are_all_kept(self):
        """同事件多值（SET_RELATIONS）不得被去重误删：猫和狗都要留下。"""
        kept, skipped = dedupe_same_key([
            _fact("猫", relation="prefers", confidence=0.8),
            _fact("狗", relation="prefers", confidence=0.7),
        ])
        self.assertEqual([f.value for f in kept], ["猫", "狗"],
                         "多值关系的不同取值必须全部保留")
        self.assertEqual(skipped, [])

    def test_same_event_single_value_still_keeps_highest_confidence(self):
        """对照：单值关系同事件不同取值仍只留最高置信（防自我取代链的原有价值）。"""
        kept, skipped = dedupe_same_key([
            _fact("公司在浦东软件园", relation="works_at", confidence=0.7),
            _fact("公司在张江", relation="works_at", confidence=0.9),
        ])
        self.assertEqual([f.value for f in kept], ["公司在张江"])
        self.assertEqual([f.value for f in skipped], ["公司在浦东软件园"])

    def test_same_value_same_event_still_deduped(self):
        """同值重复（同条件）仍去重，只留置信度最高的一条。"""
        kept, skipped = dedupe_same_key([
            _fact("猫", relation="prefers", confidence=0.7),
            _fact("猫", relation="prefers", confidence=0.9),
            _fact("狗", relation="prefers", confidence=0.8),
        ])
        self.assertEqual([(f.value, f.confidence) for f in kept],
                         [("猫", 0.9), ("狗", 0.8)])
        self.assertEqual([(f.value, f.confidence) for f in skipped], [("猫", 0.7)])

    def test_condition_scoped_variants_are_not_crushed(self):
        """不同 validity_context 的条件分支是不同事实：不得按单值关系二选一。"""
        vc_a = '{"preconditions": ["未配置异地备份"]}'
        vc_b = '{"preconditions": ["已配置 S3 备份"]}'
        kept, skipped = dedupe_same_key([
            _fact("雨云不可靠", relation="结论", confidence=0.9, validity_context=vc_a),
            _fact("雨云可用", relation="结论", confidence=0.8, validity_context=vc_b),
        ])
        self.assertEqual([f.value for f in kept], ["雨云不可靠", "雨云可用"])
        self.assertEqual(skipped, [])

    def test_absorb_rejects_incompatible_conditions(self):
        """条件不兼容的观测不得并入 keeper（否则 keeper 的条件上下文被粗暴覆盖）。"""
        vec = _angle_embed(0)
        vc_no_s3 = '{"preconditions": ["未配置异地备份"]}'
        vc_s3 = '{"preconditions": ["已配置 S3 备份"]}'
        keeper = self._write(_fact("备份不可靠", entity="雨云", relation="可靠性",
                                   source_event_ids=[1], embedding=vec,
                                   validity_context=vc_no_s3))
        self.assertEqual(keeper["action"], "created")
        blocked = self._write(_fact("备份不可靠，需要异地副本", entity="雨云",
                                    relation="运维", source_event_ids=[2],
                                    embedding=vec, validity_context=vc_s3))
        self.assertEqual(blocked["action"], "created",
                         "不同条件的观测必须独立成行，不得吸进另一个条件分支")
        self.assertNotEqual(blocked["fact_id"], keeper["fact_id"])
        keeper_row = self.store.semantic.get(keeper["fact_id"])
        self.assertEqual(keeper_row.validity_context, vc_no_s3,
                         "keeper 的条件上下文不得被来值覆盖")
        # 同条件、同实体的另一键观测可以正常吸收（换一个尚无同键行的键）
        same = self._write(_fact("备份必须有异地副本", entity="雨云",
                                 relation="运维规范", source_event_ids=[3],
                                 embedding=vec, validity_context=vc_no_s3))
        self.assertEqual(same["action"], "dedupe_absorbed")
        self.assertEqual(same["fact_id"], keeper["fact_id"])

    def test_multi_value_facts_survive_real_write_path(self):
        """真实写入路径（去重闸门 -> store_fact）不得让多值事实消失。"""
        extracted = [_fact("猫", relation="prefers", confidence=0.7,
                           embedding=_angle_embed(0)),
                     _fact("狗", relation="prefers", confidence=0.7,
                           embedding=_angle_embed(90))]
        kept, skipped = dedupe_same_key(extracted)
        self.assertEqual(len(kept), 2)
        self.assertEqual(skipped, [])
        for i, fact in enumerate(kept, start=1):
            fact.source_event_ids = [500]
            self._write(fact, source="model")
        values = {r["value"] for r in self._rows()}
        self.assertEqual(values, {"猫", "狗"},
                         "两条多值事实都必须存在（active 或待裁），不得静默丢失")


if __name__ == "__main__":
    unittest.main()
