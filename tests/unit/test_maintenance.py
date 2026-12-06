"""B0/B5/B2 测试：备份还原、嵌入回填、实体归一、维度过滤。P0-3：存量垃圾清理。"""
from __future__ import annotations

import contextlib
import io
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from unittest import mock

from memagent import settings
from memagent.core import EpisodicMemory, Event, ProceduralSkill, SemanticFact
from memagent.encoding.entity_resolver import (
    normalize_entity,
    normalize_relation,
    resolve_fact,
)
from memagent.maintenance import cleanup_garbage, reembed, resolve_entities
from memagent.storage import SqliteStore


def _load_main():
    """按路径加载 main.py（与 test_bugfix_round 同款，测试包导入路径与项目根解耦）。"""
    spec = importlib.util.spec_from_file_location(
        "main_cli_maintenance", os.path.join(settings.BASE_DIR, "main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _store(tmpdir, name="t.db"):
    return SqliteStore(os.path.join(tmpdir, name))


class TestBackupAndMigrationLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = _store(self.tmp)

    def tearDown(self):
        self.store.close()

    def test_backup_restores_data(self):
        mem = EpisodicMemory(summary="会被删掉的重要记忆", strength=0.9, importance=0.9)
        mid = self.store.episodic.add(mem)
        path = self.store.backup("test")
        self.assertTrue(os.path.exists(path))
        # 破坏原库后，备份仍完整
        self.store.conn.execute("DELETE FROM episodic")
        self.store.conn.commit()
        restored = SqliteStore(path)
        try:
            self.assertEqual(restored.episodic.get(mid).summary, "会被删掉的重要记忆")
        finally:
            restored.close()

    def test_migration_log_recorded(self):
        self.store.log_migration("reembed", "ok", affected_rows=3, backup_path="x", detail="d")
        rows = self.store.conn.execute("SELECT * FROM migration_log").fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["name"], "reembed")
        self.assertEqual(rows[0]["affected_rows"], 3)


class TestEntityResolver(unittest.TestCase):
    def test_pronoun_exact_match_only(self):
        self.assertEqual(normalize_entity("我"), "user")
        self.assertEqual(normalize_entity("您"), "assistant")
        # 子串绝不误伤
        self.assertEqual(normalize_entity("我朋友"), "我朋友")
        self.assertEqual(normalize_entity("我的电脑"), "我的电脑")

    def test_text_normalization(self):
        self.assertEqual(normalize_entity(" Ｕｓｅｒ "), "user")   # 全角+空白
        self.assertEqual(normalize_entity("User"), "user")

    def test_alias_table_lookup(self):
        self.assertEqual(normalize_entity("老板", aliases={"老板": "user"}), "user")
        self.assertEqual(normalize_entity("路人", aliases={"老板": "user"}), "路人")

    def test_relation_aliases(self):
        self.assertEqual(normalize_relation("偏好"), "prefers")
        self.assertEqual(normalize_relation("不喜欢"), "dislikes")
        self.assertEqual(normalize_relation("前提条件"), "前提条件")  # 未知关系保留

    def test_resolve_fact_keeps_raw(self):
        f = SemanticFact(entity="我", relation="偏好", value="简洁回答")
        resolve_fact(f, aliases={})
        self.assertEqual(f.entity, "user")
        self.assertEqual(f.relation, "prefers")
        self.assertEqual(f.raw_entity, "我")
        self.assertEqual(f.raw_value, "简洁回答")


class TestCosineDimFilter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = _store(self.tmp)

    def tearDown(self):
        self.store.close()

    def test_mismatched_dim_skipped(self):
        a = EpisodicMemory(summary="旧维度记忆", embedding=[1.0, 0.0, 0.0, 0.0])
        b = EpisodicMemory(summary="新维度记忆", embedding=[1.0] * 8)
        self.store.episodic.add(a)
        self.store.episodic.add(b)
        hits = self.store.episodic.cosine_search([1.0] * 8, limit=10)
        self.assertEqual([i for i, _ in hits], [b.id])  # 旧维度记录被显式跳过


class TestReembed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = _store(self.tmp)

    def tearDown(self):
        self.store.close()

    def test_reembed_unifies_dims(self):
        from memagent.core.vectors import hash_embed
        m1 = EpisodicMemory(summary="旧哈希嵌入", embedding=hash_embed("旧哈希嵌入", 64))
        m2 = EpisodicMemory(summary="另一条旧记忆", embedding=[0.5] * 4)
        self.store.episodic.add(m1)
        self.store.episodic.add(m2)
        f1 = SemanticFact(entity="user", relation="prefers", value="formal",
                          confidence=0.9, embedding=[0.5] * 4)
        self.store.semantic.upsert(f1)

        report = reembed(self.store, dry_run=True)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["episodic_total"], 2)
        self.assertEqual(report["semantic_total"], 1)

        with mock.patch("memagent.maintenance.llm.embed",
                        side_effect=lambda t: hash_embed(t, 8)):
            report = reembed(self.store, dry_run=False)
        self.assertEqual(report["embedded"], 3)
        self.assertTrue(report["dim_consistent"])
        self.assertEqual(report["episodic_dims_after"], {8: 2})
        # 语义记忆的已存在分支（upsert 不覆盖 embedding）必须被 update_embedding 修复
        self.assertEqual(report["semantic_dims_after"], {8: 1})
        # 迁移日志落库
        rows = self.store.conn.execute("SELECT name FROM migration_log").fetchall()
        self.assertTrue(any(r["name"] == "reembed" for r in rows))


class TestResolveEntities(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = _store(self.tmp)

    def tearDown(self):
        self.store.close()

    def _seed(self):
        f1 = SemanticFact(entity="我", relation="偏好", value="简洁回答", confidence=0.9)
        f2 = SemanticFact(entity="我", relation="喜欢", value="简洁回答", confidence=0.9)  # 归一后与 f1 精确重复
        f3 = SemanticFact(entity="我朋友", relation="偏好", value="喝咖啡", confidence=0.8)
        for f in (f1, f2, f3):
            self.store.semantic.upsert(f)

    def test_dry_run_reports_only(self):
        self._seed()
        report = resolve_entities(self.store, dry_run=True)
        self.assertTrue(report["dry_run"])
        # f1/f2 实体+关系都变，f3（我朋友）实体不动但关系「偏好」归一
        self.assertEqual(report["affected"], 3)
        # dry-run 不落库：没有任何实体被归一成 user
        self.assertFalse(any(f.entity == "user" for f in self.store.semantic.fetch()))

    def test_apply_normalizes_and_merges(self):
        self._seed()
        self.store.aliases.add("本人", "user")
        report = resolve_entities(self.store, dry_run=False)
        self.assertEqual(report["affected"], 3)
        self.assertEqual(report["merged_duplicates"], 1)
        facts = {(f.entity, f.relation): f for f in self.store.semantic.fetch()}
        self.assertIn(("user", "prefers"), facts)
        self.assertIn(("我朋友", "prefers"), facts)
        self.assertEqual(facts[("user", "prefers")].raw_entity, "我")  # 原值保留
        # 幂等：再跑一遍无变化
        again = resolve_entities(self.store, dry_run=False)
        self.assertEqual(again["affected"], 0)
        self.assertEqual(again["merged_duplicates"], 0)


class TestCleanupGarbage(unittest.TestCase):
    """P0-3 存量垃圾清理：dry-run 零写入 / apply 生效+备份+审计 / 幂等 / 守卫 / CLI。"""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = _store(self.tmp)
        self.main = _load_main()

    def tearDown(self):
        self.store.close()

    def _seed(self):
        """造三仓储小样（与真实库 P0-3 清单同构）：垃圾情景、错标经验层、垃圾事实、垃圾技能。"""
        e1 = self.store.episodic.add(EpisodicMemory(summary="误入库的垃圾对话"))
        e2 = self.store.episodic.add(
            EpisodicMemory(summary="被误标经验层的正常记忆", category="experience"))
        f1 = self.store.semantic.upsert(
            SemanticFact(entity="experience", relation="lesson", value="误入库的教训",
                         confidence=0.9))[0]
        s1 = self.store.procedural.add(ProceduralSkill(name="误沉淀的垃圾技能"))
        s2 = self.store.procedural.add(ProceduralSkill(name="正常技能"))
        plan = {
            "archive_episodic": [e1],
            "fix_episodic_category": {str(e2): ""},   # JSON 往来键必为字符串
            "archive_semantic": [f1],
            "archive_procedural": [s1],
        }
        return plan, {"episodic": (e1, e2), "semantic": f1, "procedural": (s1, s2)}

    def _row_counts(self) -> dict:
        return {t: self.store.conn.execute(f"SELECT COUNT(*) AS n FROM {t}").fetchone()["n"]
                for t in ("episodic", "semantic", "procedural")}

    def test_dry_run_reports_without_writing(self):
        plan, ids = self._seed()
        before = self._row_counts()
        report = cleanup_garbage(self.store, plan, apply=False)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["archived"], 3)       # 情景+语义+技能各 1
        self.assertEqual(report["fix_category"], 1)
        self.assertEqual(report["skipped_count"], 0)
        self.assertEqual(len(report["changes"]), 4)
        # 变更明细带 id / 当前 status·category / 目标值
        self.assertIn({"kind": "episodic", "id": ids["episodic"][0], "action": "archive",
                       "current_status": "active", "current_category": "",
                       "target": "archived"}, report["changes"])
        # 零写入：行状态不动、行数不变、连备份目录都不建
        self.assertEqual(self._row_counts(), before)
        self.assertEqual(self.store.episodic.get(ids["episodic"][0]).status, "active")
        self.assertEqual(self.store.episodic.get(ids["episodic"][1]).category, "experience")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "backups")))

    def test_apply_archives_fixes_audits_and_backs_up(self):
        plan, ids = self._seed()
        report = cleanup_garbage(self.store, plan, apply=True)
        self.assertFalse(report["dry_run"])
        self.assertEqual((report["archived"], report["fix_category"],
                          report["skipped_count"]), (3, 1, 0))
        # 行状态全部生效；category 修正不动 status
        self.assertEqual(self.store.episodic.get(ids["episodic"][0]).status, "archived")
        e2 = self.store.episodic.get(ids["episodic"][1])
        self.assertEqual((e2.category, e2.status), ("", "active"))
        self.assertEqual(self.store.semantic.get(ids["semantic"]).status, "archived")
        self.assertEqual(self.store.procedural.get(ids["procedural"][0]).status, "archived")
        self.assertEqual(self.store.procedural.get(ids["procedural"][1]).status, "active")
        # 审计：每条变更一行 meta，action=cleanup_garbage，detail 带 P0-3 来源
        rows = self.store.conn.execute(
            "SELECT memory_type, memory_id, action, detail FROM meta "
            "WHERE action='cleanup_garbage' ORDER BY id").fetchall()
        self.assertEqual(len(rows), 4)
        self.assertTrue(all("P0-3" in r["detail"] for r in rows))
        self.assertEqual({r["memory_type"] for r in rows}, {"episodic", "semantic", "procedural"})
        # 备份确实发生：落在临时库同级的 backups/ 下，且内容是变更前状态
        backup = report["backup_path"]
        self.assertEqual(os.path.dirname(backup), os.path.join(self.tmp, "backups"))
        snap = SqliteStore(backup)
        try:
            self.assertEqual(snap.episodic.get(ids["episodic"][0]).status, "active")
            self.assertEqual(snap.episodic.get(ids["episodic"][1]).category, "experience")
        finally:
            snap.close()

    def test_idempotent_second_apply_all_skipped(self):
        plan, _ = self._seed()
        cleanup_garbage(self.store, plan, apply=True)
        backup_dir = os.path.join(self.tmp, "backups")
        backups_after_first = os.listdir(backup_dir)
        again = cleanup_garbage(self.store, plan, apply=True)   # 同一清单连跑第二次
        self.assertEqual((again["archived"], again["fix_category"]), (0, 0))
        self.assertEqual(again["skipped_count"], 4)
        self.assertEqual({s["reason"] for s in again["skipped"]},
                         {"已处于目标状态 archived", "category 已为 ''，无需修正"})
        # 全 skipped 零变更：不再产生备份文件，审计行不重复累加
        self.assertNotIn("backup_path", again)
        self.assertEqual(os.listdir(backup_dir), backups_after_first)
        n = self.store.conn.execute(
            "SELECT COUNT(*) AS n FROM meta WHERE action='cleanup_garbage'").fetchone()["n"]
        self.assertEqual(n, 4)

    def test_empty_plan_and_missing_ids(self):
        # 空 plan：直接零动作，apply 也不备份不报错
        empty = cleanup_garbage(self.store, {}, apply=True)
        self.assertEqual(empty["changes"], [])
        self.assertEqual((empty["archived"], empty["fix_category"],
                          empty["skipped_count"]), (0, 0, 0))
        self.assertNotIn("backup_path", empty)
        # 不存在的 id：不炸，逐条进 skipped
        plan = {"archive_episodic": [99999], "fix_episodic_category": {"88888": ""},
                "archive_semantic": [77777], "archive_procedural": [66666]}
        r = cleanup_garbage(self.store, plan, apply=True)
        self.assertEqual(r["skipped_count"], 4)
        self.assertTrue(all(s["reason"] == "行不存在" for s in r["skipped"]))
        self.assertEqual(r["archived"], 0)

    def test_plan_guards(self):
        with self.assertRaises(ValueError):    # 未知动作键
            cleanup_garbage(self.store, {"archive_episodic2": [1]})
        with self.assertRaises(TypeError):     # 归档 id 须为 int
            cleanup_garbage(self.store, {"archive_episodic": ["40"]})
        with self.assertRaises(TypeError):     # bool 是 int 子类，显式拒绝
            cleanup_garbage(self.store, {"archive_semantic": [True]})
        with self.assertRaises(ValueError):    # fix 键须可转 int
            cleanup_garbage(self.store, {"fix_episodic_category": {"abc": ""}})
        with self.assertRaises(TypeError):     # 目标 category 须为字符串
            cleanup_garbage(self.store, {"fix_episodic_category": {"25": 0}})
        with self.assertRaises(TypeError):     # plan 整体非 dict
            cleanup_garbage(self.store, "[40, 45]")

    def test_cli_dry_run_apply_and_argparse(self):
        """CLI 层：--plan JSON 字符串与 JSON 文件路径两种形态 + dry-run/apply 输出 +
        argparse 必填校验（缺失 --plan 退出码 2，不会触到数据库）。"""
        plan, ids = self._seed()
        plan_json = json.dumps(plan, ensure_ascii=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.main.cmd_cleanup_garbage(self.store, Namespace(plan=plan_json, apply=False))
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("[dry-run]", out)
        self.assertIn("将归档", out)
        self.assertIn("将修正", out)
        self.assertIn("dry-run 未写入；确认后加 --apply 执行（执行前自动热备份）", out)
        self.assertEqual(self.store.episodic.get(ids["episodic"][0]).status, "active")  # 未写入

        plan_file = os.path.join(self.tmp, "plan.json")
        with open(plan_file, "w", encoding="utf-8") as f:
            f.write(plan_json)
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc = self.main.cmd_cleanup_garbage(self.store, Namespace(plan=plan_file, apply=True))
        self.assertEqual(rc, 0)
        self.assertIn("备份: ", buf2.getvalue())
        self.assertIn("已归档 3 条，修正 category 1 条", buf2.getvalue())
        self.assertEqual(self.store.episodic.get(ids["episodic"][0]).status, "archived")

        p = subprocess.run([sys.executable, "main.py", "cleanup-garbage"],
                           cwd=settings.BASE_DIR, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, "--plan 必填，缺失应被 argparse 拒绝")

    def test_cli_idempotent_second_apply_no_crash(self):
        """CLI 层幂等：全部 skipped 的 --apply 复跑不得崩（cleanup_garbage 零变更时
        早退、无 backup_path 键，CLI 曾无条件打印它而 KeyError——函数级幂等测试
        （test_idempotent_second_apply_all_skipped）探不到这条 CLI 入口路径）。"""
        plan, _ids = self._seed()
        plan_json = json.dumps(plan, ensure_ascii=False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.main.cmd_cleanup_garbage(self.store, Namespace(plan=plan_json, apply=True))
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc = self.main.cmd_cleanup_garbage(self.store, Namespace(plan=plan_json, apply=True))
        self.assertEqual(rc, 0)
        out = buf2.getvalue()
        self.assertIn("无待执行变更", out, "幂等复跑应走无变更分支而非报备份路径")
        self.assertIn("已归档 0 条", out)
        self.assertNotIn("备份: ", out, "零变更不应产生备份文件")


if __name__ == "__main__":
    unittest.main()
