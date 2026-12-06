"""B1 跨键近重复合并测试：写入侧吸收（防新增）+ dedupe-facts 存量治理。

背景：同一知识点以不同 (entity, relation) 键、不同措辞写入会产生平行活跃事实
（真实库 6 份「跑 python 前设 PYTHONIOENCODING」），根因是去重只认
(entity, relation, value) 三元组完全一致。

覆盖点（对应验收清单）：
  1. 跨键吸收：同实体新键 + 高相似值 → 不建新行、keeper evidence+1、审计
     dedupe_absorb、outcome.action 正确；跨实体默认不吸收（向量再像也不行），
     只有 entity_alias 显式登记同义后才允许（task-7 实体隔离）；
  2. 同键路径不受影响：显式偏好取代 / 冲突挂起 / 同值续证照旧（回归）；
  3. 相似度不足（< DEDUP_ABSORB_SIM 的不同知识）不吸收；
  4. pending 来值不吸收（试用期事实必须保留独立行攒 hit_count，否则破坏转正通道）；
  5. 吸收后检索不炸；
  6. dedupe-facts：并查集分组（6 份两簇）、keeper 选择规则、superseded 链、
     dry-run 不改库、--apply 后 FTS 一致（rebuild 幂等不炸）、审计与
     migration_log/备份、重复执行幂等。
全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件自包裹兜底）。
相似度标定（hash_embed/64 实测）：V1-V2=0.9478、V1-V3=0.9697、V2-V3=0.9175、
T1-T2=0.9147（≥ 阈值，成簇）；其余两两 <0.16（< 阈值，不并）。
"""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent import settings
from memagent.consolidation.conflict_resolver import store_fact_with_conflict_check
from memagent.core import SemanticFact, clock
from memagent.core.vectors import cosine, hash_embed
from tests._stubs import offline_mode
from memagent.maintenance import dedupe_facts, rebuild_fts
from memagent.retrieval import retrieve
from memagent.storage import SqliteStore

V1 = "跑 python 前先设置 PYTHONIOENCODING 避免输出乱码"
V2 = "运行 python 前先设置 PYTHONIOENCODING 避免输出乱码"
V3 = "跑 python 之前先设置 PYTHONIOENCODING 避免输出乱码"
T1 = "番茄炒蛋要先炒鸡蛋再放番茄"
T2 = "做番茄炒蛋要先炒鸡蛋再放番茄"
W1 = "周末喜欢去郊外爬山呼吸新鲜空气"
G1 = "git 提交前先 pull 更新本地分支"


def _embed(value: str) -> list[float]:
    return hash_embed(value, settings.EMBED_FALLBACK_DIM)


class TestWriteSideAbsorb(unittest.TestCase):
    """D1 写入侧吸收：store_fact_with_conflict_check 是事实写入唯一入口。"""

    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 辅助 ----------
    def _write(self, entity: str, relation: str, value: str, confidence: float = 0.9,
               source: str = "model", status: str = "active") -> dict:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence, status=status, embedding=_embed(value))
        return store_fact_with_conflict_check(self.store, fact, source=source)

    def _rows(self, status: str | None = None) -> list:
        sql = "SELECT * FROM semantic" + (" WHERE status=?" if status else "")
        return self.store.conn.execute(sql, (status,) if status else "").fetchall()

    def _audit_count(self, action: str, fact_id: int | None = None) -> int:
        sql = "SELECT COUNT(*) FROM meta WHERE action=?"
        args: tuple = (action,)
        if fact_id is not None:
            sql += " AND memory_id=?"
            args = (action, fact_id)
        return self.store.conn.execute(sql, args).fetchone()[0]

    # ---------- 1. 跨键吸收 ----------
    def test_cross_key_high_sim_absorbs_no_new_row(self):
        # 跨键 = 同实体、不同 relation：B1 吸收保留（同实体是默认前提，见 task-7）
        first = self._write("python", "lesson", V1)
        self.assertEqual(first["action"], "created", "前置：首写正常建行")

        second = self._write("python", "practice", V2)

        self.assertEqual(second["action"], "dedupe_absorbed")
        self.assertEqual(second["fact_id"], first["fact_id"], "证据并入 keeper，不建新行")
        self.assertEqual(second["superseded"], [])
        self.assertEqual(len(self._rows()), 1, "库内只有一行——平行行从未产生")
        self.assertEqual(len(self._rows("active")), 1)

        keeper = self.store.semantic.get(first["fact_id"])
        self.assertEqual(keeper.evidence_count, 2, "keeper evidence+1（一次真实观测）")
        self.assertEqual(keeper.confidence, 0.9, "confidence 取 max")
        self.assertEqual(keeper.value, V1, "keeper 的既有表达继续代表该事实")

        self.assertEqual(self._audit_count("dedupe_absorb", keeper.id), 1)
        detail = self.store.conn.execute(
            "SELECT detail FROM meta WHERE action='dedupe_absorb'").fetchone()[0]
        self.assertIn("practice", detail, "审计摘要须含来值 relation，可溯源从哪个键并入")

    def test_cross_entity_default_never_absorbs_alias_allows(self):
        """task-7 实体隔离：向量再像，默认也不跨 entity 合并；显式 alias 才允许。

        旧行为仅凭余弦把不同实体的事实并成一条（真实事故：项目 A/B 的同一技术
        选型互相吸收，证据与历史挂错项目）。现在默认同 entity；用户显式登记
        别名（entity_alias）表达「这两个名字是同一事物」后才跨实体吸收。
        """
        self.assertGreaterEqual(cosine(_embed(V1), _embed(V2)), settings.DEDUP_ABSORB_SIM,
                                "前置：两值嵌入足够相似，向量维度不构成阻碍")
        first = self._write("项目甲", "技术栈", V1)
        blocked = self._write("项目乙", "技术栈", V2)

        self.assertEqual(blocked["action"], "created", "默认不得跨实体吸收")
        self.assertNotEqual(blocked["fact_id"], first["fact_id"])
        self.assertEqual(len(self._rows("active")), 2, "两个实体各自成行")
        self.assertEqual(self._audit_count("dedupe_absorb"), 0)

        # 显式别名（项目丙 -> 项目甲）后才允许跨实体吸收。
        # 用「尚无自己行」的别名实体验证跨实体路径：项目乙自己已有行，会优先同实体吸收。
        self.assertTrue(self.store.aliases.add("项目丙", "项目甲"))
        third = self._write("项目丙", "部署", V2)
        self.assertEqual(third["action"], "dedupe_absorbed")
        self.assertEqual(third["fact_id"], first["fact_id"],
                         "显式同义实体的证据并入 canonical keeper")
        self.assertEqual(self.store.semantic.get(first["fact_id"]).evidence_count, 2)

    def test_absorb_keeps_existing_confidence_when_incoming_lower(self):
        first = self._write("python", "lesson", V1, confidence=0.9)
        self._write("python", "practice", V3, confidence=0.6)
        keeper = self.store.semantic.get(first["fact_id"])
        self.assertEqual(keeper.confidence, 0.9, "来值置信更低不得拉低 keeper")
        self.assertEqual(keeper.evidence_count, 2)

    def test_absorbed_fact_still_retrievable(self):
        """吸收后检索不炸：keeper 正常被召回（跨键合并不能弄丢可检索性）。"""
        first = self._write("python", "lesson", V1)
        self._write("python", "practice", V2)
        hits = retrieve(self.store, "PYTHONIOENCODING 乱码", top_k=5)
        self.assertIn(first["fact_id"], [h.id for h in hits])

    # ---------- 2. 同键路径回归 ----------
    def test_same_key_explicit_supersede_unchanged(self):
        first = self._write("user", "prefers", "正式风格", source="model")
        second = self._write("user", "prefers", "轻松风格", source="explicit")

        self.assertEqual(second["action"], "superseded", "显式偏好取代语义原样")
        self.assertEqual(second["superseded"], [first["fact_id"]])
        self.assertEqual(self.store.semantic.get(first["fact_id"]).status, "superseded")
        self.assertEqual(len(self._rows("active")), 1)

    def test_same_key_low_conflict_pending_unchanged(self):
        first = self._write("user", "prefers", "正式风格", confidence=0.9)
        second = self._write("user", "prefers", "轻松风格", confidence=0.5, source="model")

        self.assertEqual(second["action"], "pending", "低置信同键新值挂起待裁决，原样")
        self.assertEqual(len(second["conflict_ids"]), 1, "挂起须登记待裁冲突")
        self.assertEqual(len(self.store.conflicts.fetch_all(status="pending")), 1)
        self.assertEqual(self.store.semantic.get(second["fact_id"]).status, "pending")

    def test_same_key_exact_renew_unchanged(self):
        """三元组全同的重复写入走 upsert 续证，不被跨键吸收劫持。"""
        first = self._write("python", "lesson", V1)
        second = self._write("python", "lesson", V1)

        self.assertEqual(second["action"], "renewed")
        self.assertEqual(second["fact_id"], first["fact_id"])
        self.assertEqual(len(self._rows()), 1)
        self.assertEqual(self.store.semantic.get(first["fact_id"]).evidence_count, 2)
        self.assertEqual(self._audit_count("dedupe_absorb"), 0, "同键续证不记吸收审计")

    # ---------- 3. 相似度不足不吸收 ----------
    def test_low_sim_distinct_knowledge_not_absorbed(self):
        self.assertLess(cosine(_embed(G1), _embed(W1)), settings.DEDUP_ABSORB_SIM,
                        "前置：对照对相似度须低于阈值")
        first = self._write("git", "lesson", G1)
        second = self._write("habit", "hobby", W1)

        self.assertEqual(second["action"], "created", "不同知识不得被误并（宁漏勿错杀）")
        self.assertEqual(len(self._rows("active")), 2, "两条独立事实同时 active")
        self.assertEqual(self._audit_count("dedupe_absorb"), 0)

    # ---------- 4. pending 来值不吸收 ----------
    def test_pending_incoming_not_absorbed(self):
        """试用期写入必须保留独立行：转正通道的 hit_count 挂在事实自己身上，
        吸收进 active keeper 等于把 B 类偷换成正式证据（probation 场景的回归守卫）。"""
        self._write("甲", "prefers", T1, confidence=0.9)
        second = self._write("乙", "prefers", T2, confidence=0.9, status="pending")

        self.assertEqual(second["action"], "created")
        self.assertEqual(len(self._rows("pending")), 1, "pending 行保留独立存在")
        self.assertEqual(len(self._rows("active")), 1)
        self.assertEqual(self._audit_count("dedupe_absorb"), 0)


class TestDedupeFactsMaintenance(unittest.TestCase):
    """D3 存量治理：6 份两簇 + 1 孤儿的并查集分组、keeper 规则与 apply 副作用。"""

    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        # 簇 A（python 乱码知识 3 份）：a3 以置信度险胜 a2（evidence 同为 3）；
        # 簇 B（番茄炒蛋 2 份）：b1/b2 evidence 与 confidence 全同，id 小者留。
        self.a1 = self._seed("python", "lesson", V1, confidence=0.9, evidence=1)
        self.a2 = self._seed("powershell", "practice", V2, confidence=0.7, evidence=3)
        self.a3 = self._seed("system", "lesson", V3, confidence=0.8, evidence=3)
        self.b1 = self._seed("cook", "lesson", T1, confidence=0.9, evidence=2)
        self.b2 = self._seed("kitchen", "note", T2, confidence=0.9, evidence=2)
        self.w1 = self._seed("habit", "hobby", W1, confidence=0.9, evidence=1)

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    def _seed(self, entity: str, relation: str, value: str, confidence: float,
              evidence: int) -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence, evidence_count=evidence,
                            embedding=_embed(value))
        fid, created = self.store.semantic.upsert(fact)
        self.assertTrue(created, "前置：种子行直接插入，不应触发续证")
        return fid

    def _row(self, fid: int) -> dict:
        return dict(self.store.conn.execute(
            "SELECT * FROM semantic WHERE id=?", (fid,)).fetchone())

    # ---------- 分组与 keeper 规则 ----------
    def test_dry_run_groups_and_keeper_rules(self):
        report = dedupe_facts(self.store, dry_run=True)

        self.assertTrue(report["dry_run"])
        self.assertEqual(report["total_active"], 6)
        self.assertEqual(report["affected"], 3, "两簇共 5 份，并 3 份、留 2 个 keeper")
        keepers = sorted(g["keeper"]["id"] for g in report["groups"])
        self.assertEqual(keepers, sorted([self.a3, self.b1]),
                         "keeper：簇 A 取 evidence 并列中置信最高者，簇 B 取最老 id")
        merged = {g["keeper"]["id"]: [a["id"] for a in g["absorbed"]]
                  for g in report["groups"]}
        self.assertEqual(merged[self.a3], sorted([self.a1, self.a2]))
        self.assertEqual(merged[self.b1], [self.b2])

    def test_dry_run_never_mutates(self):
        dedupe_facts(self.store, dry_run=True)

        rows = self.store.conn.execute("SELECT status FROM semantic").fetchall()
        self.assertEqual([r["status"] for r in rows], ["active"] * 6, "dry-run 不改状态")
        self.assertEqual(self.store.conn.execute(
            "SELECT COUNT(*) FROM migration_log").fetchone()[0], 0, "dry-run 不写迁移日志")
        self.assertEqual(self.store.conn.execute(
            "SELECT COUNT(*) FROM meta WHERE action IN ('dedupe_merge','superseded')"
        ).fetchone()[0], 0, "dry-run 不写审计")
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "backups")),
                         "dry-run 不备份")

    # ---------- apply 副作用 ----------
    def test_apply_merges_groups_with_evidence_and_audit(self):
        report = dedupe_facts(self.store, dry_run=False)

        self.assertFalse(report["dry_run"])
        self.assertEqual(report["affected"], 3)
        self.assertEqual(len(self.store.conn.execute(
            "SELECT id FROM semantic WHERE status='active'").fetchall()), 3)
        self.assertEqual(len(self.store.conn.execute(
            "SELECT id FROM semantic WHERE status='superseded'").fetchall()), 3)

        # superseded 链指向 keeper + keeper 证据并入
        for keeper_id, absorbed_ids, total_evidence in (
                (self.a3, [self.a1, self.a2], 7), (self.b1, [self.b2], 4)):
            for fid in absorbed_ids:
                row = self._row(fid)
                self.assertEqual(row["status"], "superseded")
                self.assertEqual(row["superseded_by"], keeper_id, "被并者指向 keeper")
                self.assertNotEqual(row["valid_to"], "", "版本链留痕")
            keeper = self._row(keeper_id)
            self.assertEqual(keeper["evidence_count"], total_evidence, "独立观测求和")
            self.assertEqual(keeper["status"], "active")

        # 审计与 migration_log / 备份
        self.assertEqual(self.store.conn.execute(
            "SELECT COUNT(*) FROM meta WHERE action='dedupe_merge'").fetchone()[0], 2)
        mig = self.store.conn.execute(
            "SELECT status, affected_rows, backup_path FROM migration_log "
            "WHERE name='dedupe-facts'").fetchone()
        self.assertIsNotNone(mig, "必须写 migration_log")
        self.assertEqual(mig["status"], "ok")
        self.assertEqual(mig["affected_rows"], 3)
        self.assertTrue(os.path.exists(mig["backup_path"]), "apply 前自动备份")

    def test_apply_then_fts_rebuild_consistent(self):
        """--apply 后 FTS 一致：rebuild 幂等不炸，索引不再残留被并者
        （retriever 例试图按 status 过滤残留，重建后两侧口径统一）。"""
        dedupe_facts(self.store, dry_run=False)
        rebuilt = rebuild_fts(self.store, dry_run=False)

        self.assertEqual(rebuilt["semantic"], 3, "重建只覆盖可检索状态")
        hits = self.store.semantic.search_fts("番茄炒蛋", limit=20)
        hit_ids = [h[0] for h in hits]
        self.assertIn(self.b1, hit_ids)
        self.assertNotIn(self.b2, hit_ids, "重建后被并者不再占索引名额")

        results = retrieve(self.store, "番茄炒蛋", top_k=5)
        self.assertIn(self.b1, [h.id for h in results], "keeper 正常召回")

    def test_apply_twice_idempotent(self):
        dedupe_facts(self.store, dry_run=False)
        second = dedupe_facts(self.store, dry_run=False)

        self.assertEqual(second["groups"], [], "已并过的库再跑无组可并")
        self.assertEqual(second["affected"], 0)
        self.assertEqual(len(self.store.conn.execute(
            "SELECT id FROM semantic WHERE status='active'").fetchall()), 3)


if __name__ == "__main__":
    unittest.main()
