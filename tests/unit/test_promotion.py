"""V1.7 P1 试用期转正通道测试：短期记忆 → 频繁使用 → 自动转正。

背景（PLAN-V1.7.md §1 F1）：pending 事实此前被检索过滤挡在门外，永远拿不到
「被频繁使用」的证据，转正通道只进不出。P1 让 pending 参与检索并接通转正。

覆盖点（对应验收清单）：
  1. B 类转正：低置信新事实够数即转 active；
  2. 不转正：次数不够留在试用期；
  3. A 类豁免：冲突待裁型命中再多也不自动转正（转正=取代旧事实，只能裁决）；
  4. 分数惩罚：试用期事实带 meta.probation 且分数按 PENDING_SCORE_PENALTY 打折；
  5. 联想命中不计数（守 E4/C3 零写回契约）；
  6. 转正前冲突复查：入库后新出现的 active 冲突 -> 挂待裁维持 pending；
  7. 遗忘侧出口：长期无人问津的 pending 归档；
  8. 存量库幂等加列 hit_count。
全部离线确定性（tests/__init__ 包级已 mock LLM 三通道；本文件再自包裹兜底）。
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.core import SemanticFact, clock
from memagent.core.vectors import hash_embed
from tests._stubs import offline_mode
from memagent.forgetting import run_forgetting
from memagent.retrieval import retrieve
from memagent.retrieval.retriever import _try_promote
from memagent.storage import SqliteStore

TOKEN = "镧系元素"


class TestPromotionChannel(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()  # 自包裹离线：单文件直跑也不上网
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    # ---------- 辅助 ----------
    def _add_fact(self, entity: str, relation: str, value: str, confidence: float = 0.9,
                  status: str = "active", valid_from: str | None = None) -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence, status=status, valid_from=valid_from,
                            embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM))
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def _pending_fact(self, value: str, entity: str = "user",
                      relation: str = "prefers", confidence: float = 0.6) -> int:
        """B 类低置信新事实：与谁都不冲突，只是证据不足——转正通道的作用对象。"""
        return self._add_fact(entity, relation, value, confidence, status="pending")

    def _audit_count(self, action: str, fact_id: int | None = None) -> int:
        sql = "SELECT COUNT(*) FROM meta WHERE action=?"
        args: tuple = (action,)
        if fact_id is not None:
            sql += " AND memory_id=?"
            args = (action, fact_id)
        return self.store.conn.execute(sql, args).fetchone()[0]

    def _hit(self, query: str, times: int = 1) -> None:
        for _ in range(times):
            retrieve(self.store, query, top_k=5)

    @staticmethod
    def _isolated_channels():
        """压高 ACTIVATION_MIN 关联想外送、清零 ACTIVATION_BOOST，量纯转正机制。

        联想通道是只读通道（E4），本不该影响分数比较；但它的排序加成会让两条
        同分事实拿到不同 boost，分数断言就不干净了——隔离掉再比。
        """
        return (mock.patch.object(settings, "ACTIVATION_MIN", 2.0),
                mock.patch.object(settings, "ACTIVATION_BOOST", 0.0))

    # ---------- 1. B 类转正 ----------
    def test_promote_after_enough_hits(self):
        fid = self._pending_fact(f"{TOKEN}萃取流程")
        self._hit(f"{TOKEN} 萃取", times=settings.PROMOTE_MIN_HITS)

        fact = self.store.semantic.get(fid)
        self.assertEqual(fact.status, "active", "达标事实应转出试用期")
        self.assertEqual(fact.hit_count, settings.PROMOTE_MIN_HITS)
        self.assertEqual(self._audit_count("promote", fid), 1, "转正必须留审计")

    def test_promoted_fact_keeps_evidence_untouched(self):
        """红线：转正走 set_status，绝不走 upsert 的 renew 分支。

        evidence_count 只由真实观测累积——检索路径续证会让 evidence 由检索累积，
        而 evidence 又是联想激活 base 的输入（E6 自增强回路）。
        """
        fid = self._pending_fact(f"{TOKEN}分离工艺")
        before = self.store.semantic.get(fid).evidence_count
        self._hit(f"{TOKEN} 分离", times=settings.PROMOTE_MIN_HITS)
        self.assertEqual(self.store.semantic.get(fid).evidence_count, before)

    def test_no_count_when_boost_access_off(self):
        """boost_access=False 是只读检索：不计数、不转正（供重复提问稳定率等指标用）。"""
        fid = self._pending_fact(f"{TOKEN}光谱标定")
        for _ in range(settings.PROMOTE_MIN_HITS + 2):
            retrieve(self.store, f"{TOKEN} 光谱", top_k=5, boost_access=False)
        fact = self.store.semantic.get(fid)
        self.assertEqual(fact.status, "pending")
        self.assertEqual(fact.hit_count, 0)

    # ---------- 2. 不转正 ----------
    def test_stays_pending_below_threshold(self):
        fid = self._pending_fact(f"{TOKEN}磁制冷")
        self._hit(f"{TOKEN} 制冷", times=settings.PROMOTE_MIN_HITS - 1)

        fact = self.store.semantic.get(fid)
        self.assertEqual(fact.status, "pending", "未达门槛不得转正")
        self.assertEqual(fact.hit_count, settings.PROMOTE_MIN_HITS - 1)
        self.assertEqual(self._audit_count("promote", fid), 0)

    # ---------- 3. A 类冲突待裁型豁免 ----------
    def test_conflict_pending_excluded_from_retrieval(self):
        """A 类不进检索结果：它的新值与 active 旧事实互斥，同台只会误导消费方。

        且它按 D1 永不自动转正——可检索对它没有任何通路价值，唯一出口是裁决队列。
        B 类则必须可检索（否则永远攒不到转正证据），两者的区别在冲突表而不在 status。
        """
        self._add_fact("user", "prefers", "正式风格", confidence=0.9)   # 已有 active
        fid = self._pending_fact("轻松风格", confidence=0.6)            # 同键不同值
        for old in self.store.semantic.find_conflicts("user", "prefers", "轻松风格"):
            self.store.conflicts.create(old.id, fid, "value_conflict", "test")
        self.assertTrue(self.store.conflicts.pending_for_new(fid), "前置：A 类应有待裁冲突")

        hits = retrieve(self.store, "回答风格", top_k=5)
        self.assertNotIn(fid, [h.id for h in hits], "A 类冲突待裁型不进检索结果")

    def test_conflict_pending_never_auto_promotes(self):
        """A 类转正即取代互斥的 active 旧事实——只能由裁决决定，命中再多也不行。

        检索层已经把 A 类挡在门外，这里直接触发转正判定（模拟计数被外部改写、
        或事实是在成为 A 类之前攒够的次数），验证判定本身也拒绝——双保险。
        """
        active_id = self._add_fact("user", "prefers", "正式风格", confidence=0.9)
        fid = self._pending_fact("轻松风格", confidence=0.6)
        for old in self.store.semantic.find_conflicts("user", "prefers", "轻松风格"):
            self.store.conflicts.create(old.id, fid, "value_conflict", "test")

        for _ in range(settings.PROMOTE_MIN_HITS):
            self.store.semantic.bump_hit_count(fid)
        fact = self.store.semantic.get(fid)
        self.assertFalse(_try_promote(self.store, fact), "A 类冲突待裁型不得自动转正")

        self.assertEqual(self.store.semantic.get(fid).status, "pending")
        self.assertEqual(self._audit_count("promote", fid), 0)
        self.assertGreaterEqual(self._audit_count("promote_blocked", fid), 1)
        self.assertEqual(self.store.semantic.get(active_id).status, "active",
                         "A 类不得转正的另一面：旧事实不能被悄悄取代")

    def test_promote_recheck_does_not_duplicate_conflict_rows(self):
        """复查挂起的冲突只挂一次：此后再达标由 A 类分支短路，不重复建行。

        待裁队列随检索次数无限增长是本项目踩过的坑（V1.6.2 根因 A：一次巩固的
        renew 反复把同一对事实挂上冲突）。转正复查每轮都跑，必须幂等。
        """
        fid = self._pending_fact("番茄", entity="user", relation="prefers")
        self._add_fact("user", "prefers", "土豆", confidence=0.9)

        self._hit("番茄", times=settings.PROMOTE_MIN_HITS + 5)

        self.assertEqual(self.store.semantic.get(fid).status, "pending")
        self.assertEqual(len(self.store.conflicts.fetch_all()), 1,
                         "同一对事实只应挂一条待裁冲突")

    # ---------- 4. 分数惩罚 ----------
    def test_probation_score_penalty(self):
        active_id = self._add_fact("金属", "uses", TOKEN, confidence=0.9)
        pending_id = self._add_fact("陶瓷", "uses", TOKEN, confidence=0.9, status="pending")

        with self._isolated_channels()[0], self._isolated_channels()[1]:
            hits = {h.id: h for h in retrieve(self.store, TOKEN, top_k=5)
                    if h.kind == "semantic"}

        self.assertIn(active_id, hits)
        self.assertIn(pending_id, hits, "试用期事实必须可检索，否则永远转不了正")
        self.assertTrue(hits[pending_id].meta.get("probation"), "试用期命中须带 probation 标记")
        self.assertFalse(hits[active_id].meta.get("probation"))
        self.assertLess(hits[pending_id].score, hits[active_id].score,
                        "同分事实中试用期必须排在正式之后")
        self.assertAlmostEqual(hits[pending_id].score,
                               hits[active_id].score * settings.PENDING_SCORE_PENALTY,
                               places=3, msg="折扣幅度应等于 PENDING_SCORE_PENALTY")

    # ---------- 5. 联想命中不计数（守 C3/E4 零写回契约）----------
    def test_association_hit_does_not_count(self):
        """联想通道只读：被带出的事实不计数、不写回（联想不是「被想起」的证据）。

        断言对象必须是 **pending** 事实，测试才非空洞（P0-2 复核发现）：命中计数
        只作用于试用期事实（retriever._count_probation_hit 仅 pending 分支），
        拿 active 事实断言「联想不计数」是恒真——active 本来就不进计数，契约
        破了也测不出来。构造：pending 事实与 genuine 直接命中同实体、经向量
        噪声级进入候选（不匹配 FTS、vec 分数低于 ACTIVATION_VEC_DIRECT_BAR），
        被联想通道 3a「认领噪声级候选」外送。若契约被破坏（联想命中也走
        _reinforce），hit_count 与 confidence 立刻变化——两条断言都有区分度。
        """
        self._add_fact("user", "prefers", "分点列举的回答格式", confidence=0.9)
        vac = self._pending_fact("喜欢周末去爬山", relation="hobby", confidence=0.6)

        hits = retrieve(self.store, "回答格式有什么讲究")
        assoc = [h for h in hits if h.meta.get("associated")]
        self.assertTrue(vac in [h.id for h in assoc],
                        "前置：pending 事实应经联想通道（认领）带出，测试才有意义")

        after = self.store.semantic.get(vac)
        self.assertEqual(after.hit_count, 0, "联想命中不得计数")
        self.assertEqual(after.confidence, 0.6, "联想命中不得写回置信度")

    # ---------- 6. 转正前冲突复查 ----------
    def test_promote_recheck_blocks_on_new_conflict(self):
        """B 类入库时无冲突，但转正前已有 active 事实占了同键 -> 挂待裁维持 pending。

        写入侧只拿 active 事实比对（pending 不入比对集），这个空档查不到，
        只能在转正那一刻复查。
        """
        fid = self._pending_fact("番茄", entity="user", relation="prefers")
        self._add_fact("user", "prefers", "土豆", confidence=0.9)  # 期间出现的新 active

        self._hit("番茄", times=settings.PROMOTE_MIN_HITS)

        fact = self.store.semantic.get(fid)
        self.assertEqual(fact.status, "pending", "转正复查发现冲突 -> 维持试用期")
        self.assertTrue(self.store.conflicts.pending_for_new(fact.id),
                        "复查发现的冲突必须挂待裁，交回既有裁决路径")
        self.assertEqual(self._audit_count("promote", fid), 0)
        self.assertGreaterEqual(self._audit_count("promote_blocked", fid), 1)

    # ---------- 7. 遗忘侧出口 ----------
    def test_stale_probation_archived_by_forgetting(self):
        stale = self._pending_fact(f"{TOKEN}无人问津")
        warm = self._pending_fact(f"{TOKEN}慢热但被想起")
        self.store.semantic.bump_hit_count(warm)  # 被想起过：慢热不等于没用

        clock.set_offset(days=settings.PROBATION_MAX_DAYS + 1)
        report = run_forgetting(self.store)

        self.assertEqual(self.store.semantic.get(stale).status, "archived",
                         "长期无人问津的试用期事实应归档（试用期不能只进不出）")
        self.assertEqual(self.store.semantic.get(warm).status, "pending",
                         "已被想起过的事实不该被清掉")
        # 归档走审计（report 结构是被 test_regression 锁定的迁移快照，不加键）
        self.assertEqual(
            self.store.conn.execute(
                "SELECT memory_id FROM meta WHERE action='forgot->archive' "
                "AND memory_type='semantic'").fetchall()[0][0], stale)
        self.assertEqual(report["archived"], 0, "语义侧归档不混入情景侧的计数")

    def test_fresh_probation_survives_forgetting(self):
        fid = self._pending_fact(f"{TOKEN}刚入库")
        run_forgetting(self.store)
        self.assertEqual(self.store.semantic.get(fid).status, "pending")

    # ---------- 8. 存量库幂等加列 ----------
    def test_hit_count_column_added_to_legacy_db(self):
        """旧库（semantic 表无 hit_count）打开后应自动补列，且读回默认为 0。"""
        path = os.path.join(self.tmp, "legacy.db")
        legacy = sqlite3.connect(path)
        legacy.execute(
            "CREATE TABLE semantic (id INTEGER PRIMARY KEY AUTOINCREMENT, entity TEXT NOT NULL, "
            "relation TEXT NOT NULL, value TEXT NOT NULL, confidence REAL DEFAULT 0, "
            "valid_from TEXT NOT NULL, valid_to TEXT DEFAULT '', conflict_note TEXT DEFAULT '', "
            "embedding TEXT DEFAULT '[]', status TEXT DEFAULT 'active', raw_entity TEXT DEFAULT '', "
            "raw_value TEXT DEFAULT '', superseded_by INTEGER DEFAULT 0, "
            "evidence_count INTEGER DEFAULT 1, source_event_ids TEXT DEFAULT '[]')")
        legacy.execute("INSERT INTO semantic (entity, relation, value, valid_from) "
                       "VALUES ('user','prefers','旧库事实','2020-01-01T00:00:00+00:00')")
        legacy.commit()
        legacy.close()

        store = SqliteStore(path)
        try:
            cols = {r["name"] for r in store.conn.execute("PRAGMA table_info(semantic)")}
            self.assertIn("hit_count", cols, "幂等加列机制应补上 hit_count")
            rows = store.conn.execute("SELECT hit_count FROM semantic").fetchall()
            self.assertEqual([r["hit_count"] for r in rows], [0], "存量行默认 0 次命中")
        finally:
            store.close()


class TestProbationReportBlock(unittest.TestCase):
    """P3 健康报告「试用期转正」区块：三个数都从既有痕迹读出，可被人工核对。

    转正数/归档数读审计（promote / forgot->archive+试用期前缀），待观察数读
    当前 pending 并按 D1 拆 A/B 类——报告与机制的口径必须同源，否则「报表
    说一套、机制做一套」（E7 检索空缺区块的同一原则）。
    """

    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        clock.clear_offset()
        self.store.close()
        self._offline.__exit__(None, None, None)

    def _pending_fact(self, value: str, entity: str = "user",
                      relation: str = "prefers", confidence: float = 0.6) -> int:
        fact = SemanticFact(entity=entity, relation=relation, value=value,
                            confidence=confidence, status="pending",
                            embedding=hash_embed(value, settings.EMBED_FALLBACK_DIM))
        fid, _ = self.store.semantic.upsert(fact)
        return fid

    def _hit(self, query: str, times: int = 1) -> None:
        for _ in range(times):
            retrieve(self.store, query, top_k=5)

    def test_report_counts_promotion_archive_and_watchlist(self):
        """转正 1 条 + 试用归档 1 条 + 待观察 1 条，区块数字逐一可对账。"""
        fid = self._pending_fact(f"{TOKEN}萃取流程")
        self._hit(f"{TOKEN} 萃取", times=settings.PROMOTE_MIN_HITS)
        self.assertEqual(self.store.semantic.get(fid).status, "active", "前置：已转正")

        stale = self._pending_fact(f"{TOKEN}无人问津")
        clock.set_offset(days=settings.PROBATION_MAX_DAYS + 1)
        run_forgetting(self.store)
        self.assertEqual(self.store.semantic.get(stale).status, "archived", "前置：已归档")

        # 归档之后再入库的观察对象：created_at 在偏移之后，不会被同一轮遗忘误伤
        watch = self._pending_fact(f"{TOKEN}还在观察期")

        from memagent.reports import build_health_report
        report = build_health_report(self.store)

        self.assertIn("## 试用期转正", report)
        self.assertIn("- 累计转正: 1 条", report)
        self.assertIn("- 试用期归档: 1 条", report)
        self.assertIn(f"- 待观察: 1 条 pending"
                      f"（其中冲突待裁 A 类 0 条，不参与自动转正）", report)
        self.assertIn(f"PROBATION_MAX_DAYS={settings.PROBATION_MAX_DAYS}", report)
        self.assertNotIn("还在观察期", report.split("## 试用期转正")[1].split("##")[0],
                         "待观察数是计数不是清单，不该泄漏具体内容")

    def test_report_a_type_counted_as_conflict_pending(self):
        """A 类（冲突待裁）计入待观察总数，但单独标出「不参与自动转正」。"""
        self._pending_fact("土豆")  # B 类：无冲突，普通观察对象
        active = SemanticFact(entity="user", relation="prefers", value="番茄炒蛋",
                              confidence=0.9,
                              embedding=hash_embed("番茄炒蛋", settings.EMBED_FALLBACK_DIM))
        self.store.semantic.upsert(active)
        a_type = self._pending_fact("番茄炒蛋放糖")
        for old in self.store.semantic.find_conflicts("user", "prefers", "番茄炒蛋放糖"):
            self.store.conflicts.create(old.id, a_type, "value_conflict", "test")

        from memagent.reports import build_health_report
        report = build_health_report(self.store)
        block = report.split("## 试用期转正")[1].split("##")[0]
        self.assertIn("- 待观察: 2 条 pending（其中冲突待裁 A 类 1 条，不参与自动转正）", block)


if __name__ == "__main__":
    unittest.main()
