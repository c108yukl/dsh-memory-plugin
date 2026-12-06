"""核心单元测试：门控、编码、检索、遗忘、间隔重复。"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest

from memagent import settings
from memagent.adapters import llm
from memagent.attention import attention_gate, score_by_rules
from memagent.core import EpisodicMemory, Event, SemanticFact
from memagent.core.vectors import cosine, hash_embed
from memagent.encoding import encode_episodic, extract_semantic_facts
from memagent.forgetting import run_forgetting
from memagent.learning import SpacedRepetition
from memagent.pipeline import ingest_event
from memagent.retrieval import build_context, retrieve
from memagent.storage import SqliteStore


class TestUtils(unittest.TestCase):
    def test_cosine_similar(self):
        a = [1.0, 0.0, 0.0]
        b = [1.0, 0.0, 0.0]
        self.assertAlmostEqual(cosine(a, b), 1.0)

    def test_cosine_orthogonal(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        self.assertAlmostEqual(cosine(a, b), 0.0)

    def test_hash_embed_dim(self):
        self.assertEqual(len(hash_embed("你好世界")), settings.EMBED_FALLBACK_DIM)

    def test_cosine_rejects_non_finite_values(self):
        self.assertEqual(cosine([1.0, float("nan")], [1.0, 0.0]), 0.0)
        self.assertEqual(cosine([1.0, float("inf")], [1.0, 0.0]), 0.0)
        self.assertEqual(cosine("10", [1.0, 0.0]), 0.0)

    def test_hash_embed_requires_positive_dimension(self):
        with self.assertRaises(ValueError):
            hash_embed("x", 0)
        with self.assertRaises(ValueError):
            hash_embed("x", -1)
        with self.assertRaises(TypeError):
            hash_embed(123, 8)


class TestAttention(unittest.TestCase):
    def test_explicit_instruction_scores_high(self):
        e = Event(content="以后请记住我的回答要正式")
        self.assertGreaterEqual(score_by_rules(e), settings.WRITE_THRESHOLD)

    def test_small_talk_scores_low(self):
        e = Event(content="今天天气不错")
        self.assertLess(score_by_rules(e), settings.WRITE_THRESHOLD)

    def test_gate_sets_importance(self):
        e = attention_gate(Event(content="以后回答用正式风格"), use_llm=False)
        self.assertGreater(e.importance, 0)

    def test_gate_floors_explicit_types(self):
        """显式声明类型不受低分拦截：门控过滤观察，不过滤用户点名的记忆。"""
        e = attention_gate(Event(content="算了，就这样吧", type="preference_statement"),
                           use_llm=False)
        self.assertGreaterEqual(e.importance, settings.WRITE_THRESHOLD)
        e2 = attention_gate(Event(content="今天天气不错", type="observation"), use_llm=False)
        self.assertLess(e2.importance, settings.WRITE_THRESHOLD)


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db = os.path.join(self.tmp, "test.db")
        self.store = SqliteStore(self.db)

    def tearDown(self):
        self.store.close()

    def test_episodic_crud(self):
        mem = encode_episodic(Event(content="用户希望回答风格正式", importance=0.9))
        mem_id = self.store.episodic.add(mem)
        loaded = self.store.episodic.get(mem_id)
        self.assertEqual(loaded.summary, mem.summary)
        self.assertEqual(loaded.status, "active")

    def test_semantic_upsert_dedup(self):
        f = SemanticFact(entity="user", relation="prefers", value="formal", confidence=0.8)
        f.embedding = llm.embed("user prefers formal")
        id1, created1 = self.store.semantic.upsert(f)
        f2 = SemanticFact(entity="user", relation="prefers", value="formal", confidence=0.9)
        f2.embedding = llm.embed("user prefers formal")
        id2, created2 = self.store.semantic.upsert(f2)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(id1, id2)

    def test_conflict_detection(self):
        f1 = SemanticFact(entity="user", relation="style", value="casual", confidence=0.7)
        self.store.semantic.upsert(f1)
        conflicts = self.store.semantic.find_conflicts("user", "style", "formal")
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].value, "casual")

    def test_default_database_path_is_resolved_when_store_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "runtime.db")
            previous = settings.DB_PATH
            settings.DB_PATH = path
            try:
                store = SqliteStore()
                self.assertEqual(store.db_path, path)
                store.close()
                store.close()
            finally:
                settings.DB_PATH = previous

    def test_store_context_manager_closes_connection(self):
        with tempfile.TemporaryDirectory() as tmp:
            with SqliteStore(os.path.join(tmp, "context.db")) as store:
                self.assertIsNotNone(store.conn)
            self.assertIsNone(store.conn)


class TestRetriever(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "test.db"))

    def tearDown(self):
        self.store.close()

    def test_retrieve_and_reinforce(self):
        e1 = Event(content="用户偏好正式、结构化回答风格", importance=0.9)
        m1 = encode_episodic(e1)
        s1 = self.store.episodic.add(m1)
        hits = retrieve(self.store, "用户喜欢什么风格", top_k=3)
        self.assertTrue(any(h.id == s1 for h in hits))
        reinforced = self.store.episodic.get(s1)
        self.assertGreater(reinforced.access_count, 0)
        self.assertGreaterEqual(reinforced.strength, m1.strength)

    def test_build_context(self):
        hits = retrieve(self.store, "风格", top_k=1)
        ctx = build_context(hits)
        self.assertIsInstance(ctx, str)


class TestForgetting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "test.db"))

    def tearDown(self):
        self.store.close()

    def test_low_strength_archives(self):
        from memagent.core import EpisodicMemory
        mem = EpisodicMemory(summary="很久以前的一条琐碎记录", importance=0.1,
                             strength=0.05, created_at="2020-01-01T00:00:00+00:00")
        self.store.episodic.add(mem)
        run_forgetting(self.store)
        archived = [m for m in self.store.episodic.fetch(status="archived", limit=100)]
        self.assertGreaterEqual(len(archived), 1)


class TestSpacedRepetition(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "test.db"))
        self.sr = SpacedRepetition(self.store.conn)

    def tearDown(self):
        self.store.close()

    def test_review_success_increases_interval(self):
        r1 = self.sr.review(1, quality=5)
        r2 = self.sr.review(1, quality=5)
        self.assertGreater(r2["interval_days"], r1["interval_days"])

    def test_review_fail_resets(self):
        self.sr.review(1, quality=5)
        r2 = self.sr.review(1, quality=0)
        self.assertEqual(r2["repetitions"], 0)
        self.assertEqual(r2["interval_days"], 1)


class TestRelationAlias(unittest.TestCase):
    """LLM 抽取的 relation 窄别名归一：在线/离线口径接平，版本链不断裂。

    V1.7.3 多轮实测翻车：turn1 显式偏好存 [user] prefers，turn10 改偏好被 LLM
    写成 [user] 回答偏好——不同键互不冲突不取代，两条矛盾偏好同时 active。
    """

    def test_llm_relation_drift_normalized(self):
        from unittest import mock
        from memagent.adapters import llm
        raw = '[{"entity": "user", "relation": "回答偏好", "value": "简洁为主,先给结论", "confidence": 0.9}]'
        with mock.patch.object(llm, "llm_available", return_value=True),                 mock.patch.object(llm, "chat", return_value=raw):
            facts = extract_semantic_facts(Event(type="preference_statement",
                                                 content="把我的回答偏好改成简洁为主", source="user"))
        self.assertTrue(facts)
        self.assertEqual(facts[0].relation, "prefers", "自由 relation 须归一到 prefers")

    def test_unknown_relation_not_forced(self):
        from unittest import mock
        from memagent.adapters import llm
        raw = '[{"entity": "猫", "relation": "毛色", "value": "黑白花", "confidence": 0.8}]'
        with mock.patch.object(llm, "llm_available", return_value=True),                 mock.patch.object(llm, "chat", return_value=raw):
            facts = extract_semantic_facts(Event(type="observation",
                                                 content="我家的猫是黑白花色", source="user"))
        self.assertTrue(facts)
        self.assertEqual(facts[0].relation, "毛色", "不在别名表里的自由 relation 不强行归一（宁窄勿宽）")



# P0-4 前的 episodic 表结构（无 arousal/category/source 列），用于旧库自动补列测试
# （照抄 test_e2_emotion.TestArousalMigration 的旧库构造方式）
_LEGACY_EPISODIC_DDL = """
CREATE TABLE episodic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL,
    context TEXT DEFAULT '',
    action TEXT DEFAULT '',
    outcome TEXT DEFAULT '',
    importance REAL DEFAULT 0,
    created_at TEXT NOT NULL,
    access_count INTEGER DEFAULT 0,
    last_access_at TEXT DEFAULT '',
    strength REAL DEFAULT 0,
    status TEXT DEFAULT 'active',
    embedding TEXT DEFAULT '[]',
    source_ids TEXT DEFAULT '[]',
    summarized_by INTEGER DEFAULT 0,
    is_summary INTEGER DEFAULT 0
);
"""


class TestSourceColumn(unittest.TestCase):
    """P0-4 情景记忆来源列：Event.source 编码透传落库（记录"这条记忆是谁说的"）。

    防复发基础设施：事后可按来源圈定清理范围。红线：检索/注入暂不消费此列
    （P1-5 启用），本组测试只验证存储透传、旧库升级与 round-trip。
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))

    def tearDown(self):
        self.store.close()

    def test_ingest_source_passthrough(self):
        # 新写入行 source 透传：与 Event.source 一致（user / assistant 两侧各证一条）
        r_asst = ingest_event(self.store, "识图要用 base64 内联而不是 URL", source="assistant",
                              type="experience", task_context="识图任务", use_llm=False)
        r_user = ingest_event(self.store, "请记住：我的回答要正式",
                              type="preference_statement", use_llm=False)
        self.assertEqual(self.store.episodic.get(r_asst["episodic_id"]).source, "assistant")
        self.assertEqual(self.store.episodic.get(r_user["episodic_id"]).source, "user")

    def test_source_roundtrip_add_get_update(self):
        # add -> get -> update -> get：source 往返不丢（update 只保证字段完整，不改语义）
        mem = EpisodicMemory(summary="来源往返样本", source="tool")
        mid = self.store.episodic.add(mem)
        self.assertEqual(self.store.episodic.get(mid).source, "tool")
        mem.access_count += 1
        self.store.episodic.update(mem)
        self.assertEqual(self.store.episodic.get(mid).source, "tool")

    def test_legacy_db_source_migration(self):
        # 旧库无 source 列：打开自动补列，存量行 source='unknown'（不可追溯，诚实标注），
        # 升级后新写入正常携带真实来源；重开不重复加列（幂等）
        db = os.path.join(self.tmp, "legacy.db")
        conn = sqlite3.connect(db)
        conn.executescript(_LEGACY_EPISODIC_DDL)
        conn.execute("INSERT INTO episodic (summary, created_at) "
                     "VALUES ('旧记忆', '2024-01-01T00:00:00+00:00')")
        conn.commit()
        conn.close()
        store = SqliteStore(db)  # 打开即触发 _ensure_columns 补列
        try:
            cols = {r["name"] for r in store.conn.execute("PRAGMA table_info(episodic)")}
            self.assertIn("source", cols)
            legacy = store.episodic.fetch()[0]
            self.assertEqual(legacy.source, "unknown", "存量行不可追溯，默认 'unknown'")
            r = ingest_event(store, "请记住：升级后的新偏好", use_llm=False)
            self.assertEqual(store.episodic.get(r["episodic_id"]).source, "user")
        finally:
            store.close()
        # 幂等：重开不重复加列
        reopened = SqliteStore(db)
        try:
            n = sum(1 for r in reopened.conn.execute("PRAGMA table_info(episodic)")
                    if r["name"] == "source")
            self.assertEqual(n, 1)
        finally:
            reopened.close()


if __name__ == "__main__":
    unittest.main()
