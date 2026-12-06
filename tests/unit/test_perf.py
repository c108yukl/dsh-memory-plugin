"""性能关键路径的回归测试：批量嵌入、短文本摘要跳过、窄列余弦检索、WAL。"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters.llm import CloudClient
from memagent.adapters import llm
from memagent.consolidation.cluster import cluster_episodes
from memagent.core import EpisodicMemory, Event, SemanticFact
from memagent.core.text import SubstringMatcher
from memagent.core.vectors import hash_embed
from memagent.encoding.episodic_encoder import encode_episodic
from memagent.encoding.procedural_extractor import extract_skills
from tests._stubs import offline_mode
from memagent.pipeline import ingest_event
from memagent.retrieval.activation import build_entity_graph
from memagent.storage import SqliteStore
from memagent.storage import vector_search

_FACTS_JSON = (
    '[{"entity":"project","relation":"stack","value":"python 3.12","confidence":0.9},'
    ' {"entity":"project","relation":"storage","value":"todos.json","confidence":0.9},'
    ' {"entity":"project","relation":"constraint","value":"only stdlib","confidence":0.9},'
    ' {"entity":"project","relation":"command","value":"add/list/done","confidence":0.9},'
    ' {"entity":"project","relation":"progress","value":"add and list done","confidence":0.9}]'
)


def test_substring_matcher_matches_literal_overlap_and_suffixes():
    patterns = ["", "雨", "雨云", "云", "云服务", "编程", "😀云", "Cloud", "a.a", "aa", "aaa"]
    matcher = SubstringMatcher(patterns)
    for text in ("雨云与😀云服务", "Cloud cloud AAA a.aaaa", "编程与云", "", "aaa"):
        assert set(matcher.matches(text)) == {pattern for pattern in patterns if pattern and pattern in text}


def test_recall_graph_projects_facts_without_decoding_vectors(tmp_path):
    with SqliteStore(str(tmp_path / "graph.db")) as store:
        store.aliases.add("云服务", "雨云")
        store.semantic.upsert(SemanticFact(entity="项目", relation="托管", value="采用云服务",
                                           embedding=[1, 0]))
        store.semantic.upsert(SemanticFact(entity="雨云", relation="位置", value="香港",
                                           embedding=[0, 1]))
        graph = build_entity_graph(store)
        with mock.patch("memagent.memory.semantic.decode_embedding", side_effect=AssertionError):
            lightweight = build_entity_graph(store, include_embedding=False)
        assert graph.edges == lightweight.edges == {"项目": {"雨云"}, "雨云": {"项目"}}
        assert lightweight.entities_in("测试云服务和雨云") == {"雨云"}
        assert lightweight.activate({"雨云": 0.9, "云服务": 0.5})["雨云"] == 0.9


def test_clusters_preserve_connectivity_and_stable_split_with_mixed_vectors():
    embeddings = [[1e308, 0], [0.8, 0.6], [0.28, 0.96], [1.0], [float("nan"), 1], []]
    episodes = [EpisodicMemory(id=i, embedding=embedding) for i, embedding in enumerate(embeddings)]
    groups = cluster_episodes(episodes, min_similarity=0.75, max_size=3)
    assert [[episode.id for episode in group] for group in groups] == [[0, 1, 2], [3], [4], [5]]
    groups = cluster_episodes(episodes, min_similarity=0.75, max_size=2)
    assert [[episode.id for episode in group] for group in groups] == [[0, 1], [2], [3], [4], [5]]


class PropertiesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_wal_enabled(self):
        store = SqliteStore(os.path.join(self.tmp.name, "wal.db"))
        self.addCleanup(store.close)
        mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual("wal", str(mode).lower())

    def test_wal_can_be_disabled_for_strict_durability(self):
        with mock.patch.object(settings, "SQLITE_WAL", False), \
             mock.patch.object(settings, "SQLITE_SYNCHRONOUS", "FULL"):
            store = SqliteStore(os.path.join(self.tmp.name, "delete.db"))
            self.addCleanup(store.close)
            mode = store.conn.execute("PRAGMA journal_mode").fetchone()[0]
            sync = store.conn.execute("PRAGMA synchronous").fetchone()[0]
        self.assertEqual("delete", str(mode).lower())
        self.assertEqual(2, int(sync))  # FULL = 2

    def test_write_path_batches_fact_embeddings(self):
        store = SqliteStore(os.path.join(self.tmp.name, "batch.db"))
        self.addCleanup(store.close)
        embed_calls, batch_calls = [], []

        def fake_embed(text):
            embed_calls.append(text)
            return hash_embed(text, settings.EMBED_FALLBACK_DIM)

        def fake_embed_many(texts):
            batch_calls.append(list(texts))
            return [hash_embed(t, settings.EMBED_FALLBACK_DIM) for t in texts]

        def fake_chat(prompt, *a, **k):
            if "重要性" in prompt:
                return "0.9"
            if "情感" in prompt:
                return '{"valence": 0, "arousal": 0}'
            if "抽取" in prompt:
                return _FACTS_JSON
            return None

        with mock.patch.object(settings, "DECISION_ENABLED", False), \
             mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", side_effect=fake_chat), \
             mock.patch.object(llm, "embed", side_effect=fake_embed), \
             mock.patch.object(llm, "embed_many", side_effect=fake_embed_many):
            result = ingest_event(store, "记录项目约定", use_llm=True)

        self.assertEqual(5, len(result["facts"]))
        self.assertEqual(1, len(embed_calls), "事件向量只算一次（working/情景复用）")
        self.assertEqual(1, len(batch_calls), "5 条事实必须合并成一次批量嵌入")
        self.assertEqual(5, len(batch_calls[0]))

    def test_short_event_skips_summary_call(self):
        calls = []
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", side_effect=lambda p, *a, **k: calls.append(p) or "摘要"), \
             mock.patch.object(llm, "embed",
                              side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)):
            mem = encode_episodic(Event(content="短句：记住用分点", importance=0.9))
        self.assertEqual("短句：记住用分点", mem.summary)
        self.assertEqual([], calls, "短文本不该再花一次摘要调用")

    def test_long_event_uses_summary(self):
        long_text = "这" * (settings.SUMMARY_MIN_CHARS + 1)
        with mock.patch.object(llm, "llm_available", return_value=True), \
             mock.patch.object(llm, "chat", return_value="压缩后的摘要"), \
             mock.patch.object(llm, "embed",
                              side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)):
            mem = encode_episodic(Event(content=long_text, importance=0.9))
        self.assertEqual("压缩后的摘要", mem.summary)


class NarrowCosineSearchTest(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.addCleanup(lambda: self._offline.__exit__(None, None, None))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SqliteStore(os.path.join(self.tmp.name, "vec.db"))
        self.addCleanup(self.store.close)

    def test_semantic_cosine_search_does_not_fetch_full_rows(self):
        vec = hash_embed("项目约定", settings.EMBED_FALLBACK_DIM)
        for i in range(3):
            self.store.semantic.upsert(SemanticFact(
                entity="project", relation=f"r{i}", value=f"v{i}",
                confidence=0.9, embedding=vec))
        with mock.patch.object(self.store.semantic, "fetch",
                               side_effect=AssertionError("cosine_search 不该 fetch 整行")):
            hits = self.store.semantic.cosine_search(vec, limit=3)
        self.assertEqual(3, len(hits))
        self.assertTrue(all(score > 0.99 for _, score in hits))

    def test_episodic_cosine_search_does_not_fetch_full_rows(self):
        from memagent.core import EpisodicMemory
        from memagent.core.clock import now_iso
        vec = hash_embed("一次经历", settings.EMBED_FALLBACK_DIM)
        for i in range(2):
            self.store.episodic.add(EpisodicMemory(
                summary=f"经历{i}", importance=0.5, created_at=now_iso(),
                embedding=vec))
        with mock.patch.object(self.store.episodic, "fetch",
                               side_effect=AssertionError("cosine_search 不该 fetch 整行")):
            hits = self.store.episodic.cosine_search(vec, limit=2)
        self.assertEqual(2, len(hits))

    def test_semantic_cache_is_used_and_invalidated_on_reembed(self):
        vec = hash_embed("缓存测试", settings.EMBED_FALLBACK_DIM)
        fact_id, _ = self.store.semantic.upsert(SemanticFact(
            entity="cache", relation="r", value="v", confidence=0.9, embedding=vec))
        with mock.patch.object(vector_search, "_decode", wraps=vector_search._decode) as decode:
            self.store.semantic.cosine_search(vec, limit=1)
            self.store.semantic.cosine_search(vec, limit=1)
            self.assertEqual(1, decode.call_count)
            other = hash_embed("另一段文本", settings.EMBED_FALLBACK_DIM)
            self.store.semantic.update_embedding(fact_id, other)
            hits = dict(self.store.semantic.cosine_search(other, limit=1))
            self.assertGreater(hits[fact_id], 0.99)
            self.assertEqual(2, decode.call_count)


class SkillExtractionShortcutTest(unittest.TestCase):
    def test_plain_observation_skips_skill_llm(self):
        with mock.patch.object(llm, "chat") as chat:
            self.assertEqual([], extract_skills(Event(content="今天天气不错")))
        chat.assert_not_called()

    def test_skill_cue_still_calls_llm(self):
        with mock.patch.object(
                llm, "chat",
                return_value='{"name":"分点回答","trigger":"回答时","policy":"用分点"}'):
            skills = extract_skills(Event(content="以后回答要分点"))
        self.assertEqual(1, len(skills))
        self.assertEqual("分点回答", skills[0].name)


class BatchEmbeddingResponseTest(unittest.TestCase):
    def test_openai_batch_response_restored_by_index(self):
        client = CloudClient(url="https://example.test/v1", api_key="k",
                             model="text-embedding-test", kind="embed")
        fixture = {"data": [
            {"index": 1, "embedding": [2.0, 2.0]},
            {"index": 0, "embedding": [1.0, 1.0]},
        ]}
        with mock.patch.object(client, "_request", return_value=fixture):
            vecs = client.embed_many(["a", "b"])
        self.assertEqual([[1.0, 1.0], [2.0, 2.0]], vecs)

    def test_batch_404_returns_hash_without_per_text_calls(self):
        client = CloudClient(url="https://example.test/v1", api_key="k",
                             model="text-embedding-test", kind="embed")
        with mock.patch.object(client, "_request", return_value=None), \
             mock.patch("memagent.adapters.llm.cloud_client.last_error",
                        return_value="/embeddings HTTP 404 Not Found"), \
             mock.patch.object(client, "embed") as single:
            vecs = client.embed_many(["a", "b"])
        self.assertEqual(2, len(vecs))
        self.assertEqual(settings.EMBED_FALLBACK_DIM, len(vecs[0]))
        single.assert_not_called()


if __name__ == "__main__":
    unittest.main()
