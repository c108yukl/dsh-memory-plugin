"""task-8 维护迁移可靠性：嵌入模型身份/维度、每向量来源、覆盖率与失败判据。

覆盖四个明确场景（全部用 mock llm.embed 确定性模拟，零网络）：
  · 全失败    —— 不得写 ok、不得改写任何向量；
  · 部分失败  —— 只能 partial，失败行保留旧来源标签，可幂等重试收敛；
  · 同维不同模型 —— dry-run 能识别（指纹变化），检索闸门禁止旧模型向量参与比较；
  · 全部成功  —— ok + 覆盖率 1.0 + 每个向量都有来源记录 + apply 前备份。
另外覆盖「服务静默退哈希兜底」不得被当成成功写入（旧实现的核心盲区）。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.core import EpisodicMemory, SemanticFact
from memagent.core.vectors import hash_embed
from memagent.maintenance import _EMBED_PROBES, reembed
from memagent.storage import SqliteStore
from memagent.storage.vector_search import (
    get_vector_model_state,
    vector_provenance_map,
)


def _vec(text: str, dim: int = 8, salt: str = "") -> list[float]:
    return hash_embed(salt + text, dim)


class ReembedIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        self.addCleanup(self.store.close)

    # ---- helpers ---------------------------------------------------------
    def _seed(self):
        e1 = self.store.episodic.add(EpisodicMemory(
            summary="第一条旧记忆", embedding=hash_embed("第一条旧记忆", 64)))
        e2 = self.store.episodic.add(EpisodicMemory(
            summary="第二条旧记忆", embedding=[0.5] * 4))
        f1, _ = self.store.semantic.upsert(SemanticFact(
            entity="user", relation="prefers", value="formal",
            confidence=0.9, embedding=[0.5] * 4))
        return e1, e2, f1

    def _run(self, embed_fn, dry_run: bool, backend: str = "hash") -> dict:
        with mock.patch.object(llm, "embed", side_effect=embed_fn), \
                mock.patch.object(llm, "embed_backend", return_value=backend):
            return reembed(self.store, dry_run=dry_run)

    def _migration_rows(self):
        return self.store.conn.execute(
            "SELECT name, status, affected_rows, backup_path, detail FROM migration_log "
            "WHERE name='reembed' ORDER BY id").fetchall()

    def _episodic_embeddings(self) -> dict[int, list[float]]:
        return {row.id: row.embedding
                for row in self.store.episodic.fetch(status="active", limit=100)}

    def _epoch_counts(self) -> dict[str, int]:
        tables = ("episodic", "semantic", "meta", "migration_log",
                  "vector_provenance", "vector_model_state")
        return {table: self.store.conn.execute(
            f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in tables}

    # ---- 全部成功 --------------------------------------------------------
    def test_full_success_identifies_model_and_records_provenance(self):
        e1, e2, f1 = self._seed()
        # 先用旧向量检索一次（把旧向量放进逐行缓存），验证迁移后缓存被版本触发器失效
        old_hits = dict(self.store.episodic.cosine_search(
            hash_embed("第一条旧记忆", 64), limit=10))
        self.assertAlmostEqual(old_hits[e1], 1.0, places=6)

        report = self._run(lambda text: _vec(text, 8), dry_run=False)

        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["embedded"], 3)
        self.assertEqual(report["failed_count"], 0)
        self.assertEqual(report["coverage"], 1.0)
        self.assertFalse(report["mixed_models"])
        self.assertFalse(report["retry_needed"])
        # 目标身份/维度被真实探测出来
        self.assertEqual(report["target_dim"], 8)
        self.assertEqual(report["target_backend"], "hash")
        self.assertTrue(report["target_model"])
        self.assertTrue(report["target_fingerprint"])
        self.assertEqual(report["target_identity"],
                         f"{report['target_model']}@8#{report['target_fingerprint']}")
        # 旧字段保持兼容（CLI 仍按这些键出报告）
        self.assertTrue(report["dim_consistent"])
        self.assertEqual(report["episodic_dims_after"], {8: 2})
        self.assertEqual(report["semantic_dims_after"], {8: 1})

        # apply 前备份：备份里还是迁移前的旧向量
        self.assertTrue(os.path.exists(report["backup_path"]))
        snapshot = SqliteStore(report["backup_path"])
        try:
            self.assertEqual(len(snapshot.episodic.get(e1).embedding), 64)
        finally:
            snapshot.close()

        # 每个向量都记录了模型来源，且与目标身份一致
        for kind, ids in (("episodic", (e1, e2)), ("semantic", (f1,))):
            provenance = vector_provenance_map(self.store.conn, kind)
            for memory_id in ids:
                self.assertEqual(provenance[memory_id]["model"], report["target_model"])
                self.assertEqual(provenance[memory_id]["dim"], 8)
                self.assertEqual(provenance[memory_id]["fingerprint"],
                                 report["target_fingerprint"])
        for kind, total in (("episodic", 2), ("semantic", 1)):
            state = get_vector_model_state(self.store.conn, kind)
            self.assertEqual((state["status"], state["total"], state["covered"]),
                             ("ok", total, total))

        log = self._migration_rows()[-1]
        self.assertEqual((log["status"], log["affected_rows"]), ("ok", 3))

        # 迁移后的新向量立即生效（旧缓存必须被 vector_revision 触发器失效）
        new_hits = dict(self.store.episodic.cosine_search(
            _vec("第一条旧记忆", 8), limit=10))
        self.assertAlmostEqual(new_hits[e1], 1.0, places=6)

    # ---- 全失败 ----------------------------------------------------------
    def test_all_embeddings_fail_never_writes_ok(self):
        e1, e2, f1 = self._seed()
        before = self._episodic_embeddings()

        def boom(_text):
            raise RuntimeError("embed service down")

        dry = self._run(boom, dry_run=True)
        self.assertEqual(dry["status"], "error")
        self.assertIsNone(dry["target_model"])
        self.assertTrue(dry["error"])
        self.assertEqual(dry["pending"], 3)
        self.assertEqual(len(self._migration_rows()), 0, "dry-run 不写迁移日志")

        report = self._run(boom, dry_run=False)
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["embedded"], 0)
        self.assertEqual(report["failed_count"], 3)
        self.assertEqual(report["coverage"], 0.0)
        self.assertTrue(report["retry_needed"])
        self.assertEqual(report["backup_path"], "")
        # 失败不得改写任何向量、不得留下任何来源/状态
        self.assertEqual(self._episodic_embeddings(), before)
        self.assertEqual(vector_provenance_map(self.store.conn, "episodic"), {})
        self.assertIsNone(get_vector_model_state(self.store.conn, "episodic"))
        logs = self._migration_rows()
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["status"], "error")
        self.assertNotEqual(logs[0]["status"], "ok")
        # CLI apply 分支会无条件读这些键：全失败时也必须齐全（不能 KeyError）
        for key in ("embedded", "dim_consistent", "episodic_dims_after",
                    "semantic_dims_after", "failed", "backup_path"):
            self.assertIn(key, report)
        self.assertFalse(report["dim_consistent"])

    def test_single_row_failure_with_uniform_dims_never_ok(self):
        """复现旧 bug 的判据形状：旧向量全部同维、embedded=0 且有 1 条失败时，
        旧实现仍会 dim_consistent=True 并写 migration_log=ok。"""
        self.store.episodic.add(EpisodicMemory(summary="唯一一条", embedding=[0.5] * 4))
        probes = set(_EMBED_PROBES)

        def flaky(text):
            if text in probes:
                return [0.25] * 4
            raise RuntimeError("single row down")

        report = self._run(flaky, dry_run=False)
        self.assertEqual((report["embedded"], report["failed_count"]), (0, 1))
        self.assertEqual(report["status"], "error")
        self.assertTrue(report["dims_single_valued"],
                        "旧 bug 的形状：失败后维度统计仍是单值")
        self.assertFalse(report["dim_consistent"],
                         "维度单值不等于迁移成功——不许报「一致」")
        self.assertEqual(self._migration_rows()[-1]["status"], "error")

    # ---- 部分失败 + 幂等重试 + 同维不同模型 + 检索闸门 -----------------
    def test_partial_failure_partial_status_retry_and_no_silent_mixing(self):
        e1, e2, f1 = self._seed()
        # 第一轮：全部成功，建立模型 A 的完整来源
        first = self._run(lambda text: _vec(text, 8), dry_run=False)
        self.assertEqual(first["status"], "ok")
        identity_a = first["target_identity"]
        vector_a = self.store.episodic.get(e2).embedding

        # 第二轮：同维不同模型（salt 变 ⇒ 指纹变），其中 e2 失败
        def flaky(text):
            if "第二条旧记忆" in text:
                raise RuntimeError("this row always fails")
            return _vec(text, 8, salt="v2")

        report = self._run(flaky, dry_run=False)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["embedded"], 2)
        self.assertEqual(report["failed_count"], 1)
        self.assertAlmostEqual(report["coverage"], 2 / 3)
        self.assertNotEqual(report["target_identity"], identity_a)   # 同维、不同模型
        self.assertTrue(report["mixed_models"])
        self.assertTrue(report["retry_needed"])
        # 旧 bug 的场景：维度恰好仍是单值（同维不同模型），但绝不能报「一致」
        self.assertTrue(report["dims_single_valued"])
        self.assertFalse(report["dim_consistent"])
        self.assertEqual(self._migration_rows()[-1]["status"], "partial")

        # 成功行换成新身份；失败行必须保留旧身份，绝不能被静默打上新标签
        provenance = vector_provenance_map(self.store.conn, "episodic")
        self.assertEqual(provenance[e1]["fingerprint"], report["target_fingerprint"])
        self.assertEqual(provenance[e2]["fingerprint"], first["target_fingerprint"])
        self.assertNotEqual(provenance[e2]["fingerprint"], report["target_fingerprint"])
        self.assertIn(f1, vector_provenance_map(self.store.conn, "semantic"))
        self.assertEqual(self.store.episodic.get(e2).embedding, vector_a,
                         "失败行保留旧向量，不被新模型向量覆盖")

        # 检索闸门：查询来自新模型（维度相同），已知旧模型行被排除出余弦比较
        state = get_vector_model_state(self.store.conn, "episodic")
        self.assertEqual(state["status"], "partial")
        query = _vec("任意查询", 8, salt="v2")
        hits = self.store.episodic.cosine_search(query, limit=10)
        hit_ids = {memory_id for memory_id, _ in hits}
        self.assertIn(e1, hit_ids)
        self.assertNotIn(e2, hit_ids, "已知旧模型向量不得静默参与新查询的余弦比较")

        # dry-run 准确：只剩 1 行待重嵌；零写入（不新增日志/备份/来源变更）
        dry = self._run(lambda text: _vec(text, 8, salt="v2"), dry_run=True)
        self.assertEqual(dry["status"], "dry_run")
        self.assertEqual((dry["pending"], dry["episodic_pending"]), (1, 1))
        self.assertEqual(dry["already_current"], 2)
        self.assertFalse(dry["clean"])
        self.assertEqual(len(self._migration_rows()), 2, "dry-run 不写迁移日志")

        # 重试：只重嵌失败行，收敛到 ok
        retry = self._run(lambda text: _vec(text, 8, salt="v2"), dry_run=False)
        self.assertEqual(retry["status"], "ok")
        self.assertEqual(retry["embedded"], 1)
        self.assertEqual(retry["coverage"], 1.0)
        self.assertFalse(retry["mixed_models"])
        self.assertEqual(get_vector_model_state(self.store.conn, "episodic")["status"], "ok")
        # 收敛后闸门放行：旧失败行已换成新模型向量，可再次被检索
        hit_ids = {memory_id for memory_id, _ in
                   self.store.episodic.cosine_search(query, limit=10)}
        self.assertIn(e2, hit_ids)

        # 第三次（无变化）：幂等 no-op，不再备份，也不重嵌数据行（只探测）
        calls: list[str] = []

        def counting(text):
            calls.append(text)
            return _vec(text, 8, salt="v2")

        third = self._run(counting, dry_run=False)
        self.assertEqual(third["status"], "ok")
        self.assertEqual(third["embedded"], 0)
        self.assertEqual(third["pending"], 0)
        self.assertEqual(third["coverage"], 1.0)
        self.assertEqual(third["backup_path"], "")
        self.assertEqual(calls, list(_EMBED_PROBES),
                         "无待重嵌行时只允许身份探测，不得重嵌已有数据")

    # ---- dry-run 识别同维不同模型且零写入 -------------------------------
    def test_dry_run_detects_same_dim_model_change_without_writing(self):
        self._seed()
        first = self._run(lambda text: _vec(text, 8), dry_run=False)
        backup_dir = os.path.join(self.tmp, "backups")
        backups_before = sorted(os.listdir(backup_dir))
        provenance_before = {kind: vector_provenance_map(self.store.conn, kind)
                             for kind in ("episodic", "semantic")}
        counts_before = self._epoch_counts()

        dry = self._run(lambda text: _vec(text, 8, salt="v2"), dry_run=True)
        self.assertEqual(dry["status"], "dry_run")
        self.assertEqual(dry["target_dim"], first["target_dim"])          # 维度相同
        self.assertNotEqual(dry["target_identity"], first["target_identity"])  # 模型不同
        self.assertEqual(dry["pending"], 3)
        self.assertEqual(dry["coverage"], 0.0)
        self.assertEqual((dry["stale"], dry["unknown"]), (3, 0),
                         "同维换模型的行必须被判为 stale（旧来源），不是 unknown")
        self.assertFalse(dry["clean"])

        # 零写入
        for kind in ("episodic", "semantic"):
            self.assertEqual(vector_provenance_map(self.store.conn, kind),
                             provenance_before[kind])
        self.assertEqual(get_vector_model_state(self.store.conn, "episodic")["status"], "ok")
        self.assertEqual(len(self._migration_rows()), 1)
        self.assertEqual(self._epoch_counts(), counts_before)
        self.assertEqual(sorted(os.listdir(backup_dir)), backups_before)

    # ---- 静默哈希兜底：探测阶段 -----------------------------------------
    def test_probe_hash_fallback_is_refused(self):
        self._seed()
        before = self._episodic_embeddings()
        with mock.patch.object(
                llm, "embed",
                side_effect=lambda text: hash_embed(text, settings.EMBED_FALLBACK_DIM)), \
                mock.patch.object(llm, "embed_backend", return_value="cloud"):
            report = reembed(self.store, dry_run=False)
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["embedded"], 0)
        self.assertIn("兜底", report["error"])
        self.assertEqual(self._episodic_embeddings(), before)
        self.assertEqual(self._migration_rows()[-1]["status"], "error")
        self.assertIsNone(get_vector_model_state(self.store.conn, "episodic"))

    # ---- 静默哈希兜底：逐行阶段（同维兜底不得当成功写入） ----------------
    def test_same_dim_hash_fallback_row_is_failure(self):
        e1, e2, f1 = self._seed()
        probes = set(_EMBED_PROBES)

        def embed(text):
            if text in probes:
                return [0.25] * 8          # 真实后端可用的探针输出
            if "第二条旧记忆" in text:
                return hash_embed(text, 8)  # 与目标同维的哈希兜底向量
            return _vec(text, 8, salt="real")

        with mock.patch.object(settings, "EMBED_FALLBACK_DIM", 8):
            report = self._run(embed, dry_run=False, backend="cloud")

        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["embedded"], 2)
        self.assertEqual(report["failed_count"], 1)
        self.assertIn("兜底", report["failed"][0]["error"])
        # 失败行保留旧向量（4 维），没有被兜底向量替换
        self.assertEqual(len(self.store.episodic.get(e2).embedding), 4)
        self.assertNotIn(e2, vector_provenance_map(self.store.conn, "episodic"))
        self.assertEqual(len(self.store.episodic.get(e1).embedding), 8)

    # ---- 覆盖率口径：pending（试用期）事实也参与检索，必须被覆盖 ---------
    def test_pending_fact_is_part_of_coverage(self):
        self.store.semantic.upsert(SemanticFact(
            entity="user", relation="likes", value="tea", confidence=0.5,
            status="pending"))
        report = self._run(lambda text: _vec(text, 8), dry_run=False)
        self.assertEqual(report["semantic_total"], 1)
        self.assertEqual(report["coverage"], 1.0)
        self.assertEqual(report["status"], "ok")


if __name__ == "__main__":
    unittest.main()
