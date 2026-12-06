# -*- coding: utf-8 -*-
"""Bug 猎人修复轮回归测试（V1.5.2）。

覆盖外部实测报告的 5 个问题：
1. repetition --review 幽灵排期（不校验记忆存在性）
2. --quality 越界污染 SM-2 曲线（CLI choices + review() 双层钳制）
3. retrieve --top-k 负数反向切片（argparse 拒绝 + retriever 钳 0 兜底）
4. embed 网络黑洞挂死（超时收紧 + 连续失败熔断）
5. alias add 重复添加谎报「已添加」（三态反馈）
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import unittest
from argparse import Namespace
from unittest import mock

from memagent import settings
from memagent.adapters import llm as llm_mod
from memagent.adapters.llm.cloud_client import CloudClient
from memagent.core import SemanticFact
from memagent.core.clock import now_iso
from tests._stubs import offline_mode
from memagent.learning.spaced_repetition import SpacedRepetition
from memagent.retrieval import retrieve
from memagent.storage import SqliteStore


def _load_main():
    """按路径加载 main.py（测试包导入路径与项目根解耦）。"""
    spec = importlib.util.spec_from_file_location(
        "main_cli", os.path.join(settings.BASE_DIR, "main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BugfixCliTest(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        self.main = _load_main()

    def tearDown(self):
        self.store.close()
        self._offline.__exit__(None, None, None)

    def _add_fact(self, value: str) -> int:
        fact = SemanticFact(entity="user", relation="prefers", value=value,
                            confidence=0.9, valid_from=now_iso())
        fact_id, _created = self.store.semantic.upsert(fact)
        return fact_id

    # ---- #1 幽灵排期 ----
    def test_ghost_review_rejected(self):
        rc = self.main.cmd_repetition(self.store, Namespace(review=9999, quality=4))
        self.assertEqual(rc, 1)
        row = SpacedRepetition(self.store.conn).status_row(9999)
        self.assertIsNone(row, "不存在的记忆 id 不得进入排期表")

    def test_review_zero_id_also_validated(self):
        rc = self.main.cmd_repetition(self.store, Namespace(review=0, quality=4))
        self.assertEqual(rc, 1, "--review 0 不能因 falsy 被静默跳过")

    def test_real_fact_review_accepted(self):
        fid = self._add_fact("回答用中文")
        rc = self.main.cmd_repetition(self.store, Namespace(review=fid, quality=4))
        self.assertEqual(rc, 0)
        self.assertIsNotNone(SpacedRepetition(self.store.conn).status_row(fid))

    # ---- #2 quality 越界 ----
    def test_quality_clamped_high(self):
        sr = SpacedRepetition(self.store.conn)
        r = sr.review(1, quality=99)  # 钳为 5：成功回忆路径
        self.assertEqual(r["repetitions"], 1)

    def test_quality_clamped_negative(self):
        sr = SpacedRepetition(self.store.conn)
        sr.review(1, quality=4)
        r = sr.review(1, quality=-3)  # 钳为 0：失败路径，重置
        self.assertEqual(r["repetitions"], 0)
        self.assertEqual(r["interval_days"], settings.SM2_MIN_INTERVAL)

    def test_cli_rejects_out_of_range_quality(self):
        p = subprocess.run([sys.executable, "main.py", "repetition",
                            "--review", "1", "--quality", "9"],
                           cwd=settings.BASE_DIR, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, "argparse choices 应拒绝越界 quality")

    # ---- #3 负数 top-k ----
    def test_cli_rejects_non_positive_top_k(self):
        p = subprocess.run([sys.executable, "main.py", "retrieve", "x", "--top-k", "-3"],
                           cwd=settings.BASE_DIR, capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, "负数 top-k 应在入口被拒绝")

    def test_retriever_clamps_negative_top_k(self):
        self._add_fact("回答用中文")
        hits = retrieve(self.store, "回答", top_k=-3)  # API 层兜底：负数钳 0
        self.assertEqual(hits, [], "负数 top_k 不得变成反向切片")

    # ---- #5 alias 三态反馈 ----
    def test_alias_add_three_states(self):
        rc = self.main.cmd_alias(self.store, Namespace(alias_cmd="add",
                                                       alias="老板", canonical="user"))
        self.assertEqual(rc, 0)  # 新增
        rc = self.main.cmd_alias(self.store, Namespace(alias_cmd="add",
                                                       alias="老板", canonical="user"))
        self.assertEqual(rc, 0)  # 幂等：已存在且一致（重复添加不得谎报「已添加」）
        rc = self.main.cmd_alias(self.store, Namespace(alias_cmd="add",
                                                       alias="老板", canonical="别的实体"))
        self.assertEqual(rc, 1)  # 冲突：指向不同实体
        rows = self.store.aliases.fetch_all()
        self.assertEqual(len(rows), 1)


class EmbedBreakerTest(unittest.TestCase):
    """#4 熔断器：用独立模块实例测真实 embed()，绕开测试包级 mock。"""

    @staticmethod
    def _fresh_llm():
        spec = importlib.util.spec_from_file_location("llm_fresh", llm_mod.__file__)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_consecutive_failures_open_breaker(self):
        fresh = self._fresh_llm()
        client = CloudClient(kind="embed")
        hash_dim_vec = [0.01] * settings.EMBED_FALLBACK_DIM  # 模拟云端失败退哈希
        with mock.patch.object(client, "embed", return_value=hash_dim_vec):
            fresh._cache["embed"].update(client=client, probed=True, at=time.monotonic())
            fresh._embed_failures["count"] = 0

            v1 = fresh.embed("a")
            self.assertEqual(len(v1), settings.EMBED_FALLBACK_DIM)
            self.assertIsNotNone(fresh._cache["embed"]["client"], "首次失败不熔断")

            fresh.embed("b")
            self.assertIsNone(fresh._cache["embed"]["client"],
                              "连续两次失败后熔断：嵌入槽置空")

            t0 = time.monotonic()
            v3 = fresh.embed("c")  # 熔断期：直接哈希，不触碰任何客户端
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertEqual(len(v3), settings.EMBED_FALLBACK_DIM)

    def test_success_resets_failure_counter(self):
        fresh = self._fresh_llm()
        client = CloudClient(kind="embed")
        real_vec = [0.01] * 1024  # bge-m3 维度：成功信号
        with mock.patch.object(client, "embed", return_value=real_vec):
            fresh._cache["embed"].update(client=client, probed=True, at=time.monotonic())
            fresh._embed_failures["count"] = 1  # 预置一次失败
            fresh.embed("a")  # 成功 → 清零
            self.assertEqual(fresh._embed_failures["count"], 0)
            self.assertIsNotNone(fresh._cache["embed"]["client"])


if __name__ == "__main__":
    unittest.main()
