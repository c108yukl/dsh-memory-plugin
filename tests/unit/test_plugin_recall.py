"""plugin_recall：公共召回结果计数与旧后端降级的回归测试。"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import closing
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "py"))

from memagent.adapters import llm  # noqa: E402
from memagent.core.domain import SemanticFact  # noqa: E402
from memagent.settings import EMBED_FALLBACK_DIM  # noqa: E402
from memagent.storage import SqliteStore  # noqa: E402
from plugin_recall import recall  # noqa: E402


def _vec() -> list[float]:
    v = [0.0] * EMBED_FALLBACK_DIM
    v[0] = 1.0
    return v


class TestPluginRecall(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "t.db"))
        self.store.semantic.upsert(SemanticFact(
            entity="project", relation="uses", value="sqlite " * 80,
            confidence=1.0, embedding=_vec(),
        ))

    def tearDown(self):
        self.store.close()

    def test_injected_count_matches_actual_context_budget(self):
        with mock.patch.object(llm, "embed", return_value=_vec()):
            r = recall(self.store, "project", top_k=5, max_chars=1, gate=False)
        self.assertEqual(r["rawCount"], 1)
        self.assertEqual(r["context"], "")
        self.assertEqual(r["injectedCount"], 0,
                         "被 max_chars 裁掉的命中不能算 injected")

    def test_injected_count_when_context_is_kept(self):
        with mock.patch.object(llm, "embed", return_value=_vec()):
            r = recall(self.store, "project", top_k=5, max_chars=8000, gate=False)
        self.assertGreaterEqual(r["rawCount"], 1)
        self.assertGreaterEqual(r["injectedCount"], 1)
        self.assertTrue(r["context"].startswith("- "))

    def test_deferred_field_does_not_borrow_neighboring_value(self):
        self.store.semantic.upsert(SemanticFact(
            entity="青松服务", relation="主区编号",
            value="青松服务的主区编号是MAIN-X7。青松服务的备区编号尚待确认。",
            confidence=1.0, embedding=_vec(),
        ))
        options = {"top_k": 5, "max_chars": 800, "min_vec": 0.55}
        with mock.patch.object(llm, "embed", return_value=_vec()):
            deferred = recall(self.store, "青松服务的备区编号是什么？", **options)
            explicit_search = recall(self.store, "青松服务的备区编号是什么？", gate=False, **options)
            primary = recall(self.store, "青松服务的主区编号是什么？", **options)
            self.store.semantic.upsert(SemanticFact(
                entity="青松服务", relation="备区编号", value="青松服务的备区编号是BACKUP-Y6。",
                confidence=1.0, embedding=_vec(),
            ))
            confirmed = recall(self.store, "青松服务的备区编号是什么？", **options)
        self.assertNotIn("MAIN-X7", deferred["context"])
        self.assertIn("MAIN-X7", explicit_search["context"])
        self.assertIn("MAIN-X7", primary["context"])
        self.assertIn("BACKUP-Y6", confirmed["context"])

    def test_old_backend_without_recall_gate_still_recalls(self):
        # 模拟外部旧后端：injector 模块不存在 recall_gate 这个公开入口。
        with mock.patch.object(llm, "embed", return_value=_vec()), \
                mock.patch.dict(sys.modules, {"memagent.agent.injector": None}):
            r = recall(self.store, "project", top_k=5, max_chars=8000, gate=True)
        self.assertGreaterEqual(r["injectedCount"], 1)
        self.assertTrue(r["context"])

    def test_diagnostics_expose_injected_and_skip_reason(self):
        with mock.patch.object(llm, "embed", return_value=_vec()):
            kept = recall(self.store, "project", top_k=5, max_chars=8000, gate=False)
            dropped = recall(self.store, "project", top_k=5, max_chars=1, gate=False)
        self.assertEqual(kept["diagnostics"]["candidates"], kept["rawCount"])
        self.assertEqual(kept["diagnostics"]["injected"], kept["injectedCount"])
        self.assertTrue(kept["hits"][0]["injected"])
        self.assertFalse(kept["hits"][0]["truncated"])
        self.assertIsNone(kept["hits"][0]["skipReason"])
        self.assertEqual(dropped["diagnostics"]["injected"], 0)
        self.assertFalse(dropped["hits"][0]["injected"])
        self.assertEqual(dropped["hits"][0]["skipReason"], "min_line")


if __name__ == "__main__":
    unittest.main()
