"""本地会话缓存库与 AgentLoop 会话恢复测试。"""
from __future__ import annotations

import os
import tempfile
import unittest

from memagent.agent.loop import AgentLoop
from tests._stubs import offline_mode
from memagent.storage import SessionStore, SqliteStore


class SessionStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SessionStore(os.path.join(self.tmp.name, "sessions.db"))
        self.addCleanup(self.store.close)

    def test_create_list_rename_delete(self):
        s = self.store.create("初始会话")
        self.assertEqual("初始会话", s["title"])
        self.assertEqual(1, self.store.count())
        self.store.rename(s["id"], "改名")
        self.assertEqual("改名", self.store.get(s["id"])["title"])
        self.assertEqual(1, len(self.store.list()))
        self.assertTrue(self.store.delete(s["id"]))
        self.assertIsNone(self.store.get(s["id"]))
        self.assertEqual(0, self.store.count())

    def test_append_autotitle_and_order(self):
        s = self.store.create()
        self.store.append(s["id"], "user", "帮我记住：项目只用标准库")
        self.store.append(s["id"], "assistant", "好的")
        got = self.store.get(s["id"])
        self.assertIn("项目只用标准库", got["title"])
        msgs = self.store.messages(s["id"])
        self.assertEqual(["user", "assistant"], [m["role"] for m in msgs])
        self.assertEqual("好的", msgs[-1]["content"])

    def test_invalid_id_rejected(self):
        for bad in ("../x", "a/b", "", "x" * 65):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.store.get(bad)

    def test_delete_is_scoped(self):
        a = self.store.create()
        b = self.store.create()
        self.store.append(a["id"], "user", "a")
        self.store.append(b["id"], "user", "b")
        self.store.delete(a["id"])
        self.assertEqual(1, len(self.store.messages(b["id"])))
        self.assertEqual(0, len(self.store.messages(a["id"])))


class AgentSessionTest(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.addCleanup(lambda: self._offline.__exit__(None, None, None))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SqliteStore(os.path.join(self.tmp.name, "memory.db"))
        self.addCleanup(self.store.close)
        self.sessions = SessionStore(os.path.join(self.tmp.name, "sessions.db"))
        self.addCleanup(self.sessions.close)

    def test_turn_persists_and_restores_history(self):
        loop = AgentLoop(self.store, use_llm=False, session_store=self.sessions,
                         session_id="s-test", responder=lambda p: "回答")
        turn = loop.turn("第一轮")
        self.assertEqual("回答", turn.assistant_text)
        msgs = self.sessions.messages("s-test")
        self.assertEqual(["user", "assistant"], [m["role"] for m in msgs])
        self.assertEqual("第一轮", msgs[0]["content"])

        again = AgentLoop(self.store, use_llm=False, session_store=self.sessions,
                          session_id="s-test", responder=lambda p: "第二轮回答")
        self.assertEqual(1, len(again.history), "新进程应恢复上一轮历史")
        self.assertEqual("第一轮", again.history[0].user_text)
        again.turn("第二轮")
        self.assertEqual(4, len(self.sessions.messages("s-test")))

    def test_new_session_id_is_generated(self):
        loop = AgentLoop(self.store, use_llm=False, session_store=self.sessions)
        self.assertTrue(loop.session_id.startswith("s-"))
        self.assertIsNotNone(self.sessions.get(loop.session_id))


if __name__ == "__main__":
    unittest.main()
