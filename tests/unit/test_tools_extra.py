"""工具权限模式 / 按行读写 / 网页抓取 / 沙盒命令的回归测试。"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import web_client
from memagent.agent.toolkit import (
    ToolCall,
    ToolContext,
    build_tools_prompt,
    execute_tool,
)
from tests._stubs import offline_mode
from memagent.storage import SqliteStore


class ToolsTestBase(unittest.TestCase):
    def setUp(self):
        self._offline = offline_mode()
        self._offline.__enter__()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SqliteStore(os.path.join(self.tmp.name, "t.db"))
        self.addCleanup(self.store.close)
        self.cwd = mock.patch.object(settings, "SANDBOX_CWD", self.tmp.name)
        self.cwd.start()
        self.addCleanup(self.cwd.stop)

    def ctx(self, mode: str) -> ToolContext:
        return ToolContext(store=self.store, access_mode=mode)

    def call(self, mode: str, name: str, **args):
        return execute_tool(self.store, ToolCall(name, args), self.ctx(mode))


class AccessModeTest(ToolsTestBase):
    def test_read_only_denies_write_tools(self):
        for name, args in (("write_file", {"path": "a.txt", "content": "x"}),
                           ("edit_file_lines", {"path": "a.txt", "start_line": 1,
                                                "end_line": 0, "content": "x"}),
                           ("memory_remember", {"content": "经验", "type": "experience"}),
                           ("run_command", {"command": "whoami"})):
            with self.subTest(name=name):
                res = self.call("read_only", name, **args)
                self.assertFalse(res.ok)
                self.assertIn("只读", res.text)
                self.assertIn("未执行", res.text)

    def test_auto_allows_workspace_write_but_denies_destructive(self):
        res = self.call("auto", "write_file", path="a.txt", content="hello\n")
        self.assertTrue(res.ok, res.text)
        res = self.call("auto", "memory_archive", id=1, kind="semantic")
        self.assertFalse(res.ok)
        self.assertIn("自动检查", res.text)

    def test_full_allows_destructive_tool(self):
        # 不真的归档：不存在的 id 会走 handler 并返回业务错误，证明确实放行到 handler
        res = self.call("full", "memory_archive", id=999999, kind="semantic")
        self.assertFalse(res.ok)
        self.assertNotIn("当前模式", res.text)

    def test_prompt_filters_by_mode(self):
        ro = build_tools_prompt("read_only")
        self.assertIn("read_file", ro)
        self.assertIn("web_fetch", ro)
        self.assertNotIn("write_file", ro)
        self.assertNotIn("memory_remember", ro)
        af = build_tools_prompt("auto")
        self.assertIn("write_file", af)
        self.assertNotIn("memory_forget", af)
        self.assertIn("memory_forget", build_tools_prompt("full"))


class LineFileToolsTest(ToolsTestBase):
    def _seed(self) -> str:
        path = os.path.join(self.tmp.name, "sample.py")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("line1\nline2\nline3\nline4\n")
        return path

    def test_read_file_line_range(self):
        self._seed()
        res = self.call("read_only", "read_file", path="sample.py",
                        start_line=2, end_line=3)
        self.assertTrue(res.ok, res.text)
        self.assertIn("2: line2", res.text)
        self.assertIn("3: line3", res.text)
        self.assertNotIn("line4", res.text)
        self.assertIn("共 4 行", res.text)

    def test_edit_replace_insert_delete(self):
        self._seed()
        res = self.call("auto", "edit_file_lines", path="sample.py",
                        start_line=2, end_line=3, content="new2\nnew3")
        self.assertTrue(res.ok, res.text)
        res = self.call("auto", "edit_file_lines", path="sample.py",
                        start_line=1, end_line=0, content="zero")
        self.assertTrue(res.ok, res.text)
        res = self.call("auto", "edit_file_lines", path="sample.py",
                        start_line=2, end_line=2, content="")
        self.assertTrue(res.ok, res.text)
        with open(os.path.join(self.tmp.name, "sample.py"), encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual(["zero", "new2", "new3", "line4"], lines)

    def test_write_confined_to_workspace(self):
        res = self.call("auto", "write_file", path="../escape.txt", content="x")
        self.assertFalse(res.ok)
        self.assertIn("越出工作区", res.text)

    def test_read_file_no_longer_cuts_at_old_4000_limit(self):
        body = "\n".join(f"line-{i}" for i in range(800))  # 约 6KB
        self.call("auto", "write_file", path="big.txt", content=body)
        res = self.call("read_only", "read_file", path="big.txt")
        self.assertTrue(res.ok, res.text)
        self.assertIn("line-799", res.text)
        self.assertNotIn("已截断", res.text)


class WebFetchToolTest(ToolsTestBase):
    def test_web_fetch_renders_patched_result(self):
        fake = {"url": "https://example.com", "status": 200, "title": "示例",
                "text": "正文", "truncated": False, "content_type": "text/html"}
        with mock.patch.object(web_client, "fetch_text", return_value=fake):
            res = self.call("read_only", "web_fetch", url="https://example.com")
        self.assertTrue(res.ok, res.text)
        self.assertIn("标题: 示例", res.text)
        self.assertIn("正文", res.text)

    def test_html_to_text_strips_scripts(self):
        title, text = web_client.html_to_text(
            "<html><head><title>T</title><style>x{}</style></head>"
            "<body><h1>Hi</h1><script>alert(1)</script><p>World</p></body></html>")
        self.assertEqual("T", title)
        self.assertIn("Hi", text)
        self.assertIn("World", text)
        self.assertNotIn("alert", text)

    def test_private_host_rejected(self):
        with self.assertRaises(web_client.WebFetchError):
            web_client._assert_public_host("127.0.0.1")


class SandboxModeTest(ToolsTestBase):
    def test_auto_rejects_non_whitelisted_command(self):
        res = self.call("auto", "run_command", command="python -c 1")
        self.assertFalse(res.ok)
        self.assertIn("白名单", res.text)

    def test_full_blocks_system_destructive(self):
        res = self.call("full", "run_command", command="shutdown /s")
        self.assertFalse(res.ok)
        self.assertIn("full 模式仍禁止", res.text)

    def test_full_still_rejects_pipes(self):
        res = self.call("full", "run_command", command="whoami | more")
        self.assertFalse(res.ok)
        self.assertIn("元字符", res.text)


if __name__ == "__main__":
    unittest.main()
