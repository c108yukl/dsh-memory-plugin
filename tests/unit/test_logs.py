# -*- coding: utf-8 -*-
"""运行日志（memagent.logs）测试：装配、幂等、落盘、级别与命名。

全部离线确定性：log_dir 一律指向临时目录。用例内的临时目录靠 addCleanup
收尾，且**先注册目录清理、后注册 handler 关闭**——addCleanup 是 LIFO，
顺序颠倒会让 RotatingFileHandler 拿着句柄时目录先被删（Windows 上
TemporaryDirectory 清理因文件被占用而抛 PermissionError）。
"""
from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from memagent import logs


class LogsSetupTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)          # 先注册（后执行）
        self.dir = self._tmp.name
        self._saved_configured = logs._CONFIGURED
        self._saved_handlers = logging.getLogger("memagent").handlers[:]
        self._saved_level = logging.getLogger("memagent").level
        # 后注册（先执行）：关掉本次用例挂上的 handler，释放文件句柄
        self.addCleanup(self._restore)

    def _restore(self):
        root = logging.getLogger("memagent")
        for h in root.handlers:
            h.close()
        root.handlers[:] = self._saved_handlers
        root.setLevel(self._saved_level)
        logs._CONFIGURED = self._saved_configured

    def test_setup_writes_file_and_is_idempotent(self):
        ok = logs.setup(level=logging.DEBUG, log_dir=self.dir, console=False)
        self.assertTrue(ok)
        logs.get("test").info("hello-中文")
        # 幂等：二次调用不再追加 handler，也不重复落盘同一行
        n_handlers = len(logging.getLogger("memagent").handlers)
        self.assertTrue(logs.setup(level=logging.DEBUG, log_dir=self.dir, console=False))
        self.assertEqual(n_handlers, len(logging.getLogger("memagent").handlers))
        for h in logging.getLogger("memagent").handlers:
            h.flush()
        body = Path(self.dir, "memagent.log").read_text(encoding="utf-8")
        self.assertEqual(1, body.count("hello-中文"))
        self.assertIn("memagent.test", body)
        self.assertIn("INFO", body)

    def test_setup_console_only_when_dir_unwritable(self):
        # 指向一个「文件路径」当目录：makedirs 抛 OSError，应退化为仅控制台而非抛错
        blocker = Path(self.dir, "not-a-dir")
        blocker.write_text("x", encoding="utf-8")
        ok = logs.setup(level=logging.INFO, log_dir=str(blocker / "logs"),
                        console=True)
        self.assertFalse(ok)
        self.assertTrue(any(isinstance(h, logging.StreamHandler)
                            for h in logging.getLogger("memagent").handlers))

    def test_file_gets_debug_below_console_level(self):
        # 文件 handler 固定 DEBUG：默认级别 INFO 下，DEBUG 素材仍进文件（注入上下文全文）
        logs.setup(level=logging.INFO, log_dir=self.dir, console=False)
        logs.get("probe").debug("dbg-only")
        for h in logging.getLogger("memagent").handlers:
            h.flush()
        self.assertIn("dbg-only", Path(self.dir, "memagent.log").read_text(encoding="utf-8"))

    def test_get_naming(self):
        self.assertEqual("memagent.injector", logs.get("injector").name)
        self.assertEqual("memagent.injector", logs.get(".injector").name)


if __name__ == "__main__":
    unittest.main()
