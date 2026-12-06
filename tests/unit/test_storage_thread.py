"""SqliteStore 连接跨线程共享测试（check_same_thread=False 的依据与最小保证）。

TUI 流式输出需要工作线程调 loop.turn 写库（working / 审计直写）。依据：本机
CPython sqlite3 threadsafety=3（编译级 serialized，实测 sqlite3.threadsafety==3），
同一连接的跨线程共享由 SQLite 串行化保证。本文件验证最小保证：子线程写库成功、
主线程 join 后可读回。全部离线，不依赖 LLM。
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
import unittest

from memagent.storage import SqliteStore


class TestStorageCrossThread(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = SqliteStore(os.path.join(self.tmp, "thread.db"))

    def tearDown(self):
        self.store.close()

    def test_sqlite_threadsafety_is_serialized(self):
        # check_same_thread=False 的安全性前提：编译级 serialized（3 = 连接可共享）
        self.assertEqual(sqlite3.threadsafety, 3)

    def test_worker_thread_writes_main_thread_reads_back(self):
        errors: list[Exception] = []

        def worker():
            try:
                self.store.log("system", 0, "thread-probe", "审计：子线程写入")
                self.store.working.add("子线程写入的工作记忆条目")
            except Exception as e:  # 任何异常都捕获，交由主线程断言
                errors.append(e)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=10)
        self.assertFalse(errors, f"子线程写库失败: {errors}")
        # 主线程读回：审计在 meta 表；working 随实例共享（纯内存列表）
        row = self.store.conn.execute(
            "SELECT COUNT(*) FROM meta WHERE action='thread-probe'").fetchone()
        self.assertEqual(row[0], 1)
        self.assertTrue(any(e.text == "子线程写入的工作记忆条目"
                            for e in self.store.working.entries))

    def test_deferred_commit_failure_rolls_back_and_connection_remains_usable(self):
        conn = self.store.conn
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        conn.execute("CREATE TABLE child (pid INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED)")
        with self.assertRaises(sqlite3.IntegrityError), self.store.transaction():
            conn.execute("INSERT INTO child VALUES (1)")
        self.assertFalse(conn.in_transaction)
        self.assertIsNone(conn.execute("SELECT pid FROM child").fetchone())
        with self.store.transaction():
            conn.execute("INSERT INTO parent VALUES (1)")
            conn.execute("INSERT INTO child VALUES (1)")
        self.assertEqual(conn.execute("SELECT pid FROM child").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
