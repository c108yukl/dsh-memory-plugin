"""多用户库测试：注册表、路径解析、ID 校验与隔离边界（零网络、零 settings）。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from memagent import users


class UserRegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = self.tmp.name

    def test_default_user_uses_legacy_db(self):
        self.assertEqual(os.path.join(self.base, "memory.db"),
                         str(users.db_path(self.base, "default")))
        rows = users.list_users(self.base)
        self.assertEqual(["default"], [r["id"] for r in rows])
        self.assertEqual(os.path.join(self.base, "memory.db"), rows[0]["db_path"])

    def test_create_and_list_user(self):
        entry = users.create_user(self.base, "Alice", "alice")
        self.assertEqual("alice", entry["id"])
        self.assertTrue(os.path.isdir(os.path.dirname(entry["db_path"])))
        self.assertFalse(os.path.exists(entry["db_path"]), "库文件由 SqliteStore 初始化")
        rows = users.list_users(self.base)
        self.assertEqual(["alice", "default"], [r["id"] for r in rows])
        self.assertEqual("Alice", users.get_user(self.base, "alice")["name"])

    def test_user_ids_are_lowercased(self):
        entry = users.create_user(self.base, "Alice", "ALICE")
        self.assertEqual("alice", entry["id"])

    def test_duplicate_user_rejected(self):
        users.create_user(self.base, "Alice", "alice")
        with self.assertRaises(ValueError):
            users.create_user(self.base, "Alice 2", "alice")

    def test_invalid_ids_rejected(self):
        for bad in ("../evil", "a/b", "-bad", "has space", "中文", "x" * 33):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    users.normalize_user_id(bad)

    def test_default_cannot_be_created_twice(self):
        with self.assertRaises(ValueError):
            users.create_user(self.base, "默认", "default")

    def test_registry_is_atomic_and_corruption_is_loud(self):
        users.create_user(self.base, "Alice", "alice")
        path = users.registry_path(self.base)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("alice", data["users"])
        path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            users.list_users(self.base)

    def test_scan_argv(self):
        # 只认 --user / --user= 精确形态；内容里的 --user 不算
        self.assertEqual("alice", users.scan_argv_for_user(["--user", "Alice"]))
        self.assertEqual("alice", os.environ.get(users.USER_ENV))
        self.assertEqual("bob", users.scan_argv_for_user(["--user=bob"]))
        self.assertIsNone(users.scan_argv_for_user(["add", "用 --user 切换"]))
        os.environ.pop(users.USER_ENV, None)

    def test_each_user_has_distinct_db_path(self):
        a = users.create_user(self.base, "Alice", "alice")
        b = users.create_user(self.base, "Bob", "bob")
        self.assertNotEqual(a["db_path"], b["db_path"])
        self.assertIn(os.path.join("users", "alice"), a["db_path"])
        self.assertIn(os.path.join("users", "bob"), b["db_path"])


if __name__ == "__main__":
    unittest.main()