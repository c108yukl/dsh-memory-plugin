"""桥的 users.list：召回预览选择用户时依赖的只读列表。"""
from __future__ import annotations

import sys
from pathlib import Path

from memagent import settings, users

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import memory_bridge
sys.path.pop(0)


def test_users_list_is_registered_and_lists_registry(tmp_path, monkeypatch):
    users.create_user(str(tmp_path), "Alice", "alice")
    monkeypatch.setattr(settings, "BASE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "ACTIVE_USER", "default")

    assert "users.list" in memory_bridge.OPS
    out = memory_bridge.op_users_list(None, {})

    assert out["current"] == "default"
    assert [u["id"] for u in out["users"]] == ["alice", "default"]
    alice = next(u for u in out["users"] if u["id"] == "alice")
    assert alice == {"id": "alice", "name": "Alice", "current": False,
                     "dbExists": False, "builtin": False}
    default = next(u for u in out["users"] if u["id"] == "default")
    assert default["current"] is True and default["builtin"] is True
