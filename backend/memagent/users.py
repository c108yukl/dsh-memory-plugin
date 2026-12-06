"""多用户隔离库：中央注册表 + 每用户独立 SQLite 文件。

为什么不是「单库加 user_id」：本项目的仓储层（episodic/semantic/procedural/
conflicts/meta/FTS5）全部是单租户 SQL，给每张表、每条查询、每个 FTS 索引补
user_id 是一次全仓储重构，漏一处就是跨用户串记忆。用户边界放在**文件**上更
稳：一个用户一个 `memory.db`，SQLite 的连接/事务/备份/删除都天然隔离。

目录布局（`BASE_DATA_DIR` = `MEMAGENT_DATA_DIR`，默认 `data/`）：

    data/memory.db                        默认用户（沿用既有库，不迁移）
    data/users/registry.json              用户注册表（原子写）
    data/users/alice/memory.db            用户 alice
    data/users/bob/memory.db              用户 bob

本模块是纯标准库叶子（与 profiles 同层）：绝不 import settings/storage，
路径由调用方传入。settings 在 import 期用本模块的 `normalize_user_id` 算出
`DATA_DIR/DB_PATH`；CLI/API 用其余函数做注册与展示。
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

USER_ENV = "MEMAGENT_USER"
DEFAULT_USER = "default"
DEFAULT_NAME = "默认用户"
_REGISTRY_FILE = "registry.json"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def normalize_user_id(value: str | None) -> str:
    """校验并规范化用户 ID：小写 ASCII，1~32 位，字母/数字/下划线/连字符。

    空值 = 默认用户。非法值抛 ValueError（settings 在 import 期就会失败，
    避免 `--user ../x` 这类路径穿越静默落到别的库）。
    """
    uid = (value or "").strip().lower()
    if not uid:
        return DEFAULT_USER
    if not _ID_RE.fullmatch(uid):
        raise ValueError(
            f"非法用户 ID {value!r}：只能用小写字母、数字、下划线、连字符，"
            "1~32 位且不能以符号开头；中文名请用 --id 指定 ASCII ID")
    return uid


def users_dir(base_data_dir: str | os.PathLike) -> Path:
    return Path(base_data_dir) / "users"


def registry_path(base_data_dir: str | os.PathLike) -> Path:
    return users_dir(base_data_dir) / _REGISTRY_FILE


def db_path(base_data_dir: str | os.PathLike, user_id: str) -> Path:
    """该用户的库路径；默认用户沿用旧库 `data/memory.db`。"""
    uid = normalize_user_id(user_id)
    if uid == DEFAULT_USER:
        return Path(base_data_dir) / "memory.db"
    return users_dir(base_data_dir) / uid / "memory.db"


def _default_entry(base_data_dir: str | os.PathLike) -> dict:
    return {"id": DEFAULT_USER, "name": DEFAULT_NAME, "created_at": "",
            "db_path": os.path.relpath(db_path(base_data_dir, DEFAULT_USER),
                                       base_data_dir),
            "builtin": True}


def _read_registry(base_data_dir: str | os.PathLike) -> dict:
    path = registry_path(base_data_dir)
    if not path.is_file():
        return {"version": 1, "users": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"用户注册表损坏：{path}（{exc}）") from exc
    if not isinstance(data, dict) or not isinstance(data.get("users"), dict):
        raise RuntimeError(f"用户注册表格式不对：{path}（期望 {{'users': {{...}}}}）")
    return data


def _write_registry(base_data_dir: str | os.PathLike, data: dict) -> None:
    """原子写（tmp + os.replace）：崩溃时不留下半份 JSON。"""
    path = registry_path(base_data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def list_users(base_data_dir: str | os.PathLike) -> list[dict]:
    """全部用户（默认用户永远在列，即使注册表里没有它）。"""
    data = _read_registry(base_data_dir)
    users = dict(data["users"])
    users.setdefault(DEFAULT_USER, _default_entry(base_data_dir))
    out = []
    for uid in sorted(users):
        entry = dict(users[uid])
        entry["id"] = uid
        entry["db_path"] = str(db_path(base_data_dir, uid))
        entry["db_exists"] = Path(entry["db_path"]).is_file()
        out.append(entry)
    return out


def get_user(base_data_dir: str | os.PathLike, user_id: str) -> dict | None:
    uid = normalize_user_id(user_id)
    for entry in list_users(base_data_dir):
        if entry["id"] == uid:
            return entry
    return None


def create_user(base_data_dir: str | os.PathLike, name: str,
                user_id: str | None = None) -> dict:
    """注册一个新用户并建目录；数据库文件由调用方用 SqliteStore 初始化。

    返回注册项。ID 已存在 / 目标目录已有内容 -> ValueError（不覆盖、不收养，
    避免把别人的库悄悄挂到一个新名字下）。
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("用户显示名不能为空")
    uid = normalize_user_id(user_id or name)
    if uid == DEFAULT_USER:
        raise ValueError("default 是内置用户，不能重复创建")
    data = _read_registry(base_data_dir)
    if uid in data["users"]:
        raise ValueError(f"用户 {uid} 已存在")
    target = db_path(base_data_dir, uid)
    if target.parent.exists() and any(target.parent.iterdir()):
        raise ValueError(f"目录 {target.parent} 已存在且非空；换一个 --id")
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "id": uid,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "db_path": os.path.relpath(target, base_data_dir),
    }
    data["users"][uid] = entry
    _write_registry(base_data_dir, data)
    return {**entry, "db_path": str(target), "db_exists": target.is_file()}


def scan_argv_for_user(argv) -> str | None:
    """认 `--user ID` / `--user=ID`，命中即写环境并返回（必须早于 settings import）。"""
    for i, arg in enumerate(argv):
        if arg == "--user":
            value = argv[i + 1].strip() if i + 1 < len(argv) else ""
        elif arg.startswith("--user="):
            value = arg[len("--user="):].strip()
        else:
            continue
        if not value:
            return None
        uid = normalize_user_id(value)  # 非法值当场抛 ValueError
        os.environ[USER_ENV] = uid
        return uid
    return None