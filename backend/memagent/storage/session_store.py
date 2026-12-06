"""本地会话缓存库：会话 + 消息时间线（独立于 memory.db 的 sessions.db）。

为什么单独一个库：会话历史是**对话缓存**，不是长期记忆。混进 memory.db 会让
情景/语义检索把整段聊天当记忆候选，也会让「删会话」变成危险的记忆删除操作。
独立库让两件事互不干扰：记忆继续走 SQLiteStore，会话走 SessionStore。

布局：`settings.DATA_DIR/sessions.db`（多用户档天然落在各自目录）。
表：
  session(id TEXT PK, title, created_at, updated_at)
  session_message(id INTEGER PK, session_id, role, content, meta, created_at)

并发：与 SqliteStore 一样是单连接；调用方（API）用同一把锁串行化。
"""
from __future__ import annotations

import functools
import json
import os
import re
import secrets
import sqlite3
import threading
from datetime import datetime, timezone

from memagent import settings

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS session (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS session_message (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_session_message ON session_message(session_id, id);
CREATE INDEX IF NOT EXISTS idx_session_updated ON session(updated_at);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_session_id(session_id: str) -> str:
    """会话 ID 白名单：会作为 API 路径参数与 SQL 键，禁止路径/注入字符。"""
    sid = (session_id or "").strip()
    if not _ID_RE.fullmatch(sid):
        raise ValueError("会话 ID 只能包含字母、数字、下划线、连字符，1~64 位")
    return sid


def _synchronized(method):
    """给公开方法加同一把可重入锁：SessionStore 是单连接，跨线程裸调会丢写。"""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class SessionStore:
    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or settings.SESSIONS_DB
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.DatabaseError:
            pass
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ---------- 会话 ----------
    @_synchronized
    def create(self, title: str = "") -> dict:
        sid = "s-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S") + "-" + secrets.token_hex(3)
        now = _now()
        self.conn.execute(
            "INSERT INTO session (id, title, created_at, updated_at) VALUES (?,?,?,?)",
            (sid, (title or "新会话").strip()[:60] or "新会话", now, now))
        self.conn.commit()
        return self.get(sid)

    @_synchronized
    def ensure(self, session_id: str = "default", title: str = "") -> dict:
        sid = validate_session_id(session_id or "default")
        got = self.get(sid)
        if got:
            return got
        now = _now()
        self.conn.execute(
            "INSERT INTO session (id, title, created_at, updated_at) VALUES (?,?,?,?)",
            (sid, (title or "默认会话").strip()[:60] or "默认会话", now, now))
        self.conn.commit()
        return self.get(sid)

    @_synchronized
    def get(self, session_id: str) -> dict | None:
        sid = validate_session_id(session_id)
        row = self.conn.execute("SELECT * FROM session WHERE id=?", (sid,)).fetchone()
        return dict(row) if row else None

    @_synchronized
    def rename(self, session_id: str, title: str) -> dict | None:
        sid = validate_session_id(session_id)
        title = (title or "").strip()[:60]
        if not title:
            raise ValueError("标题不能为空")
        self.conn.execute("UPDATE session SET title=?, updated_at=? WHERE id=?",
                          (title, _now(), sid))
        self.conn.commit()
        return self.get(sid)

    @_synchronized
    def delete(self, session_id: str) -> bool:
        sid = validate_session_id(session_id)
        self.conn.execute("DELETE FROM session_message WHERE session_id=?", (sid,))
        cur = self.conn.execute("DELETE FROM session WHERE id=?", (sid,))
        self.conn.commit()
        return cur.rowcount > 0

    @_synchronized
    def list(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT s.*, COUNT(m.id) AS message_count, "
            "       (SELECT content FROM session_message x WHERE x.session_id=s.id "
            "        ORDER BY x.id DESC LIMIT 1) AS last_message "
            "FROM session s LEFT JOIN session_message m ON m.session_id=s.id "
            "GROUP BY s.id ORDER BY s.updated_at DESC LIMIT ?", (max(1, limit),)).fetchall()
        return [dict(r) for r in rows]

    @_synchronized
    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM session").fetchone()
        return int(row[0]) if row else 0

    # ---------- 消息 ----------
    @_synchronized
    def append(self, session_id: str, role: str, content: str,
               meta: dict | None = None) -> int:
        sid = validate_session_id(session_id)
        self.ensure(sid)
        now = _now()
        cur = self.conn.execute(
            "INSERT INTO session_message (session_id, role, content, meta, created_at) "
            "VALUES (?,?,?,?,?)",
            (sid, role, content, json.dumps(meta or {}, ensure_ascii=False), now))
        # 首条用户消息自动成为标题（默认标题/空标题才改，不覆盖用户改名）
        row = self.conn.execute("SELECT title FROM session WHERE id=?", (sid,)).fetchone()
        if row and role == "user" and (not row["title"] or row["title"] in ("新会话", "默认会话")):
            title = " ".join(content.split())[:40] or "新会话"
            self.conn.execute("UPDATE session SET title=? WHERE id=?", (title, sid))
        self.conn.execute("UPDATE session SET updated_at=? WHERE id=?", (now, sid))
        self.conn.commit()
        return int(cur.lastrowid)

    @_synchronized
    def messages(self, session_id: str, limit: int = 200) -> list[dict]:
        sid = validate_session_id(session_id)
        rows = self.conn.execute(
            "SELECT * FROM session_message WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (sid, max(1, limit))).fetchall()
        out = []
        for row in reversed(rows):
            item = dict(row)
            try:
                item["meta"] = json.loads(item.get("meta") or "{}")
            except ValueError:
                item["meta"] = {}
            out.append(item)
        return out

    def last_messages(self, session_id: str, limit: int = 40) -> list[dict]:
        return self.messages(session_id, limit=limit)