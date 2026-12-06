"""因果依赖图（Nix/Bazel for beliefs）：底层输入变了，衍生结论自动标脏。

核心问题：库里存着「显卡 8GB」「本地模型占 6GB」和衍生结论「禁止同时加载两个模型」。
换了 24GB 卡之后，传统记忆系统只会更新底层事实，衍生结论仍然阴魂不散。
这里用最轻的办法先解决「知道它脏了」：
  - vcs_dep 记录 fact -> 输入（env:python / port:7890 / path:D:/x / vram:8gb / fact:<id>）
  - 输入变化的探针或写入调用 mark_dirty -> 沿图反向 BFS 标 semantic.dirty
  - 检索/注入侧看到 dirty 就降权并提示，重算留给后续（默认不自动烧 LLM）
"""
from __future__ import annotations

import re
import sqlite3

_DDL = """
CREATE TABLE IF NOT EXISTS vcs_dep (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id INTEGER NOT NULL,
    dep_kind TEXT NOT NULL,
    dep_ref TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vcs_dep_fact ON vcs_dep(fact_id);
CREATE INDEX IF NOT EXISTS idx_vcs_dep_ref ON vcs_dep(dep_ref);
"""

# 端口：4-5 位数字，排除年份区间
_PORT = re.compile(r"(?<![\d.])(\d{4,5})(?![\d.])")
_PATH = re.compile(r"[A-Za-z]:[\\/][^\s，,;；)）\]]+")
_VRAM = re.compile(r"(\d{1,2})\s*GB", re.IGNORECASE)
_PY = re.compile(r"\bpython\s*3(?:\.\d+)?\b", re.IGNORECASE)
_NODE = re.compile(r"\bnode(?:\.js)?\s*v?\d+", re.IGNORECASE)


def ensure(conn) -> None:
    """幂等建表（独立使用时也要能跑）。"""
    conn.executescript(_DDL)


def _now():
    return conn_now()


def conn_now():
    import sqlite3 as _s
    return _s.connect(":memory:").execute(
        "SELECT strftime('%Y-%m-%dT%H:%M:%f+00:00','now')").fetchone()[0]


def _rows(conn, sql, args=()):
    conn.row_factory = sqlite3.Row
    return conn.execute(sql, args).fetchall()


def infer_deps(text: str, limit: int = 8) -> list[str]:
    """从一段事实文本里抽出可指纹化的输入引用，形如 env:python / port:7890。"""
    t = str(text or "")
    refs: list[str] = []
    if _PY.search(t):
        refs.append("env:python")
    if _NODE.search(t):
        refs.append("env:node")
    for m in _PORT.finditer(t):
        n = int(m.group(1))
        if 1024 <= n <= 65535 and not 1900 <= n <= 2100:
            refs.append("port:%d" % n)
    for m in _VRAM.finditer(t):
        refs.append("vram:%sgb" % m.group(1))
    for m in _PATH.finditer(t):
        p = m.group(0).replace("\\", "/").rstrip(".,;:")
        refs.append("path:" + p[:120].lower())
    seen, out = set(), []
    for r in refs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out[:limit]


def _kind(ref: str) -> str:
    return ref.split(":", 1)[0]


def declare_dep(conn, fact_id: int, dep_ref: str, dep_kind: str = "") -> int:
    ensure(conn)
    kind = dep_kind or _kind(dep_ref)
    hit = _rows(conn, "SELECT id FROM vcs_dep WHERE fact_id=? AND dep_ref=?",
                (int(fact_id), dep_ref))
    if hit:
        return int(hit[0]["id"])
    cur = conn.execute(
        "INSERT INTO vcs_dep(fact_id,dep_kind,dep_ref,created_at) VALUES(?,?,?,?)",
        (int(fact_id), kind, dep_ref, conn_now()))
    return int(cur.lastrowid)


def deps_of(conn, fact_id: int) -> list[dict]:
    ensure(conn)
    return [dict(r) for r in _rows(
        conn, "SELECT * FROM vcs_dep WHERE fact_id=? ORDER BY id", (int(fact_id),))]


def dependents_of(conn, dep_ref: str) -> list[int]:
    ensure(conn)
    return [int(r["fact_id"]) for r in _rows(
        conn, "SELECT DISTINCT fact_id FROM vcs_dep WHERE dep_ref=?", (dep_ref,))]


def mark_dirty(conn, dep_ref: str, max_depth: int = 2, apply: bool = True) -> dict:
    """输入变了：沿 vcs_dep 反向 BFS，把受影响事实的 dirty 置 1。"""
    ensure(conn)
    visited: set[int] = set()
    affected: list[int] = []
    queue = [(dep_ref, 0)]
    depth_reached = 0
    while queue:
        ref, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        depth_reached = max(depth_reached, depth)
        for fid in dependents_of(conn, ref):
            if fid in visited:
                continue
            visited.add(fid)
            affected.append(fid)
            if depth + 1 < max_depth:
                queue.append(("fact:%d" % fid, depth + 1))
    if apply and affected:
        marks = ",".join("?" * len(affected))
        conn.execute("UPDATE semantic SET dirty=1 WHERE id IN (%s)" % marks, tuple(affected))
    return {"ref": dep_ref, "affected": affected, "depth_reached": depth_reached}


def clear_dirty(conn, fact_id: int = 0) -> int:
    ensure(conn)
    if fact_id:
        cur = conn.execute("UPDATE semantic SET dirty=0 WHERE id=?", (int(fact_id),))
    else:
        cur = conn.execute("UPDATE semantic SET dirty=0 WHERE dirty=1")
    return int(cur.rowcount or 0)


def dirty_context(conn, limit: int = 20) -> list[str]:
    """给注入侧的提示行。纯读，失败返回空。"""
    try:
        rows = _rows(conn, "SELECT id, entity, relation FROM semantic WHERE dirty=1 ORDER BY id LIMIT ?",
                     (int(limit),))
    except sqlite3.DatabaseError:
        return []
    has_deps = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vcs_dep'").fetchone()
    out = []
    for r in rows:
        deps = (conn.execute("SELECT dep_ref FROM vcs_dep WHERE fact_id=? ORDER BY id LIMIT 2",
                             (r["id"],)) if has_deps else ())
        refs = ", ".join(dep[0] for dep in deps) or "未知输入"
        out.append("[DIRTY] 事实 #%d（%s/%s）的输入 %s 已变更，结论可能过期"
                   % (r["id"], r["entity"], r["relation"], refs))
    return out


def backfill_deps(conn, apply: bool = True) -> dict:
    """给 active 的 lesson / env_state / practice 事实推断依赖并落库。"""
    ensure(conn)
    out = {"scanned": 0, "declared": 0, "facts_with_deps": 0}
    try:
        rows = _rows(conn, "SELECT id, entity, relation, value FROM semantic"
                           " WHERE status='active' AND relation IN"
                           " ('lesson','经验教训','practice','env_state')")
    except sqlite3.DatabaseError:
        return out
    for r in rows:
        out["scanned"] += 1
        refs = infer_deps(str(r["entity"] or "") + " " + str(r["value"] or ""))
        if not refs:
            continue
        out["facts_with_deps"] += 1
        for ref in refs:
            out["declared"] += 1
            if apply:
                declare_dep(conn, int(r["id"]), ref)
    return out