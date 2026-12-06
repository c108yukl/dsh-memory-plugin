"""数据库备份：在线热备份 + 完整性校验 + 清单 + 保留轮转。

为什么单独一个模块
------------------
`SqliteStore.backup()` 只负责「拷一份」——它是迁移类命令的内部前置（reembed /
rebuild-fts / cleanup-garbage 等），返回路径就完事。运维侧缺的是另外三件事：

1. **校验**：备份不做校验等于没有备份。SQLite 的在线备份 API 保证一致性，
   但磁盘写坏、空间不足、被安全软件截断，都可能在「成功返回」之后发生。
   这里对每个产物跑 `PRAGMA integrity_check` 并数一遍核心表。
2. **清单**：一份 json 记录本次备份的文件、大小、sha256、表计数、时间戳——
   三个月后要判断「哪份能用」时，靠文件名猜是猜不出来的。
3. **轮转**：只增不减的备份目录最终会吃满磁盘，然后下一次备份静默失败。
   按时间保留最近 N 份（settings.BACKUP_KEEP），其余连同清单一起清掉。

不做的事：不做远程/异地同步（那是另一层），不碰历史遗留的 `*.bak`
（那些是旧 `store.backup()` 的产物，命名不同，保留不动，只统计体积）。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timezone

from memagent import settings
from memagent.workspace_paths import workspace_path, workspace_root

# 旧 store.backup() 的产物：memory.db.<tag>.<ts>.bak —— 不参与轮转
_LEGACY_RE = re.compile(r"^memory\.db\..+\.bak$")
# 本模块的产物：memory.<tag>.<ts>.db / sessions.<tag>.<ts>.db / manifest.<tag>.<ts>.json
_OWN_RE = re.compile(r"^(memory|sessions|workspace|manifest)\..+\.(\d{8}T\d{12}Z)\.(db|json)$")
_CORE_TABLES = ("episodic", "semantic", "procedural", "memory_conflict", "meta", "repetition")


def backup_dir() -> str:
    os.makedirs(settings.BACKUP_DIR, exist_ok=True)
    return settings.BACKUP_DIR


def _ts() -> str:
    """UTC 时间戳，精确到微秒：同一秒内连拍两次也不会互相覆盖
    （秒级时间戳下第二次备份会静默盖掉第一次——这正是轮转测试先抓到的 bug）。"""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_db(path: str) -> dict:
    """只读打开一个备份文件，跑完整性检查并数核心表。"""
    uri = "file:%s?mode=ro" % path.replace("\\", "/").replace(" ", "%20")
    con = sqlite3.connect(uri, uri=True)
    try:
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE '%_fts%'")]
        counts = {}
        for t in _CORE_TABLES:
            if t in names:
                counts[t] = con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
        if not counts:  # sessions.db 之类结构不同的库：有多少张表就数多少张
            for t in names:
                counts[t] = con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]
        return {"integrity": integrity, "counts": counts}
    finally:
        con.close()


def _copy(src_conn: sqlite3.Connection, dest: str) -> None:
    """在线备份 API：源连接可以是活的（WAL 内容一并落进产物）。

    拷完把产物切回 rollback journal（DELETE）：备份是**归档件**，不该是 WAL 库。
    WAL 库没有 -wal/-shm 就不是一个可独立打开的文件——一旦有人只拷走那个 .db，
    打开时 SQLite 会重建 32KB 的 -shm，既污染备份目录，也让「一个文件=一份备份」
    的直觉失效。
    """
    d = sqlite3.connect(dest)
    try:
        src_conn.backup(d)
        d.execute("PRAGMA journal_mode=DELETE")
        d.commit()
    finally:
        d.close()


def create_backup(store, tag: str = "manual", keep: int | None = None,
                  include_sessions: bool = True) -> dict:
    """热备份个人库、工作区分片与可选会话库，校验、写清单、轮转。"""
    keep = settings.BACKUP_KEEP if keep is None else max(1, int(keep))
    out = backup_dir()
    ts = _ts()
    files: list[dict] = []

    _copy(store.conn, os.path.join(out, "memory.%s.%s.db" % (tag, ts)))
    targets = [(os.path.join(out, "memory.%s.%s.db" % (tag, ts)), "memory")]
    shards = workspace_root(store.db_path)
    if shards.is_dir():
        for directory in sorted(shards.iterdir()):
            if not re.fullmatch(r"[a-f0-9]{64}", directory.name) or directory.is_symlink():
                continue
            source = workspace_path(store.db_path, directory.name)
            if not source.is_file():
                continue
            dest = os.path.join(out, f"workspace.{directory.name}.{tag}.{ts}.db")
            src = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
            try:
                _copy(src, dest)
            finally:
                src.close()
            targets.append((dest, f"workspace:{directory.name}"))
    if include_sessions:
        sdb = os.path.join(os.path.dirname(os.path.abspath(store.db_path)), "sessions.db")
        if os.path.isfile(sdb):
            dest = os.path.join(out, "sessions.%s.%s.db" % (tag, ts))
            src = sqlite3.connect(sdb)
            try:
                _copy(src, dest)
            finally:
                src.close()
            targets.append((dest, "sessions"))

    for path, name in targets:
        info = inspect_db(path)
        files.append({
            "name": name,
            "path": path,
            "bytes": os.path.getsize(path),
            "sha256": _sha256(path),
            **info,
        })

    manifest = {
        "tag": tag,
        "ts": ts,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_db": store.db_path,
        "keep": keep,
        "files": files,
    }
    mpath = os.path.join(out, "manifest.%s.%s.json" % (tag, ts))
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    manifest["manifest_path"] = mpath
    manifest["pruned"] = prune(keep)
    return manifest


def prune(keep: int | None = None) -> list[str]:
    """只轮转本模块的产物：按时间保留最近 keep 组，旧组连清单一起删。"""
    keep = settings.BACKUP_KEEP if keep is None else max(1, int(keep))
    d = backup_dir()
    groups: dict[str, list[str]] = {}
    for fn in os.listdir(d):
        m = _OWN_RE.match(fn)
        if m:
            groups.setdefault(m.group(2), []).append(fn)
    ordered = sorted(groups, reverse=True)  # ts 字典序 = 时间序
    removed: list[str] = []
    for ts in ordered[keep:]:
        for fn in groups[ts]:
            for suffix in ("", "-shm", "-wal", "-journal"):
                p = os.path.join(d, fn + suffix)
                if os.path.exists(p):
                    try:
                        os.remove(p)
                        removed.append(fn + suffix)
                    except OSError:
                        pass
    return removed


def list_backups() -> dict:
    """列出已有备份：本模块产物按组汇总，历史 .bak 只统计不纳入轮转。"""
    d = backup_dir()
    groups: dict[str, dict] = {}
    legacy: list[dict] = []
    for fn in sorted(os.listdir(d)):
        full = os.path.join(d, fn)
        if not os.path.isfile(full):
            continue
        size = os.path.getsize(full)
        m = _OWN_RE.match(fn)
        if m:
            g = groups.setdefault(m.group(2), {"ts": m.group(2), "files": [], "bytes": 0})
            g["files"].append(fn)
            g["bytes"] += size
        elif _LEGACY_RE.match(fn) or fn.endswith(".db"):
            legacy.append({"name": fn, "bytes": size})
    return {
        "dir": d,
        "keep": settings.BACKUP_KEEP,
        "groups": [groups[k] for k in sorted(groups, reverse=True)],
        "legacy": legacy,
        "legacy_bytes": sum(x["bytes"] for x in legacy),
    }
