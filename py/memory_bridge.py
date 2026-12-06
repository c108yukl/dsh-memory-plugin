#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""memory_bridge.py —— dsh-supermemory-plugin 的常驻 JSONL 桥（记忆浏览器 / 测试台后端）

协议
----
stdin 每行一个请求：
    {"id": 1, "op": "facts", "args": {"status": "active", "limit": 30}}
stdout 每行一个响应（stdout 只许出现协议行，日志一律 stderr）：
    {"id": 1, "ok": true,  "result": {...}}
    {"id": 1, "ok": false, "error": "...", "code": "BAD_ARGS|NOT_FOUND|..."}

任一行/任一 op 抛异常都只返回错误行，进程继续服务（浏览器刷新不能把桥弄死）。

为什么常驻
----------
浏览分页 / 搜索 / 详情每次都要读库。spawn 一次 Python 约 0.3~0.5s，常驻后单次
查询 1~20ms；测试台的 inject 也要量「真实路径的延迟」，不能被解释器启动抖动污染。

启动顺序（必须与 main.py 一致，颠倒 = --profile/--user 形同虚设）
----------------------------------------------------------------
  1) sys.path[0] 加项目根（Node 侧 cwd 就是 projectPath，这里再兜一次）
  2) memagent.profiles.scan_argv_for_profile(sys.argv[1:])
  3) os.environ["MEMAGENT_USER"] = normalize 后的 user id
  4) 最后才 import memagent.settings / SqliteStore —— settings 在 import 期就把
     配置灌进 os.environ、把 DB_PATH 定死（见 memagent/settings.py 第 22-25 行）

安全边界
--------
只接受固定 op 名（OPS），不接受执行任意 Python；所有 SQL 一律参数化，用户输入
只作为绑定值出现，绝不拼进语句（表名/列名是代码里的字面量）。
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
import traceback
from contextlib import nullcontext
from copy import deepcopy

from plugin_recall import capture_embedding, read_only, recall, retrieve_read_only

#: 固定 op 集合：路由之外的任何名字都拒绝（含拼写错误），不提供通用调用口
OPS = (
    "overview", "facts", "fact", "episodes", "procedures", "conflicts",
    "vcs", "battery", "inject", "recall", "probes.run", "probes.autogen",
    "probes.analyze", "probes.reconcile", "probes.status", "tokens.summary",
    "fact.archive", "conflict.resolve", "conflict.resolve-all", "workspace.status", "workspace.save", "workspace.turn",
    "workspace.lesson", "workspace.card", "workspace.card.refresh", "facts.at", "users.list",
)

FACT_STATUSES = {"active", "archived", "superseded", "pending", "all"}
EPISODE_STATUSES = {"active", "archived", "folded", "summarized", "all"}
PROCEDURE_STATUSES = {"active", "archived", "all"}
CONFLICT_STATUSES = {"pending", "resolved", "all"}
SORT_COLUMNS = {"id": "id", "confidence": "confidence", "evidence": "evidence_count"}
RESOLUTIONS = {"accept-new", "keep-old", "both"}
TOKEN_RANGES = {"24h", "7d", "30d", "all"}
#: 这些 op 可能产生或显式查询 Token 用量，结束就落盘；浏览/召回类保持只读，
#: 不把计量写入带进自动召回路径（token 队列留到下一次写操作/打开面板时再落）。
TOKEN_FLUSH_OPS = frozenset({
    "probes.run", "probes.autogen", "probes.analyze", "probes.reconcile",
    "tokens.summary", "fact.archive", "conflict.resolve", "conflict.resolve-all",
    "workspace.save", "workspace.turn",
    "workspace.lesson",
})

#: 回给前端的文本截断长度（协议约定：命中 value 截到 500 字）
HIT_VALUE_MAX = 500


def _rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        try:
            import resource
            value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            return value * (1024 if sys.platform != "darwin" else 1)
        except Exception:
            return None


class ReqError(Exception):
    """可预期的请求错误：带 code，由主循环翻译成 ok:false 行。"""

    def __init__(self, message: str, code: str = "BAD_ARGS"):
        super().__init__(message)
        self.code = code


def log(msg: str) -> None:
    try:
        print("[memory_bridge] %s" % msg, file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - 日志失败绝不影响协议
        pass


# --------------------------------------------------------------------------
# 参数与序列化 helpers（全部纯函数，保证同一套口径）
# --------------------------------------------------------------------------

def _cut(value, limit: int = HIT_VALUE_MAX) -> str:
    text = "" if value is None else str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _loads(raw, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _arg_int(args: dict, key: str, default=None, minimum=None, maximum=None,
             required: bool = False):
    raw = args.get(key)
    if raw is None or raw == "":
        if required:
            raise ReqError("缺少参数 %s" % key)
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ReqError("参数 %s 必须是整数" % key) from None
    if minimum is not None and value < minimum:
        raise ReqError("参数 %s 不能小于 %s" % (key, minimum))
    if maximum is not None and value > maximum:
        raise ReqError("参数 %s 不能大于 %s" % (key, maximum))
    return value


def _arg_str(args: dict, key: str, default: str = "", max_len: int = 400) -> str:
    raw = args.get(key)
    if raw is None:
        return default
    text = str(raw).strip()
    if len(text) > max_len:
        text = text[:max_len]
    return text


def _arg_bool(args: dict, key: str, default: bool = False) -> bool:
    raw = args.get(key)
    if raw is None:
        return default
    return bool(raw)


def _arg_enum(args: dict, key: str, allowed, default=None):
    """枚举参数：缺省返回 default；给了就必须在 allowed 里（大小写不敏感）。"""
    raw = args.get(key)
    if raw is None or raw == "":
        return default
    value = str(raw).strip().lower()
    if value not in allowed:
        raise ReqError("参数 %s 只能取 %s" % (key, "/".join(sorted(allowed))))
    return value


def _has_column(conn, table: str, column: str) -> bool:
    try:
        return any(row[1] == column for row in conn.execute("PRAGMA table_info(%s)" % table))
    except sqlite3.Error:
        return False


def _tx(store, message: str):
    """写操作的版本化事务：一个用户动作 = 一个 commit（作者固定 dsh-ui）。

    store.vcs 为 None（MEMAGENT_VCS=0 或旧库 DDL 失败）时退化成无事务写入：
    记忆功能优先于版本记录，不能因为 VCS 不可用就把归档按钮弄坏。
    """
    vcs = getattr(store, "vcs", None)
    if vcs is None:
        return nullcontext()
    return vcs.transaction(message, author="dsh-ui")


# --------------------------------------------------------------------------
# 行 -> 前端契约字段（驼峰命名是 HTTP 契约的一部分，不要改）
# --------------------------------------------------------------------------

def _fact_item(row, version_count: int = 0) -> dict:
    keys = row.keys()
    trust = (row["trust"] if "trust" in keys else "") or "unknown"
    dirty = bool(row["dirty"]) if "dirty" in keys else False
    embedding = _loads(row["embedding"], [])
    superseded_by = row["superseded_by"] if "superseded_by" in keys else 0
    return {
        "id": int(row["id"]),
        "entity": row["entity"] or "",
        "relation": row["relation"] or "",
        "value": row["value"] or "",
        "confidence": float(row["confidence"] or 0.0),
        "evidenceCount": int(row["evidence_count"] or 0) if "evidence_count" in keys else 0,
        "hitCount": int(row["hit_count"] or 0) if "hit_count" in keys else 0,
        "status": row["status"] or "",
        "trust": trust,
        "dirty": dirty,
        "validFrom": row["valid_from"] or None,
        "lastVerifiedAt": row_keys_get(row, "last_verified_at") or None,
        "validTo": row["valid_to"] or None,
        "supersededBy": int(superseded_by) if superseded_by else None,
        "hasEmbedding": bool(embedding),
        "versionCount": int(version_count),
    }


def _probe_item(p: dict) -> dict:
    return {
        "id": int(p.get("id") or 0),
        "name": p.get("name") or "",
        "kind": p.get("kind") or "",
        "target": p.get("target") or "",
        "expect": p.get("expect") or "",
        "ttlSeconds": int(p.get("ttl_seconds") or 0),
        "lastRun": p.get("last_run") or None,
        "lastStatus": p.get("last_status") or "",
        "lastValue": p.get("last_value") or "",
        "source": p.get("source") or "",
        "origin": p.get("origin") or "manual",
        # 时间戳是探针审计的一部分：创建 / 配置更新 / 最近一次被分析看见 /
        # 何时被回收。全部原样透传 ISO 字符串，前端只做格式化。
        "createdAt": p.get("created_at") or None,
        "updatedAt": p.get("updated_at") or None,
        "lastAnalyzedAt": p.get("last_analyzed_at") or None,
        "archivedAt": p.get("archived_at") or None,
        "archivedReason": p.get("archived_reason") or "",
        "mergedFrom": p.get("merged_from") or "",
    }


def _count_by(conn, sql: str, params=()) -> dict:
    return {str(row[0] if row[0] is not None else "unknown"): int(row[1])
            for row in conn.execute(sql, params)}


def _version_counts(conn, ids) -> dict:
    """一次聚合取多条事实的版本数，避免详情/列表 N+1 查询。"""
    ids = [int(i) for i in ids if i]
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        "SELECT row_id, COUNT(*) FROM vcs_version"
        " WHERE table_name='semantic' AND row_id IN (%s) GROUP BY row_id" % marks, ids)
    return {int(r[0]): int(r[1]) for r in rows}


def _fts_where(table: str, column: str, q: str):
    """返回 (SQL 片段, 绑定值) 供 WHERE 使用；FTS 表达式按上游口径（bigram）构造。

    索引里存的是 bigram(文本)（见 memory/semantic.py::_sync_fts），所以查询也必须
    先 bigram 再用短语 MATCH，否则中文整句会被当成单个 token 永不命中。
    """
    from memagent.core.text import bigram
    tokens = [t.replace('"', "") for t in bigram(q).split() if t.strip()]
    expr = " OR ".join('"%s"' % t for t in tokens if t)
    if not expr:
        return None, None
    return ("%s IN (SELECT rowid FROM %s WHERE %s MATCH ?)" % (column, table, table), expr)


# --------------------------------------------------------------------------
# op: overview
# --------------------------------------------------------------------------

def op_overview(store, args: dict) -> dict:
    conn = store.conn
    db_path = str(getattr(store, "db_path", "") or "")
    try:
        size_bytes = os.path.getsize(db_path) if db_path and os.path.isfile(db_path) else 0
    except OSError:
        size_bytes = 0

    sem_total = int(conn.execute("SELECT COUNT(*) FROM semantic").fetchone()[0])
    sem_status = _count_by(conn, "SELECT status, COUNT(*) FROM semantic GROUP BY status")
    trust = {}
    if _has_column(conn, "semantic", "trust"):
        trust = _count_by(conn, "SELECT trust, COUNT(*) FROM semantic GROUP BY trust")
    dirty = 0
    if _has_column(conn, "semantic", "dirty"):
        dirty = int(conn.execute("SELECT COUNT(*) FROM semantic WHERE dirty=1").fetchone()[0])

    epi_status = _count_by(conn, "SELECT status, COUNT(*) FROM episodic GROUP BY status")
    epi_summaries = int(conn.execute(
        "SELECT COUNT(*) FROM episodic WHERE is_summary=1").fetchone()[0])
    proc_status = _count_by(conn, "SELECT status, COUNT(*) FROM procedural GROUP BY status")
    conflict_status = _count_by(conn, "SELECT status, COUNT(*) FROM memory_conflict GROUP BY status")

    probes = []
    latest_analysis = None
    try:
        from memagent.probes import latest_analysis as _latest_analysis, list_probes
        probes = [_probe_item(p) for p in list_probes(conn)]
        latest_analysis = _latest_analysis(conn)
    except Exception as exc:  # noqa: BLE001 - 探针模块缺失不该拖垮总览
        log("overview: probes unavailable: %s" % exc)

    vcs = {"head": None, "commits": 0, "versions": 0, "integrity": False}
    try:
        if getattr(store, "vcs", None) is not None:
            report = store.vcs.verify()
            vcs = {
                "head": store.vcs.head(),
                "commits": int(report.get("commits") or 0),
                "versions": int(report.get("versions") or 0),
                "integrity": bool(report.get("ok")),
            }
    except Exception as exc:  # noqa: BLE001
        log("overview: vcs unavailable: %s" % exc)
        vcs["error"] = str(exc)[:200]

    entities = int(conn.execute(
        "SELECT COUNT(DISTINCT entity) FROM semantic").fetchone()[0])

    vector_cache = {}
    try:
        vector_cache = store.vector_cache_stats()
    except Exception:
        vector_cache = {}
    return {"overview": {
        "db": {"sizeBytes": size_bytes, "path": db_path},
        "semantic": {
            "total": sem_total,
            "active": sem_status.get("active", 0),
            "archived": sem_status.get("archived", 0),
            "superseded": sem_status.get("superseded", 0),
            "pending": sem_status.get("pending", 0),
            "dirty": dirty,
            "trust": trust,
        },
        "episodic": {
            "total": sum(epi_status.values()),
            "active": epi_status.get("active", 0),
            "archived": epi_status.get("archived", 0),
            "folded": epi_status.get("folded", 0),
            "summarized": epi_status.get("summarized", 0),
            "summaries": epi_summaries,
        },
        "procedural": {
            "total": sum(proc_status.values()),
            "active": proc_status.get("active", 0),
            "archived": proc_status.get("archived", 0),
        },
        "conflicts": {
            "open": conflict_status.get("pending", 0),
            "resolved": conflict_status.get("resolved", 0),
        },
        "probes": probes,
        "latestAnalysis": latest_analysis,
        "vcs": vcs,
        "entities": entities,
        "vectorCache": vector_cache,
        "rssBytes": _rss_bytes(),
    }}


# --------------------------------------------------------------------------
# op: users.list（多用户库的 id / 显示名，供召回预览选择）
# --------------------------------------------------------------------------

def op_users_list(store, args: dict) -> dict:
    """列出所有已注册用户；默认用户永远在列。

    只回展示字段，不回数据库路径/权限位：前端只需要选人，不需要知道库落在哪。
    """
    from memagent import settings, users

    current = getattr(settings, "ACTIVE_USER", users.DEFAULT_USER)
    items = []
    for entry in users.list_users(getattr(settings, "BASE_DATA_DIR", "")):
        uid = str(entry.get("id") or "")
        if not uid:
            continue
        items.append({
            "id": uid,
            "name": entry.get("name") or uid,
            "current": uid == current,
            "dbExists": bool(entry.get("db_exists")),
            "builtin": bool(entry.get("builtin")),
        })
    return {"current": current, "users": items}


# --------------------------------------------------------------------------
# op: facts / fact
# --------------------------------------------------------------------------

_FACT_BASE_COLUMNS = "id, entity, relation, value, confidence, evidence_count, hit_count," \
                    " status, valid_from, valid_to, superseded_by, embedding"


def _fact_select(conn) -> str:
    """事实查询的列清单。

    trust / dirty 不是建表列，是 VCS 初始化时的迁移列（memagent/vcs/schema.py
    ::COLUMN_MIGRATIONS）。旧库没跑过迁移时这两个列不存在：
      - 硬拼进 SELECT -> 整页 500（列表直接打不开）；
      - 干脆不取     -> 前端 trust 永远 unknown、dirty 永远 false（看起来正常，
                        其实全是错的，更难查）。
    所以按 PRAGMA 现查现拼：有就取，没有就保持老字段。
    """
    extra = [col for col in ("trust", "dirty", "last_verified_at", "source_event_ids")
             if _has_column(conn, "semantic", col)]
    return _FACT_BASE_COLUMNS + (", " + ", ".join(extra) if extra else "")


def row_keys_get(row, key, default=None):
    """sqlite3.Row 的可选列读取（老库缺列时不炸）。"""
    try:
        value = row[key]
    except (IndexError, KeyError):
        return default
    return default if value is None else value


def _fact_where(conn, args: dict):
    """把查询参数翻成 WHERE 片段；返回 (where 列表, 绑定列表)。"""
    where, params = [], []
    status = _arg_enum(args, "status", FACT_STATUSES, default=None)
    if status and status != "all":
        where.append("status=?")
        params.append(status)
    for key in ("entity", "relation", "trust"):
        value = _arg_str(args, key, max_len=200)
        if not value:
            continue
        if key == "trust" and not _has_column(conn, "semantic", "trust"):
            raise ReqError("当前数据库没有 trust 列（旧库未迁移），无法按信任级别筛选",
                           code="BAD_STATE")
        where.append("%s=?" % key)
        params.append(value)
    return where, params


def _fts_or_like(where, params, conn, q: str):
    """q 的查询条件：FTS 命中 OR 三个文本列 LIKE；FTS 不可用时只用 LIKE。"""
    like = "%%%s%%" % q
    fts_sql, fts_expr = _fts_where("semantic_fts", "id", q)
    if fts_sql is not None:
        where2 = where + ["(%s OR entity LIKE ? OR relation LIKE ? OR value LIKE ?)" % fts_sql]
        params2 = params + [fts_expr, like, like, like]
        try:
            conn.execute("SELECT COUNT(*) FROM semantic WHERE " + " AND ".join(where2), params2)
            return where2, params2
        except sqlite3.OperationalError as exc:  # 缺 FTS 表 / 表达式不兼容：退回 LIKE
            log("facts: fts fallback (%s)" % exc)
    where2 = where + ["(entity LIKE ? OR relation LIKE ? OR value LIKE ?)"]
    return where2, params + [like, like, like]


def op_facts(store, args: dict) -> dict:
    conn = store.conn
    q = _arg_str(args, "q", max_len=200)
    limit = _arg_int(args, "limit", default=50, minimum=1, maximum=100)
    offset = _arg_int(args, "offset", default=0, minimum=0, maximum=10 ** 6)
    sort = _arg_enum(args, "sort", set(SORT_COLUMNS), default="id")
    order = "ASC" if _arg_str(args, "order", max_len=8).lower() == "asc" else "DESC"

    where, params = _fact_where(conn, args)
    if q:
        where, params = _fts_or_like(where, params, conn, q)
    clause = (" WHERE " + " AND ".join(where)) if where else ""

    total = int(conn.execute("SELECT COUNT(*) FROM semantic" + clause, params).fetchone()[0])
    order_by = "%s %s" % (SORT_COLUMNS[sort], order)
    if SORT_COLUMNS[sort] != "id":
        order_by += ", id %s" % order   # 同分稳定序：翻页不会重复/漏行
    sql = ("SELECT " + _fact_select(conn) + " FROM semantic" + clause
           + " ORDER BY " + order_by + " LIMIT ? OFFSET ?")
    rows = conn.execute(sql, params + [limit, offset]).fetchall()
    versions = _version_counts(conn, [row["id"] for row in rows])
    items = [_fact_item(row, versions.get(int(row["id"]), 0)) for row in rows]
    return {"kind": "semantic", "total": total, "offset": offset,
            "limit": limit, "q": q, "items": items}


def op_fact(store, args: dict) -> dict:
    conn = store.conn
    fact_id = _arg_int(args, "id", required=True, minimum=1)
    row = conn.execute("SELECT " + _fact_select(conn) + " FROM semantic WHERE id=?",
                       (fact_id,)).fetchone()
    if row is None:
        raise ReqError("事实 #%d 不存在" % fact_id, code="NOT_FOUND")

    versions = []
    try:
        for r in conn.execute(
                "SELECT v.id, v.commit_id, v.op, v.before_json, v.after_json,"
                "       c.message, c.author, c.ts"
                " FROM vcs_version v LEFT JOIN vcs_commit c ON c.id=v.commit_id"
                " WHERE v.table_name='semantic' AND v.row_id=?"
                " ORDER BY v.id DESC LIMIT 50", (fact_id,)):
            before = _loads(r["before_json"], {})
            after = _loads(r["after_json"], {})
            versions.append({
                "id": int(r["id"]),
                "commitId": int(r["commit_id"]) if r["commit_id"] else None,
                "op": r["op"] or "",
                "message": r["message"] or "",
                "author": r["author"] or "",
                "createdAt": r["ts"] or None,
                # 只留契约里要展示的几列，别把整行 JSON 灌给浏览器
                "before": {k: before.get(k) for k in
                           ("entity", "relation", "value", "confidence", "status", "trust")},
                "after": {k: after.get(k) for k in
                          ("entity", "relation", "value", "confidence", "status", "trust")},
            })
    except sqlite3.OperationalError as exc:  # 没有 vcs_version 的极老库
        log("fact: versions unavailable: %s" % exc)

    deps = []
    try:
        for r in conn.execute(
                "SELECT dep_kind, dep_ref FROM vcs_dep WHERE fact_id=? ORDER BY id", (fact_id,)):
            deps.append({"depKind": r["dep_kind"] or "", "depRef": r["dep_ref"] or ""})
    except sqlite3.OperationalError as exc:
        log("fact: deps unavailable: %s" % exc)

    conflicts = []
    for r in conn.execute(
            "SELECT conflict_id, status, resolution, old_id, new_id, reason,"
            "       conflict_type, created_at FROM memory_conflict"
            " WHERE old_id=? OR new_id=? ORDER BY conflict_id DESC LIMIT 20",
            (fact_id, fact_id)):
        conflicts.append({
            "conflictId": int(r["conflict_id"]),
            "status": r["status"] or "",
            "resolution": r["resolution"] or "",
            "oldId": int(r["old_id"] or 0),
            "newId": int(r["new_id"] or 0),
            "reason": r["reason"] or "",
            "conflictType": r["conflict_type"] or "",
            "requiresUser": _conflict_requires_user(row["relation"]),
            "createdAt": r["created_at"] or None,
        })

    source_ids = _loads(row_keys_get(row, "source_event_ids"), [])
    origin_events = []
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='fact_origin'").fetchone():
        origin_events = [{"sessionId": r[0], "seq": r[1]} for r in conn.execute(
            "SELECT session_id,seq FROM fact_origin WHERE fact_id=? ORDER BY session_id,seq LIMIT 30",
            (fact_id,))]
    # versionCount 是总数（版本数组只回最近 50 条），两者不能混用
    total_versions = _version_counts(conn, [fact_id]).get(int(fact_id), len(versions))
    return {
        "fact": _fact_item(row, total_versions),
        "versions": versions,
        "deps": deps,
        "conflicts": conflicts,
        "sources": [str(s) for s in source_ids if s],
        "originEvents": origin_events,
    }


# --------------------------------------------------------------------------
# op: episodes / procedures / conflicts / vcs
# --------------------------------------------------------------------------

_EPISODE_COLUMNS = "id, summary, context, action, outcome, importance, strength," \
                   " access_count, created_at, status, is_summary, digest"
_LESSON_COLUMNS = ("goal", "cause", "fix", "lesson")


def _episode_columns(conn) -> str:
    """列清单：旧库缺 goal/cause/fix/lesson 时用空串占位，不炸 SELECT。"""
    lineage = "summarized_by" if _has_column(conn, "episodic", "summarized_by") \
        else "NULL AS summarized_by"
    parts = [_EPISODE_COLUMNS, lineage]
    for column in _LESSON_COLUMNS:
        parts.append(column if _has_column(conn, "episodic", column) else "'' AS " + column)
    return ", ".join(parts)


def _episode_origins(conn, ids) -> dict:
    """情景 -> 原话定位（session_id, seq）；老库没有 workspace_event 时返回空。"""
    ids = [int(i) for i in ids if i]
    if not ids:
        return {}
    marks = ",".join("?" for _ in ids)
    try:
        rows = conn.execute(
            "SELECT episode_id, session_id, seq FROM workspace_event WHERE episode_id IN (" + marks + ")",
            tuple(ids)).fetchall()
    except sqlite3.OperationalError:
        return {}
    result = {}
    for row in rows:
        result.setdefault(int(row["episode_id"]), []).append(
            {"sessionId": row["session_id"], "seq": int(row["seq"])})
    return result


def _episode_text_columns(conn) -> list:
    columns = ["summary", "context", "action", "outcome"]
    columns += [column for column in _LESSON_COLUMNS if _has_column(conn, "episodic", column)]
    return columns


def op_episodes(store, args: dict) -> dict:
    conn = store.conn
    columns = _episode_columns(conn)
    q = _arg_str(args, "q", max_len=200)
    status = _arg_enum(args, "status", EPISODE_STATUSES, default="all")
    outcome = _arg_enum(args, "outcome", ("success", "failure", "mixed"), default=None)
    lessons = _arg_bool(args, "lessons", default=False)
    limit = _arg_int(args, "limit", default=50, minimum=1, maximum=100)
    offset = _arg_int(args, "offset", default=0, minimum=0, maximum=10 ** 6)

    base_where, base_params = [], []
    if status and status != "all":
        base_where.append("status=?")
        base_params.append(status)
    if outcome:
        base_where.append("outcome=?")
        base_params.append(outcome)
    if lessons:
        if _has_column(conn, "episodic", "lesson"):
            base_where.append("(outcome='failure' OR (lesson IS NOT NULL AND lesson<>''))")
        else:
            base_where.append("outcome='failure'")

    text_columns = _episode_text_columns(conn)
    like_clause = " OR ".join(column + " LIKE ?" for column in text_columns)
    where, params = list(base_where), list(base_params)
    use_fts = False
    if q:
        fts_sql, fts_expr = _fts_where("episodic_fts", "id", q)
        likes = ["%%%s%%" % q] * len(text_columns)
        if fts_sql is not None:
            where.append("(%s OR %s)" % (fts_sql, like_clause))
            params += [fts_expr, *likes]
            use_fts = True
        else:
            where.append("(" + like_clause + ")")
            params += likes
    clause = (" WHERE " + " AND ".join(where)) if where else ""

    try:
        total = int(conn.execute("SELECT COUNT(*) FROM episodic" + clause,
                                 params).fetchone()[0])
        rows = conn.execute(
            "SELECT " + columns + " FROM episodic" + clause
            + " ORDER BY id DESC LIMIT ? OFFSET ?", params + [limit, offset]).fetchall()
    except sqlite3.OperationalError as exc:
        if not (q and use_fts):
            raise
        # 极老库没有 episodic_fts：退回纯 LIKE 再跑一次
        log("episodes: fts fallback (%s)" % exc)
        where, params = list(base_where), list(base_params)
        where.append("(" + like_clause + ")")
        params += ["%%%s%%" % q] * len(text_columns)
        clause = (" WHERE " + " AND ".join(where)) if where else ""
        total = int(conn.execute("SELECT COUNT(*) FROM episodic" + clause,
                                 params).fetchone()[0])
        rows = conn.execute(
            "SELECT " + columns + " FROM episodic" + clause
            + " ORDER BY id DESC LIMIT ? OFFSET ?", params + [limit, offset]).fetchall()

    origins = _episode_origins(conn, [r["id"] for r in rows])
    items = []
    for r in rows:
        items.append({
            "id": int(r["id"]),
            "summary": r["summary"] or "",
            "context": r["context"] or "",
            "action": r["action"] or "",
            "outcome": r["outcome"] or "",
            "goal": r["goal"] or "",
            "cause": r["cause"] or "",
            "fix": r["fix"] or "",
            "lesson": r["lesson"] or "",
            "importance": float(r["importance"] or 0.0),
            "strength": float(r["strength"] or 0.0),
            "accessCount": int(r["access_count"] or 0),
            "createdAt": r["created_at"] or None,
            "status": r["status"] or "",
            "isSummary": bool(r["is_summary"]),
            "digest": r["digest"] or "",
            "summarizedBy": r["summarized_by"] or None,
            "origins": origins.get(int(r["id"]), []),
        })
    return {"kind": "episodic", "total": total, "offset": offset,
            "limit": limit, "q": q, "items": items}


def op_procedures(store, args: dict) -> dict:
    conn = store.conn
    q = _arg_str(args, "q", max_len=200)
    status = _arg_enum(args, "status", PROCEDURE_STATUSES, default="all")
    limit = _arg_int(args, "limit", default=50, minimum=1, maximum=100)
    offset = _arg_int(args, "offset", default=0, minimum=0, maximum=10 ** 6)

    where, params = [], []
    if status and status != "all":
        where.append("status=?")
        params.append(status)
    if q:
        like = "%%%s%%" % q
        where.append("(name LIKE ? OR trigger LIKE ? OR policy LIKE ?)")
        params += [like, like, like]
    clause = (" WHERE " + " AND ".join(where)) if where else ""

    total = int(conn.execute("SELECT COUNT(*) FROM procedural" + clause,
                             params).fetchone()[0])
    rows = conn.execute(
        "SELECT id, name, trigger, policy, success_count, failure_count,"
        " usage_count, success_rate, status FROM procedural" + clause
        + " ORDER BY id DESC LIMIT ? OFFSET ?", params + [limit, offset]).fetchall()
    items = [{
        "id": int(r["id"]),
        "name": r["name"] or "",
        "trigger": r["trigger"] or "",
        "policy": r["policy"] or "",
        "usageCount": int(r["usage_count"] or 0),
        "successRate": float(r["success_rate"] or 0.0),
        "status": r["status"] or "",
    } for r in rows]
    return {"kind": "procedural", "total": total, "offset": offset,
            "limit": limit, "q": q, "items": items}


def _conflict_text(entity, relation, value) -> str:
    head = " ".join(str(x) for x in (entity or "", relation or "") if x).strip()
    text = str(value or "")
    return ("[%s] %s" % (head, text)) if head else text


def _conflict_requires_user(*relations):
    try:
        from memagent.consolidation.conflict_verification import requires_user
    except ModuleNotFoundError as exc:
        if exc.name != "memagent.consolidation.conflict_verification":
            raise
        return True
    return requires_user(*relations)


def op_conflicts(store, args: dict) -> dict:
    conn = store.conn
    status = _arg_enum(args, "status", CONFLICT_STATUSES, default="all")
    limit = _arg_int(args, "limit", default=100, minimum=1, maximum=200)
    offset = _arg_int(args, "offset", default=0, minimum=0, maximum=10 ** 6)

    where, params = [], []
    if status and status != "all":
        where.append("c.status=?")
        params.append(status)
    clause = (" WHERE " + " AND ".join(where)) if where else ""

    total = int(conn.execute("SELECT COUNT(*) FROM memory_conflict c" + clause,
                             params).fetchone()[0])
    rows = conn.execute(
        "SELECT c.conflict_id, c.status, c.resolution, c.old_id, c.new_id, c.reason,"
        "       c.conflict_type, c.created_at,"
        "       o.entity AS old_entity, o.relation AS old_relation, o.value AS old_value,"
        "       n.entity AS new_entity, n.relation AS new_relation, n.value AS new_value"
        " FROM memory_conflict c"
        " LEFT JOIN semantic o ON o.id=c.old_id"
        " LEFT JOIN semantic n ON n.id=c.new_id" + clause
        + " ORDER BY c.conflict_id DESC LIMIT ? OFFSET ?",
        params + [limit, offset]).fetchall()
    items = [{
        "conflictId": int(r["conflict_id"]),
        "status": r["status"] or "",
        "resolution": r["resolution"] or "",
        "oldId": int(r["old_id"] or 0),
        "newId": int(r["new_id"] or 0),
        "oldText": _cut(_conflict_text(r["old_entity"], r["old_relation"], r["old_value"]), 300),
        "newText": _cut(_conflict_text(r["new_entity"], r["new_relation"], r["new_value"]), 300),
        "reason": r["reason"] or "",
        "conflictType": r["conflict_type"] or "",
        "requiresUser": _conflict_requires_user(r["old_relation"], r["new_relation"]),
        "createdAt": r["created_at"] or None,
    } for r in rows]
    return {"kind": "conflict", "total": total, "offset": offset,
            "limit": limit, "items": items}


def op_vcs(store, args: dict) -> dict:
    conn = store.conn
    limit = _arg_int(args, "limit", default=30, minimum=1, maximum=100)
    vcs = getattr(store, "vcs", None)

    commits, head = [], None
    total_commits = total_versions = 0
    if vcs is not None:
        try:
            head = vcs.head()
        except Exception as exc:  # noqa: BLE001
            log("vcs: head unavailable: %s" % exc)
        try:
            rows = vcs.log(limit=limit)
            counts = {}
            ids = [int(r["id"]) for r in rows]
            if ids:
                marks = ",".join("?" * len(ids))
                counts = {int(r[0]): int(r[1]) for r in conn.execute(
                    "SELECT commit_id, COUNT(*) FROM vcs_version"
                    " WHERE commit_id IN (%s) GROUP BY commit_id" % marks, ids)}
            commits = [{
                "id": int(r["id"]),
                "author": r["author"] or "",
                "message": r["message"] or "",
                "createdAt": r["ts"] or None,
                "versions": counts.get(int(r["id"]), 0),
            } for r in rows]
        except Exception as exc:  # noqa: BLE001 - 没有 main 分支等异常按空列表返回
            log("vcs: log unavailable: %s" % exc)

    try:
        total_commits = int(conn.execute(
            "SELECT COUNT(*) FROM vcs_commit WHERE id>0").fetchone()[0])
        total_versions = int(conn.execute("SELECT COUNT(*) FROM vcs_version").fetchone()[0])
    except sqlite3.OperationalError as exc:
        log("vcs: totals unavailable: %s" % exc)

    return {"commits": commits, "totalCommits": total_commits,
            "totalVersions": total_versions, "head": head}


# --------------------------------------------------------------------------
# op: battery（测试题库：本身是插件包里的静态 JSON，Node 侧可直接读文件）
# --------------------------------------------------------------------------

BATTERY_SETS = {"core", "negative", "baseline"}


def op_battery(store, args: dict) -> dict:
    set_name = _arg_enum(args, "set", BATTERY_SETS, default="core")
    plugin_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(plugin_root, "test", "battery-%s.json" % set_name)
    if not os.path.isfile(path):
        # 题库由 eval-dev 交付；还没生成时不是错误，前端照常显示「尚未就绪」
        return {"set": set_name, "items": [], "baseline": None, "missing": path}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ReqError("读取测试题库失败：%s" % exc, code="BATTERY") from None
    if set_name == "baseline":
        return {"set": "baseline", "baseline": data,
                "items": data.get("items", []) if isinstance(data, dict) else []}
    items = data.get("items") if isinstance(data, dict) else data
    return {"set": set_name, "items": items or [], "path": path}


# --------------------------------------------------------------------------
# op: inject（真实注入路径：retrieve 候选 + injector 最终上下文，分别计时）
# --------------------------------------------------------------------------

def _hit_maps(conn, hits) -> dict:
    sem, epi, proc = {}, {}, {}
    sem_ids = [int(h.id) for h in hits if getattr(h, "kind", "") == "semantic" and h.id]
    epi_ids = [int(h.id) for h in hits if getattr(h, "kind", "") == "episodic" and h.id]
    proc_ids = [int(h.id) for h in hits if getattr(h, "kind", "") == "procedural" and h.id]
    if sem_ids:
        marks = ",".join("?" * len(sem_ids))
        for r in conn.execute(
                "SELECT id, entity, relation, value FROM semantic WHERE id IN (%s)"
                % marks, sem_ids):
            sem[int(r["id"])] = r
    if epi_ids:
        marks = ",".join("?" * len(epi_ids))
        for r in conn.execute(
                "SELECT id, summary FROM episodic WHERE id IN (%s)" % marks, epi_ids):
            epi[int(r["id"])] = r
    if proc_ids:
        marks = ",".join("?" * len(proc_ids))
        for r in conn.execute(
                "SELECT id, name, trigger, policy, success_rate FROM procedural"
                " WHERE id IN (%s)" % marks, proc_ids):
            proc[int(r["id"])] = r
    return {"semantic": sem, "episodic": epi, "procedural": proc}


def _hit_item(hit, maps: dict, text_limit: int = HIT_VALUE_MAX) -> dict:
    kind = getattr(hit, "kind", "") or ""
    hit_id = int(getattr(hit, "id", 0) or 0)
    meta = getattr(hit, "meta", {}) or {}
    text = str(getattr(hit, "text", "") or "")
    item = {
        "kind": kind,
        "id": hit_id,
        "score": round(float(getattr(hit, "score", 0.0) or 0.0), 3),
        "vec": meta.get("vec"),
        "fts": bool(meta.get("fts")),
        "status": bool(meta.get("status")),
        "associated": bool(meta.get("associated")),
        "entity": meta.get("entity") or "",
        "relation": "",
        "value": _cut(text, text_limit),
        "text": _cut(text, text_limit),
    }
    if kind == "semantic":
        row = maps["semantic"].get(hit_id)
        if row is not None:
            item["entity"] = row["entity"] or ""
            item["relation"] = row["relation"] or ""
            item["value"] = _cut(row["value"], text_limit)
    elif kind == "episodic":
        row = maps["episodic"].get(hit_id)
        if row is not None:
            item["text"] = _cut(row["summary"], text_limit)
            item["value"] = item["text"]
    elif kind == "procedural":
        row = maps["procedural"].get(hit_id)
        if row is not None:
            item["entity"] = row["name"] or ""
            item["text"] = _cut(row["trigger"] or row["policy"] or row["name"], text_limit)
            item["value"] = item["text"]
    return item


def _skill_item(hit, maps: dict) -> dict:
    hit_id = int(getattr(hit, "id", 0) or 0)
    row = maps["procedural"].get(hit_id)
    return {
        "id": hit_id,
        "kind": "procedural",
        "name": (row["name"] if row is not None else "") or "",
        "trigger": (row["trigger"] if row is not None else "") or "",
        "policy": (row["policy"] if row is not None else "") or "",
        "successRate": float(row["success_rate"] or 0.0) if row is not None else None,
        "score": round(float(getattr(hit, "score", 0.0) or 0.0), 3),
    }


def _recall_args(args: dict):
    query = _arg_str(args, "query", max_len=2000)
    if not query:
        raise ReqError("缺少参数 query")
    top_k = _arg_int(args, "topK", default=5, minimum=1, maximum=50)
    raw_max_chars = args.get("maxChars")
    max_chars = None
    if raw_max_chars not in (None, ""):
        try:
            max_chars = int(raw_max_chars)
        except (TypeError, ValueError):
            raise ReqError("参数 maxChars 必须是整数") from None
        if max_chars < 50 or max_chars > 20000:
            raise ReqError("参数 maxChars 需要在 50~20000 之间")

    return query, top_k, max_chars


def _optional_score(args, key):
    value = args.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ReqError("参数 %s 需要在 0~1 之间" % key)
    return float(value)


def op_recall(store, args: dict) -> dict:
    query, top_k, max_chars = _recall_args(args)
    return recall(store, query, top_k=top_k, max_chars=max_chars or 800,
                  min_vec=_optional_score(args, "minVec"),
                  min_skill=_optional_score(args, "minSkillCoverage"),
                  gate=_arg_bool(args, "gate", default=True))


def op_inject(store, args: dict) -> dict:
    with read_only(store):
        return _preview_injection(store, args)


def _preview_injection(store, args: dict) -> dict:
    query, top_k, max_chars = _recall_args(args)
    from memagent.agent.injector import _status_hits, inject as inject_run

    started = time.perf_counter()
    with capture_embedding() as embedding:
        candidates = retrieve_read_only(store, query, top_k)
    retrieve_ms = (time.perf_counter() - started) * 1000.0
    t1 = time.perf_counter()
    # The injector annotates its hits, so retain an independent candidate view.
    injection = inject_run(store, query, top_k=top_k, max_chars=max_chars,
                           retriever_fn=lambda *_args, **_kwargs: deepcopy(candidates))
    inject_ms = (time.perf_counter() - t1) * 1000.0
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    hits = list(getattr(injection, "hits", []) or [])
    skill_hits = list(getattr(injection, "skill_hits", []) or [])
    maps = _hit_maps(store.conn, list(hits) + list(candidates) + skill_hits)

    context = str(getattr(injection, "context", "") or "")
    # advisory 单独返回：测试台要「advisory 单独高亮」，而 inject() 已经把它拼在
    # context 末尾 —— 不剥掉会在界面上出现两遍。
    advisory = getattr(injection, "advisory", None)
    if advisory is None:
        try:
            from memagent.agent.advisory import build_advisory
            advisory = build_advisory(store, query, hits) or ""
        except Exception as exc:
            log("inject: advisory skipped: %s" % exc)
            advisory = ""
    if advisory and context.endswith(advisory):
        context = context[: -len(advisory)].rstrip()

    status_hits = []
    try:
        status_hits = [_hit_item(h, maps, 300) for h in _status_hits(store, query, top_k)]
    except Exception as exc:  # noqa: BLE001
        log("inject: status hits skipped: %s" % exc)

    return {"result": {
        "query": query,
        "topK": top_k,
        "maxChars": max_chars,
        "elapsedMs": round(elapsed_ms),
        "retrieveMs": round(retrieve_ms),
        "injectMs": round(inject_ms),
        "contextChars": len(context),
        "embedding": embedding or None,
        "injected": [str(t) for t in (getattr(injection, "injected_texts", []) or [])],
        "context": context,
        "advisory": advisory,
        "hits": [_hit_item(h, maps) for h in hits],
        "candidates": [_hit_item(h, maps, 240) for h in candidates],
        "statusHits": status_hits,
        "skills": [_skill_item(h, maps) for h in skill_hits],
    }}


# --------------------------------------------------------------------------
# op: probes.run
# --------------------------------------------------------------------------

def op_probes_run(store, args: dict) -> dict:
    from memagent.probes import list_probes, run_all, sync_state

    started = time.perf_counter()
    # 巡检结果会写 semantic 的 env_state 事实（sync_state）——归到一个 dsh-ui 提交里，
    # 版本时间线上能看出「这是从记忆浏览器手动跑的探针带来的变化」。
    with _tx(store, "dsh-ui: probes run"):
        summary = run_all(store.conn, only_due=False)
        try:
            synced = sync_state(store.conn)
        except Exception as exc:  # noqa: BLE001 - 同步失败不该让「跑完了」变成 500
            log("probes.run: sync_state failed: %s" % exc)
            synced = {"error": str(exc)[:300]}
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    probes = [_probe_item(p) for p in list_probes(store.conn)]
    return {
        "elapsedMs": round(elapsed_ms),
        "total": int(summary.get("total") or 0),
        "ok": int(summary.get("ok") or 0),
        "fail": int(summary.get("fail") or 0),
        "skip": int(summary.get("skip") or 0),
        "probes": probes,
        "results": summary.get("results") or [],
        "sync": synced,
    }


# --------------------------------------------------------------------------
# op: probes.autogen（从语义记忆分析可验证断言 → 探针候选）
# --------------------------------------------------------------------------

def op_probes_autogen(store, args: dict) -> dict:
    from memagent.probes import apply_candidates, analyze_candidates

    apply_now = _arg_bool(args, "apply", False)
    limit = _arg_int(args, "limit", default=40, minimum=1, maximum=100)
    if apply_now:
        report = apply_candidates(store.conn, limit=limit)
    else:
        report = analyze_candidates(store.conn, limit=limit)
    # 自动生成的探针定义不进 VCS（与 probes.run 不同：这里只写 probe 配置表，
    # 不产生 semantic 观测），因此不需要 _tx 包一层。
    return report


def op_probes_analyze(store, args: dict) -> dict:
    """分片分析（可调 LLM）+ 可选登记 + 回收；返回带时间戳的报告。"""
    from memagent.probes import analyze_sharded

    apply_now = _arg_bool(args, "apply", False)
    limit = _arg_int(args, "limit", default=100, minimum=1, maximum=500)
    shard_max = _arg_int(args, "shardMax", default=None, minimum=50, maximum=5000)
    use_llm = _arg_bool(args, "useLlm", True)
    reconcile = _arg_bool(args, "reconcile", True)
    stale_days = _arg_int(args, "staleDays", default=None, minimum=0, maximum=365)
    # 探针定义与分析审计表都不进 VCS（它们是配置/运行记录，不是记忆内容）；
    # 但 apply 时写 probe 表仍走 autogen 的原路径，手写探针不会被覆盖。
    return analyze_sharded(
        store.conn, apply=apply_now, limit=limit, shard_max=shard_max,
        use_llm=use_llm, reconcile=reconcile, stale_days=stale_days)


def op_probes_reconcile(store, args: dict) -> dict:
    from memagent.probes.analysis import reconcile_probes

    stale_days = _arg_int(args, "staleDays", default=None, minimum=0, maximum=365)
    return reconcile_probes(store.conn, stale_days=stale_days)


def op_probes_status(store, args: dict) -> dict:
    from memagent.core.clock import now_iso
    from memagent.probes import analysis_runs, latest_analysis

    limit = _arg_int(args, "limit", default=10, minimum=1, maximum=50)
    return {
        "latestAnalysis": latest_analysis(store.conn),
        "analysisRuns": analysis_runs(store.conn, limit=limit),
        "generatedAt": now_iso(),
    }


def op_tokens_summary(store, args: dict) -> dict:
    """Token 消耗面板：先落盘本次进程已记录但未写的用量，再按时间段聚合。"""
    from memagent import token_usage

    range_key = _arg_enum(args, "range", TOKEN_RANGES, default="7d")
    try:
        token_usage.flush(store.conn)
    except Exception as exc:  # noqa: BLE001 - 落盘失败不该让面板整页打不开
        log("tokens.summary: flush failed: %s" % exc)
    return token_usage.summary(store.conn, range_key=range_key)


# --------------------------------------------------------------------------
# op: fact.archive / conflict.resolve（写操作 → 版本化事务）
# --------------------------------------------------------------------------

def op_fact_archive(store, args: dict) -> dict:
    fact_id = _arg_int(args, "id", required=True, minimum=1)
    restore = _arg_bool(args, "restore", False)
    fact = store.semantic.get(fact_id)
    if fact is None:
        raise ReqError("事实 #%d 不存在" % fact_id, code="NOT_FOUND")

    if restore:
        if fact.status != "archived":
            raise ReqError("只有已归档的事实可以恢复（当前 %s）" % fact.status,
                           code="BAD_STATE")
        with _tx(store, "dsh-ui: restore #%d" % fact_id):
            if store.semantic.find_conflicts(fact.entity, fact.relation, fact.value):
                raise ReqError("同一实体和字段已有其他生效值，请先裁决或归档当前值", code="BAD_STATE")
            # 恢复 = 撤销失效时间 + 状态回 active；set_status 负责 FTS 索引同步
            store.conn.execute("UPDATE semantic SET valid_to='' WHERE id=?", (fact_id,))
            store.semantic.set_status(fact_id, "active")
        action = "restore"
    else:
        if fact.status not in ("active", "pending"):
            raise ReqError("只有 active/pending 的事实可以归档（当前 %s）" % fact.status,
                           code="BAD_STATE")
        with _tx(store, "dsh-ui: archive #%d" % fact_id):
            # expire() 是上游的规范失效路径：写 valid_to、改 status、同步 FTS、留审计
            store.semantic.expire(fact_id, note="dsh-ui: archive", status="archived")
        action = "archive"

    row = store.conn.execute("SELECT " + _fact_select(store.conn)
                             + " FROM semantic WHERE id=?", (fact_id,)).fetchone()
    return {"action": action, "fact": _fact_item(row) if row is not None else None,
            "status": (row["status"] if row is not None else "")}


def op_conflict_resolve(store, args: dict) -> dict:
    conflict_id = _arg_int(args, "id", required=True, minimum=1)
    resolution = _arg_enum(args, "resolution", RESOLUTIONS | {"agent"}, default=None)
    if not resolution:
        raise ReqError("缺少参数 resolution（accept-new/keep-old/both）")

    row = store.conflicts.get(conflict_id)
    if row is None:
        raise ReqError("冲突 #%d 不存在" % conflict_id, code="NOT_FOUND")
    if row.get("status") != "pending":
        raise ReqError("冲突 #%d 已经裁决过（%s）" % (
            conflict_id, row.get("resolution") or row.get("status")), code="BAD_STATE")

    from memagent.consolidation.conflict_resolver import resolve_conflict

    agent = resolution == "agent"
    evidence = ""
    source = "manual"
    confidence = None
    channel = ""
    model = ""
    if agent:
        from memagent.consolidation.conflict_verification import verify_conflict
        old, new = store.semantic.get(row["old_id"]), store.semantic.get(row["new_id"])
        # 正常状态是「旧 active / 新 pending」；迁移或整理可能把旧版先归档，
        # 这种历史冲突仍值得裁决（accept-new 时新版转正、旧归档行不动）。
        if not old or not new or old.status not in ("active", "archived") \
                or new.status != "pending":
            return {"conflictId": conflict_id, "status": "pending",
                    "evidence": "冲突涉及的事实已变动，请刷新", "source": "pending"}
        # 第一层：本机路径/探针等可直接核验的证据。能被观测证实的冲突不交给模型，
        # 避免让 LLM 猜本机事实。
        resolution, evidence = verify_conflict(old, new)
        source = "local" if resolution else ""
        if not resolution:
            # 第二层：本地证据区分不了时，才让 AI Agent 逐条判断。
            try:
                from memagent.consolidation.conflict_agent import adjudicate_conflict
                verdict = adjudicate_conflict(old, new, reason=row.get("reason") or "")
            except Exception as exc:  # noqa: BLE001 - 模型/适配层故障不能把整页打挂
                log("conflict.adjudicate #%d failed: %s" % (conflict_id, exc))
                return {"conflictId": conflict_id, "status": "pending",
                        "evidence": "AI Agent 调用失败，保留待裁决：%s" % exc,
                        "source": "pending"}
            confidence = verdict.get("confidence")
            channel = verdict.get("channel") or ""
            model = verdict.get("model") or ""
            if not verdict.get("resolution"):
                return {"conflictId": conflict_id, "status": "pending",
                        "evidence": verdict.get("reason") or "AI Agent 无法判断，保留待裁决",
                        "source": "pending", "confidence": confidence,
                        "channel": channel, "model": model}
            resolution = verdict["resolution"]
            evidence = "AI Agent（置信度 %.2f）：%s" % (
                float(confidence or 0.0), verdict.get("reason") or "模型裁决")
            source = "llm"
        else:
            evidence = "本机核验：" + evidence

    with store.transaction():
        if agent and (old != store.semantic.get(old.id) or new != store.semantic.get(new.id)
                      or len(store.conflicts.pending_for_new(new.id)) != 1):
            return {"conflictId": conflict_id, "status": "pending",
                    "evidence": "核验期间事实或冲突已变动，请刷新", "source": "pending"}
        with _tx(store, "dsh-ui: conflict resolve #%d -> %s" % (conflict_id, resolution)):
            resolved = resolve_conflict(store, conflict_id, resolution)
            if resolved and evidence:
                store.conn.execute(
                    "UPDATE memory_conflict SET reason=TRIM(reason || ?) WHERE conflict_id=?",
                    ("\n" + evidence, conflict_id))
                store.log("conflict", conflict_id,
                          "agent_verify" if source == "local" else "agent_adjudicate",
                          evidence)
    if resolved is None:  # 并发下被别的进程抢先裁决
        raise ReqError("冲突 #%d 不存在或已裁决" % conflict_id, code="NOT_FOUND")

    return {"conflictId": conflict_id, "resolution": resolution,
            "oldId": int(resolved.get("old_id") or 0),
            "newId": int(resolved.get("new_id") or 0),
            "status": "resolved", "evidence": evidence, "source": source,
            "confidence": confidence, "channel": channel, "model": model}


def op_conflict_resolve_all(store, args: dict) -> dict:
    """逐条让 AI Agent 裁决；不再用规则批量收口。

    顺序：
    1) 本机路径/探针能区分的冲突先用本地证据（不花 Token，也不让模型猜本机事实）；
    2) 本地不能区分的交给 AI LLM Agent（维护通道逐条判断，Token 计入 conflict 分类）；
    3) 模型不可用、返回格式坏或置信度低于阈值时保留 pending，不硬判、不复活休眠行。

    这样「全部裁决」的真实含义是「能判的判，判不了的留下」，而不是为了清空队列
    把冲突标成 resolved 却不动事实。
    """
    rows = store.conn.execute(
        "SELECT conflict_id FROM memory_conflict WHERE status='pending' ORDER BY conflict_id ASC"
    ).fetchall()
    items = []
    resolved = local_resolved = llm_resolved = deferred = errors = 0
    llm_calls = 0
    for row in rows:
        conflict_id = int(row[0])
        try:
            item = op_conflict_resolve(store, {"id": conflict_id, "resolution": "agent"})
        except ReqError as exc:
            errors += 1
            item = {"conflictId": conflict_id, "status": "error",
                    "code": exc.code, "evidence": str(exc)}
        except Exception as exc:  # noqa: BLE001 - 单条失败不能中断整批
            errors += 1
            log("conflict.resolve-all #%d failed: %s" % (conflict_id, exc))
            item = {"conflictId": conflict_id, "status": "error",
                    "code": "ERROR", "evidence": str(exc)}
        else:
            source = item.get("source") or ""
            if item.get("status") == "resolved":
                resolved += 1
                if source == "local":
                    local_resolved += 1
                elif source == "llm":
                    llm_resolved += 1
            else:
                deferred += 1
                if item.get("channel"):
                    llm_calls += 1
        if item.get("channel") and item.get("source") == "llm":
            llm_calls += 1
        items.append(item)

    remaining = int(store.conn.execute(
        "SELECT COUNT(*) FROM memory_conflict WHERE status='pending'"
    ).fetchone()[0])
    return {"total": len(rows), "resolved": resolved,
            "resolvedByAgent": resolved, "resolvedByLocal": local_resolved,
            "resolvedByLlm": llm_resolved, "deferred": deferred,
            "resolvedByRules": 0, "pendingAfterAgent": deferred,
            "pendingAfter": remaining, "errors": errors,
            "llmCalls": llm_calls, "byResolution": {}, "needsReview": [],
            "items": items}


#: op 名 -> 处理函数
HANDLERS = {
    "overview": op_overview,
    "users.list": op_users_list,
    "facts": op_facts,
    "fact": op_fact,
    "episodes": op_episodes,
    "procedures": op_procedures,
    "conflicts": op_conflicts,
    "vcs": op_vcs,
    "battery": op_battery,
    "inject": op_inject,
    "recall": op_recall,
    "probes.run": op_probes_run,
    "probes.autogen": op_probes_autogen,
    "probes.analyze": op_probes_analyze,
    "probes.reconcile": op_probes_reconcile,
    "probes.status": op_probes_status,
    "tokens.summary": op_tokens_summary,
    "fact.archive": op_fact_archive,
    "conflict.resolve": op_conflict_resolve,
    "conflict.resolve-all": op_conflict_resolve_all,
}


# --------------------------------------------------------------------------
# 启动与主循环
# --------------------------------------------------------------------------

def _bootstrap(argv):
    """按 main.py 的顺序装配 settings/store，返回 SqliteStore。

    顺序是本文件最容易被改坏的地方：--profile 决定灌哪份 config/<名>.env，
    MEMAGENT_USER 决定 DB_PATH 落在 data/ 还是 data/users/<id>/；两者都必须
    早于 import memagent.settings，因为 settings 在 import 期就把它们定死了。
    """
    parser = argparse.ArgumentParser(
        prog="memory_bridge.py",
        description="dsh-supermemory-plugin 的常驻 JSONL 桥（只服务固定 op 集合）")
    parser.add_argument("--profile", default="", help="配置档名（config/<名>.env）")
    parser.add_argument("--user", default="", help="多用户库用户 id")
    parser.add_argument("--project", default="", help="项目根（默认取 cwd）")
    args, _unknown = parser.parse_known_args(argv)

    project = os.path.abspath(args.project or os.getcwd())
    if project and project not in sys.path:
        sys.path.insert(0, project)   # sys.path[0] = projectPath（cwd）

    # 1) profile 预扫描（只写 os.environ，纯标准库，不 import settings）
    from memagent import profiles as _profiles
    _profiles.scan_argv_for_profile(argv)

    # 2) 用户 id 必须在 settings import 之前落进环境
    if args.user:
        from memagent import users as _users
        try:
            user_id = _users.normalize_user_id(args.user)
        except ValueError as exc:
            raise SystemExit("非法用户 id：%s" % exc) from None
        os.environ["MEMAGENT_USER"] = user_id

    # 3) 最后才 import settings / 存储层
    from memagent import settings
    from memagent.storage import SqliteStore

    os.makedirs(settings.DATA_DIR, exist_ok=True)
    store = SqliteStore()
    log("ready db=%s user=%s profile=%s" % (
        settings.DB_PATH, settings.ACTIVE_USER, settings.ACTIVE_PROFILE or "(default)"))
    return store


def _flush_token_usage(store) -> None:
    """桥内每次 op 结束都把客户端的 usage 队列落盘；空队列不碰库。"""
    try:
        from memagent import token_usage
        token_usage.flush(store.conn)
    except Exception as exc:  # noqa: BLE001 - 计量失败不能影响 op 结果
        log("token usage flush failed: %s" % exc)


WORKSPACE_WRITES = {"workspace.save", "workspace.turn", "workspace.lesson", "workspace.card.refresh"}


def _run_workspace(root, op, args, handler):
    try:
        from memagent.storage.workspaces import open_workspace
    except ModuleNotFoundError as exc:
        if exc.name != "memagent.storage.workspaces":
            raise
        raise ReqError("外部后端未支持工作区记忆，请升级后端或使用内置后端",
                       code="WORKSPACE_UNSUPPORTED") from None
    from workspace_memory import (project_card, recent_receipts, refresh_card, save_lesson,
                                  save_manual, save_turn, valid_at)

    def run(db):
        if op == "workspace.status":
            return {"receipts": recent_receipts(db, args["sessionId"]), "exists": db is not None}
        if op == "workspace.card":
            return {"card": project_card(db)}
        if op == "workspace.save":
            return save_manual(db, args)
        if op == "workspace.turn":
            return save_turn(db, args)
        if op == "workspace.lesson":
            return save_lesson(db, args)
        if op == "workspace.card.refresh":
            with db.transaction():
                return {"card": refresh_card(db, args)}
        if op == "facts.at":
            rows = valid_at(db.conn if db else None, args["entity"], args.get("relation", ""), args["at"])
            return {"items": [dict(row) for row in rows]}
        if db is not None:
            if args.get("refreshCard") and op in ("fact.archive", "conflict.resolve"):
                with db.transaction():
                    result = handler(db, args)
                    refresh_card(db, args)
                return result
            return handler(db, args)
        if op in ("recall", "inject"):
            return {"context": "", "hits": [], "rawCount": 0, "injectedCount": 0, "afterGateCount": 0}
        if op in ("facts", "episodes", "procedures", "conflicts"):
            return {"items": [], "total": 0, "offset": args.get("offset", 0)}
        raise ReqError("这个工作区还没有记忆", code="NOT_FOUND")

    key = args.get("workspaceKey")
    if not key:
        return run(root)
    with open_workspace(root, key, create=op in WORKSPACE_WRITES) as db:
        return run(db)


def _serve(store) -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        op = ""
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ReqError("请求必须是 JSON 对象")
            request_id = request.get("id")
            op = str(request.get("op") or "")
            args = request.get("args") or {}
            if not isinstance(args, dict):
                raise ReqError("args 必须是对象")
            handler = HANDLERS.get(op)
            if op not in OPS:
                raise ReqError("未知 op：%s（允许：%s）" % (op, ", ".join(OPS)))
            result = _run_workspace(store, op, args, handler) if (
                args.get("workspaceKey") or handler is None) else handler(store, args)
            response = {"id": request_id, "ok": True, "result": result}
        except ReqError as exc:
            response = {"id": request_id, "ok": False, "error": str(exc), "code": exc.code}
        except Exception as exc:  # noqa: BLE001 - 任何异常都只回错误行，进程不退出
            if getattr(exc, "code", None):
                response = {"id": request_id, "ok": False, "error": str(exc), "code": exc.code}
            else:
                log("op failed:\n%s" % traceback.format_exc())
                response = {"id": request_id, "ok": False, "error": "记忆操作失败", "code": "INTERNAL"}
        if op in TOKEN_FLUSH_OPS:
            _flush_token_usage(store)
        try:
            sys.stdout.write(json.dumps(response, ensure_ascii=False, default=str) + "\n")
            sys.stdout.flush()
        except (BrokenPipeError, OSError):
            # Node 侧已经退出（管道关了）：干净退出，不留孤儿进程
            return 0
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    # Windows 下 stdout 默认 cp936，中文 JSON 会炸/乱码；管道两端统一 UTF-8
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001 - 非文本流/老 Python：交给 PYTHONIOENCODING
            pass
    try:
        store = _bootstrap(argv[1:])
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        log("启动失败：\n%s" % traceback.format_exc())
        return 1
    try:
        return _serve(store)
    except KeyboardInterrupt:
        return 0
    finally:
        _flush_token_usage(store)
        try:
            store.conn.close()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(main())
