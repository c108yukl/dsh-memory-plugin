"""LLM Token 用量计量：分类作用域、内存队列、落库与时间段聚合。

为什么放在这里而不是客户端里：同一个 LLM 调用会被不同入口触发（探针分析、
睡眠巩固、写入管线、检索深搜、Agent 对话），调用方只声明"现在属于哪一类工作"，
真正的 usage 解析与落库由客户端统一做。这样任何新增调用点只要包一层
@token_usage.scoped("probe") 就不会漏账，也不需要每个调用点都拿到 DB 连接。

计量口径：
- 云端 OpenAI 兼容响应读 usage.prompt_tokens / completion_tokens / total_tokens；
  Anthropic Messages 读 input_tokens / output_tokens；
- 嵌入响应同样读 usage（OpenAI 兼容网关一般会回 prompt_tokens）；
- 网关没回 usage（本地 LM Studio 常见）时按字符数估算并标 estimated=1，
  前端必须能区分"真实计量"和"估算"。

队列是进程内的：常驻桥在写操作/维护类 op 后 flush，CLI 在退出前 flush。进程被杀时
未 flush 的少量记录会丢，这是为了避免在每个客户端里持有 DB 连接。
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import threading
from datetime import datetime, timedelta, timezone

from memagent.core.clock import now_dt, now_iso

#: 单一真源：新建库的 SCHEMA 与旧库首次 flush 都用这份 DDL。
TOKEN_USAGE_DDL = """
CREATE TABLE IF NOT EXISTS token_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'other',
    operation TEXT DEFAULT '',
    channel TEXT DEFAULT '',
    model TEXT DEFAULT '',
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    calls INTEGER DEFAULT 1,
    estimated INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_token_usage_created
    ON token_usage(created_at);
CREATE INDEX IF NOT EXISTS idx_token_usage_category_created
    ON token_usage(category, created_at);
"""

CATEGORY_LABELS = {
    "probe": "探针分析",
    "consolidation": "记忆巩固",
    "encoding": "记忆编码",
    "auto_memory": "会话记忆保存",
    "maintenance": "维护整理",
    "retrieval": "检索召回",
    "conflict": "AI 冲突裁决",
    "forgetting": "遗忘降级",
    "chat": "其他对话",
    "other": "未分类",
}

MEMORY_CATEGORIES = ("consolidation", "encoding", "auto_memory", "maintenance",
                    "conflict", "forgetting")
PROBE_CATEGORIES = ("probe",)

RANGES = {
    "24h": {"label": "近 24 小时", "bucket": "hour", "bucket_label": "按小时"},
    "7d": {"label": "近 7 天", "bucket": "day", "bucket_label": "按天"},
    "30d": {"label": "近 30 天", "bucket": "day", "bucket_label": "按天"},
    "all": {"label": "全部", "bucket": "day", "bucket_label": "按天"},
}

_INSERT_SQL = (
    "INSERT INTO token_usage(created_at, category, operation, channel, model,"
    " prompt_tokens, completion_tokens, total_tokens, calls, estimated)"
    " VALUES(?,?,?,?,?,?,?,?,?,?)"
)

_CURRENT: contextvars.ContextVar[tuple[str, str] | None] = contextvars.ContextVar(
    "memagent_token_scope", default=None)
_PENDING: list[tuple] = []
_LOCK = threading.Lock()
_MAX_PENDING = 5000


# --------------------------------------------------------------------------
# 作用域：调用方声明这段工作属于哪一类
# --------------------------------------------------------------------------

@contextlib.contextmanager
def scope(category: str, operation: str = ""):
    """强制设置当前分类（覆盖外层）；退出时恢复外层。"""
    token = _CURRENT.set((str(category or "other"), str(operation or "")))
    try:
        yield
    finally:
        _CURRENT.reset(token)


@contextlib.contextmanager
def ensure_scope(category: str, operation: str = ""):
    """仅在外层没有分类时设置；已有分类时保持调用方更具体的标签。"""
    if _CURRENT.get() is not None:
        yield
        return
    with scope(category, operation):
        yield


def scoped(category: str, operation: str = ""):
    """装饰器版强制作用域；operation 缺省取函数名。"""
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with scope(category, operation or fn.__name__):
                return fn(*args, **kwargs)
        return wrapper
    return decorate


def current_scope() -> tuple[str, str]:
    return _CURRENT.get() or ("other", "")


# --------------------------------------------------------------------------
# 记录：客户端解析 usage 后调用
# --------------------------------------------------------------------------

def _as_int(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def estimate_tokens(text: str) -> int:
    """无 usage 时的保守估算：中文按 1 字 1 token，其余按 4 字符 1 token。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return max(1, cjk + (len(text) - cjk + 3) // 4)


def record(category: str | None = None, operation: str | None = None,
           *, channel: str = "", model: str = "", prompt_tokens: int = 0,
           completion_tokens: int = 0, total_tokens: int = 0, calls: int = 1,
           estimated: bool = False) -> None:
    """入内存队列；真正落库由 flush() 做。空数据不记，避免制造零值行。"""
    prompt_tokens = _as_int(prompt_tokens)
    completion_tokens = _as_int(completion_tokens)
    total_tokens = max(_as_int(total_tokens), prompt_tokens + completion_tokens)
    if total_tokens <= 0:
        return
    cat, op = current_scope()
    row = (
        now_iso(),
        str(category or cat or "other"),
        str(operation if operation is not None else op or ""),
        str(channel or ""),
        str(model or ""),
        prompt_tokens,
        completion_tokens,
        total_tokens,
        max(1, _as_int(calls) or 1),
        1 if estimated else 0,
    )
    with _LOCK:
        _PENDING.append(row)
        if len(_PENDING) > _MAX_PENDING:
            del _PENDING[:len(_PENDING) - _MAX_PENDING]


def record_usage(usage, *, model: str = "", channel: str = "",
                 prompt_text: str = "", completion_text: str = "",
                 prompt_tokens: int | None = None,
                 completion_tokens: int | None = None,
                 estimated: bool | None = None) -> None:
    """解析 OpenAI / Anthropic 的 usage 对象；缺失时按文本估算。

    prompt_tokens / completion_tokens 显式传入时优先（调用方已知 input 数组长度、
    或想覆盖网关的异常字段）。estimated 缺省由"是否有 usage"决定。
    """
    usage = usage if isinstance(usage, dict) else {}
    has_usage = bool(usage)
    p = _as_int(prompt_tokens) if prompt_tokens is not None else _as_int(
        usage.get("prompt_tokens", usage.get("input_tokens")))
    c = _as_int(completion_tokens) if completion_tokens is not None else _as_int(
        usage.get("completion_tokens", usage.get("output_tokens")))
    total = _as_int(usage.get("total_tokens"))
    if not has_usage:
        p = p or estimate_tokens(prompt_text)
        c = c or estimate_tokens(completion_text)
    if estimated is None:
        estimated = not has_usage
    record(channel=channel, model=model, prompt_tokens=p, completion_tokens=c,
           total_tokens=total, estimated=bool(estimated))


# --------------------------------------------------------------------------
# 落库与聚合
# --------------------------------------------------------------------------

def ensure_table(conn) -> None:
    conn.executescript(TOKEN_USAGE_DDL)


def flush(conn) -> int:
    """把内存队列写入 token_usage；空队列不碰库（只读路径零写入）。"""
    with _LOCK:
        rows = _PENDING[:]
        _PENDING.clear()
    if not rows:
        return 0
    try:
        ensure_table(conn)
        conn.executemany(_INSERT_SQL, rows)
        conn.commit()
    except Exception:
        # 落库失败不能静默丢账：放回队首，下一次 flush 再试。
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            pass
        with _LOCK:
            _PENDING[:0] = rows
        raise
    return len(rows)


def reset_pending() -> None:
    """清空队列（测试用；生产进程没有理由调用）。"""
    with _LOCK:
        _PENDING.clear()


def _blank() -> dict:
    return {"prompt": 0, "completion": 0, "total": 0, "calls": 0, "estimated": 0}


def _add(dst: dict, row) -> None:
    dst["prompt"] += _as_int(row["prompt_tokens"])
    dst["completion"] += _as_int(row["completion_tokens"])
    dst["total"] += max(_as_int(row["total_tokens"]),
                        _as_int(row["prompt_tokens"]) + _as_int(row["completion_tokens"]))
    dst["calls"] += _as_int(row["calls"]) or 1
    if "estimated" in row.keys() and row["estimated"]:
        dst["estimated"] += _as_int(row["calls"]) or 1


def _group_for(category: str) -> str:
    if category in PROBE_CATEGORIES:
        return "probe"
    if category in MEMORY_CATEGORIES:
        return "memory"
    return "other"


def _bucket_key(dt: datetime, unit: str) -> str:
    if unit == "hour":
        return dt.strftime("%Y-%m-%dT%H")
    if unit == "month":
        return dt.strftime("%Y-%m")
    return dt.strftime("%Y-%m-%d")


def _bucket_label(key: str, unit: str) -> str:
    if unit == "hour":
        return key[11:13] + ":00"
    if unit == "month":
        return key
    return key[5:]


def _bucket_expr(unit: str) -> str:
    # created_at 统一是 UTC ISO（+00:00）；按本机时区分桶，前端看到的时间才符合直觉。
    fmt = {"hour": "%Y-%m-%dT%H", "month": "%Y-%m", "day": "%Y-%m-%d"}[unit]
    return "strftime('" + fmt + "', created_at, 'localtime')"


def _iter_buckets(start: datetime, end: datetime, unit: str) -> list[str]:
    keys: list[str] = []
    cur = start
    if unit == "hour":
        cur = cur.replace(minute=0, second=0, microsecond=0)
        end = end.replace(minute=0, second=0, microsecond=0)
        while cur <= end and len(keys) < 2000:
            keys.append(_bucket_key(cur, unit))
            cur += timedelta(hours=1)
    elif unit == "month":
        cur = cur.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        end = end.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        while cur <= end and len(keys) < 2000:
            keys.append(_bucket_key(cur, unit))
            cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    else:
        cur = cur.replace(hour=0, minute=0, second=0, microsecond=0)
        end = end.replace(hour=0, minute=0, second=0, microsecond=0)
        while cur <= end and len(keys) < 2000:
            keys.append(_bucket_key(cur, unit))
            cur += timedelta(days=1)
    return keys


def _range_plan(conn, range_key: str):
    """返回 (key, spec, since_local, until_local, unit, series_start, series_end)。"""
    key = range_key if range_key in RANGES else "7d"
    spec = RANGES[key]
    now_local = now_dt().astimezone()
    if key == "all":
        try:
            row = conn.execute("SELECT MIN(created_at) FROM token_usage").fetchone()
            first = row[0] if row else None
        except Exception:  # noqa: BLE001 - 旧库还没有 token_usage 表
            first = None
        if not first:
            return key, spec, None, now_local, "day", None, now_local
        try:
            first_local = datetime.fromisoformat(first).astimezone()
        except ValueError:
            first_local = now_local - timedelta(days=30)
        span_days = max(0, (now_local - first_local).days)
        unit = "month" if span_days >= 120 else "day"
        return key, spec, first_local, now_local, unit, first_local, now_local
    if key == "24h":
        start = now_local.replace(minute=0, second=0, microsecond=0) - timedelta(hours=23)
        unit = "hour"
    elif key == "7d":
        start = now_local.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=6)
        unit = "day"
    else:
        start = now_local.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=29)
        unit = "day"
    return key, spec, start, now_local, unit, start, now_local


def summary(conn, range_key: str = "7d") -> dict:
    """返回前端 Token 面板所需的完整聚合结果。只读；表不存在时返回全零。"""
    key, spec, since_local, until_local, unit, series_start, series_end = _range_plan(
        conn, range_key)
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='token_usage'").fetchone()
    totals = _blank()
    categories: list[dict] = []
    groups = {
        "memory": {"label": "维护记忆", **_blank()},
        "probe": {"label": "探针分析", **_blank()},
        "other": {"label": "其他", **_blank()},
    }
    series: list[dict] = []
    recent: list[dict] = []
    since_iso = (since_local.astimezone(timezone.utc).isoformat(timespec="seconds")
                 if since_local else "")
    if exists:
        if since_iso:
            rows = conn.execute(
                "SELECT category, operation, channel, model,"
                " SUM(prompt_tokens) AS prompt_tokens,"
                " SUM(completion_tokens) AS completion_tokens,"
                " SUM(total_tokens) AS total_tokens,"
                " SUM(calls) AS calls, SUM(estimated) AS estimated"
                " FROM token_usage WHERE created_at >= ?"
                " GROUP BY category, operation, channel, model",
                (since_iso,)).fetchall()
            cat_map: dict[str, dict] = {}
            for row in rows:
                cat = row["category"] or "other"
                _add(totals, row)
                bucket = cat_map.setdefault(cat, {"key": cat, **_blank()})
                _add(bucket, row)
                _add(groups[_group_for(cat)], row)
            categories = sorted(cat_map.values(), key=lambda c: c["total"], reverse=True)
            for c in categories:
                c["label"] = CATEGORY_LABELS.get(c["key"], c["key"])
                c["percent"] = round(c["total"] * 100.0 / totals["total"], 1) if totals["total"] else 0.0

            expr = _bucket_expr(unit)
            srows = conn.execute(
                "SELECT category, " + expr + " AS bucket,"
                " SUM(prompt_tokens) AS prompt_tokens,"
                " SUM(completion_tokens) AS completion_tokens,"
                " SUM(total_tokens) AS total_tokens,"
                " SUM(calls) AS calls, SUM(estimated) AS estimated"
                " FROM token_usage WHERE created_at >= ?"
                " GROUP BY category, bucket", (since_iso,)).fetchall()
            bucket_map: dict[str, dict] = {}
            for row in srows:
                bkey = row["bucket"]
                if not bkey:
                    continue
                item = bucket_map.setdefault(bkey, {
                    "key": bkey, "label": _bucket_label(bkey, unit),
                    **_blank(), "memory": 0, "probe": 0, "other": 0,
                })
                _add(item, row)
                item[_group_for(row["category"] or "other")] += max(
                    _as_int(row["total_tokens"]),
                    _as_int(row["prompt_tokens"]) + _as_int(row["completion_tokens"]))
            if series_start and series_end:
                for bkey in _iter_buckets(series_start, series_end, unit):
                    item = bucket_map.get(bkey) or {
                        "key": bkey, "label": _bucket_label(bkey, unit),
                        **_blank(), "memory": 0, "probe": 0, "other": 0,
                    }
                    series.append(item)
            else:
                series = []
        recent_rows = conn.execute(
            "SELECT created_at, category, operation, channel, model,"
            " prompt_tokens, completion_tokens, total_tokens, calls, estimated"
            " FROM token_usage ORDER BY id DESC LIMIT 30").fetchall()
        for row in recent_rows:
            recent.append({
                "at": row["created_at"],
                "category": row["category"] or "other",
                "label": CATEGORY_LABELS.get(row["category"] or "other", row["category"] or "other"),
                "operation": row["operation"] or "",
                "channel": row["channel"] or "",
                "model": row["model"] or "",
                "prompt": _as_int(row["prompt_tokens"]),
                "completion": _as_int(row["completion_tokens"]),
                "total": max(_as_int(row["total_tokens"]),
                             _as_int(row["prompt_tokens"]) + _as_int(row["completion_tokens"])),
                "estimated": bool(row["estimated"]),
            })
    if key == "all":
        spec = {**spec, "bucket": unit,
                "bucket_label": "按月" if unit == "month" else "按天"}
    return {
        "generatedAt": now_iso(),
        "range": {
            "key": key,
            "label": spec["label"],
            "bucket": unit,
            "bucketLabel": spec["bucket_label"],
            "since": since_iso or None,
            "until": until_local.astimezone(timezone.utc).isoformat(timespec="seconds"),
        },
        "totals": totals,
        "groups": groups,
        "categories": categories,
        "series": series,
        "recent": recent,
    }
