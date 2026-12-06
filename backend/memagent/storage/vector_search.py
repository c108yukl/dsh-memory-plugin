"""SQLite 精确向量检索与逐行缓存版本。"""
from __future__ import annotations

import heapq
import json
import math
import sqlite3
from array import array
from threading import Lock

from memagent import settings
from memagent.storage.full_text import UNDISPUTED
from memagent.core.clock import now_iso
from memagent.core.vectors import dot_product, query_dot_product, unit_vector

_TABLES = ("episodic", "semantic")


def _revision_triggers(table: str) -> str:
    # 随机版本在回滚后也不会重用，避免读到同一连接中未提交过的向量。
    mark = f"""
        INSERT INTO vector_revision (kind, memory_id, revision)
        VALUES ('{table}', NEW.id, randomblob(16))
        ON CONFLICT (kind, memory_id) DO UPDATE SET revision=excluded.revision;
    """
    return f"""
    CREATE TRIGGER IF NOT EXISTS vector_{table}_insert AFTER INSERT ON {table} BEGIN
        {mark}
    END;
    CREATE TRIGGER IF NOT EXISTS vector_{table}_update AFTER UPDATE ON {table}
        WHEN OLD.id IS NOT NEW.id OR OLD.embedding IS NOT NEW.embedding BEGIN
        DELETE FROM vector_revision WHERE kind='{table}' AND memory_id=OLD.id AND OLD.id IS NOT NEW.id;
        {mark}
    END;
    CREATE TRIGGER IF NOT EXISTS vector_{table}_blob_update AFTER UPDATE OF embedding_blob ON {table}
        WHEN OLD.id IS NEW.id AND OLD.embedding IS NEW.embedding
             AND OLD.embedding_blob IS NOT NEW.embedding_blob BEGIN
        {mark}
    END;
    CREATE TRIGGER IF NOT EXISTS vector_{table}_delete AFTER DELETE ON {table} BEGIN
        DELETE FROM vector_revision WHERE kind='{table}' AND memory_id=OLD.id;
    END;
    CREATE TRIGGER IF NOT EXISTS vector_{table}_json_sync AFTER UPDATE OF embedding ON {table}
        WHEN OLD.embedding IS NOT NEW.embedding AND OLD.embedding_blob IS NEW.embedding_blob BEGIN
        UPDATE {table} SET embedding_blob=X'' WHERE id=NEW.id;
    END;
    CREATE TRIGGER IF NOT EXISTS vector_{table}_invalidate_provenance
        AFTER UPDATE OF id, embedding, embedding_blob ON {table}
        WHEN OLD.id IS NOT NEW.id OR OLD.embedding IS NOT NEW.embedding
             OR OLD.embedding_blob IS NOT NEW.embedding_blob BEGIN
        DELETE FROM vector_provenance WHERE kind='{table}' AND memory_id=OLD.id;
    END;
    CREATE TRIGGER IF NOT EXISTS vector_{table}_delete_provenance AFTER DELETE ON {table} BEGIN
        DELETE FROM vector_provenance WHERE kind='{table}' AND memory_id=OLD.id;
    END;
    CREATE TRIGGER IF NOT EXISTS vector_{table}_insert_provenance AFTER INSERT ON {table} BEGIN
        DELETE FROM vector_provenance WHERE kind='{table}' AND memory_id=NEW.id;
    END;
    """


# ---- 向量模型来源（provenance）--------------------------------------------
# 为什么需要：reembed 过去只统计维度，三个盲区都真实存在——
#   1. 云端/本地嵌入失败时适配层静默返回哈希兜底向量（adapters/llm/*_client.embed），
#      旧实现把它当成功写库：整库被悄悄换成 64 维哈希，而维度统计「依旧一致」；
#   2. 同维不同模型（例如换了一个 1024 维嵌入服务）完全不可见，新旧向量在同一余弦
#      空间静默混用；
#   3. embedded=0 / 有失败时，只要 after 维度仍是单值，旧实现就写 dim_consistent=True
#      并记 migration_log=ok。
# 本表记录「每个向量由哪个模型产生」——(model, dim, fingerprint) 三元组才是身份，
# 同名模型换了权重/版本时靠 fingerprint（固定探针输出的摘要）区分；
# vector_model_state 记录该仓储当前声明的模型与收敛状态，供 reembed 判覆盖率、
# 供检索闸门在未收敛时跳过**已知**旧模型向量：宁可暂时少召回，也不把两种模型的
# 向量混在同一个余弦空间里比较。
#
# 维护责任：只有 maintenance.reembed 写这两张表。普通写入路径不写 provenance
# （写入层拿不到模型身份），因此「有 provenance 且与当前模型不符」= 确定过期，
# 「无 provenance」= 未知（存量行/常规写入）——reembed 一律当待重嵌，检索闸门对
# 未知行保持宽容（向后兼容），只拦截有据可查的不同模型向量。
VECTOR_PROVENANCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS vector_provenance (
    kind TEXT NOT NULL,
    memory_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    fingerprint TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (kind, memory_id)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS vector_model_state (
    kind TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    fingerprint TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'unknown',
    total INTEGER NOT NULL DEFAULT 0,
    covered INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
) WITHOUT ROWID;
"""


# 存量行无需回填：无版本记录的向量照常读，首次改写时由触发器生成版本。
VECTOR_REVISION_SCHEMA = """
CREATE TABLE IF NOT EXISTS vector_revision (
    kind TEXT NOT NULL,
    memory_id INTEGER NOT NULL,
    revision BLOB NOT NULL,
    PRIMARY KEY (kind, memory_id)
) WITHOUT ROWID;
""" + VECTOR_PROVENANCE_SCHEMA + "".join(_revision_triggers(table) for table in _TABLES)


def encode_embedding(values) -> bytes:
    if values is None:
        return b""
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError, OverflowError):
        return b""
    if not vector or not all(math.isfinite(value) for value in vector):
        return b""
    return array("f", vector).tobytes()


def _validated_vector(raw: str | bytes | None) -> tuple[array, float] | None:
    """Decode one stored embedding, rejecting empty, non-numeric or non-finite data.

    The finite check is done by a C-level dot product instead of a Python
    all(map(isfinite, ...)) scan: NaN and +/-Inf both make the squared norm
    non-finite, so one pass protects the hot path without a per-element loop.
    """
    if not raw:
        return None
    if isinstance(raw, bytes):
        try:
            vector = array("d", array("f", raw))
        except (OverflowError, TypeError, ValueError):
            return None
    else:
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, list) or not parsed:
            return None
        try:
            vector = array("d", parsed)
        except (OverflowError, TypeError, ValueError):
            return None
    if not vector:
        return None
    try:
        norm_sq = dot_product(vector, vector)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(norm_sq):
        return None
    return vector, norm_sq


def decode_embedding(raw: str | bytes | None) -> list[float]:
    validated = _validated_vector(raw)
    return validated[0].tolist() if validated is not None else []


def _decode(raw: str | bytes | None) -> tuple[array, float] | None:
    validated = _validated_vector(raw)
    if validated is None:
        return None
    vector, norm_sq = validated
    try:
        norm = math.sqrt(norm_sq)
    except (OverflowError, ValueError):
        return None
    return (vector, norm) if norm > 0 and math.isfinite(norm) else None


def _check_vector_kind(kind: str) -> str:
    if kind not in _TABLES:
        raise ValueError(f"Unknown vector kind: {kind}")
    return kind


def record_vector_provenance(conn: sqlite3.Connection, kind: str, memory_id: int,
                             model: str, dim: int, fingerprint: str = "") -> None:
    """记录一条向量由哪个嵌入模型产生（调用方负责 commit，重复记录以最新为准）。

    只在 reembed **确认写入成功** 后调用：失败行保留旧记录/保持无记录，绝不给旧向量
    打上新模型标签——这正是「禁止静默混用」的落点。
    """
    kind = _check_vector_kind(kind)
    conn.execute(
        "INSERT INTO vector_provenance (kind, memory_id, model, dim, fingerprint, updated_at)"
        " VALUES (?,?,?,?,?,?)"
        " ON CONFLICT (kind, memory_id) DO UPDATE SET model=excluded.model,"
        " dim=excluded.dim, fingerprint=excluded.fingerprint, updated_at=excluded.updated_at",
        (kind, int(memory_id), str(model), int(dim), str(fingerprint or ""), now_iso()))


def delete_vector_provenance(conn: sqlite3.Connection, kind: str,
                             memory_id: int | None = None) -> None:
    """删除一条/整类向量的来源记录（调用方负责 commit；迁移或清理用）。"""
    kind = _check_vector_kind(kind)
    if memory_id is None:
        conn.execute("DELETE FROM vector_provenance WHERE kind=?", (kind,))
    else:
        conn.execute("DELETE FROM vector_provenance WHERE kind=? AND memory_id=?",
                     (kind, int(memory_id)))


def vector_provenance_map(conn: sqlite3.Connection, kind: str) -> dict[int, dict]:
    """一次读出某仓储全部向量的来源记录：{memory_id: {model, dim, fingerprint}}。"""
    kind = _check_vector_kind(kind)
    rows = conn.execute(
        "SELECT memory_id, model, dim, fingerprint FROM vector_provenance WHERE kind=?",
        (kind,))
    return {int(row[0]): {"model": row[1], "dim": int(row[2]),
                          "fingerprint": row[3] or ""} for row in rows}


def get_vector_model_state(conn: sqlite3.Connection, kind: str) -> dict | None:
    """读某仓储声明的当前向量模型与收敛状态（纯读；表缺失时返回 None）。"""
    kind = _check_vector_kind(kind)
    try:
        row = conn.execute(
            "SELECT model, dim, fingerprint, status, total, covered"
            " FROM vector_model_state WHERE kind=?", (kind,)).fetchone()
    except sqlite3.OperationalError:  # 裸连接/旧库没建表：按「未知」处理
        return None
    if row is None:
        return None
    return {"kind": kind, "model": row[0], "dim": int(row[1]),
            "fingerprint": row[2] or "", "status": row[3],
            "total": int(row[4]), "covered": int(row[5])}


def set_vector_model_state(conn: sqlite3.Connection, kind: str, model: str, dim: int,
                           fingerprint: str = "", status: str = "unknown",
                           total: int = 0, covered: int = 0) -> None:
    """写入某仓储的当前向量模型与收敛状态（调用方负责 commit）。

    status：applying（迁移中/中断）/ ok（全库收敛到该模型）/ partial（部分行未收敛）/
    error（一条都没写成）。检索闸门对非 ok 状态生效。
    """
    kind = _check_vector_kind(kind)
    conn.execute(
        "INSERT INTO vector_model_state"
        " (kind, model, dim, fingerprint, status, total, covered, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?)"
        " ON CONFLICT (kind) DO UPDATE SET model=excluded.model, dim=excluded.dim,"
        " fingerprint=excluded.fingerprint, status=excluded.status,"
        " total=excluded.total, covered=excluded.covered, updated_at=excluded.updated_at",
        (kind, str(model), int(dim), str(fingerprint or ""), str(status),
         int(total), int(covered), now_iso()))


class VectorSearch:
    """遍历所有可检索向量，按余弦降序、同分按 id 升序返回。"""

    def __init__(self, conn: sqlite3.Connection, table: str):
        if table not in _TABLES:
            raise ValueError(f"Unknown vector table: {table}")
        self._conn = conn
        self._table = table
        self._cache: dict[int, tuple[bytes | None, tuple[array, float] | None]] = {}
        self._cache_bytes = 0
        self._lock = Lock()
        self._has_vector_fn = f"has_cached_{table}_vector"
        conn.create_function(self._has_vector_fn, 2, self._has_vector)

    def _has_vector(self, memory_id: int, revision: bytes | None) -> bool:
        cached = self._cache.get(memory_id)
        return cached is not None and cached[0] == revision

    def search(self, query: list[float], limit: int, *, exclude_disputed: bool = False) -> list[tuple[int, float]]:
        statuses = settings.RETRIEVABLE_STATUSES
        if limit <= 0 or not query or not statuses:
            return []
        unit_query = unit_vector(query)
        if unit_query is None:
            return []
        with self._lock:
            scores = self._scores(unit_query, statuses, exclude_disputed)
            return heapq.nlargest(limit, scores, key=lambda match: (match[1], -match[0]))

    def _scores(self, query: list[float], statuses: tuple[str, ...], exclude_disputed: bool):
        dot = query_dot_product(query)
        # Model identity, eligibility, revision and bytes must describe the same SQLite snapshot.
        marks = ",".join("?" for _ in statuses)
        conflict_filter = f" AND {UNDISPUTED}" if exclude_disputed else ""
        rows = self._conn.execute(f"""
            SELECT memory.id, ver.revision,
                   CASE WHEN {self._has_vector_fn}(memory.id, ver.revision)
                        THEN NULL ELSE COALESCE(NULLIF(memory.embedding_blob, X''), memory.embedding) END
            FROM {self._table} AS memory
            LEFT JOIN vector_revision ver ON ver.kind=? AND ver.memory_id=memory.id
            LEFT JOIN vector_model_state gate ON gate.kind=? AND gate.status<>'ok'
                AND gate.dim=? AND gate.model<>''
            LEFT JOIN vector_provenance prov ON prov.kind=gate.kind AND prov.memory_id=memory.id
            WHERE memory.status IN ({marks}) {conflict_filter}
                AND (prov.kind IS NULL OR (prov.model=gate.model AND prov.dim=gate.dim
                                           AND prov.fingerprint=gate.fingerprint))
        """, (self._table, self._table, len(query), *statuses))
        next_cache = {}
        total_bytes = 0
        for memory_id, revision, raw in rows:
            if self._has_vector(memory_id, revision):
                entry = self._cache[memory_id]
            else:
                entry = (revision, _decode(raw))
            decoded = entry[1]
            vector_bytes = 0 if decoded is None else len(decoded[0]) * decoded[0].itemsize
            if (len(next_cache) < settings.VECTOR_CACHE_MAX
                    and total_bytes + vector_bytes <= settings.VECTOR_CACHE_MAX_BYTES):
                next_cache[memory_id] = entry
                total_bytes += vector_bytes
            if decoded is not None and len(decoded[0]) == len(query):
                vector, stored_norm = decoded
                yield memory_id, max(-1.0, min(1.0, dot(vector) / stored_norm))
        self._cache = next_cache
        self._cache_bytes = total_bytes

    def cache_stats(self) -> dict[str, int]:
        """Return the current decoded-vector cache footprint for diagnostics."""
        with self._lock:
            return {"entries": len(self._cache), "bytes": self._cache_bytes}
