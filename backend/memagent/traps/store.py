"""负知识指纹索引（trap_index）：独立 FTS5 表 + 构建 + 精确命中。

为什么不用 external content 表
------------------------------
semantic 的 external content FTS 有两条实测红线：单条 DELETE 与「UPDATE 到空条目」
都会损坏索引（见 memory/episodic.py::_sync_fts 的注释）。陷阱索引需要「先清空
重建」，用 external content 就得 DROP/CREATE，反而更脆。独立 FTS5 表（不挂
content）的 DELETE/INSERT 都安全，代价只是一点空间——教训文本是「几十条」量级。

为什么 build 是「先清空重建」而不是增量
--------------------------------------
指纹抽取规则会演进（新增 kind、修正则）。增量更新会让新旧规则混在一张表里，
无法判断「这条没命中是因为没有指纹还是因为规则旧了」。全量重建是毫秒级，
一致性优先；所以 build 的语义是「用当前规则重建整张索引」，不是 append。

为什么 match 不依赖语义相似度
----------------------------
反例召回要的是「我当时就是被这个标识符坑过」，不是「这段话听起来像」。指纹
命中是精确的、可解释的（返回命中的那个 fingerprint 本身），也天然离线可用。
"""
from __future__ import annotations

import sqlite3

from .extract import extract_fingerprints

#: 从哪些 semantic relation 里收集教训（与项目既有约定一致：英文 + 中文两种写法）
LESSON_RELATIONS = ("lesson", "经验教训", "practice")

#: 单条事实最多收多少指纹，避免一条超长教训把索引撑爆
MAX_PER_FACT = 40

#: 存进索引的教训文本长度上限（注入时只用于展示，不需要全文）
SUMMARY_MAX = 300

TRAP_DDL = ("CREATE VIRTUAL TABLE IF NOT EXISTS trap_index "
            "USING fts5(fingerprint, summary, fact_id UNINDEXED, kind UNINDEXED)")


def ensure(conn) -> None:
    """幂等建索引表。独立 FTS5 表，重复调用安全。"""
    conn.execute(TRAP_DDL)
    conn.commit()


def _table_exists(conn, name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?",
            (name,)).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def build(conn, apply: bool = True) -> dict:
    """从 semantic 的 lesson/经验教训/practice 事实重建整个陷阱索引。

    apply=False 是试跑：只计算「会索引多少条」，不动库（迁移前先看规模）。
    返回 {"facts", "rows", "facts_without_fingerprint", "applied"}。
    """
    if not _table_exists(conn, "semantic"):
        return {"facts": 0, "rows": 0, "facts_without_fingerprint": 0, "applied": False}
    marks = ",".join("?" * len(LESSON_RELATIONS))
    rows = conn.execute(
        f"SELECT id, entity, relation, value FROM semantic"
        f" WHERE status='active' AND relation IN ({marks}) ORDER BY id",
        tuple(LESSON_RELATIONS)).fetchall()
    pairs, no_fp = [], 0
    for row in rows:
        fact_id, relation, value = int(row[0]), str(row[2] or ""), str(row[3] or "").strip()
        fingerprints = extract_fingerprints(value)
        if not fingerprints:
            no_fp += 1
            continue
        summary = value[:SUMMARY_MAX]
        for fingerprint in fingerprints[:MAX_PER_FACT]:
            pairs.append((fingerprint, summary, fact_id, relation))
    if apply:
        ensure(conn)
        conn.execute("DELETE FROM trap_index")
        conn.executemany(
            "INSERT INTO trap_index(fingerprint, summary, fact_id, kind) VALUES(?,?,?,?)", pairs)
        conn.commit()
    return {"facts": len(rows), "rows": len(pairs),
            "facts_without_fingerprint": no_fp, "applied": bool(apply)}


#: FTS5 短语查询里需要转义的只有双引号（双写）
def _fts_phrase(fingerprint: str) -> str:
    return '"' + str(fingerprint).replace('"', '""') + '"'


def _rows_for(conn, fingerprint: str) -> list:
    """先走 FTS5 短语命中；FTS 把标点当分隔符时会漏（如 __init__），再兜底子串匹配。

    必须限定只搜 fingerprint 列（'fingerprint : 短语'）：FTS5 的 MATCH 默认搜
    所有索引列，不限定的话 summary 里的词也会让整条教训「命中」，那就退化成
    全文检索了，违背「按指纹命中、不靠语义相似」的设计。
    """
    try:
        rows = conn.execute(
            "SELECT fact_id, fingerprint, summary FROM trap_index"
            " WHERE trap_index MATCH ? LIMIT 50",
            ("fingerprint : " + _fts_phrase(fingerprint),)).fetchall()
        if rows:
            return rows
    except sqlite3.OperationalError:
        pass                      # 短语被 FTS 判为非法（纯标点等）时直接降级
    try:
        return conn.execute(
            "SELECT fact_id, fingerprint, summary FROM trap_index"
            " WHERE instr(lower(fingerprint), lower(?)) > 0 LIMIT 50",
            (fingerprint,)).fetchall()
    except sqlite3.Error:
        return []


def match(conn, text: str, limit: int = 5) -> list:
    """按指纹命中历史教训，返回 [{"fact_id","fingerprint","summary"}]。

    - 纯读：不建表、不写库（索引不存在时返回空列表，不报错——调用方可能只是
      在 build 之前先查了一下）。
    - 同一事实命中多个指纹时只返回一次，fingerprint 取命中的最长那个（信息量最大）。
    - 排序：命中指纹数多的优先，其次 fact_id 升序（确定性，便于测试与对账）。
    """
    if not text or limit <= 0:
        return []
    if not _table_exists(conn, "trap_index"):
        return []
    fingerprints = extract_fingerprints(text)
    if not fingerprints:
        return []
    best = {}
    for fingerprint in fingerprints:
        if not any(ch.isalnum() for ch in fingerprint):
            continue
        for fact_id, stored_fp, summary in _rows_for(conn, fingerprint):
            fid = int(fact_id or 0)
            if not fid:
                continue
            stored = str(stored_fp or "")
            item = best.get(fid)
            if item is None:
                best[fid] = {"fact_id": fid, "fingerprint": stored,
                             "summary": str(summary or ""), "_score": 1}
            else:
                item["_score"] += 1
                if len(stored) > len(item["fingerprint"]):
                    item["fingerprint"] = stored
    ordered = sorted(best.values(), key=lambda card: (-card["_score"], card["fact_id"]))
    return [{"fact_id": card["fact_id"], "fingerprint": card["fingerprint"],
             "summary": card["summary"]} for card in ordered[:limit]]
