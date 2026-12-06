"""负知识指纹（traps）单测：抽取六类指纹、全量重建索引、精确命中。

用 tmp_path 最小库（只建 semantic），不碰线上库；教训文本用真实的踩坑描述
（SQLite FTS 陷阱 / Windows 命令坑 / 路径坑），断言的是「指纹命中」而不是
「语义相似」——向量相似度判相近的文本，如果指纹不同就必须不命中。
"""
from __future__ import annotations

import sqlite3

import pytest

from memagent.traps import build, extract_fingerprints, match

DDL = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL DEFAULT '',
    relation TEXT NOT NULL,
    value TEXT NOT NULL,
    status TEXT DEFAULT 'active');
"""

LESSON_SQLITE = ("SQLite 的 `fts5vocab` 表不能直接 SELECT；删 .db-wal 之前先 checkpoint，"
                 "否则会 database disk image is malformed。")
LESSON_WINDOWS = ("Windows 下裸跑 dir 会报 FileNotFoundError / WinError 2；"
                  "端口 7890 被代理占用时要先 netstat -ano。")
LESSON_PATH = ("不要直接打开 C:\\Example Workspace\\memory-agent\\data\\memory.db（线上库），"
               "测试一律用 tmp_path。")


@pytest.fixture()
def conn(tmp_path):
    db = sqlite3.connect(str(tmp_path / "traps.db"))
    db.executescript(DDL)
    db.commit()
    yield db
    db.close()


def _add(conn, value, relation="lesson", entity="踩坑记录", status="active"):
    cur = conn.execute(
        "INSERT INTO semantic(entity,relation,value,status) VALUES(?,?,?,?)",
        (entity, relation, value, status))
    conn.commit()
    return int(cur.lastrowid)


def _index_rows(conn):
    return conn.execute(
        "SELECT fact_id, fingerprint FROM trap_index ORDER BY rowid").fetchall()


def _table_exists(conn, name):
    return conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()[0] > 0


# ---------------- 指纹抽取 ----------------

def test_extract_backtick_sql_error_and_sqlite_tokens():
    fps = extract_fingerprints(LESSON_SQLITE)
    lowered = [fp.lower() for fp in fps]
    assert "fts5vocab" in lowered
    assert "database disk image is malformed" in lowered
    assert ".db-wal" in lowered


def test_extract_exception_error_code_and_port():
    lowered = [fp.lower() for fp in extract_fingerprints(LESSON_WINDOWS)]
    assert "filenotfounderror" in lowered
    assert "winerror:2" in lowered
    assert "port:7890" in lowered


def test_extract_windows_path_keeps_spaces_and_normalizes_separators():
    fps = extract_fingerprints(LESSON_PATH)
    assert "C:/Example Workspace/memory-agent/data/memory.db" in fps


def test_extract_sql_phrase_and_http_code():
    lowered = [fp.lower() for fp in
               extract_fingerprints("建表前先 CREATE VIRTUAL TABLE IF NOT EXISTS；"
                                    "报 errno 13 或 HTTP 404 就是它。")]
    assert "create virtual table" in lowered
    assert "errno:13" in lowered
    assert "http:404" in lowered


def test_extract_empty_and_plain_prose_yield_nothing():
    assert extract_fingerprints("") == []
    assert extract_fingerprints("今天天气不错，适合散步。") == []
    assert extract_fingerprints("please update the user profile today") == []


def test_extract_dedupes_repeated_identifiers():
    fps = extract_fingerprints("`fts5vocab` 和 `fts5vocab` 是同一个坑")
    assert [fp.lower() for fp in fps].count("fts5vocab") == 1


# ---------------- 索引构建 ----------------

def test_build_dry_run_does_not_touch_database(conn):
    _add(conn, LESSON_SQLITE)
    got = build(conn, apply=False)
    assert got["applied"] is False and got["facts"] == 1 and got["rows"] > 0
    assert not _table_exists(conn, "trap_index"), "试跑不许建表/写库"


def test_build_indexes_only_active_lesson_relations(conn):
    keep_1 = _add(conn, LESSON_SQLITE, relation="lesson")
    keep_2 = _add(conn, LESSON_WINDOWS, relation="经验教训")
    keep_3 = _add(conn, LESSON_PATH, relation="practice")
    _add(conn, "今天天气不错", relation="lesson")
    _add(conn, LESSON_SQLITE, relation="lesson", status="superseded")
    _add(conn, "喜欢简洁", relation="prefers", entity="用户")
    got = build(conn)
    assert got["facts"] == 4                  # 4 条 active lesson 关系
    assert got["facts_without_fingerprint"] == 1   # 天气那条抽不出指纹
    indexed = {row[0] for row in _index_rows(conn)}
    assert indexed == {keep_1, keep_2, keep_3}
    assert len(_index_rows(conn)) == got["rows"]


def test_build_rebuilds_idempotently(conn):
    _add(conn, LESSON_SQLITE)
    first = build(conn)
    second = build(conn)
    assert first["rows"] == second["rows"]
    assert len(_index_rows(conn)) == second["rows"], "先清空重建：重复 build 不许叠行"


# ---------------- 精确命中 ----------------

def test_match_hits_by_fingerprint_not_similarity(conn):
    fact_id = _add(conn, LESSON_SQLITE)
    build(conn)
    hits = match(conn, "我又被 fts5vocab 坑了一次")
    assert [hit["fact_id"] for hit in hits] == [fact_id]
    assert hits[0]["fingerprint"] == "fts5vocab"
    assert set(hits[0]) == {"fact_id", "fingerprint", "summary"}
    # 「SQLite 有什么坑」不含任何指纹 -> 不命中（不做语义相似召回）
    assert match(conn, "SQLite 有什么坑") == []


def test_match_only_searches_fingerprint_column(conn):
    """summary 里出现的词不能算命中——否则就退化成全文检索了。"""
    _add(conn, LESSON_SQLITE)
    build(conn)
    conn.execute(
        "INSERT INTO trap_index(fingerprint,summary,fact_id,kind)"
        " VALUES('marker-x','summary 里提到 fts5vocab 但没有该指纹',99,'lesson')")
    conn.commit()
    ids = [hit["fact_id"] for hit in match(conn, "fts5vocab")]
    assert 99 not in ids


def test_match_returns_fact_once_and_respects_limit(conn):
    _add(conn, "打开线上 `memory.db` 之前先备份。")
    _add(conn, "测试里不要连真实 `memory.db`。")
    _add(conn, "复制 `memory.db` 到 tmp 再跑迁移。")
    build(conn)
    hits = match(conn, "`memory.db`", limit=2)
    assert len(hits) == 2
    assert len({hit["fact_id"] for hit in hits}) == 2, "同一事实命中多个指纹只返回一次"
    assert match(conn, "`memory.db`", limit=0) == []


def test_match_on_missing_index_returns_empty(conn):
    _add(conn, LESSON_SQLITE)
    assert match(conn, "fts5vocab") == []


def test_match_handles_empty_text_and_punctuation(conn):
    _add(conn, LESSON_SQLITE)
    build(conn)
    assert match(conn, "") == []
    assert match(conn, "。。。！！！") == []
