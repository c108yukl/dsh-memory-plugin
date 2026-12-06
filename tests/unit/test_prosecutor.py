"""对抗式检索（prosecutor）单测：四类卡片、优先级、渲染长度、纯读。

用 tmp_path 最小库构造「矛盾/约束/反例/脏事实」各一条，断言的是行为契约：
- 顺序固定为 约束 > 反例 > 矛盾 > 污染；
- 只注入可信来源的约束（llm_inferred 的「要求」不注入）；
- render <= 400 字且空卡片不渲染标题；
- conflict_cards 纯读（不建表、不写库）。
"""
from __future__ import annotations

import sqlite3

import pytest

from memagent.prosecutor import (MAX_RENDER_CHARS, TITLE, TYPE_ORDER,
                                 conflict_cards, render_cards)
from memagent.traps import build as trap_build

DDL = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL, relation TEXT NOT NULL, value TEXT NOT NULL,
    confidence REAL DEFAULT 0, valid_from TEXT NOT NULL DEFAULT '',
    valid_to TEXT DEFAULT '', status TEXT DEFAULT 'active',
    evidence_count INTEGER DEFAULT 1, superseded_by INTEGER DEFAULT 0,
    trust TEXT NOT NULL DEFAULT 'llm_inferred', dirty INTEGER NOT NULL DEFAULT 0);
CREATE VIRTUAL TABLE semantic_fts USING fts5(value, content='semantic', content_rowid='id');
"""


@pytest.fixture()
def conn(tmp_path):
    db = sqlite3.connect(str(tmp_path / "pros.db"))
    db.row_factory = sqlite3.Row
    db.executescript(DDL)
    rows = [
        # 同一实体同一关系两条 active（矛盾）+ 一条被取代的旧值（旧值陷阱）
        ("用户", "编辑器", "VSCode", "active", 0, "", "llm_inferred", 0),
        ("用户", "编辑器", "Vim", "active", 0, "", "user_direct", 0),
        ("用户", "编辑器", "Emacs", "superseded", 1, "2026-01-01", "llm_inferred", 0),
        # 用户明说的硬约束 / 模型推断的「要求」（后者不该注入）
        ("用户", "禁止行为", "不要自动删除记忆", "active", 0, "", "user_direct", 0),
        ("用户", "要求", "回答先给结论", "active", 0, "", "llm_inferred", 0),
        # 探针验证过的硬约束
        ("本机探针", "要求", "跑测试只用 tmp_path", "active", 0, "", "probe_verified", 0),
        # 依赖已变更的脏事实
        ("服务器", "状态", "备用", "active", 0, "", "llm_inferred", 1),
    ]
    db.executemany(
        "INSERT INTO semantic(entity,relation,value,status,superseded_by,valid_to,trust,dirty)"
        " VALUES(?,?,?,?,?,?,?,?)", rows)
    db.commit()
    yield db
    db.close()


def _types(cards):
    return [card["type"] for card in cards]


def _texts(cards):
    return " | ".join(card["text"] for card in cards)


def test_constraint_cards_only_trusted_sources(conn):
    cards = conflict_cards(conn, "随便聊聊")
    constraints = [card for card in cards if card["type"] == "constraint"]
    joined = _texts(constraints)
    assert "不要自动删除记忆" in joined
    assert "跑测试只用 tmp_path" in joined
    assert "回答先给结论" not in joined, "llm_inferred 的约束不许注入"
    assert _types(cards)[0] == "constraint", "硬约束必须排第一"
    assert "用户明说" in joined and "探针验证" in joined


def test_stale_detects_multiple_active_values(conn):
    cards = conflict_cards(conn, "用户 编辑器 怎么选")
    texts = _texts([card for card in cards if card["type"] == "stale"])
    assert "VSCode" in texts and "Vim" in texts
    assert "2 条同时有效的值" in texts


def test_stale_reports_superseded_old_value(conn):
    cards = conflict_cards(conn, "用户 编辑器")
    texts = _texts([card for card in cards if card["type"] == "stale"])
    assert "Emacs" in texts
    assert "VSCode" in texts, "旧值卡片应带上接替它的新值"


def test_stale_uses_current_state_even_without_query_mention(conn):
    cards = conflict_cards(conn, "", current_state={"服务器": "在线"})
    texts = _texts([card for card in cards if card["type"] == "stale"])
    assert "在线" in texts and "当前状态" in texts


def test_dirty_card(conn):
    cards = conflict_cards(conn, "服务器还好吗")
    dirty = [card for card in cards if card["type"] == "dirty"]
    assert dirty and "备用" in dirty[0]["text"] and "dirty" in dirty[0]["text"]
    assert _types(cards)[-1] == "dirty", "污染只是提示，排最后"


def test_trap_card_comes_from_fingerprint_hit(conn):
    cur = conn.execute(
        "INSERT INTO semantic(entity,relation,value,status) VALUES('踩坑记录','lesson',?, 'active')",
        ("SQLite 的 `fts5vocab` 表不能直接 SELECT",))
    fact_id = int(cur.lastrowid)
    conn.commit()
    trap_build(conn)
    cards = conflict_cards(conn, "我又被 fts5vocab 坑了")
    traps = [card for card in cards if card["type"] == "trap"]
    assert len(traps) == 1
    assert traps[0]["fact_id"] == fact_id
    assert "fts5vocab" in traps[0]["text"]


def test_cards_are_sorted_by_type_priority(conn):
    conn.execute(
        "INSERT INTO semantic(entity,relation,value,status) VALUES('踩坑记录','lesson',?,'active')",
        ("`fts5vocab` 不能直接查",))
    conn.commit()
    trap_build(conn)
    cards = conflict_cards(conn, "用户 编辑器 fts5vocab 服务器",
                           current_state={"服务器": "在线"}, limit=10)
    types = _types(cards)
    assert len(types) <= 10
    ranks = [TYPE_ORDER.index(card_type) for card_type in types]
    assert ranks == sorted(ranks), f"卡片必须按优先级排序，实际: {types}"
    assert set(types) == {"constraint", "trap", "stale", "dirty"}


def test_cards_shape_and_limit(conn):
    cards = conflict_cards(conn, "用户 编辑器")
    for card in cards:
        assert set(card) == {"type", "text", "fact_id"}
        assert card["type"] in TYPE_ORDER
        assert isinstance(card["text"], str) and card["text"].strip()
        assert isinstance(card["fact_id"], int)
    assert len(conflict_cards(conn, "用户 编辑器", limit=2)) == 2
    assert conflict_cards(conn, "用户 编辑器", limit=0) == []


def test_conflict_cards_is_pure_read(conn):
    before = conn.total_changes
    cards = conflict_cards(conn, "用户 编辑器", current_state={"用户": "Emacs"})
    render_cards(cards)
    assert conn.total_changes == before, "对抗检索必须纯读（不写库）"
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "trap_index" not in tables, "索引不存在时也不许顺手建表"


def test_render_empty_cards_returns_empty_string():
    assert render_cards([]) == ""
    assert render_cards([{"type": "trap", "text": "   ", "fact_id": 1}]) == ""


def test_render_title_and_one_line_per_card(conn):
    cards = conflict_cards(conn, "用户 编辑器 服务器")
    text = render_cards(cards)
    assert text.startswith(TITLE)
    assert text.count("\n") == len(cards), "除标题外每条卡片恰好一行"
    for card in cards:
        assert card["text"] in text


def test_render_never_exceeds_400_chars():
    cards = [{"type": "trap", "text": "很长的教训文本" * 20, "fact_id": index}
             for index in range(6)]
    text = render_cards(cards)
    assert len(text) <= MAX_RENDER_CHARS
    assert text.startswith(TITLE)
    assert text.endswith("…"), "超长时最后一行应截断并加省略号"


def test_tolerates_old_schema_without_trust_dirty_or_successor(tmp_path):
    """极老库没有 trust/dirty/superseded_by：降级成「少给卡片」，绝不抛。"""
    old = sqlite3.connect(str(tmp_path / "old.db"))
    old.executescript("""
        CREATE TABLE semantic (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity TEXT NOT NULL, relation TEXT NOT NULL, value TEXT NOT NULL,
            confidence REAL DEFAULT 0, valid_from TEXT NOT NULL DEFAULT '',
            valid_to TEXT DEFAULT '', status TEXT DEFAULT 'active', evidence_count INTEGER DEFAULT 1);
    """)
    old.execute("INSERT INTO semantic(entity,relation,value) VALUES('用户','编辑器','VSCode')")
    old.commit()
    cards = conflict_cards(old, "用户 编辑器")
    assert cards == []
    old.close()
