# -*- coding: utf-8 -*-
"""记忆整理引擎单测：dry-run 零写入 / 五个批次 / 幂等 / 事务归属。

测试库是 tmp_path 下的独立 SQLite（最小表结构，列与生产表对齐，含 trust/dirty），
预置脏数据：同义实体、子串实体、日期长句实体、300 字巨行、无标点长行、
语义/情景/程序三张表的重复行、3 条 pending 冲突（1 组集合关系 + 2 组单值）。
不依赖 SqliteStore，不碰 data/memory.db。

事务归属单独验证：引擎只执行 SQL、从不 commit —— 调用方事务里抛异常后
磁盘状态必须原样回滚；apply 全部写折叠进调用方那一个 commit。
"""
from __future__ import annotations

import json
import sqlite3
import sys
import types

import pytest

from memagent.cleanup import engine
from memagent.vcs import VCS

SCHEMA = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL,
    relation TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL DEFAULT 0,
    valid_from TEXT NOT NULL,
    valid_to TEXT DEFAULT '',
    conflict_note TEXT DEFAULT '',
    embedding TEXT DEFAULT '[]',
    status TEXT DEFAULT 'active',
    raw_entity TEXT DEFAULT '',
    raw_value TEXT DEFAULT '',
    superseded_by INTEGER DEFAULT 0,
    evidence_count INTEGER DEFAULT 1,
    source_event_ids TEXT DEFAULT '[]',
    hit_count INTEGER DEFAULT 0,
    validity_context TEXT NOT NULL DEFAULT '',
    trust TEXT NOT NULL DEFAULT 'llm_inferred',
    dirty INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE episodic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL,
    context TEXT DEFAULT '',
    action TEXT DEFAULT '',
    outcome TEXT DEFAULT '',
    importance REAL DEFAULT 0,
    created_at TEXT NOT NULL,
    access_count INTEGER DEFAULT 0,
    strength REAL DEFAULT 0,
    status TEXT DEFAULT 'active',
    embedding TEXT DEFAULT '[]',
    source_ids TEXT DEFAULT '[]',
    summarized_by INTEGER DEFAULT 0,
    is_summary INTEGER DEFAULT 0,
    arousal REAL DEFAULT 0,
    category TEXT DEFAULT '',
    source TEXT NOT NULL DEFAULT 'unknown',
    digest TEXT DEFAULT '',
    shadowed_values TEXT DEFAULT '[]',
    trust TEXT NOT NULL DEFAULT 'llm_inferred'
);
CREATE TABLE procedural (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    trigger TEXT DEFAULT '',
    policy TEXT DEFAULT '',
    success_count INTEGER DEFAULT 0,
    failure_count INTEGER DEFAULT 0,
    usage_count INTEGER DEFAULT 0,
    success_rate REAL DEFAULT 1.0,
    status TEXT DEFAULT 'active'
);
CREATE TABLE memory_conflict (
    conflict_id INTEGER PRIMARY KEY AUTOINCREMENT,
    old_id INTEGER NOT NULL,
    new_id INTEGER NOT NULL,
    conflict_type TEXT DEFAULT 'value_conflict',
    status TEXT DEFAULT 'pending',
    reason TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    resolved_at TEXT DEFAULT '',
    resolution TEXT DEFAULT ''
);
CREATE TABLE entity_alias (
    alias TEXT PRIMARY KEY,
    canonical TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source TEXT DEFAULT 'manual'
);
"""

# 300 字左右的巨行：4 个可独立成条的段 + 1 个碎片段（"太短" 应被丢弃）。
_GIANT_SEGMENTS = [
    "在真实库里语义行的长度分布很不均匀：有的只有四五个字，有的把整段对话塞进一条事实，"
    "检索时只能命中整段的一小部分，等于没有命中",
    "整理引擎的第二步是原子化：把超长行按中英文句号、分号与换行切开，"
    "让每一段都能被单独召回，同时保留证据数与环境前提",
    "原子化只处理 active 行是有意为之：pending 是试用期事实，拆成子行并置为 active "
    "就等于绕过转正通道，这是整理模块不该越过的边界",
    "拆分后的父行不会删除：它被置为 archived，并通过 superseded_by 指向第一个子行，"
    "这样版本链仍可回溯，审计与回滚都不会丢线索",
]
_GIANT = "。".join(_GIANT_SEGMENTS) + "。太短。"
# 无标点长行：切出来只有一段，不应被拆。
_GIANT_ONE = "连续文本" * 60

_TABLES = ("semantic", "episodic", "procedural", "memory_conflict", "entity_alias")


# ---------------------------------------------------------------------------
# 建库 / 造脏数据
# ---------------------------------------------------------------------------
def _add_sem(conn, entity, relation, value, *, confidence=0.8,
             valid_from="2026-01-01", status="active", evidence_count=1,
             validity_context="", raw_value="", raw_entity="",
             trust="llm_inferred", dirty=0):
    cur = conn.execute(
        "INSERT INTO semantic(entity, relation, value, confidence, valid_from,"
        " status, evidence_count, validity_context, raw_value, raw_entity,"
        " trust, dirty) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (entity, relation, value, confidence, valid_from, status,
         evidence_count, validity_context, raw_value, raw_entity, trust, dirty))
    return cur.lastrowid


def _add_epi(conn, summary, source="user", status="active"):
    cur = conn.execute(
        "INSERT INTO episodic(summary, source, status, created_at) VALUES(?,?,?,?)",
        (summary, source, status, "2026-01-01T00:00:00+00:00"))
    return cur.lastrowid


def _add_proc(conn, name, trigger, rate, status="active"):
    cur = conn.execute(
        "INSERT INTO procedural(name, trigger, success_rate, status) VALUES(?,?,?,?)",
        (name, trigger, rate, status))
    return cur.lastrowid


def _add_conflict(conn, old_id, new_id, status="pending"):
    cur = conn.execute(
        "INSERT INTO memory_conflict(old_id, new_id, status, created_at)"
        " VALUES(?,?,?,?)",
        (old_id, new_id, status, "2026-01-01T00:00:00+00:00"))
    return cur.lastrowid


def _seed(conn):
    ids = {}
    # 同义实体组：归一化键都是 aitree
    ids["ai1"] = _add_sem(conn, "AI tree", "项目", "整理引擎所在仓库是长期记忆项目")
    ids["ai2"] = _add_sem(conn, "AI tree", "项目", "整理引擎的代码放在 memagent 目录下")
    ids["ai3"] = _add_sem(conn, "AI tree项目", "项目", "项目根目录是 E 盘下的长期记忆仓库")
    ids["ai4"] = _add_sem(conn, "005-AI tree", "路径", "整库路径由环境变量 MEMAGENT_HOME 决定")
    # 子串组：共享 relation=别名
    ids["mem1"] = _add_sem(conn, "记忆库", "别名", "长期记忆库")
    ids["mem2"] = _add_sem(conn, "记忆库", "别名", "类脑记忆系统")
    ids["mem3"] = _add_sem(conn, "记忆库 v2", "别名", "第二代记忆库")
    # 反例：子串但 relation 不同，不应合并
    ids["neg1"] = _add_sem(conn, "缓存", "类型", "内存缓存")
    ids["neg2"] = _add_sem(conn, "缓存策略", "位置", "写入磁盘前先落缓存")
    # 日期长句实体：不合并，只列 needs_review
    ids["date1"] = _add_sem(conn, "2026-11-24 整理项目", "记录",
                            "那天的整理讨论了归一与去重")
    # 语义重复组：只差标点
    ids["dup_a"] = _add_sem(conn, "user", "prefers", "简洁直接", confidence=0.6)
    ids["dup_b"] = _add_sem(conn, "user", "prefers", "简洁，直接", confidence=0.9)
    ids["dup_c"] = _add_sem(conn, "user", "prefers", "简洁直接。", confidence=0.9)
    # 反例：值相同但 relation 不同，不是重复
    ids["dup_other_rel"] = _add_sem(conn, "user", "dislikes", "简洁直接",
                                    confidence=0.9)
    # 300 字巨行
    ids["giant"] = _add_sem(conn, "user", "总结", _GIANT, confidence=0.95,
                            evidence_count=3,
                            validity_context='{"environment": ["win11"]}',
                            raw_value="原始长文", raw_entity="用户")
    # 无标点长行：切不出第二段，不拆
    ids["giant_one"] = _add_sem(conn, "user", "总结", _GIANT_ONE, confidence=0.9)
    # 集合关系冲突：prefers 允许共存
    ids["pref_old"] = _add_sem(conn, "user", "prefers", "简洁", confidence=0.8,
                               valid_from="2026-01-01")
    ids["pref_new"] = _add_sem(conn, "user", "prefers", "详细", confidence=0.7,
                               valid_from="2026-05-01")
    # 单值冲突 1：新值 valid_from 更新 -> accept-new
    ids["py_old"] = _add_sem(conn, "本机", "python版本", "3.13",
                             valid_from="2026-01-01")
    ids["py_new"] = _add_sem(conn, "本机", "python版本", "3.14",
                             valid_from="2026-06-01")
    # 单值冲突 2：旧值 valid_from 更新 -> keep-old
    ids["node_old"] = _add_sem(conn, "本机", "node版本", "22",
                               valid_from="2026-09-01")
    ids["node_new"] = _add_sem(conn, "本机", "node版本", "20",
                               valid_from="2026-03-01")

    # 情景：完全重复（保留 id 大的一条）
    ids["epi_dup_old"] = _add_epi(conn, "用户在周三下午讨论了记忆整理引擎的设计方案")
    ids["epi_dup_keep"] = _add_epi(conn, "用户在周三下午讨论了记忆整理引擎的设计方案")
    # 情景：近重复（ratio >= 0.92，保留 id 大的一条）
    ids["epi_near_old"] = _add_epi(conn, "团队在周五上午评审了记忆整理引擎的实现方案")
    ids["epi_near_keep"] = _add_epi(conn, "团队在周五上午评审了记忆整理引擎的实现方法")
    # 情景：同一句话但 source 不同 -> 两条独立证据，不合并
    ids["epi_src_user"] = _add_epi(conn, "用户重启了服务", source="user")
    ids["epi_src_tool"] = _add_epi(conn, "用户重启了服务", source="tool")
    ids["epi_unique"] = _add_epi(conn, "今天天气很好")

    # 程序：name+trigger 相同保留 success_rate 高的
    ids["proc_bad"] = _add_proc(conn, "部署", "上线前", 0.4)
    ids["proc_good"] = _add_proc(conn, "部署", "上线前", 0.9)
    ids["proc_other_trigger"] = _add_proc(conn, "部署", "回滚", 1.0)
    ids["proc_named"] = _add_proc(conn, "备份", "每日", 0.8)

    ids["c_both"] = _add_conflict(conn, ids["pref_old"], ids["pref_new"])
    ids["c_new"] = _add_conflict(conn, ids["py_old"], ids["py_new"])
    ids["c_old"] = _add_conflict(conn, ids["node_old"], ids["node_new"])
    return ids


def _make_db(path):
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    ids = _seed(conn)
    conn.commit()
    return conn, ids


def _make_entity_db(path, rows):
    """只建表 + 按 (entity, relation, status) 造 semantic 行，用于归一细粒度用例。"""
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    for entity, relation, status in rows:
        _add_sem(conn, entity, relation, "值-%s" % entity, status=status)
    conn.commit()
    return conn


@pytest.fixture()
def db(tmp_path):
    conn, ids = _make_db(tmp_path / "memory.db")
    yield conn, ids
    conn.close()


@pytest.fixture()
def no_trust(monkeypatch):
    """让 classify_trust 走「trust 包不可用」分支，使 run_all 与队友模块解耦。"""
    monkeypatch.setitem(sys.modules, "memagent.trust", None)
    monkeypatch.setitem(sys.modules, "memagent.trust.trust", None)


def _snapshot(conn):
    out = {}
    for table in _TABLES:
        rows = conn.execute("SELECT * FROM %s ORDER BY 1" % table).fetchall()
        out[table] = [tuple(r) for r in rows]
    return out


def _row(conn, sql, args=()):
    r = conn.execute(sql, args).fetchone()
    return dict(r) if r is not None else None


def _count_pending(conn):
    return conn.execute(
        "SELECT COUNT(*) FROM memory_conflict WHERE status='pending'").fetchone()[0]


def _count_active(conn):
    return conn.execute(
        "SELECT COUNT(*) FROM semantic WHERE status='active'").fetchone()[0]


def _set_sem_status(conn, rid, status, superseded_by=0):
    conn.execute("UPDATE semantic SET status=?, superseded_by=? WHERE id=?",
                 (status, superseded_by, rid))
    conn.commit()


def _iso_conflict(conn, keep_conflict_id):
    """只留一条 pending，其余置 resolved：让单条冲突的断言不受其它冲突影响。"""
    conn.execute("UPDATE memory_conflict SET status='resolved'"
                 " WHERE conflict_id<>? AND status='pending'", (keep_conflict_id,))
    conn.commit()


# ---------------------------------------------------------------------------
# 造数据本身的健康检查（避免巨行长度不达标导致用例假绿）
# ---------------------------------------------------------------------------
def test_fixture_is_dirty(db):
    conn, _ids = db
    assert len(_GIANT) >= 200
    assert len(_GIANT_ONE) >= 200
    assert conn.execute("SELECT COUNT(*) FROM semantic").fetchone()[0] == 22
    assert _count_pending(conn) == 3


# ---------------------------------------------------------------------------
# dry-run 零写入
# ---------------------------------------------------------------------------
def test_dry_run_writes_nothing(db, no_trust):
    conn, _ids = db
    before = _snapshot(conn)
    stats = engine.run_all(conn, apply=False)
    assert _snapshot(conn) == before
    assert stats["apply"] is False
    assert stats["normalize_entities"]["rows_changed"] == 2
    assert stats["normalize_entities"]["aliases"] == 2
    assert stats["atomicize"] == {"rows_split": 1, "children": 4}
    assert stats["dedupe"] == {
        "semantic_dups": 2, "episodic_dups": 2,
        "procedural_dups": 1, "merged": 5,
    }
    assert stats["resolve_conflicts"]["pending_before"] == 3
    assert "error" in stats["classify_trust"]


# ---------------------------------------------------------------------------
# 1) 实体归一
# ---------------------------------------------------------------------------
def test_normalize_entities_apply(db):
    """收紧口径：只合并比较键完全相同的组；子串包含只进 rejected。"""
    conn, _ids = db
    dry = engine.normalize_entities(conn, apply=False)
    applied = engine.normalize_entities(conn, apply=True)

    assert dry["rows_changed"] == applied["rows_changed"] == 2
    assert dry["aliases"] == applied["aliases"] == 2
    assert dry["groups"] == applied["groups"]
    assert len(applied["groups"]) == 1
    group = applied["groups"][0]
    assert group["canonical"] == "AI tree"
    assert set(group["members"]) == {"AI tree", "AI tree项目", "005-AI tree"}
    assert group["reason"] == "exact-key"

    entities = {r["entity"] for r in conn.execute("SELECT DISTINCT entity FROM semantic")}
    assert "AI tree" in entities
    assert "AI tree项目" not in entities
    assert "005-AI tree" not in entities
    # 记忆库 / 记忆库 v2 只共享前缀，属于子串包含 -> 不合并
    assert "记忆库" in entities and "记忆库 v2" in entities
    # 不同 relation 的 缓存 / 缓存策略 不相关，连 rejected 都不该出现
    assert "缓存" in entities and "缓存策略" in entities
    assert "2026-11-24 整理项目" in entities
    assert applied["detail"]["needs_review"] == ["2026-11-24 整理项目"]

    rejected = {r["entity"]: r for r in applied["detail"]["rejected"]}
    assert rejected["记忆库 v2"]["reason"] == "not-equal"
    assert rejected["记忆库 v2"]["candidate"] == "记忆库"
    assert "缓存" not in rejected and "缓存策略" not in rejected

    aliases = {r["alias"]: (r["canonical"], r["source"])
               for r in conn.execute("SELECT alias, canonical, source FROM entity_alias")}
    assert aliases["AI tree项目"] == ("AI tree", "cleanup-v1")
    assert aliases["005-AI tree"] == ("AI tree", "cleanup-v1")
    assert "记忆库 v2" not in aliases


def test_normalize_manual_alias_skips_whole_group(db):
    """人工别名指向别的 canonical -> 整组跳过，人工决定优先于自动归一。"""
    conn, _ids = db
    conn.execute(
        "INSERT INTO entity_alias(alias, canonical, created_at, source)"
        " VALUES('005-AI tree','旧标准','2026-01-01','manual')")
    conn.commit()
    dry = engine.normalize_entities(conn, apply=False)
    applied = engine.normalize_entities(conn, apply=True)
    assert applied["aliases"] == dry["aliases"] == 0
    assert applied["rows_changed"] == dry["rows_changed"] == 0
    assert applied["groups"] == []
    # 整组跳过：AI tree 系列实体原样
    entities = {r["entity"] for r in conn.execute("SELECT DISTINCT entity FROM semantic")}
    assert {"AI tree", "AI tree项目", "005-AI tree"} <= entities
    rejected = {r["entity"]: r for r in applied["detail"]["rejected"]}
    assert rejected["005-AI tree"]["reason"] == "manual-alias"
    assert rejected["005-AI tree"]["manual_canonical"] == "旧标准"
    assert rejected["AI tree项目"]["reason"] == "manual-alias"
    # 人工别名未被覆盖
    row = _row(conn, "SELECT * FROM entity_alias WHERE alias='005-AI tree'")
    assert row["canonical"] == "旧标准" and row["source"] == "manual"


def test_normalize_exact_key_only(tmp_path):
    """真实库同款实体：只合比较键完全相同的组，其余全部进 rejected 并标原因。"""
    rows = [
        ("memory-agent", "lesson", "active"),
        ("005-memory-agent 项目", "lesson", "active"),
        ("dsh-memory-agent", "lesson", "active"),
        ("memory-agent 测试", "lesson", "active"),
        ("memory-agent 运维", "lesson", "active"),
        ("抓取工具", "practice", "active"),
        ("抓取工具交付", "practice", "active"),
        ("抓取工具统一契约", "practice", "active"),
        ("四个p0抓取工具", "practice", "active"),
        ("网页抓取工具", "practice", "active"),
        ("本机抓取工具", "practice", "active"),
        ("ssh", "env_state", "active"),
        ("ssh", "practice", "active"),
        ("ssh key", "practice", "active"),
        ("git", "lesson", "active"),
        ("git推送网络", "lesson", "active"),
    ]
    conn = _make_entity_db(tmp_path / "entities.db", rows)
    try:
        applied = engine.normalize_entities(conn, apply=True)
        conn.commit()
        assert applied["rows_changed"] == 1
        assert applied["aliases"] == 1
        assert len(applied["groups"]) == 1
        group = applied["groups"][0]
        assert group["canonical"] == "memory-agent"
        assert set(group["members"]) == {"memory-agent", "005-memory-agent 项目"}
        assert group["reason"] == "exact-key"
        assert conn.execute(
            "SELECT COUNT(*) FROM semantic WHERE entity='005-memory-agent 项目'"
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM semantic WHERE entity='memory-agent'"
        ).fetchone()[0] == 2

        rejected = {r["entity"]: r["reason"] for r in applied["detail"]["rejected"]}
        assert rejected == {
            "dsh-memory-agent": "different-level",
            "memory-agent 测试": "qualifier",
            "memory-agent 运维": "qualifier",
            "抓取工具交付": "qualifier",
            "抓取工具统一契约": "not-equal",
            "四个p0抓取工具": "qualifier",
            "网页抓取工具": "qualifier",
            "本机抓取工具": "qualifier",
            "ssh key": "qualifier",
            "git推送网络": "not-equal",
        }
    finally:
        conn.close()


def test_normalize_canonical_votes_only_live_rows(tmp_path):
    """canonical 只数 active/pending 行：archived 再多也不参与投票。"""
    rows = [("A项目", "fact", "archived")] * 5 + [("A", "fact", "active")]
    conn = _make_entity_db(tmp_path / "vote.db", rows)
    try:
        applied = engine.normalize_entities(conn, apply=True)
        conn.commit()
        assert len(applied["groups"]) == 1
        assert applied["groups"][0]["canonical"] == "A"
        assert applied["rows_changed"] == 5
        assert applied["aliases"] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM semantic WHERE entity='A项目'").fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM semantic WHERE entity='A'").fetchone()[0] == 6
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 2) 原子化
# ---------------------------------------------------------------------------
def test_atomicize_apply(db):
    conn, ids = db
    dry = engine.atomicize(conn, apply=False)
    assert dry == {"rows_split": 1, "children": 4}
    applied = engine.atomicize(conn, apply=True)
    assert applied == dry

    parent = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["giant"],))
    assert parent["status"] == "archived"
    assert parent["superseded_by"] > ids["giant"]

    first_child = parent["superseded_by"]
    children = [dict(r) for r in conn.execute(
        "SELECT * FROM semantic WHERE id >= ? ORDER BY id LIMIT 4", (first_child,))]
    assert [c["value"] for c in children] == _GIANT_SEGMENTS
    assert children[0]["id"] == first_child
    assert [c["id"] for c in children] == [first_child + i for i in range(4)]
    for c in children:
        assert c["status"] == "active"
        assert abs(c["confidence"] - 0.7) < 1e-9      # min(0.95, 0.7)
        assert c["evidence_count"] == 3
        assert c["validity_context"] == '{"environment": ["win11"]}'
        assert c["raw_value"] == ""
        assert c["raw_entity"] == "用户"
        assert c["trust"] == "llm_inferred"

    # 无标点长行切不出第二段 -> 保持原样
    one = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["giant_one"],))
    assert one["status"] == "active"


def test_atomicize_min_len_threshold(db):
    conn, ids = db
    # 把阈值抬到 1000，巨行也不该被拆
    assert engine.atomicize(conn, min_len=1000, apply=False) == {
        "rows_split": 0, "children": 0}
    assert engine.atomicize(conn, min_len=1000, apply=True) == {
        "rows_split": 0, "children": 0}
    parent = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["giant"],))
    assert parent["status"] == "active"


# ---------------------------------------------------------------------------
# 3) 去重
# ---------------------------------------------------------------------------
def test_dedupe_apply(db):
    conn, ids = db
    dry = engine.dedupe(conn, apply=False)
    assert dry == {"semantic_dups": 2, "episodic_dups": 2,
                   "procedural_dups": 1, "merged": 5}
    applied = engine.dedupe(conn, apply=True)
    assert applied == dry

    status = {r["id"]: r["status"] for r in conn.execute("SELECT id, status FROM semantic")}
    assert status[ids["dup_c"]] == "active"       # confidence 最高 + id 最大
    assert status[ids["dup_a"]] == "archived"
    assert status[ids["dup_b"]] == "archived"
    assert status[ids["dup_other_rel"]] == "active"

    estatus = {r["id"]: r["status"] for r in conn.execute("SELECT id, status FROM episodic")}
    assert estatus[ids["epi_dup_keep"]] == "active"
    assert estatus[ids["epi_dup_old"]] == "archived"
    assert estatus[ids["epi_near_keep"]] == "active"
    assert estatus[ids["epi_near_old"]] == "archived"
    assert estatus[ids["epi_src_user"]] == "active"
    assert estatus[ids["epi_src_tool"]] == "active"
    assert estatus[ids["epi_unique"]] == "active"

    pstatus = {r["id"]: r["status"] for r in conn.execute(
        "SELECT id, status FROM procedural")}
    assert pstatus[ids["proc_good"]] == "active"
    assert pstatus[ids["proc_bad"]] == "archived"
    assert pstatus[ids["proc_other_trigger"]] == "active"


# ---------------------------------------------------------------------------
# 4) 冲突收口
# ---------------------------------------------------------------------------
def test_resolve_conflicts_apply(db):
    conn, ids = db
    dry = engine.resolve_conflicts(conn, apply=False)
    assert dry["pending_before"] == 3
    assert dry["resolved"] == 3
    assert dry["by_resolution"] == {
        "both_kept_active": 1, "both_left_dormant": 0,
        "both": 1, "accept-new": 1, "keep-old": 1,
    }
    assert dry["detail"]["needs_review"] == []
    applied = engine.resolve_conflicts(conn, apply=True)
    assert applied == dry
    assert _count_pending(conn) == 0

    # 集合关系：两条本来就 active -> 维持 active、不写 status、不碰 supersede
    for rid in (ids["pref_old"], ids["pref_new"]):
        row = _row(conn, "SELECT * FROM semantic WHERE id=?", (rid,))
        assert row["status"] == "active"
        assert not row["superseded_by"]

    # 单值：新值 valid_from 更新 -> accept-new
    py_old = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["py_old"],))
    py_new = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["py_new"],))
    assert py_new["status"] == "active"
    assert py_old["status"] == "superseded"
    assert py_old["superseded_by"] == ids["py_new"]

    # 单值：旧值 valid_from 更新 -> keep-old
    node_old = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["node_old"],))
    node_new = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["node_new"],))
    assert node_old["status"] == "active"
    assert node_new["status"] == "superseded"
    assert node_new["superseded_by"] == ids["node_old"]

    conflicts = {r["conflict_id"]: dict(r) for r in conn.execute(
        "SELECT * FROM memory_conflict")}
    assert conflicts[ids["c_both"]]["resolution"] == "both"
    assert conflicts[ids["c_new"]]["resolution"] == "accept-new"
    assert conflicts[ids["c_old"]]["resolution"] == "keep-old"
    for row in conflicts.values():
        assert row["status"] == "resolved"
        assert row["resolved_at"]


def test_resolve_conflicts_stale(db):
    conn, ids = db
    stale_id = _add_conflict(conn, ids["py_old"], 999999)
    conn.commit()
    dry = engine.resolve_conflicts(conn, apply=False)
    assert dry["pending_before"] == 4
    assert dry["by_resolution"]["stale"] == 1
    applied = engine.resolve_conflicts(conn, apply=True)
    assert applied == dry
    assert _count_pending(conn) == 0
    stale = _row(conn, "SELECT * FROM memory_conflict WHERE conflict_id=?",
                 (stale_id,))
    assert stale["resolution"] == "stale" and stale["status"] == "resolved"


def test_both_relation_new_superseded_stays_superseded(db):
    """线上事故回归：集合关系里新行已被取代 -> 不许置回 active。"""
    conn, ids = db
    _iso_conflict(conn, ids["c_both"])
    _set_sem_status(conn, ids["pref_new"], "superseded",
                    superseded_by=ids["pref_old"])
    active_before = _count_active(conn)
    dry = engine.resolve_conflicts(conn, apply=False)
    assert dry["by_resolution"]["both"] == 1
    assert dry["by_resolution"]["both_kept_active"] == 1
    assert dry["by_resolution"]["both_left_dormant"] == 1

    applied = engine.resolve_conflicts(conn, apply=True)
    conn.commit()
    new_row = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["pref_new"],))
    old_row = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["pref_old"],))
    assert new_row["status"] == "superseded"              # 不复活
    assert new_row["superseded_by"] == ids["pref_old"]    # 不清 supersede 链接
    assert old_row["status"] == "active"                  # 本来就 active，维持
    assert _count_active(conn) == active_before           # active 数不增加
    assert applied == dry
    conflict = _row(conn, "SELECT * FROM memory_conflict WHERE conflict_id=?",
                    (ids["c_both"],))
    assert conflict["status"] == "resolved"
    assert conflict["resolution"] == "both"


def test_both_relation_old_archived_stays_archived(db):
    """集合关系里旧行已 archived -> 不许复活。"""
    conn, ids = db
    _iso_conflict(conn, ids["c_both"])
    _set_sem_status(conn, ids["pref_old"], "archived")
    active_before = _count_active(conn)
    applied = engine.resolve_conflicts(conn, apply=True)
    conn.commit()
    old_row = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["pref_old"],))
    new_row = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["pref_new"],))
    assert old_row["status"] == "archived"    # 不复活
    assert new_row["status"] == "active"      # 本来就 active，维持
    assert applied["by_resolution"]["both_kept_active"] == 1
    assert applied["by_resolution"]["both_left_dormant"] == 1
    assert _count_active(conn) == active_before


def test_both_relation_both_active_stay_active(db):
    """两侧本来就 active -> 仍是 both、两侧 active、零语义写。"""
    conn, ids = db
    _iso_conflict(conn, ids["c_both"])
    before = _snapshot(conn)
    applied = engine.resolve_conflicts(conn, apply=True)
    conn.commit()
    for rid in (ids["pref_old"], ids["pref_new"]):
        row = _row(conn, "SELECT * FROM semantic WHERE id=?", (rid,))
        assert row["status"] == "active"
        assert not row["superseded_by"]
    assert applied["by_resolution"] == {
        "both_kept_active": 1, "both_left_dormant": 0, "both": 1}
    assert applied["detail"]["needs_review"] == []
    # 只有 memory_conflict 一行变化，semantic 一行没动
    assert _snapshot(conn)["semantic"] == before["semantic"]


def test_single_value_dormant_keeper_is_not_resurrected(db):
    """单值分支第二处复活口子：keeper 已非 active 时两行都保持原状。"""
    conn, ids = db
    _iso_conflict(conn, ids["c_new"])
    _set_sem_status(conn, ids["py_new"], "archived")   # 更新版 keeper 已休眠
    active_before = _count_active(conn)
    before = _snapshot(conn)
    dry = engine.resolve_conflicts(conn, apply=False)
    assert _snapshot(conn) == before
    assert dry["by_resolution"]["accept-new"] == 1
    needs = dry["detail"]["needs_review"]
    assert len(needs) == 1
    assert needs[0]["conflict_id"] == ids["c_new"]
    assert needs[0]["keeper_status"] == "archived"

    applied = engine.resolve_conflicts(conn, apply=True)
    conn.commit()
    assert applied["detail"] == dry["detail"]
    py_new = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["py_new"],))
    py_old = _row(conn, "SELECT * FROM semantic WHERE id=?", (ids["py_old"],))
    assert py_new["status"] == "archived"   # keeper 不被强行置 active
    assert py_old["status"] == "active"     # loser 也不被动
    assert _count_active(conn) == active_before
    conflict = _row(conn, "SELECT * FROM memory_conflict WHERE conflict_id=?",
                    (ids["c_new"],))
    assert conflict["resolution"] == "accept-new"


# ---------------------------------------------------------------------------
# 5) 信任源委托
# ---------------------------------------------------------------------------
def test_classify_trust_unavailable(db, monkeypatch):
    conn, _ids = db
    monkeypatch.setitem(sys.modules, "memagent.trust", None)
    monkeypatch.setitem(sys.modules, "memagent.trust.trust", None)
    before = _snapshot(conn)
    res = engine.classify_trust(conn, apply=False)
    assert "error" in res
    assert res["semantic"] == {} and res["episodic"] == {}
    assert _snapshot(conn) == before


def test_classify_trust_delegates(db, monkeypatch):
    conn, _ids = db
    calls = []

    def backfill(conn_arg, apply=True):
        calls.append((conn_arg is conn, apply))
        return {"semantic": {"changed": 1}, "episodic": {"changed": 0}}

    fake_mod = types.ModuleType("memagent.trust.trust")
    fake_mod.backfill = backfill
    fake_pkg = types.ModuleType("memagent.trust")
    fake_pkg.trust = fake_mod
    fake_pkg.backfill = backfill
    fake_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "memagent.trust", fake_pkg)
    monkeypatch.setitem(sys.modules, "memagent.trust.trust", fake_mod)

    dry = engine.classify_trust(conn, apply=False)
    assert calls[-1] == (True, False)
    assert dry["semantic"] == {"changed": 1}
    assert dry["episodic"] == {"changed": 0}
    assert dry["applied"] is False

    applied = engine.classify_trust(conn, apply=True)
    assert calls[-1] == (True, True)
    assert applied["applied"] is True


# ---------------------------------------------------------------------------
# 汇总 / 幂等 / dry-run 与 apply 统计一致
# ---------------------------------------------------------------------------
def test_apply_is_idempotent(db, no_trust):
    conn, _ids = db
    engine.run_all(conn, apply=True)
    second = engine.run_all(conn, apply=True)
    assert second["normalize_entities"]["aliases"] == 0
    assert second["normalize_entities"]["rows_changed"] == 0
    assert second["atomicize"] == {"rows_split": 0, "children": 0}
    assert second["dedupe"]["merged"] == 0
    assert second["resolve_conflicts"]["pending_before"] == 0


def test_dry_run_and_apply_stats_match(db, no_trust):
    conn, _ids = db
    before = _snapshot(conn)
    dry = engine.run_all(conn, apply=False)
    assert _snapshot(conn) == before            # dry-run 一行没写
    applied = engine.run_all(conn, apply=True)
    assert _snapshot(conn) != before            # apply 确实写了
    for step in ("normalize_entities", "atomicize", "dedupe", "resolve_conflicts"):
        assert dry[step] == applied[step], step
    assert "error" in dry["classify_trust"]
    assert "error" in applied["classify_trust"]
    assert _count_pending(conn) == 0


# ---------------------------------------------------------------------------
# 行工厂无关性：默认 tuple 行也能跑
# ---------------------------------------------------------------------------
def test_engine_works_with_tuple_rows(tmp_path):
    conn = sqlite3.connect(str(tmp_path / "tuple.db"))
    conn.executescript(SCHEMA)
    _seed(conn)
    conn.commit()
    assert conn.row_factory is None
    dry = engine.normalize_entities(conn, apply=False)
    # C 口径（只合并归一化后完全相同的组）：seed 里 3 条候选只应合掉 2 条
    assert dry["rows_changed"] == 2
    assert dry["detail"].get("rejected")
    engine.dedupe(conn, apply=True)
    archived = conn.execute(
        "SELECT COUNT(*) FROM semantic WHERE status='archived'").fetchone()[0]
    assert archived == 2
    conn.close()


# ---------------------------------------------------------------------------
# 事务归属：引擎不 commit，调用方事务回滚后磁盘状态原样
# ---------------------------------------------------------------------------
def _vcs_db(path):
    conn = sqlite3.connect(str(path))
    conn.executescript(SCHEMA)
    _seed(conn)
    conn.commit()
    conn.close()
    vcs = VCS.open(str(path))
    vcs.init()
    return vcs


def test_engine_never_commits(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "memagent.trust", None)
    monkeypatch.setitem(sys.modules, "memagent.trust.trust", None)
    vcs = _vcs_db(tmp_path / "rollback.db")
    try:
        before = _snapshot(vcs.conn)
        with pytest.raises(RuntimeError):
            with vcs.transaction("整理（会失败）", author="cleanup"):
                engine.run_all(vcs.conn, apply=True)
                raise RuntimeError("boom")
        # 引擎若偷偷 commit，回滚就带不走它的写
        assert _snapshot(vcs.conn) == before
        assert vcs.conn.execute(
            "SELECT COUNT(*) FROM vcs_version").fetchone()[0] == 0
        assert vcs.conn.execute(
            "SELECT COUNT(*) FROM vcs_commit WHERE id>0").fetchone()[0] == 0
    finally:
        vcs.conn.close()


def test_apply_folds_into_one_callers_commit(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "memagent.trust", None)
    monkeypatch.setitem(sys.modules, "memagent.trust.trust", None)
    vcs = _vcs_db(tmp_path / "commit.db")
    try:
        with vcs.transaction("整理 5 批", author="cleanup") as cid:
            stats = engine.run_all(vcs.conn, apply=True)
        assert stats["atomicize"]["children"] == 4
        log = vcs.log(10)
        assert len(log) == 1
        assert log[0]["id"] == cid
        assert log[0]["message"] == "整理 5 批"
        assert json.loads(log[0]["stats"])["versions"] > 0
        assert _count_pending(vcs.conn) == 0
        assert vcs.head() == cid

        # dry-run 不产生 commit（空事务会被丢弃）
        n0 = len(vcs.log(10))
        with vcs.transaction("只统计"):
            engine.run_all(vcs.conn, apply=False)
        assert len(vcs.log(10)) == n0
    finally:
        vcs.conn.close()
