
"""记忆版本控制（VCS）schema：表、触发器、列的幂等迁移。

设计约束：
- 只版本化「状态变更」，不版本化读侧流水（retrieve / implicit_review / rif_suppress
  仍然只进 meta 表）。按 2026-11-24 盘点：写侧 1,169 条 vs 读侧 111,023 条，
  全量版本化会让条目从 1.7k 涨到 11 万。
- embedding 绝不进版本库（11.27 MB，正文只有 74 KB）；payload 的列清单里没有它。
- 任何写入（哪怕绕过 Python API 直接 SQL）都必须被捕获：靠触发器而不是靠自觉。
- 触发器在 vcs_ctx 为空时自动开一个 auto commit，保证「一次写 = 一个 commit」；
  批量操作走 vcs.transaction() 把多条写折叠成一个 commit。
"""
from __future__ import annotations

import sqlite3

SCHEMA_VERSION = 1

# 需要版本化的表：表名 -> (行键列, 参与比对的列, payload 列)
# 比对列用于 UPDATE 触发器的 WHEN 子句：只有这些列变了才记版本，
# hit_count / access_count / strength / last_access_at 这类读侧计数不制造 commit。
_TABLES = {
    "semantic": (
        "id",
        # confidence 刻意不参与比对：retrieve 的 boost_access 会按 0.01 衰减置信度，
        # 那是读侧副作用，不该每个命中写一个 commit（实测一天能刷出 1.8 万个）。
        ["entity", "relation", "value", "valid_from", "valid_to", "status",
         "evidence_count", "validity_context", "superseded_by", "raw_entity", "raw_value",
         "trust", "dirty"],
        ["id", "entity", "relation", "value", "confidence", "valid_from", "valid_to", "status",
         "evidence_count", "validity_context", "superseded_by", "raw_entity", "raw_value",
         "trust", "dirty"],
    ),
    "episodic": (
        "id",
        ["summary", "context", "action", "outcome", "importance", "status", "source",
         "arousal", "category", "digest", "shadowed_values", "is_summary", "created_at"],
        ["id", "summary", "context", "action", "outcome", "importance", "status", "source",
         "arousal", "category", "digest", "shadowed_values", "is_summary", "created_at"],
    ),
    "procedural": (
        "id",
        ["name", "trigger", "policy", "status"],
        ["id", "name", "trigger", "policy", "status"],
    ),
    "memory_conflict": (
        "conflict_id",
        ["old_id", "new_id", "status", "resolution", "reason"],
        ["conflict_id", "old_id", "new_id", "status", "resolution", "reason", "created_at"],
    ),
}

DDL = """
CREATE TABLE IF NOT EXISTS vcs_branch (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    parent_branch INTEGER,
    base_commit INTEGER,
    scope TEXT DEFAULT '',
    status TEXT DEFAULT 'active',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vcs_commit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    branch_id INTEGER NOT NULL DEFAULT 1,
    parent_id INTEGER,
    author TEXT DEFAULT 'system',
    message TEXT DEFAULT '',
    ts TEXT NOT NULL,
    schema_version INTEGER DEFAULT 1,
    diff_hash TEXT DEFAULT '',
    stats TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS vcs_version (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    commit_id INTEGER NOT NULL,
    table_name TEXT NOT NULL,
    row_id INTEGER NOT NULL,
    op TEXT NOT NULL,
    before_json TEXT DEFAULT '',
    after_json TEXT DEFAULT '',
    text_hash TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS vcs_blob (hash TEXT PRIMARY KEY, text TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS vcs_ref (name TEXT PRIMARY KEY, commit_id INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS vcs_tag (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL,
    commit_id INTEGER NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS vcs_ctx (
    token INTEGER PRIMARY KEY CHECK (token = 1),
    commit_id INTEGER,
    branch_id INTEGER DEFAULT 1,
    author TEXT DEFAULT 'system',
    message TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS vcs_dep (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id INTEGER NOT NULL,
    dep_kind TEXT NOT NULL,
    dep_ref TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vcs_merge_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    branch TEXT NOT NULL,
    target TEXT NOT NULL,
    commit_id INTEGER,
    rows INTEGER DEFAULT 0,
    conflicts INTEGER DEFAULT 0,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vcs_shadow (
    branch_id INTEGER NOT NULL,
    table_name TEXT NOT NULL,
    row_id INTEGER NOT NULL,
    op TEXT NOT NULL,
    payload_json TEXT DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (branch_id, table_name, row_id)
);
CREATE INDEX IF NOT EXISTS idx_vcs_ver_commit ON vcs_version(commit_id);
CREATE INDEX IF NOT EXISTS idx_vcs_ver_row ON vcs_version(table_name, row_id);
CREATE INDEX IF NOT EXISTS idx_vcs_commit_branch ON vcs_commit(branch_id, id);
CREATE INDEX IF NOT EXISTS idx_vcs_dep_fact ON vcs_dep(fact_id);
CREATE INDEX IF NOT EXISTS idx_vcs_shadow_branch ON vcs_shadow(branch_id, table_name);
"""


def _json(prefix: str, cols) -> str:
    return "json_object(" + ",".join("'%s',%s.%s" % (c, prefix, c) for c in cols) + ")"


def _auto_commit_sql(table: str, op: str) -> str:
    return (
        "  INSERT INTO vcs_commit(branch_id,parent_id,author,message,ts,schema_version)\n"
        "  SELECT COALESCE((SELECT branch_id FROM vcs_ctx WHERE token=1),1),\n"
        "         (SELECT NULLIF(commit_id,0) FROM vcs_ref WHERE name='main'),\n"
        "         COALESCE(NULLIF((SELECT author FROM vcs_ctx WHERE token=1),''),'auto'),\n"
        "         COALESCE(NULLIF((SELECT message FROM vcs_ctx WHERE token=1),''),'auto: " + table + "." + op + "'),\n"
        "         strftime('%Y-%m-%dT%H:%M:%f+00:00','now')," + str(SCHEMA_VERSION) + "\n"
        "  WHERE (SELECT commit_id FROM vcs_ctx WHERE token=1) IS NULL;\n"
    )


def _auto_ref_sql() -> str:
    """自动提交后推进 main 指针。必须放在 vcs_version 插入之后，
    否则 INSERT OR REPLACE 会改写 last_insert_rowid()，让版本挂到错误的 commit 上。"""
    return (
        "  INSERT OR REPLACE INTO vcs_ref(name,commit_id)\n"
        "  SELECT 'main', (SELECT MAX(id) FROM vcs_commit)\n"
        "  WHERE (SELECT commit_id FROM vcs_ctx WHERE token=1) IS NULL;\n"
    )


def _triggers(table: str) -> list:
    key, changed, payload = _TABLES[table]
    when = " OR ".join("OLD.{0} IS NOT NEW.{0}".format(c) for c in changed)
    head_ai = ("CREATE TRIGGER IF NOT EXISTS vcs_{t}_ai AFTER INSERT ON {t} BEGIN\n"
               .format(t=table))
    head_au = ("CREATE TRIGGER IF NOT EXISTS vcs_{t}_au AFTER UPDATE ON {t} WHEN {w} BEGIN\n"
               .format(t=table, w=when))
    head_ad = ("CREATE TRIGGER IF NOT EXISTS vcs_{t}_ad AFTER DELETE ON {t} BEGIN\n"
               .format(t=table))
    body = ("  INSERT INTO vcs_version(commit_id,table_name,row_id,op,before_json,after_json)\n"
            "  VALUES (COALESCE((SELECT commit_id FROM vcs_ctx WHERE token=1), last_insert_rowid()),\n"
            "          '{t}', {key}, '{op}', {before}, {after});\n"
            + _auto_ref_sql() +
            "END")
    ai = head_ai + _auto_commit_sql(table, "create") + body.format(
        t=table, key="NEW." + key, op="create", before="''", after=_json("NEW", payload))
    au = head_au + _auto_commit_sql(table, "update") + body.format(
        t=table, key="NEW." + key, op="update",
        before=_json("OLD", payload), after=_json("NEW", payload))
    ad = head_ad + _auto_commit_sql(table, "delete") + body.format(
        t=table, key="OLD." + key, op="delete", before=_json("OLD", payload), after="''")
    return [ai, au, ad]


# 列迁移：新增列（幂等）。trust 是「信任源污点」方向的最小落地；dirty 是因果依赖图。
COLUMN_MIGRATIONS = {
    "semantic": {
        "trust": "TEXT NOT NULL DEFAULT 'llm_inferred'",
        "dirty": "INTEGER NOT NULL DEFAULT 0",
    },
    "episodic": {
        "trust": "TEXT NOT NULL DEFAULT 'llm_inferred'",
    },
}


def _existing_tables(conn) -> set:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def apply(conn, with_triggers: bool = True) -> dict:
    """幂等：建表、加列、建触发器、seed main 分支与 ctx。返回做了什么。"""
    done = {"tables": [], "columns": [], "triggers": 0}
    conn.executescript(DDL)
    tables = _existing_tables(conn)
    for table, cols in COLUMN_MIGRATIONS.items():
        if table not in tables:
            continue
        have = {r[1] for r in conn.execute("PRAGMA table_info(%s)" % table)}
        for col, decl in cols.items():
            if col not in have:
                conn.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, col, decl))
                done["columns"].append("%s.%s" % (table, col))
    now = conn.execute("SELECT strftime('%Y-%m-%dT%H:%M:%f+00:00','now')").fetchone()[0]
    cur = conn.execute("SELECT id FROM vcs_branch WHERE name='main'")
    row = cur.fetchone()
    if row:
        main_id = row[0]
    else:
        cur = conn.execute(
            "INSERT INTO vcs_branch(name,parent_branch,base_commit,scope,status,created_at)"
            " VALUES('main',NULL,NULL,'global','active',?)", (now,))
        main_id = cur.lastrowid
    conn.execute("INSERT OR IGNORE INTO vcs_ref(name,commit_id) VALUES('main',0)")
    conn.execute("INSERT OR IGNORE INTO vcs_ctx(token,commit_id,branch_id,author,message)"
                 " VALUES(1,NULL,?,'system','')", (main_id,))
    if with_triggers:
        # 触发器定义会随版本演进（例如 confidence 退出比对列），IF NOT EXISTS 会让
        # 老库永远停在旧定义上。这里先删后建：幂等、便宜，也保证「代码改了=库生效」。
        for table in _TABLES:
            if table not in tables:
                continue
            for op in ("ai", "au", "ad"):
                conn.execute("DROP TRIGGER IF EXISTS vcs_%s_%s" % (table, op))
        for table in _TABLES:
            if table not in tables:
                continue
            for sql in _triggers(table):
                conn.execute(sql)
                done["triggers"] += 1
    conn.commit()
    done["main_branch"] = main_id
    return done
