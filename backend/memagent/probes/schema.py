"""探针表（probe）与分析运行记录：一条探针一行，幂等建表。

设计取舍
--------
- **探针定义不进 VCS 版本库**：探针是「配置」而不是「记忆」。VCS 只版本化
  semantic/episodic/procedural/memory_conflict 四张表；probe 表的 last_* 三列
  是每轮巡检覆盖写的读侧结果，塞进版本库只会制造海量无意义 commit。
- **只留最后一次结果**：历史不在这里堆，历史在 semantic 的版本链里——
  sync_state 写出的 env_state 事实会被 VCS 触发器捕获，要追溯「某天机器是什么样」
  去查 commit 而不是查 probe 表。
- **name 唯一**：巡检项的身份是「名字」而不是自增 id，register 因此天然幂等；
  改名即新探针（旧行保留，旧结果仍可解释）。
- **时间戳是审计信息**：created_at / updated_at / last_analyzed_at / archived_at
  分别回答「何时创建」「何时被配置更新」「最近一次被分片分析看见」「何时被回收」。
  这些列不参与探针执行，但让「自动生成的探针从哪来、有没有过期」可追溯。

分析运行表
----------
probe_analysis_run / probe_analysis_shard 记录每次分片分析的开始、结束、分片
边界、候选数、LLM 状态和错误。**只追加不覆盖**：每次分析都留一行，便于回答
「这条探针是哪一轮分析生成的」「上一轮为什么没更新」。与 probe 定义一样不
进 VCS（它们描述配置变更过程，不是记忆内容）。
"""
from __future__ import annotations

from memagent.core.clock import now_iso

# 表结构刻意扁平：ttl_seconds 用整数秒（-1/0 = 永不过期，每轮都跑）。
PROBE_DDL = """
CREATE TABLE IF NOT EXISTS probe (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    target TEXT NOT NULL DEFAULT '',
    expect TEXT NOT NULL DEFAULT '',
    ttl_seconds INTEGER NOT NULL DEFAULT 3600,
    last_run TEXT NOT NULL DEFAULT '',
    last_status TEXT NOT NULL DEFAULT '',
    last_value TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    origin TEXT NOT NULL DEFAULT 'manual',
    updated_at TEXT NOT NULL DEFAULT '',
    last_analyzed_at TEXT NOT NULL DEFAULT '',
    archived_at TEXT NOT NULL DEFAULT '',
    archived_reason TEXT NOT NULL DEFAULT '',
    merged_from TEXT NOT NULL DEFAULT ''
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_probe_name ON probe(name);

CREATE TABLE IF NOT EXISTS probe_analysis_run (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL DEFAULT '',
    finished_at TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'running',
    shard_size INTEGER NOT NULL DEFAULT 0,
    fact_count INTEGER NOT NULL DEFAULT 0,
    shard_count INTEGER NOT NULL DEFAULT 0,
    eligible_count INTEGER NOT NULL DEFAULT 0,
    candidate_count INTEGER NOT NULL DEFAULT 0,
    applied_count INTEGER NOT NULL DEFAULT 0,
    llm_status TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_probe_analysis_run_started
    ON probe_analysis_run(started_at);

CREATE TABLE IF NOT EXISTS probe_analysis_shard (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    shard_index INTEGER NOT NULL DEFAULT 0,
    first_fact_id INTEGER NOT NULL DEFAULT 0,
    last_fact_id INTEGER NOT NULL DEFAULT 0,
    fact_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    started_at TEXT NOT NULL DEFAULT '',
    finished_at TEXT NOT NULL DEFAULT '',
    candidate_count INTEGER NOT NULL DEFAULT 0,
    llm_status TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    UNIQUE(run_id, shard_index)
);
CREATE INDEX IF NOT EXISTS idx_probe_analysis_shard_run
    ON probe_analysis_shard(run_id, shard_index);

CREATE TABLE IF NOT EXISTS probe_analysis_fact (
    fact_id INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    candidates TEXT NOT NULL
);
"""

#: 老库增量迁移：(列名, 列定义)。SQLite 的 ADD COLUMN 只允许常量默认值。
MIGRATIONS = (
    ("source", "TEXT NOT NULL DEFAULT ''"),
    ("origin", "TEXT NOT NULL DEFAULT 'manual'"),
    ("updated_at", "TEXT NOT NULL DEFAULT ''"),
    ("last_analyzed_at", "TEXT NOT NULL DEFAULT ''"),
    ("archived_at", "TEXT NOT NULL DEFAULT ''"),
    ("archived_reason", "TEXT NOT NULL DEFAULT ''"),
    ("merged_from", "TEXT NOT NULL DEFAULT ''"),
)


def ensure_tables(conn) -> None:
    """幂等建表 + 老库增量迁移（IF NOT EXISTS / ADD COLUMN 都是幂等操作）。

    executescript 会先隐式提交挂起事务（sqlite3 的既定行为）；探针定义是低频写，
    这里不做「不 commit 交给调用方」的优化，避免调用方忘了提交导致表不存在。

    source 记录候选来自哪些语义事实（fact id 逗号分隔），origin 区分
    manual（seed/手写）与 autogen（从记忆自动分析生成）——自动生成的探针被
    误删/改名后还能说清它从哪来。

    老库迁移后把 updated_at 回填成 created_at：没有历史更新时间时，创建时间
    是最诚实的「最后已知变更时间」；空字符串会让排序/展示出现 1970 年。
    """
    conn.executescript(PROBE_DDL)
    cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(probe)")}
    for column, ddl in MIGRATIONS:
        if column not in cols:
            conn.execute(f"ALTER TABLE probe ADD COLUMN {column} {ddl}")
    # archived_at 是迁移列，索引必须建在 ALTER 之后（老库的 CREATE TABLE 里没有它）。
    conn.execute("CREATE INDEX IF NOT EXISTS idx_probe_archived ON probe(archived_at)")
    # 只在确实有旧行时回填；新行 register 会自己写 now_iso()。
    conn.execute("UPDATE probe SET updated_at=created_at"
                 " WHERE updated_at='' AND created_at<>''")
    conn.commit()


def new_run(conn, *, shard_size: int, fact_count: int, shard_count: int,
            llm_status: str = "", model: str = "") -> int:
    """创建一次分析运行记录，返回 run id。调用方负责在结束时 finalize_run。"""
    ensure_tables(conn)
    cur = conn.execute(
        "INSERT INTO probe_analysis_run(started_at,status,shard_size,fact_count,"
        "shard_count,llm_status,model) VALUES(?,?,?,?,?,?,?)",
        (now_iso(), "running", int(shard_size), int(fact_count), int(shard_count),
         llm_status or "", model or ""))
    conn.commit()
    return int(cur.lastrowid)


def finalize_run(conn, run_id: int, *, status: str, eligible_count: int = 0,
                 candidate_count: int = 0, applied_count: int = 0,
                 llm_status: str = "", error: str = "") -> None:
    """结束一次分析运行，写入 finished_at 与统计（幂等，重复调用覆盖同一次结果）。"""
    ensure_tables(conn)
    conn.execute(
        "UPDATE probe_analysis_run SET finished_at=?,status=?,eligible_count=?,"
        "candidate_count=?,applied_count=?,llm_status=?,error=?"
        " WHERE id=?",
        (now_iso(), status or "ok", int(eligible_count), int(candidate_count),
         int(applied_count), llm_status or "", (error or "")[:1000], int(run_id)))
    conn.commit()


def add_shard(conn, run_id: int, shard_index: int, *, first_fact_id: int = 0,
              last_fact_id: int = 0, fact_count: int = 0,
              status: str = "running", llm_status: str = "") -> int:
    """登记一个分片开始（同一 run/index 幂等），返回 shard row id。"""
    ensure_tables(conn)
    conn.execute(
        "INSERT INTO probe_analysis_shard(run_id,shard_index,first_fact_id,last_fact_id,"
        "fact_count,status,started_at,llm_status) VALUES(?,?,?,?,?,?,?,?)"
        " ON CONFLICT(run_id,shard_index) DO UPDATE SET"
        " first_fact_id=excluded.first_fact_id,last_fact_id=excluded.last_fact_id,"
        " fact_count=excluded.fact_count,status=excluded.status,"
        " started_at=excluded.started_at,llm_status=excluded.llm_status",
        (int(run_id), int(shard_index), int(first_fact_id), int(last_fact_id),
         int(fact_count), status or "running", now_iso(), llm_status or ""))
    conn.commit()
    row = conn.execute(
        "SELECT id FROM probe_analysis_shard WHERE run_id=? AND shard_index=?",
        (int(run_id), int(shard_index))).fetchone()
    return int(row[0]) if row is not None else 0


def finish_shard(conn, run_id: int, shard_index: int, *, status: str,
                 candidate_count: int = 0, llm_status: str = "",
                 error: str = "") -> None:
    """结束一个分片，写入 finished_at / 候选数 / LLM 状态。"""
    ensure_tables(conn)
    conn.execute(
        "UPDATE probe_analysis_shard SET finished_at=?,status=?,candidate_count=?,"
        "llm_status=?,error=? WHERE run_id=? AND shard_index=?",
        (now_iso(), status or "ok", int(candidate_count), llm_status or "",
         (error or "")[:1000], int(run_id), int(shard_index)))
    conn.commit()


def _has_table(conn, name: str) -> bool:
    """只读探测表是否存在；status 轮询不能为了看一眼就把新表建出来。"""
    try:
        return conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (name,)).fetchone() is not None
    except Exception:
        return False


def latest_run(conn) -> dict | None:
    """最近一次分析运行 + 每个分片的摘要；没有记录/表尚未创建时返回 None。"""
    if not _has_table(conn, "probe_analysis_run"):
        return None
    row = conn.execute(
        "SELECT * FROM probe_analysis_run ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    run = dict(row)
    run["shards"] = [dict(r) for r in conn.execute(
        "SELECT * FROM probe_analysis_shard WHERE run_id=? ORDER BY shard_index",
        (int(run["id"]),)).fetchall()]
    return run


def list_runs(conn, *, limit: int = 20) -> list[dict]:
    """最近 N 次分析运行（不含分片）；表未创建时返回空列表。"""
    if not _has_table(conn, "probe_analysis_run"):
        return []
    rows = conn.execute(
        "SELECT * FROM probe_analysis_run ORDER BY id DESC LIMIT ?",
        (max(1, min(200, int(limit))),)).fetchall()
    return [dict(r) for r in rows]
