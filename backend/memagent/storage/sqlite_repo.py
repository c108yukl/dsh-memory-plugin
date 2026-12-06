"""SQLite 存储入口：建表、管理连接，组合三类记忆仓储、工作记忆与审计日志。

表设计对应类脑映射：
- episodic   情景记忆（具体事件）
- semantic   语义记忆（事实/偏好三元组）
- procedural 程序记忆（技能模板）
- meta       元记忆（审计/访问统计）
- working    工作记忆（E3）不建表——纯内存 self.working，随实例生死（易失即设计）
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from threading import RLock

from memagent import settings
from memagent.core.clock import now_iso
from memagent.memory import (
    AuditLog,
    ConflictRepo,
    EpisodicMemoryRepo,
    EntityAliasRepo,
    ProceduralSkillRepo,
    SemanticMemoryRepo,
    WorkingMemory,
)
from memagent.storage import full_text
from memagent.storage.vector_search import VECTOR_REVISION_SCHEMA
from memagent.token_usage import TOKEN_USAGE_DDL

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL,
    context TEXT DEFAULT '',
    action TEXT DEFAULT '',
    outcome TEXT DEFAULT '',
    goal TEXT DEFAULT '',
    cause TEXT DEFAULT '',
    fix TEXT DEFAULT '',
    lesson TEXT DEFAULT '',
    importance REAL DEFAULT 0,
    created_at TEXT NOT NULL,
    access_count INTEGER DEFAULT 0,
    last_access_at TEXT DEFAULT '',
    strength REAL DEFAULT 0,
    status TEXT DEFAULT 'active',
    embedding TEXT DEFAULT '[]',
    embedding_blob BLOB DEFAULT X'',
    source_ids TEXT DEFAULT '[]',
    summarized_by INTEGER DEFAULT 0,
    is_summary INTEGER DEFAULT 0,
    arousal REAL DEFAULT 0,
    category TEXT DEFAULT '',
    source TEXT NOT NULL DEFAULT 'unknown',
    digest TEXT DEFAULT '',
    shadowed_values TEXT DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL,
    relation TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL DEFAULT 0,
    valid_from TEXT NOT NULL,
    valid_to TEXT DEFAULT '',
    conflict_note TEXT DEFAULT '',
    embedding TEXT DEFAULT '[]',
    embedding_blob BLOB DEFAULT X'',
    status TEXT DEFAULT 'active',
    raw_entity TEXT DEFAULT '',
    raw_value TEXT DEFAULT '',
    superseded_by INTEGER DEFAULT 0,
    evidence_count INTEGER DEFAULT 1,
    source_event_ids TEXT DEFAULT '[]',
    hit_count INTEGER DEFAULT 0,
    last_verified_at TEXT NOT NULL DEFAULT '',
    validity_context TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS procedural (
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
CREATE TABLE IF NOT EXISTS meta (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_type TEXT NOT NULL,
    memory_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    detail TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS migration_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT DEFAULT '',
    status TEXT DEFAULT 'ok',
    affected_rows INTEGER DEFAULT 0,
    backup_path TEXT DEFAULT '',
    detail TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS entity_alias (
    alias TEXT PRIMARY KEY,
    canonical TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source TEXT DEFAULT 'manual'
);
CREATE TABLE IF NOT EXISTS memory_conflict (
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
-- 检索/统计的高频过滤列索引（此前只有主键与 FTS 索引，status 查询全表扫）。
-- IF NOT EXISTS：老库打开时自动补建，幂等；大库首次补建会有一次性成本。
CREATE INDEX IF NOT EXISTS idx_episodic_status_id ON episodic(status, id);
CREATE INDEX IF NOT EXISTS idx_semantic_status_id ON semantic(status, id);
CREATE INDEX IF NOT EXISTS idx_semantic_entity_relation ON semantic(entity, relation);
CREATE INDEX IF NOT EXISTS idx_procedural_status ON procedural(status);
CREATE INDEX IF NOT EXISTS idx_conflict_pending_new ON memory_conflict(new_id) WHERE status='pending';
CREATE INDEX IF NOT EXISTS idx_conflict_status ON memory_conflict(status);
CREATE INDEX IF NOT EXISTS idx_meta_action ON meta(action);
CREATE INDEX IF NOT EXISTS idx_meta_type_id ON meta(memory_type, memory_id);
CREATE INDEX IF NOT EXISTS idx_alias_canonical ON entity_alias(canonical);
""" + TOKEN_USAGE_DDL

# 旧库升级：加列声明（PRAGMA 检测后 ALTER TABLE，幂等）
_COLUMN_MIGRATIONS = {
    "semantic": {
        "embedding_blob": "BLOB DEFAULT X''",
        "raw_entity": "TEXT DEFAULT ''",
        "raw_value": "TEXT DEFAULT ''",
        "superseded_by": "INTEGER DEFAULT 0",
        "evidence_count": "INTEGER DEFAULT 1",
        "source_event_ids": "TEXT DEFAULT '[]'",
        "hit_count": "INTEGER DEFAULT 0",   # P1 转正通道：试用期被检索命中的累计次数
        "last_verified_at": "TEXT NOT NULL DEFAULT ''",   # 最后一次独立观测确认时间（ISO）。
        # 与 valid_from 分离：生效时间 ≠ 验证时间。存量行无法追溯真实验证时间，
        # 保持空串 = 未知，绝不回填 valid_from 冒充（读侧如实显示「未知」）。
        "validity_context": "TEXT NOT NULL DEFAULT ''",   # P2-2 条件上下文（认识论限定）：
        # JSON {"preconditions":[...],"environment":[...],"expires_if":str}；空=无条件永久有效。
        # 存量行为空串 = 事实无条件成立，语义与升级前完全一致（零回归）
    },
    "episodic": {
        "embedding_blob": "BLOB DEFAULT X''",
        "source_ids": "TEXT DEFAULT '[]'",
        "summarized_by": "INTEGER DEFAULT 0",
        "is_summary": "INTEGER DEFAULT 0",
        "arousal": "REAL DEFAULT 0",
        "category": "TEXT DEFAULT ''",   # E8 记忆分层：experience 经验层（LFU 策略标记）
        "source": "TEXT NOT NULL DEFAULT 'unknown'",   # P0-4 来源：user|assistant|system|
        # tool|feedback（编码时从 Event.source 透传）。存量行无法追溯真实来源，诚实标
        # 'unknown' 比空串可查询性好；检索/注入暂不消费，P1-5 启用
        "digest": "TEXT DEFAULT ''",   # P0-3 折叠摘要（summary 保留原文，两者分离）
        "shadowed_values": "TEXT DEFAULT '[]'",  # P0-3/9.2.1 已失效值标签（JSON 数组）
        # 「失败 → 修复 → 教训」链路（用户明确保存经历）：旧库缺列时补空串，
        # 不把普通情景误读成失败经历；outcome 复用既有字段。
        "goal": "TEXT DEFAULT ''",
        "cause": "TEXT DEFAULT ''",
        "fix": "TEXT DEFAULT ''",
        "lesson": "TEXT DEFAULT ''",
    },
}


class _TransactionalConnection(sqlite3.Connection):
    """支持「延迟提交」的 SQLite 连接：显式事务期间所有 conn.commit() 变空操作。

    为什么需要（事实写入原子性，task-7）：一条语义事实的完整写入 = 新行 INSERT +
    旧版 status/valid_to 更新 + superseded_by 链接 + memory_conflict 行 + meta 审计 +
    FTS 索引同步。仓储层每个方法都以自己的 conn.commit() 收尾（对独立调用是正确的
    自包含写法），但它们组合起来就变成「每一步各自落盘」——写入新版后进程中断/异常，
    旧版还没失效，库里就出现**两个 active**，冲突队列和审计也可能只写了一半。

    本子类把事务期间的所有 commit 暂存（不落盘），由 SqliteStore.transaction() 在
    成功时统一提交、失败时统一回滚。子类化是唯一能覆盖到「所有仓储与 AuditLog 手里的
    同一个连接对象」的干净做法（sqlite3.Connection 实例不支持挂属性，包装器又会被
    各仓储构造时捕获的裸连接绕过）。事务外的行为逐位不变：深度为 0 时 commit 原样
    透传给 sqlite3.Connection.commit。
    """
    _memagent_txn_depth = 0

    def commit(self) -> None:  # noqa: D401 - 语义见类 docstring
        if getattr(self, "_memagent_txn_depth", 0) > 0:
            return  # 事务内：交给 transaction() 统一提交（或回滚）
        super().commit()

    def _commit_now(self) -> None:
        """绕过延迟层直接提交（仅供事务管理器在事务边界调用）。"""
        super().commit()


class SqliteStore:
    """组合根：一个连接 + 三仓储 + 审计。调用方通过 store.episodic / store.semantic / store.procedural 访问。"""

    def __init__(self, db_path: str | None = None):
        # Resolve the default at call time so profile/user selection and tests
        # that override settings.DB_PATH are honored after module import.
        if db_path is None:
            db_path = settings.DB_PATH
        d = os.path.dirname(db_path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.db_path = db_path
        self._transaction_lock = RLock()
        # check_same_thread=False：TUI 流式输出由工作线程调 loop.turn 写库（working/
        # 审计直写）。本机 CPython sqlite3 threadsafety=3（编译级 serialized，实测
        # sqlite3.threadsafety==3），同一连接的跨线程共享由 SQLite 串行化保证。
        # factory=_TransactionalConnection：见类 docstring（显式事务期间延迟 commit）。
        # 连接本身仍是 sqlite3.Connection 子类，既有直接 SQL / PRAGMA / backup 全部照常。
        self.conn = sqlite3.connect(db_path, timeout=settings.SQLITE_TIMEOUT,
                                    check_same_thread=False,
                                    factory=_TransactionalConnection)
        self.conn.row_factory = sqlite3.Row
        # 写性能：WAL + NORMAL 把每次 commit 的 fsync 从「每写必刷」降到
        # checkpoint 时刷；单条记忆要写 episodic/semantic/meta 多张表，这是
        # 最直接的一档收益。temp_store/cache_size 让排序与 FTS 少落临时文件。
        # 只读库/网络盘上 PRAGMA 可能失败——失败不阻断建库（旧行为照常）。
        try:
            self.conn.execute("PRAGMA journal_mode="
                              + ("WAL" if settings.SQLITE_WAL else "DELETE"))
            self.conn.execute(f"PRAGMA synchronous={settings.SQLITE_SYNCHRONOUS}")
            self.conn.execute("PRAGMA temp_store=MEMORY")
            self.conn.execute("PRAGMA cache_size=-20000")  # 约 20MB
        except sqlite3.DatabaseError:
            pass
        try:
            self.initialize_schema()
        except BaseException:
            self.conn.close()
            raise
        self.vcs = self._ensure_vcs()

        self.audit_log = AuditLog(self.conn)
        audit = self.audit_log.log
        self.episodic = EpisodicMemoryRepo(self.conn, audit)
        self.semantic = SemanticMemoryRepo(self.conn, audit)
        self.procedural = ProceduralSkillRepo(self.conn, audit)
        self.aliases = EntityAliasRepo(self.conn, audit)
        self.conflicts = ConflictRepo(self.conn, audit)
        # E3 工作记忆：纯内存、随本实例生死（会话 = 存储实例生命周期）。
        # 纯属性组合，无表无迁移——进程退出即蒸发是设计目标。
        self.working = WorkingMemory()

    def initialize_schema(self) -> None:
        """Prepare the schema before using a new, existing or restored connection."""
        if self.conn.in_transaction:
            raise RuntimeError("Schema initialization requires an idle connection")
        self.conn.executescript(SCHEMA + VECTOR_REVISION_SCHEMA)
        with self.transaction():
            self._ensure_columns()
            from memagent.storage.workspaces import install_validity_history
            install_validity_history(self.conn)
            if full_text.needs_migration(self.conn):
                full_text.rebuild(self.conn)
            full_text.attach(self.conn)

    def _ensure_vcs(self):
        """记忆版本控制（VCS）的幂等挂载。

        默认开启：任何绕过 Python API 的直接 SQL 写入也会被触发器捕获成 commit。
        关掉的口子只有两个：MEMAGENT_VCS=0（测试/基准），或旧库/只读盘上 DDL 失败。
        失败不阻断主流程——记忆功能优先于版本记录，但会在 meta 里留一行 system/vcs-init-error。
        """
        if os.environ.get("MEMAGENT_VCS", "1") == "0":
            return None
        try:
            from memagent.vcs import VCS
            vcs = VCS(self.conn)
            vcs.init()
            return vcs
        except Exception as exc:  # noqa: BLE001 - 版本化失败不能拖垮记忆主流程
            try:
                self.conn.execute(
                    "INSERT INTO meta(memory_type,memory_id,action,detail,created_at)"
                    " VALUES('system',0,'vcs-init-error',?,?)",
                    (str(exc)[:500], now_iso()))
                self.conn.commit()
            except Exception:
                pass
            return None

    def _ensure_columns(self) -> None:
        """旧库无损升级：缺失的列补上（CREATE TABLE IF NOT EXISTS 不覆盖已有表结构）。"""
        for table, columns in _COLUMN_MIGRATIONS.items():
            existing = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for col, decl in columns.items():
                if col not in existing:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        self.conn.commit()

    def backup(self, tag: str) -> str:
        """热备份到 data/backups/，返回备份路径。迁移类命令 --apply 前必须调用。"""
        backup_dir = os.path.join(os.path.dirname(os.path.abspath(self.db_path)), "backups")
        os.makedirs(backup_dir, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = os.path.join(backup_dir, f"{os.path.basename(self.db_path)}.{tag}.{ts}.bak")
        dest = sqlite3.connect(path)
        try:
            self.conn.backup(dest)
        finally:
            dest.close()
        return path

    def log_migration(self, name: str, status: str = "ok", affected_rows: int = 0,
                      backup_path: str = "", detail: str = "") -> None:
        now = now_iso()
        self.conn.execute(
            "INSERT INTO migration_log (name, started_at, finished_at, status, affected_rows, backup_path, detail) "
            "VALUES (?,?,?,?,?,?,?)",
            (name, now, now, status, affected_rows, backup_path, detail))
        self.conn.commit()

    def log(self, memory_type: str, memory_id: int, action: str, detail: str = "") -> None:
        self.audit_log.log(memory_type, memory_id, action, detail)

    def vector_cache_stats(self) -> dict[str, int]:
        """Aggregate decoded-vector cache usage across episodic and semantic stores."""
        stats = [self.episodic._vectors.cache_stats(), self.semantic._vectors.cache_stats()]
        return {
            "entries": sum(item["entries"] for item in stats),
            "bytes": sum(item["bytes"] for item in stats),
            "maxEntries": settings.VECTOR_CACHE_MAX * 2,
            "maxBytes": settings.VECTOR_CACHE_MAX_BYTES * 2,
        }

    @contextmanager
    def read_snapshot(self):
        """Pin one read view for selection, gating, provenance and rendering."""
        with self._transaction_lock:
            conn = self.conn
            previous = conn.execute("PRAGMA query_only").fetchone()[0]
            conn.execute("PRAGMA query_only=ON")
            try:
                conn.execute("SAVEPOINT memagent_read")
                try:
                    yield
                finally:
                    conn.execute("RELEASE memagent_read")
            finally:
                conn.execute(f"PRAGMA query_only={int(previous)}")

    @contextmanager
    def transaction(self):
        """显式事务：块内所有仓储 commit 延迟到边界，异常整体回滚。

        用法：with store.transaction(): store.semantic.upsert(...); store.semantic.expire(...)

        - 顶层：BEGIN IMMEDIATE 拿写锁（多进程/多线程下尽早暴露写冲突，而不是写一半
          才发现），成功统一提交，任何异常统一回滚后原样抛出——不会出现「新版已落库、
          旧版还 active」的中间态；
        - 嵌套：用 SAVEPOINT，内层失败只回滚内层（外层可决定继续或整体回滚）；
        - 事务外零行为变化：commit 深度为 0 时照常透传。
        """
        with self._transaction_lock:
            conn = self.conn
            depth = conn._memagent_txn_depth
            savepoint = f"_memagent_tx_{depth}" if depth else None
            if savepoint:
                conn.execute(f"SAVEPOINT {savepoint}")
            elif not conn.in_transaction:
                # 已有隐式事务时沿用，成功时仍一并提交。
                conn.execute("BEGIN IMMEDIATE")

            conn._memagent_txn_depth = depth + 1
            try:
                yield self
                if savepoint:
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                else:
                    conn._commit_now()
            except BaseException:
                try:
                    if savepoint:
                        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                    else:
                        conn.rollback()
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn._memagent_txn_depth = depth

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> "SqliteStore":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
