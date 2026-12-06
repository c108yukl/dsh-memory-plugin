"""探针注册 / 执行 / 回写 / 环境状态同步（Memory as CI/CD 的主循环）。

一条探针的生命周期：register 登记 -> run_all 按 TTL 到期巡检 -> 结果回写
probe.last_* -> sync_state 把「环境变了/坏了」翻译成一条 semantic 的
env_state 事实（entity=本机探针, relation=状态, trust=probe_verified, confidence=0.95）。

设计取舍
--------
1. **run_one 绝不抛异常**：巡检是后台动作，一条坏探针（命令被卸载、端口非法、
   权限不足）只能记为 fail，不能拖垮整轮巡检、更不能让调用方崩掉。错误文本写进
   last_value 供人事后排查。
2. **同步的是「观测」，不是「探针日志」**：cmd_version / env_var 这类「关键环境
   探针」每次同步都写（机器升级、环境变量被清掉都该进记忆）；其它 kind 只在
   失败时写，避免线上库被「D 盘还在」这种每轮都成立的事实灌满。
3. **同一 (entity, relation, value) 不重复写**：探针每轮都跑，但环境事实通常不变，
   写入前先查重；变了就写新事实并把同一探针的旧事实标 superseded（env_state
   最新即正确），由 VCS 触发器留下版本链。非关键探针恢复 normal 时不新增事实，
   只把还 active 的失败事实退役，避免记忆里挂着已经修好的故障。
4. **只写 semantic 的「环境状态」键**：不碰 user/prefers 这类用户事实，探针无权
   覆盖人的偏好。当前库由触发器同步全文索引，旧版库保留插入索引的兼容路径。
"""
from __future__ import annotations

import sqlite3
import time

from memagent.core.clock import iso_to_ts, now_iso, now_ts
from memagent.core.text import bigram

from .kinds import KINDS, KIND_NEEDS_TARGET, TIMEOUT_SECONDS, _ERROR_PREFIX
from .schema import ensure_tables

#: 探针事实固定挂在这个实体/关系下，检索侧可按 (本机探针, 状态) 精确取。
ENTITY = "本机探针"
RELATION = "状态"
TRUST = "probe_verified"
CONFIDENCE = 0.95

#: 默认巡检周期：1 小时。版本/开关几乎不变，端口这类易变项由 seed_builtin 单独设短。
DEFAULT_TTL = 3600

#: 关键环境探针的 kind：每次同步都写（环境画像变化就该更新记忆）。
KEY_KINDS = frozenset({"cmd_version", "env_var"})

_COLUMNS = ("id", "name", "kind", "target", "expect", "ttl_seconds", "last_run",
            "last_status", "last_value", "created_at", "source", "origin",
            "updated_at", "last_analyzed_at", "archived_at", "archived_reason",
            "merged_from")


def _as_dict(row) -> dict:
    if isinstance(row, dict):
        return dict(row)
    if hasattr(row, "keys"):          # sqlite3.Row
        return dict(row)
    return dict(zip(_COLUMNS, row))


def _coerce(conn, probe) -> dict:
    """接受 probe 行(dict/Row)、自增 id 或纯描述 dict；统一成 dict。"""
    if isinstance(probe, int):
        row = conn.execute("SELECT * FROM probe WHERE id=?", (probe,)).fetchone()
        if row is None:
            raise LookupError(f"探针不存在: id={probe}")
        return _as_dict(row)
    if isinstance(probe, dict) or hasattr(probe, "keys"):
        return _as_dict(probe)
    raise TypeError(f"不支持的 probe 类型: {type(probe).__name__}")


def register(conn, name: str, kind: str, target: str = "", expect: str = "",
             *, ttl_seconds: int = DEFAULT_TTL, source: str = "",
             origin: str = "manual", analyzed_at: str = "") -> int:
    """登记（或更新）一条探针，返回 id。name 唯一，重复调用幂等。

    kind 必须已登记在内置 KINDS 里：拼错的 kind 在登记时就报错，而不是等巡检时
    悄悄变成 skip——「配错了」和「跑输了」必须一眼分得开。

    source 只对人类有意义（来自哪些事实 id）；origin=autogen 标记自动生成的探针，
    让「重跑分析只更新自己、不动手写探针」成为可判定的规则。

    updated_at 每次登记/更新都刷新；analyzed_at 只在分片分析真正看见该候选时
    传入，用来区分「探针被改过」和「探针最近一次参与分析是什么时候」。
    """
    name = (name or "").strip()
    kind = (kind or "").strip()
    if not name:
        raise ValueError("探针名不能为空")
    if kind not in KINDS:
        raise ValueError(f"未知探针 kind: {kind!r}；可用: {sorted(KINDS)}")
    ensure_tables(conn)
    now = now_iso()
    row = conn.execute("SELECT id FROM probe WHERE name=?", (name,)).fetchone()
    if row:
        conn.execute(
            "UPDATE probe SET kind=?, target=?, expect=?, ttl_seconds=?, source=?, origin=?,"
            " updated_at=?, last_analyzed_at=CASE WHEN ?='' THEN last_analyzed_at ELSE ? END"
            " WHERE id=?",
            (kind, target or "", expect or "", int(ttl_seconds), source or "",
             origin or "manual", now, analyzed_at or "", analyzed_at or "", int(row[0])))
        conn.commit()
        return int(row[0])
    cur = conn.execute(
        "INSERT INTO probe(name,kind,target,expect,ttl_seconds,last_run,last_status,"
        "last_value,created_at,source,origin,updated_at,last_analyzed_at)"
        " VALUES(?,?,?,?,?,'','','',?,?,?,?,?)",
        (name, kind, target or "", expect or "", int(ttl_seconds), now,
         source or "", origin or "manual", now, analyzed_at or ""))
    conn.commit()
    return int(cur.lastrowid)


def list_probes(conn, *, include_archived: bool = False) -> list:
    """探针列表（按登记顺序），每行是 dict——调用方不用关心 sqlite3.Row。

    默认不返回已回收（archived_at 非空）的探针：巡检/总览/面板看到的都是
    「当前生效的探针」。需要审计或恢复时显式传 include_archived=True。
    """
    ensure_tables(conn)
    where = "" if include_archived else " WHERE archived_at=''"
    rows = conn.execute(
        "SELECT id,name,kind,target,expect,ttl_seconds,last_run,last_status,"
        "last_value,created_at,source,origin,updated_at,last_analyzed_at,"
        "archived_at,archived_reason,merged_from"
        " FROM probe" + where + " ORDER BY id").fetchall()
    return [_as_dict(r) for r in rows]


def touch_analyzed(conn, probe_id: int, analyzed_at: str = "") -> None:
    """记录一条探针最近一次被分析看见的时间（只改读侧审计列，不触发巡检）。"""
    if not probe_id:
        return
    ensure_tables(conn)
    conn.execute("UPDATE probe SET last_analyzed_at=?, updated_at=?"
                 " WHERE id=?", (analyzed_at or now_iso(), now_iso(), int(probe_id)))
    conn.commit()


def archive_probe(conn, probe_id: int, *, reason: str = "", merged_from: str = "") -> bool:
    """回收一条探针：保留行与来源，只标 archived_at；已回收返回 False。

    不物理删除：探针 id 可能已被 sync_state 写进 semantic 事实的 value 前缀，
    删行会让历史观测失去解释。恢复用 restore_probe。
    """
    if not probe_id:
        return False
    ensure_tables(conn)
    row = conn.execute("SELECT archived_at FROM probe WHERE id=?", (int(probe_id),)).fetchone()
    if row is None or str(row[0] or ""):
        return False
    now = now_iso()
    conn.execute("UPDATE probe SET archived_at=?, archived_reason=?, updated_at=?,"
                 " merged_from=CASE WHEN ?='' THEN merged_from ELSE ? END WHERE id=?",
                 (now, (reason or "回收")[:300], now, merged_from or "", merged_from or "",
                  int(probe_id)))
    conn.commit()
    return True


def restore_probe(conn, probe_id: int) -> bool:
    """恢复一条被回收的探针（archived_at 清空），不存在的行返回 False。"""
    if not probe_id:
        return False
    ensure_tables(conn)
    row = conn.execute("SELECT archived_at FROM probe WHERE id=?", (int(probe_id),)).fetchone()
    if row is None or not str(row[0] or ""):
        return False
    conn.execute("UPDATE probe SET archived_at='', archived_reason='', updated_at=?"
                 " WHERE id=?", (now_iso(), int(probe_id)))
    conn.commit()
    return True


def run_one(conn, probe) -> dict:
    """跑一条探针，返回 {"status", "value", "ms"}，**任何异常都不外抛**。

    status:
      - "ok"  检查通过
      - "fail" 检查结果为坏，或检查本身做不了（异常文本以 error: 开头写进 value）
      - "skip" 上下文不足（未知 kind / 缺 target），不判好坏
    有 id 的探针会把结果回写 probe.last_*；纯 dict 描述（无 id）只返回不落库，
    方便调用方先「试跑」一条还没登记的检查。
    """
    started = time.perf_counter()
    row = {}
    try:
        row = _coerce(conn, probe)      # 传错类型/不存在的 id 也按 fail 处理，绝不抛
        kind = str(row.get("kind") or "")
        target = str(row.get("target") or "")
        expect = str(row.get("expect") or "")
        checker = KINDS.get(kind)
        if checker is None:
            status, value = "skip", f"未知 kind: {kind}"
        elif kind in KIND_NEEDS_TARGET and not target.strip():
            status, value = "skip", "缺少 target"
        else:
            status, value = checker(target, expect, TIMEOUT_SECONDS)
    except Exception as exc:  # noqa: BLE001 - 巡检第一原则：探针失败绝不许抛
        status, value = "fail", f"{_ERROR_PREFIX}{type(exc).__name__}: {exc}"
    ms = round((time.perf_counter() - started) * 1000.0, 1)
    value = str(value)[:500]
    _write_result(conn, row.get("id"), status, value)
    return {"status": status, "value": value, "ms": ms}


def _write_result(conn, probe_id, status: str, value: str) -> None:
    """回写最后一次巡检结果。只读库/写失败时静默（结果仍由返回值交给调用方）。"""
    if not probe_id:
        return
    try:
        conn.execute("UPDATE probe SET last_run=?, last_status=?, last_value=? WHERE id=?",
                     (now_iso(), status, value, int(probe_id)))
        conn.commit()
    except sqlite3.Error:
        pass


def _is_due(probe: dict, now: float) -> bool:
    """TTL 到期判定：ttl<=0 永不失效；从未跑过一律到期；否则按 last_run 计时。

    ttl 非法（手写 SQL 塞进非数字）时按「每轮都跑」处理——巡检宁可多跑一次，
    也不能因为一行脏数据让整轮 run_all 炸掉。
    """
    try:
        ttl = int(probe.get("ttl_seconds") or 0)
    except (TypeError, ValueError):
        ttl = 0
    if ttl <= 0:
        return True
    last = str(probe.get("last_run") or "")
    if not last:
        return True
    return (now - iso_to_ts(last)) >= ttl


def run_all(conn, only_due: bool = True) -> dict:
    """按 TTL 巡检全部探针，结果写回 probe 表，返回汇总。

    only_due=False 用于「我现在就想看一遍全部状态」（手动巡检）；默认只跑到期项，
    避免每次会话都去起子进程。
    """
    probes = list_probes(conn)
    now = now_ts()
    results, not_due = [], []
    counts = {"ok": 0, "fail": 0, "skip": 0}
    for probe in probes:
        if only_due and not _is_due(probe, now):
            not_due.append(probe["name"])
            continue
        got = run_one(conn, probe)
        counts[got["status"]] = counts.get(got["status"], 0) + 1
        results.append({"id": probe["id"], "name": probe["name"], "kind": probe["kind"],
                        "status": got["status"], "value": got["value"], "ms": got["ms"]})
    return {"total": len(probes), "due": len(results),
            "ok": counts["ok"], "fail": counts["fail"], "skip": counts["skip"],
            "results": results, "not_due": not_due}


def _describe(probe: dict) -> str:
    """把一条巡检结果翻译成一句可检索的环境事实。

    刻意不含 last_run 时间戳：value 是去重键，带时间戳会让每轮都写新事实，
    把语义记忆变成巡检流水；「何时观测的」去 VCS 版本链里看。
    """
    head = f"{probe.get('name')}（{probe.get('kind')}"
    target = str(probe.get("target") or "")
    if target:
        head += f": {target}"
    head += f"）：{probe.get('last_status') or '未跑'}"
    tail = str(probe.get("last_value") or "")
    if tail:
        head += f" — {tail}"
    return head[:500]


def _has_column(conn, table: str, column: str) -> bool:
    # table 只接受本模块写死的字面量（semantic / probe），不接受外部输入。
    try:
        return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))
    except sqlite3.Error:
        return False


def _table_exists(conn, name: str) -> bool:
    try:
        row = conn.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?",
                           (name,)).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def _sync_fts(conn, fact_id: int, value: str) -> None:
    """为尚未升级的数据库补写新事实的全文索引。

    索引维护失败不阻断状态同步：顶多检索召回不到这条事实，不能因此丢掉
    「环境变了」这件事本身。老库没有 semantic_fts 时直接跳过。
    """
    if not _table_exists(conn, "semantic_fts") or _table_exists(conn, "fts_pending"):
        return
    try:
        conn.execute("INSERT INTO semantic_fts(rowid, value) VALUES(?,?)", (fact_id, bigram(value)))
    except sqlite3.Error:
        pass


def _upsert_env_fact(conn, probe: dict, value: str):
    """写一条 (本机探针, 状态, value) 事实；返回 (fact_id|None, 是否新建, 被取代条数)。"""
    existed = conn.execute(
        "SELECT id FROM semantic WHERE entity=? AND relation=? AND value=? AND status='active' LIMIT 1",
        (ENTITY, RELATION, value)).fetchone()
    if existed:
        return int(existed[0]), False, 0
    cols = ["entity", "relation", "value", "confidence", "valid_from", "status", "evidence_count"]
    vals = [ENTITY, RELATION, value, CONFIDENCE, now_iso(), "active", 1]
    if _has_column(conn, "semantic", "trust"):
        cols.append("trust")
        vals.append(TRUST)
    placeholders = ",".join("?" * len(cols))
    cur = conn.execute(f"INSERT INTO semantic({','.join(cols)}) VALUES({placeholders})", vals)
    fact_id = int(cur.lastrowid or 0)
    # env_state 语义是「最新即正确」：同一探针的旧状态事实标 superseded，版本链留给 VCS。
    prefix = f"{probe.get('name')}（"
    superseded = 0
    try:
        old_rows = conn.execute(
            "SELECT id FROM semantic WHERE entity=? AND relation=? AND status='active'"
            " AND substr(value,1,?)=? AND id<>?",
            (ENTITY, RELATION, len(prefix), prefix, fact_id)).fetchall()
    except sqlite3.Error:          # 缺 valid_to/superseded_by 的极老库：放弃取代而不是崩
        old_rows = []
    for old in old_rows:
        conn.execute(
            "UPDATE semantic SET status='superseded', valid_to=?, superseded_by=? WHERE id=?",
            (now_iso(), fact_id, int(old[0])))
        superseded += 1
    _sync_fts(conn, fact_id, value)
    conn.commit()
    return fact_id, True, superseded


def _retire_env_facts(conn, probe: dict) -> int:
    """把某条探针还挂着的 active 事实标 superseded（不新增「恢复正常」事实）。"""
    prefix = f"{probe.get('name')}（"
    try:
        rows = conn.execute(
            "SELECT id FROM semantic WHERE entity=? AND relation=? AND status='active'"
            " AND substr(value,1,?)=?", (ENTITY, RELATION, len(prefix), prefix)).fetchall()
    except sqlite3.Error:
        return 0
    for row in rows:
        conn.execute("UPDATE semantic SET status='superseded', valid_to=? WHERE id=?",
                     (now_iso(), int(row[0])))
    if rows:
        conn.commit()
    return len(rows)


def sync_state(conn) -> dict:
    """把该进记忆的巡检结果写成 semantic 的 env_state 事实，返回写入统计。

    同步范围 = status != ok 的探针（坏了才值得提醒）+ KEY_KINDS 的关键环境探针
    （机器环境画像，正常也要记）。从未跑过的探针不同步：没有观测就没有事实。

    恢复处理：非关键探针从 fail 变 ok 时不新增「正常」事实（避免噪声），但把该
    探针还 active 的失败事实退役成 superseded——否则环境已经修好，记忆里却一直
    挂着「端口挂了」，比现实更悲观。
    """
    probes = list_probes(conn)
    written, skipped, superseded, errors = [], 0, 0, 0
    if not _table_exists(conn, "semantic"):
        return {"probes": len(probes), "written": 0, "skipped": 0,
                "superseded": 0, "errors": 0, "ids": []}
    for probe in probes:
        status = str(probe.get("last_status") or "")
        if not status:
            continue
        try:
            if status == "ok" and probe.get("kind") not in KEY_KINDS:
                superseded += _retire_env_facts(conn, probe)
                continue
            fact_id, created, n_sup = _upsert_env_fact(conn, probe, _describe(probe))
        except sqlite3.Error:          # 单条写失败不拖垮整轮同步
            errors += 1
            continue
        if created:
            written.append(fact_id)
            superseded += n_sup
        else:
            skipped += 1
    return {"probes": len(probes), "written": len(written), "skipped": skipped,
            "superseded": superseded, "errors": errors, "ids": written}


def seed_builtin_probes(conn, *, python_cmd: str = "python", node_cmd: str = "node",
                        port: int = 7890, drive: str = "D:\\",
                        env_name: str = "MEMAGENT_HOME") -> list:
    """登记 5 条本机探针（幂等；参数可注，换机器/换代理端口时改参数即可）。

    - python 版本 / node 版本：cmd_version，1h 一次
    - 7890 端口监听：port_listening，5min 一次（代理开关是这几项里唯一高频变化的）
    - D: 盘存在：path_exists，1h 一次（外置/网络盘可能掉线）
    - MEMAGENT_HOME 已设置：env_var，1h 一次
    """
    drive_label = (drive or "").strip().rstrip("\\/")
    specs = [
        ("python 版本", "cmd_version", python_cmd, "", DEFAULT_TTL),
        ("node 版本", "cmd_version", node_cmd, "", DEFAULT_TTL),
        (f"{int(port)} 端口监听", "port_listening", str(int(port)), "listening", 300),
        (f"{drive_label or drive} 盘存在", "path_exists", drive, "exists", DEFAULT_TTL),
        (f"{env_name} 已设置", "env_var", env_name, "", DEFAULT_TTL),
    ]
    ids = []
    for name, kind, target, expect, ttl in specs:
        ids.append(register(conn, name, kind, target, expect, ttl_seconds=ttl))
    return ids
