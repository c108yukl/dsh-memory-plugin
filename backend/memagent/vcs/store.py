
"""VCS 存储层：提交、查看、diff、快照、分支（overlay）、merge/reset、bisect。

用法：
    from memagent.vcs import VCS
    vcs = VCS.open(db_path)
    vcs.init()                                  # 幂等建表/触发器
    with vcs.transaction("整理：实体归一") as cid:
        ...  # 这里的每条 semantic/episodic 写入都被触发器记进这一个 commit
    vcs.log(5); vcs.diff(a, b); vcs.snapshot(b)
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager

from . import schema

_KEY = {"semantic": "id", "episodic": "id", "procedural": "id", "memory_conflict": "conflict_id"}


def now_iso() -> str:
    return sqlite3.connect(":memory:").execute(
        "SELECT strftime('%Y-%m-%dT%H:%M:%f+00:00','now')").fetchone()[0]


def default_db_path() -> str:
    env = os.environ.get("MEMAGENT_DB")
    if env:
        return env
    try:
        from memagent import settings
        return settings.DB_PATH
    except Exception:
        home = os.environ.get("MEMAGENT_HOME") or os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        return os.path.join(home, "data", "memory.db")


class VCS:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.conn.row_factory = sqlite3.Row

    # ---------- 打开/初始化 ----------
    @classmethod
    def open(cls, db_path: str = "", create: bool = True) -> "VCS":
        path = db_path or default_db_path()
        if create:
            d = os.path.dirname(os.path.abspath(path))
            if d:
                os.makedirs(d, exist_ok=True)
        conn = sqlite3.connect(path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.DatabaseError:
            pass
        if conn.execute("SELECT 1 FROM sqlite_schema WHERE name='fts_pending' AND type='table'").fetchone():
            from memagent.storage import full_text
            with conn:
                full_text.attach(conn)
        return cls(conn)

    def init(self, with_triggers: bool = True) -> dict:
        return schema.apply(self.conn, with_triggers=with_triggers)

    # ---------- 基础查询 ----------
    def _one(self, sql, args=()):
        r = self.conn.execute(sql, args).fetchone()
        return r

    def branch_id(self, name: str = "main") -> int:
        r = self._one("SELECT id FROM vcs_branch WHERE name=?", (name,))
        if not r:
            raise KeyError("no such branch: %s" % name)
        return r["id"]

    def head(self, branch: str = "main"):
        r = self._one("SELECT commit_id FROM vcs_ref WHERE name=?", (branch,))
        if not r:
            return None
        return r["commit_id"] or None

    def log(self, limit: int = 20, branch: str = "main") -> list:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM vcs_commit WHERE branch_id=? AND id>0 ORDER BY id DESC LIMIT ?",
            (self.branch_id(branch), limit))]

    def show(self, commit: int) -> dict:
        c = self._one("SELECT * FROM vcs_commit WHERE id=?", (commit,))
        if not c:
            raise KeyError("no such commit: %s" % commit)
        vers = [dict(r) for r in self.conn.execute(
            "SELECT * FROM vcs_version WHERE commit_id=? ORDER BY id", (commit,))]
        return {"commit": dict(c), "versions": vers}

    # ---------- 事务（把多条写折叠成一个 commit） ----------
    @contextmanager
    def transaction(self, message: str, author: str = "lead", branch: str = "main"):
        bid = self.branch_id(branch)
        parent = self.head(branch)
        ts = now_iso()
        cur = self.conn.execute(
            "INSERT INTO vcs_commit(branch_id,parent_id,author,message,ts,schema_version)"
            " VALUES(?,?,?,?,?,?)", (bid, parent, author, message, ts, schema.SCHEMA_VERSION))
        cid = cur.lastrowid
        self.conn.execute(
            "UPDATE vcs_ctx SET commit_id=?, branch_id=?, author=?, message=? WHERE token=1",
            (cid, bid, author, message))
        try:
            yield cid
        except BaseException:
            self.conn.execute(
                "UPDATE vcs_ctx SET commit_id=NULL,author='system',message='' WHERE token=1")
            self.conn.rollback()
            raise
        n = self.conn.execute("SELECT COUNT(*) FROM vcs_version WHERE commit_id=?", (cid,)).fetchone()[0]
        if n == 0:
            self.conn.execute("DELETE FROM vcs_commit WHERE id=?", (cid,))
        else:
            rows = self.conn.execute(
                "SELECT id FROM vcs_version WHERE commit_id=? ORDER BY id", (cid,)).fetchall()
            import hashlib
            h = hashlib.sha256(",".join(str(r[0]) for r in rows).encode()).hexdigest()[:16]
            self.conn.execute("UPDATE vcs_commit SET diff_hash=?, stats=? WHERE id=?",
                              (h, json.dumps({"versions": n}), cid))
            self.conn.execute("INSERT OR REPLACE INTO vcs_ref(name,commit_id) VALUES(?,?)",
                              (branch, cid))
        self.conn.execute(
            "UPDATE vcs_ctx SET commit_id=NULL,author='system',message='' WHERE token=1")
        self.conn.commit()
        return

    def import_current_state(self, message: str = "baseline: import current state",
                             author: str = "migration") -> int:
        """把当前物化表的状态整体导入成一个 commit（不触发版本、不改数据）。

        用于新库/老库的第一次接入：之后所有变更都由触发器增量记录。
        """
        bid = self.branch_id("main")
        parent = self.head("main")
        ts = now_iso()
        cur = self.conn.execute(
            "INSERT INTO vcs_commit(branch_id,parent_id,author,message,ts,schema_version)"
            " VALUES(?,?,?,?,?,?)", (bid, parent, author, message, ts, schema.SCHEMA_VERSION))
        cid = cur.lastrowid
        n = 0
        for table, (key, _changed, payload) in schema._TABLES.items():
            cols = [r[1] for r in self.conn.execute("PRAGMA table_info(%s)" % table)]
            if not cols:
                continue
            use = [c for c in payload if c in cols]
            if key not in use:
                continue
            rows = self.conn.execute("SELECT %s FROM %s" % (",".join(use), table)).fetchall()
            for row in rows:
                d = {c: row[i] for i, c in enumerate(use)}
                self.conn.execute(
                    "INSERT INTO vcs_version(commit_id,table_name,row_id,op,before_json,after_json)"
                    " VALUES(?,?,?,?,?,?)",
                    (cid, table, d[key], "snapshot", "",
                     json.dumps(d, ensure_ascii=False, sort_keys=True)))
                n += 1
        self.conn.execute("UPDATE vcs_commit SET stats=? WHERE id=?",
                          (json.dumps({"versions": n, "mode": "import"}), cid))
        self.conn.execute("INSERT OR REPLACE INTO vcs_ref(name,commit_id) VALUES('main',?)", (cid,))
        self.conn.commit()
        return cid

    # ---------- 快照 / diff / 物化 ----------
    def snapshot(self, commit: int, tables=None) -> dict:
        """返回 commit 时刻的完整状态：{table: {row_id: payload}}。"""
        out = {}
        q = "SELECT table_name,row_id,op,before_json,after_json FROM vcs_version" \
            " WHERE commit_id<=? AND commit_id>0 ORDER BY id"
        for r in self.conn.execute(q, (commit,)):
            t = r["table_name"]
            if tables and t not in tables:
                continue
            d = out.setdefault(t, {})
            if r["op"] == "delete":
                d.pop(r["row_id"], None)
            else:
                d[r["row_id"]] = json.loads(r["after_json"]) if r["after_json"] else {}
        return out

    def diff(self, a: int, b: int) -> dict:
        """比较两个 commit 的完整状态，返回增/删/改。"""
        sa, sb = self.snapshot(a), self.snapshot(b)
        res = {"added": [], "removed": [], "changed": []}
        for t in set(sa) | set(sb):
            ta, tb = sa.get(t, {}), sb.get(t, {})
            for rid in set(ta) | set(tb):
                if rid not in ta and rid in tb:
                    res["added"].append({"table": t, "row": rid, "after": tb[rid]})
                elif rid in ta and rid not in tb:
                    res["removed"].append({"table": t, "row": rid, "before": ta[rid]})
                elif ta[rid] != tb[rid]:
                    res["changed"].append({"table": t, "row": rid, "before": ta[rid], "after": tb[rid]})
        return res

    def materialize(self, commit: int, out_path: str) -> str:
        """把某个 commit 的状态写成一份独立只读库（用于对比评测/回滚演练）。"""
        if os.path.exists(out_path):
            os.remove(out_path)
        dest = sqlite3.connect(out_path)
        self.conn.backup(dest)
        d = dest.cursor()
        snap = self.snapshot(commit)
        for t, rows in snap.items():
            if t not in _KEY:
                continue
            cols = [r[1] for r in d.execute("PRAGMA table_info(%s)" % t)]
            key = _KEY[t]
            d.execute("DELETE FROM %s" % t)
            for payload in rows.values():
                use = {k: v for k, v in payload.items() if k in cols}
                if key not in use:
                    continue
                names = ",".join(use)
                marks = ",".join("?" * len(use))
                d.execute("INSERT INTO %s(%s) VALUES(%s)" % (t, names, marks), tuple(use.values()))
        for name in ("vcs_semantic_ai", "vcs_semantic_au", "vcs_semantic_ad",
                     "vcs_episodic_ai", "vcs_episodic_au", "vcs_episodic_ad",
                     "vcs_procedural_ai", "vcs_procedural_au", "vcs_procedural_ad",
                     "vcs_memory_conflict_ai", "vcs_memory_conflict_au", "vcs_memory_conflict_ad"):
            d.execute("DROP TRIGGER IF EXISTS %s" % name)
        if dest.execute("SELECT 1 FROM sqlite_schema WHERE name='fts_pending' AND type='table'").fetchone():
            from memagent.storage import full_text
            full_text.attach(dest)
        dest.commit()
        dest.close()
        return out_path

    # ---------- 分支（overlay，不复制库） ----------
    def fork(self, name: str, scope: str = "", from_branch: str = "main") -> int:
        base = self.head(from_branch)
        ts = now_iso()
        cur = self.conn.execute(
            "INSERT INTO vcs_branch(name,parent_branch,base_commit,scope,status,created_at)"
            " VALUES(?,?,?,?,'active',?)", (name, self.branch_id(from_branch), base, scope, ts))
        bid = cur.lastrowid
        self.conn.execute("INSERT OR REPLACE INTO vcs_ref(name,commit_id) VALUES(?,?)",
                          (name, base or 0))
        self.conn.commit()
        return bid

    def branches(self) -> list:
        return [dict(r) for r in self.conn.execute("SELECT * FROM vcs_branch ORDER BY id")]

    def shadow_put(self, branch: str, table: str, row_id: int, payload: dict, op: str = "update") -> None:
        if table not in _KEY:
            raise ValueError("unknown table: %s" % table)
        self.conn.execute(
            "INSERT INTO vcs_shadow(branch_id,table_name,row_id,op,payload_json,updated_at)"
            " VALUES(?,?,?,?,?,?)"
            " ON CONFLICT(branch_id,table_name,row_id) DO UPDATE SET"
            " op=excluded.op,payload_json=excluded.payload_json,updated_at=excluded.updated_at",
            (self.branch_id(branch), table, row_id, op,
             json.dumps(payload, ensure_ascii=False, sort_keys=True), now_iso()))
        self.conn.commit()

    def shadow_delete(self, branch: str, table: str, row_id: int) -> None:
        self.shadow_put(branch, table, row_id, {}, op="delete")

    def shadow(self, branch: str) -> dict:
        out = {}
        for r in self.conn.execute(
                "SELECT table_name,row_id,op,payload_json FROM vcs_shadow WHERE branch_id=?"
                " ORDER BY table_name,row_id", (self.branch_id(branch),)):
            out[(r["table_name"], r["row_id"])] = {
                "op": r["op"],
                "payload": json.loads(r["payload_json"]) if r["payload_json"] else {}}
        return out

    def branch_rows(self, branch: str, table: str) -> dict:
        """main 的行 + 分支 overlay（读侧隔离）。"""
        key = _KEY[table]
        rows = {r[key]: dict(r) for r in self.conn.execute("SELECT * FROM %s" % table)}
        for (t, rid), v in self.shadow(branch).items():
            if t != table:
                continue
            if v["op"] == "delete":
                rows.pop(rid, None)
            else:
                merged = dict(rows.get(rid, {}))
                merged.update(v["payload"])
                merged.setdefault(key, rid)
                rows[rid] = merged
        return rows

    def branch_diff(self, branch: str) -> dict:
        bid = self.branch_id(branch)
        base = self._one("SELECT base_commit FROM vcs_branch WHERE id=?", (bid,))["base_commit"] or 0
        main = self.snapshot(max(base, 0))
        res = {"added": [], "removed": [], "changed": []}
        for (t, rid), v in self.shadow(branch).items():
            if v["op"] == "delete":
                res["removed"].append({"table": t, "row": rid})
            elif rid in main.get(t, {}):
                res["changed"].append({"table": t, "row": rid, "after": v["payload"]})
            else:
                res["added"].append({"table": t, "row": rid, "after": v["payload"]})
        return res

    def merge(self, branch: str, message: str = "", author: str = "merge") -> dict:
        items = self.shadow(branch)
        if not items:
            self._close_branch(branch, "merged")
            return {"rows": 0, "commit": None}
        msg = message or ("merge %s: %d rows" % (branch, len(items)))
        with self.transaction(msg, author=author) as cid:
            for (table, rid), v in items.items():
                key = _KEY[table]
                cols = [r[1] for r in self.conn.execute("PRAGMA table_info(%s)" % table)]
                if v["op"] == "delete":
                    self.conn.execute("DELETE FROM %s WHERE %s=?" % (table, key), (rid,))
                    continue
                data = {k: val for k, val in (v["payload"] or {}).items() if k in cols}
                data.setdefault(key, rid)
                exists = self.conn.execute("SELECT 1 FROM %s WHERE %s=?" % (table, key), (rid,)).fetchone()
                if exists:
                    sets = ",".join("%s=?" % k for k in data if k != key)
                    self.conn.execute("UPDATE %s SET %s WHERE %s=?" % (table, sets, key),
                                      tuple(val for k, val in data.items() if k != key) + (rid,))
                else:
                    self.conn.execute("INSERT INTO %s(%s) VALUES(%s)" % (
                        table, ",".join(data), ",".join("?" * len(data))), tuple(data.values()))
        self._close_branch(branch, "merged", commit=cid)
        self.conn.execute(
            "INSERT INTO vcs_merge_log(branch,target,commit_id,rows,conflicts,ts) VALUES(?,?,?,?,0,?)",
            (branch, "main", cid, len(items), now_iso()))
        self.conn.commit()
        return {"rows": len(items), "commit": cid}

    def reset(self, branch: str) -> int:
        bid = self.branch_id(branch)
        n = self.conn.execute("DELETE FROM vcs_shadow WHERE branch_id=?", (bid,)).rowcount
        self._close_branch(branch, "dropped")
        self.conn.commit()
        return n

    def _close_branch(self, branch: str, status: str, commit=None) -> None:
        bid = self.branch_id(branch)
        self.conn.execute("UPDATE vcs_branch SET status=? WHERE id=?", (status, bid))
        if commit:
            self.conn.execute("UPDATE vcs_branch SET base_commit=? WHERE id=?", (commit, bid))
        self.conn.execute("DELETE FROM vcs_ref WHERE name=?", (branch,))
        self.conn.commit()

    # ---------- bisect ----------
    def bisect(self, good: int, bad: int, predicate, branch: str = "main") -> int:
        """good/bad 是 commit id；predicate(commit)->True 表示该 commit 状态「好」。
        返回第一个「坏」的 commit id。"""
        lo, hi = int(good), int(bad)
        if lo > hi:
            lo, hi = hi, lo
        valid = [r[0] for r in self.conn.execute(
            "SELECT id FROM vcs_commit WHERE id>=? AND id<=? AND branch_id=?"
            " AND id>0 ORDER BY id", (lo, hi, self.branch_id(branch)))]
        if not valid:
            raise ValueError("no commits in range")
        while len(valid) > 1:
            mid = valid[len(valid) // 2]
            if predicate(mid):
                lo = mid
                valid = [v for v in valid if v > mid]
            else:
                hi = mid
                valid = [v for v in valid if v < mid]
            if not valid:
                return hi
        return hi

    # ---------- 自检 ----------
    def verify(self) -> dict:
        out = {"ok": True, "checks": {}}
        def chk(name, cond, detail=""):
            out["checks"][name] = {"ok": bool(cond), "detail": detail}
            if not cond:
                out["ok"] = False
        n_commit = self._one("SELECT COUNT(*) c FROM vcs_commit WHERE id>0")["c"]
        n_ver = self._one("SELECT COUNT(*) c FROM vcs_version")["c"]
        orphan = self._one(
            "SELECT COUNT(*) c FROM vcs_version v LEFT JOIN vcs_commit c ON c.id=v.commit_id"
            " WHERE c.id IS NULL")["c"]
        chk("version_commit_fk", orphan == 0, "orphan=%d" % orphan)
        chk("main_ref", self._one("SELECT COUNT(*) c FROM vcs_ref WHERE name='main'")["c"] == 1,
            "head=%s" % self.head("main"))
        trig = {r[0] for r in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'vcs_%'")}
        chk("triggers", len(trig) >= 12, "%d triggers" % len(trig))
        chk("ctx_single", self._one("SELECT COUNT(*) c FROM vcs_ctx")["c"] == 1)
        out["commits"] = n_commit
        out["versions"] = n_ver
        out["branches"] = self._one("SELECT COUNT(*) c FROM vcs_branch")["c"]
        return out
