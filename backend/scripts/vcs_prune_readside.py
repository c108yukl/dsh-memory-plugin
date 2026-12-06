#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""清理 VCS 里的读侧置信度衰减噪声（retrieve boost_access 的 0.01 衰减）。

背景：2026-11-24 之前 semantic 的 UPDATE 触发器把 confidence 也算作「内容变更」，
而每次 retrieve 命中都会按 0.01 衰减置信度 —— 一次召回 10 条 = 10 个 auto commit。
2026-11-25 实测一天刷出 1.9 万个，版本时间线被淹没。

本脚本只删「单个 semantic.update 版本、且 before/after 差异只有 confidence、
且变化幅度 <= max_delta」的 commit；value/status/trust 等任何真实内容变化一律保留。
删完按 id 重建 parent 链与 main 指针，最后跑 verify。

用法：
  python scripts/vcs_prune_readside.py --dry-run
  python scripts/vcs_prune_readside.py --apply
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DB = os.path.join(ROOT, "data", "memory.db")
BACKUP_DIR = os.path.join(ROOT, "data", "backups")

CONTENT_KEYS = {
    "entity", "relation", "value", "valid_from", "valid_to", "status",
    "evidence_count", "validity_context", "superseded_by",
    "raw_entity", "raw_value", "trust", "dirty",
}


def loads(raw):
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}


def is_readside(version_rows, max_delta: float) -> bool:
    if len(version_rows) != 1:
        return False
    table, op, before_raw, after_raw = version_rows[0]
    if table != "semantic" or op != "update":
        return False
    before, after = loads(before_raw), loads(after_raw)
    changed = {k for k in set(before) | set(after) if before.get(k) != after.get(k)}
    if not changed or (changed - CONTENT_KEYS) != {"confidence"} or changed & CONTENT_KEYS:
        return False
    try:
        return abs(float(after.get("confidence") or 0) - float(before.get("confidence") or 0)) <= max_delta
    except (TypeError, ValueError):
        return False


def scan(conn, max_delta):
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT c.id, c.author, c.message, v.table_name, v.op, v.before_json, v.after_json"
        " FROM vcs_commit c JOIN vcs_version v ON v.commit_id=c.id"
        " WHERE c.author='system' AND c.message='auto: semantic.update'"
        " ORDER BY c.id").fetchall()
    by_commit = {}
    for r in rows:
        by_commit.setdefault(r["id"], []).append(
            (r["table_name"], r["op"], r["before_json"], r["after_json"]))
    return [cid for cid, versions in by_commit.items() if is_readside(versions, max_delta)]


def rebuild_chain(conn):
    ids = [r[0] for r in conn.execute("SELECT id FROM vcs_commit ORDER BY id")]
    prev = None
    for cid in ids:
        conn.execute("UPDATE vcs_commit SET parent_id=? WHERE id=?", (prev, cid))
        prev = cid
    head = ids[-1] if ids else 0
    conn.execute("INSERT OR REPLACE INTO vcs_ref(name,commit_id) VALUES('main',?)", (head,))
    return head


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--db", default=DB)
    ap.add_argument("--max-delta", type=float, default=0.02)
    args = ap.parse_args(argv)
    if not args.apply and not args.dry_run:
        ap.error("必须显式给 --dry-run 或 --apply")

    conn = sqlite3.connect(args.db, timeout=60)
    conn.row_factory = sqlite3.Row
    total_commits = conn.execute("SELECT COUNT(*) FROM vcs_commit").fetchone()[0]
    ids = scan(conn, args.max_delta)
    print("commits=%d noise=%d keep=%d" % (total_commits, len(ids), total_commits - len(ids)))
    if not ids:
        return 0
    if not args.apply:
        sample = ids[:5]
        print("dry-run 样例 commit ids:", sample)
        for cid in sample:
            v = conn.execute("SELECT before_json, after_json FROM vcs_version WHERE commit_id=?", (cid,)).fetchone()
            b, a = loads(v[0]), loads(v[1])
            print("  #%d confidence %s -> %s" % (cid, b.get("confidence"), a.get("confidence")))
        return 0

    os.makedirs(BACKUP_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    bak = os.path.join(BACKUP_DIR, "memory.pre-vcs-prune.%s.bak" % stamp)
    shutil.copy2(args.db, bak)
    for suffix in ("-wal", "-shm"):
        side = args.db + suffix
        if os.path.exists(side):
            shutil.copy2(side, bak + suffix)
    print("backup:", bak)

    del_versions = 0
    batch = 200
    for start in range(0, len(ids), batch):
        chunk = ids[start:start + batch]
        marks = ",".join("?" * len(chunk))
        del_versions += conn.execute(
            "DELETE FROM vcs_version WHERE commit_id IN (%s)" % marks, chunk).rowcount
        conn.execute("DELETE FROM vcs_commit WHERE id IN (%s)" % marks, chunk)
        conn.commit()
    head = rebuild_chain(conn)
    conn.commit()
    print("deleted versions=%d commits=%d, new head=%d" % (del_versions, len(ids), head))
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.commit()
    try:
        conn.execute("VACUUM")
        print("vacuum ok")
    except sqlite3.DatabaseError as exc:
        print("vacuum skipped:", exc)
    conn.close()

    from memagent.vcs.store import VCS
    v = VCS.open(args.db)
    print("integrity:", v.verify())
    v.conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
