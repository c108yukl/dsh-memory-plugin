
# -*- coding: utf-8 -*-
"""记忆「一次性收口」执行器：Git 化 + 全部整理 + 探针/指纹/依赖图落库。

每一步 = 一个 VCS commit，可 diff、可回滚、可 bisect。
    python scripts/finalize_memory.py --db PATH --dry-run
    python scripts/finalize_memory.py --db PATH --apply
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memagent.vcs import VCS, default_db_path  # noqa: E402


def _mod(name):
    try:
        return __import__(name, fromlist=["*"])
    except Exception as exc:  # noqa: BLE001
        return exc


def cold_backup(db: str, tag: str) -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(db)), "backups")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "%s.%s.%s.bak" % (os.path.basename(db), tag, time.strftime("%Y%m%dT%H%M%S")))
    src = sqlite3.connect("file:" + db.replace("\\", "/") + "?mode=ro", uri=True, timeout=30)
    dst = sqlite3.connect(out)
    src.backup(dst)
    dst.close()
    src.close()
    return out



def _call(fn, conn, **kw):
    try:
        return fn(conn, **kw)
    except TypeError:
        return fn(conn)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    if args.apply == args.dry_run:
        print("必须二选一：--apply 或 --dry-run")
        return 2
    db = args.db or default_db_path()
    apply = args.apply
    t0 = time.time()

    if apply:
        print("cold backup:", cold_backup(db, "pre-finalize"))

    vcs = VCS.open(db)
    init = vcs.init()
    print("vcs init:", json.dumps(init, ensure_ascii=False))
    if not vcs.head():
        cid = vcs.import_current_state("baseline: import current state before cleanup")
        print("baseline commit:", cid)

    steps = [
        ("cleanup", "整理1 实体归一", "memagent.cleanup.engine", "normalize_entities", {}),
        ("cleanup", "整理2 巨型行原子化", "memagent.cleanup.engine", "atomicize", {}),
        ("cleanup", "整理3 去重", "memagent.cleanup.engine", "dedupe", {}),
        ("cleanup", "整理4 冲突收口", "memagent.cleanup.engine", "resolve_conflicts", {}),
        ("cleanup", "整理5 信任源回填", "memagent.cleanup.engine", "classify_trust", {}),
        ("traps", "负知识指纹重建", "memagent.traps", "build", {}),
        ("probes", "探针登记", "memagent.probes", "seed_builtin_probes", {}),
        ("probes", "探针执行（CI）", "memagent.probes", "run_all", {}),
        ("probes", "探针结论写回记忆", "memagent.probes", "sync_state", {}),
        ("graph", "因果依赖图回填", "memagent.graph", "backfill_deps", {}),
    ]
    report = {}
    for group, title, mod_name, fn_name, kw in steps:
        if args.only and group not in args.only.split(","):
            continue
        mod = _mod(mod_name)
        if isinstance(mod, Exception):
            print("[skip] %s: %s" % (title, mod))
            report[title] = {"skipped": str(mod)}
            continue
        fn = getattr(mod, fn_name, None) or getattr(getattr(mod, "engine", None), fn_name, None)
        if fn is None:
            print("[skip] %s: 缺函数 %s" % (title, fn_name))
            report[title] = {"skipped": "no function"}
            continue
        call_kw = dict(kw)
        if fn_name in ("build", "backfill_deps", "backfill"):
            call_kw["apply"] = apply
        if apply:
            with vcs.transaction(title, author="cleanup") as cid:
                stats = _call(fn, vcs.conn, **call_kw)
            n = vcs._one("SELECT COUNT(*) c FROM vcs_version WHERE commit_id=?", (cid,))["c"]
            print("[commit %d] %s -> %s (versions=%d)" % (cid, title, json.dumps(stats, ensure_ascii=False)[:300], n))
        else:
            stats = _call(fn, vcs.conn, **call_kw)
            print("[dry-run] %s -> %s" % (title, json.dumps(stats, ensure_ascii=False)[:300]))
        report[title] = stats

    if apply:
        # 禁止 raw rebuild（会破坏中文 2-gram 索引，详见 maintenance.rebuild_fts）。
        print("fts: 请单独运行 python main.py rebuild-fts --apply")
    print("pending:", vcs._one("SELECT COUNT(*) c FROM memory_conflict WHERE status='pending'")["c"])
    print("integrity:", vcs._one("PRAGMA integrity_check")[0])
    print("verify:", json.dumps(vcs.verify(), ensure_ascii=False)[:600])
    if apply:
        out = os.path.join(os.path.dirname(os.path.abspath(db)), "reports",
                           "finalize-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "w", encoding="utf-8").write(json.dumps(
            {"db": db, "report": report, "verify": vcs.verify(),
             "head": vcs.head(), "elapsed_s": round(time.time() - t0, 1)}, ensure_ascii=False, indent=2))
        print("report:", out)
    vcs.conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
