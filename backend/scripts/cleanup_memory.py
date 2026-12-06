
# -*- coding: utf-8 -*-
"""记忆整理执行器：5 个批次，每批一个 VCS commit，可回滚、可 diff。

用法（在 C:/Projects/005-memory-agent 下）：
    python scripts/cleanup_memory.py --dry-run        # 只统计，不写一行
    python scripts/cleanup_memory.py --apply          # 真正写库（每批一个 commit）
    python scripts/cleanup_memory.py --apply --steps normalize,dedupe
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memagent.vcs import VCS, default_db_path  # noqa: E402

STEPS = [
    ("normalize", "整理1/5 实体归一", "normalize_entities"),
    ("atomicize", "整理2/5 巨型行原子化", "atomicize"),
    ("dedupe", "整理3/5 去重", "dedupe"),
    ("conflicts", "整理4/5 冲突收口（44 pending → 0）", "resolve_conflicts"),
    ("trust", "整理5/5 信任源回填", "classify_trust"),
]



def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", default="", help="逗号分隔：normalize,atomicize,dedupe,conflicts,trust")
    args = ap.parse_args(argv)
    if args.apply == args.dry_run:
        print("必须二选一：--apply 或 --dry-run")
        return 2
    db = args.db or default_db_path()
    vcs = VCS.open(db)
    vcs.init()
    if not vcs.head():
        cid = vcs.import_current_state("baseline: import current state before cleanup")
        print("先建 baseline commit:", cid)

    try:
        from memagent import cleanup
        engine = cleanup.engine
    except Exception as exc:
        print("整理引擎不可用：", exc)
        return 3

    want = {s.strip() for s in args.steps.split(",") if s.strip()}
    summary = {}
    for key, title, fn_name in STEPS:
        if want and key not in want:
            continue
        fn = getattr(engine, fn_name, None)
        if fn is None:
            print("[skip] 引擎缺函数:", fn_name)
            continue
        if args.apply:
            with vcs.transaction(title, author="cleanup") as cid:
                stats = fn(vcs.conn, apply=True)
            n = vcs._one("SELECT COUNT(*) c FROM vcs_version WHERE commit_id=?", (cid,))["c"]
            print("[commit %d] %s -> %s (versions=%d)" % (cid, title, json.dumps(stats, ensure_ascii=False), n))
        else:
            stats = fn(vcs.conn, apply=False)
            print("[dry-run] %s -> %s" % (title, json.dumps(stats, ensure_ascii=False)))
        summary[key] = stats

    if args.apply:
        # 禁止在本脚本里用 external-content FTS 的 raw 'rebuild'：它会按主表原值
        # 重扫全部行，破坏中文 2-gram 分词，还会把 archived/folded 写进索引。
        # 正确入口是 CLI 的 maintenance.rebuild_fts（DROP+CREATE + bigram + 状态过滤）。
        print("FTS 索引请单独运行：python main.py rebuild-fts --apply")
    print("pending conflicts:", vcs._one(
        "SELECT COUNT(*) c FROM memory_conflict WHERE status='pending'")["c"])
    print("integrity:", vcs._one("PRAGMA integrity_check")[0])
    print("head:", vcs.head())
    print(json.dumps({"summary": summary, "verify": vcs.verify()}, ensure_ascii=False)[:4000])
    vcs.conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
