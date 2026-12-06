
# -*- coding: utf-8 -*-
"""VCS 接入与基线导入（只读/写库都安全，幂等）。

用法（在 C:/Projects/005-memory-agent 下）：
    python scripts/vcs_migrate.py status
    python scripts/vcs_migrate.py init
    python scripts/vcs_migrate.py baseline
    python scripts/vcs_migrate.py verify
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memagent.vcs import VCS, default_db_path  # noqa: E402


def cold_backup(db: str, tag: str) -> str:
    d = os.path.join(os.path.dirname(os.path.abspath(db)), "backups")
    os.makedirs(d, exist_ok=True)
    ts = time.strftime("%Y%m%dT%H%M%S")
    out = os.path.join(d, "%s.%s.%s.bak" % (os.path.basename(db), tag, ts))
    src = sqlite3.connect("file:" + db.replace("\\", "/") + "?mode=ro", uri=True, timeout=30)
    dst = sqlite3.connect(out)
    src.backup(dst)
    dst.close()
    src.close()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="")
    p.add_argument("cmd", choices=["status", "init", "baseline", "verify", "backup"])
    args = p.parse_args(argv)
    db = args.db or default_db_path()
    if not os.path.exists(db):
        print("DB 不存在:", db)
        return 2
    if args.cmd == "backup":
        print(cold_backup(db, "pre-vcs"))
        return 0
    vcs = VCS.open(db)
    if args.cmd == "init":
        print(json.dumps(vcs.init(), ensure_ascii=False, indent=2))
    elif args.cmd == "baseline":
        if vcs.head():
            print("已有 HEAD，跳过 baseline：", vcs.head())
            return 0
        cid = vcs.import_current_state()
        print("baseline commit:", cid, "versions:",
              vcs._one("SELECT COUNT(*) c FROM vcs_version WHERE commit_id=?", (cid,))["c"])
    elif args.cmd == "status":
        print(json.dumps({
            "db": db,
            "head": vcs.head(),
            "commits": vcs._one("SELECT COUNT(*) c FROM vcs_commit WHERE id>0")["c"],
            "versions": vcs._one("SELECT COUNT(*) c FROM vcs_version")["c"],
            "branches": [b["name"] for b in vcs.branches()],
            "size_mb": round(os.path.getsize(db) / 1048576, 2),
        }, ensure_ascii=False, indent=2))
    elif args.cmd == "verify":
        print(json.dumps(vcs.verify(), ensure_ascii=False, indent=2))
    vcs.conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
