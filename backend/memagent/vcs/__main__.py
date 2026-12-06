
"""VCS 命令行：python -m memagent.vcs <cmd> [--db PATH]"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .store import VCS, default_db_path


def _load(args) -> VCS:
    return VCS.open(args.db or default_db_path())


def main(argv=None) -> int:
    p = argparse.ArgumentParser("python -m memagent.vcs")
    p.add_argument("--db", default="", help="库路径，默认 settings.DB_PATH")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="建表/触发器（幂等）")
    sub.add_parser("status", help="HEAD、提交数、版本数、分支")
    sub.add_parser("verify", help="自检")

    lg = sub.add_parser("log", help="提交历史")
    lg.add_argument("-n", type=int, default=20)
    lg.add_argument("--branch", default="main")

    sh = sub.add_parser("show", help="看一个提交的 diff 明细")
    sh.add_argument("commit", type=int)

    df = sub.add_parser("diff", help="比较两个提交的完整状态")
    df.add_argument("a", type=int)
    df.add_argument("b", type=int)

    sn = sub.add_parser("snapshot", help="导出某提交的状态 JSON")
    sn.add_argument("commit", type=int)

    mt = sub.add_parser("materialize", help="把某提交物化成独立库")
    mt.add_argument("commit", type=int)
    mt.add_argument("out")

    br = sub.add_parser("branch", help="分支：list/fork/diff/merge/reset")
    br.add_argument("action", choices=["list", "fork", "diff", "merge", "reset"])
    br.add_argument("name", nargs="?", default="")
    br.add_argument("--scope", default="")

    args = p.parse_args(argv)
    vcs = _load(args)

    if args.cmd == "init":
        print(json.dumps(vcs.init(), ensure_ascii=False))
    elif args.cmd == "status":
        print(json.dumps({
            "db": args.db or default_db_path(),
            "head": vcs.head(), "commits": vcs._one("SELECT COUNT(*) c FROM vcs_commit WHERE id>0")["c"],
            "versions": vcs._one("SELECT COUNT(*) c FROM vcs_version")["c"],
            "branches": vcs.branches(),
        }, ensure_ascii=False, indent=2))
    elif args.cmd == "verify":
        print(json.dumps(vcs.verify(), ensure_ascii=False, indent=2))
    elif args.cmd == "log":
        for c in vcs.log(args.n, args.branch):
            print("%5d  %s  %-8s  %s  (%s)" % (
                c["id"], c["ts"][:19], c["author"], c["message"], c["stats"]))
    elif args.cmd == "show":
        d = vcs.show(args.commit)
        print("#%d %s" % (d["commit"]["id"], d["commit"]["message"]))
        for v in d["versions"]:
            print("  %-15s #%-5d %-7s %s" % (v["table_name"], v["row_id"], v["op"],
                                             (v["after_json"] or v["before_json"])[:120]))
    elif args.cmd == "diff":
        print(json.dumps(vcs.diff(args.a, args.b), ensure_ascii=False, indent=2)[:20000])
    elif args.cmd == "snapshot":
        print(json.dumps(vcs.snapshot(args.commit), ensure_ascii=False)[:20000])
    elif args.cmd == "materialize":
        print(vcs.materialize(args.commit, os.path.abspath(args.out)))
    elif args.cmd == "branch":
        if args.action == "list":
            for b in vcs.branches():
                print("%2d  %-20s parent=%-3s base=%-5s status=%s scope=%s" % (
                    b["id"], b["name"], b["parent_branch"], b["base_commit"], b["status"], b["scope"]))
        elif args.action == "fork":
            print("branch id", vcs.fork(args.name, args.scope))
        elif args.action == "diff":
            print(json.dumps(vcs.branch_diff(args.name), ensure_ascii=False, indent=2)[:20000])
        elif args.action == "merge":
            print(json.dumps(vcs.merge(args.name), ensure_ascii=False))
        elif args.action == "reset":
            print("dropped rows:", vcs.reset(args.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
