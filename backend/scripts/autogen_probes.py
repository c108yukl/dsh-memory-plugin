# -*- coding: utf-8 -*-
"""从语义记忆分析可验证断言 -> 探针候选（手动 CLI）。

用法（在插件根目录执行；也可用 `python backend/main.py probes ...`）：
    python scripts/autogen_probes.py                 # 只看候选（dry-run，不写库）
    python scripts/autogen_probes.py --apply         # 登记/更新自动探针（幂等）
    python scripts/autogen_probes.py --apply --limit 20
    python scripts/autogen_probes.py --json          # 机读输出

分片 + LLM（大库推荐）：
    python scripts/autogen_probes.py --sharded --apply
    python scripts/autogen_probes.py --sharded --apply --shard-max 500 --stale-days 30
    python scripts/autogen_probes.py --sharded --no-llm --json

说明：
- 只分析 status=active 的 semantic 事实；输出带 source fact id，能回溯到原话。
- apply 只更新 origin=autogen 的同类探针，不覆盖手工/seed 探针；已有同类时进
  covered，不会重复巡检。
- --sharded 按「条数/字符」切片交给维护通道 LLM，规则候选始终先生成；LLM 不可用
  时自动降级为规则分析。每次运行都写 probe_analysis_run / shard 时间戳。
- --reconcile（分片模式默认开）会合并重复 (kind,target) 探针；--stale-days>0
  时再归档长期未被分析看见的自动探针（手写项永不自动归档）。
- 探针定义不进 VCS（probe 表是配置），所以这里不包 vcs.transaction。
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memagent.probes import apply_candidates, analyze_candidates  # noqa: E402
from memagent.vcs import default_db_path  # noqa: E402


def _print_human(report: dict, applied: bool) -> None:
    stats = report.get("stats") or {}
    analyzed = report.get("analyzed") or {}
    print("扫描 active 事实: %s，可验证候选: %s（另有 %s 条已有同类探针）" % (
        analyzed.get("facts", 0), stats.get("candidates", 0), stats.get("covered", 0)))
    if report.get("analysis"):
        a = report["analysis"]
        print("分析运行 #%s: %s · %s 片 · %s 条 · LLM %s · 开始 %s · 结束 %s" % (
            a.get("runId"), a.get("status"), a.get("shardCount"),
            a.get("factCount"), a.get("llmStatus"),
            a.get("startedAt"), a.get("finishedAt")))
    if report.get("reconcile"):
        r = report["reconcile"]
        print("回收: 合并 %s 组 / 归档 %s 条（stale_days=%s）" % (
            r.get("mergedGroups", 0), r.get("archivedCount", 0), r.get("staleDays")))
    if report.get("candidates"):
        print("\n候选：")
        for c in report["candidates"]:
            print("  [%s] %-28s %s %s  <- #%s" % (
                c.get("rule"), c.get("name"), c.get("kind"),
                (c.get("target") or "") + (" " + c.get("expect") if c.get("expect") else ""),
                ",".join(str(i) for i in c.get("sourceIds") or [])))
    if report.get("covered"):
        print("\n已有同类探针（跳过）：")
        for c in report["covered"]:
            print("  %s -> #%s %s" % (c.get("name"), c.get("existingId"), c.get("existingName")))
    if applied:
        print("\n已登记 %s 条：新建 %s / 更新 %s" % (
            stats.get("applied", 0), stats.get("created", 0), stats.get("updated", 0)))
        for row in report.get("applied") or []:
            print("  #%s %s %s" % (row["id"], row["action"], row["name"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="从记忆分析生成探针")
    ap.add_argument("--db", default="", help="默认取当前 profile/user 的 memory.db")
    ap.add_argument("--apply", action="store_true", help="真正登记（默认只预览）")
    ap.add_argument("--limit", type=int, default=40, help="最多候选数（1-100；分片模式 1-500）")
    ap.add_argument("--sharded", action="store_true", help="分片 + LLM 分析（大库推荐）")
    ap.add_argument("--shard-max", type=int, default=500, help="每片事实数（分片模式）")
    ap.add_argument("--no-llm", action="store_true", help="分片模式只跑规则，不调用 LLM")
    ap.add_argument("--no-reconcile", action="store_true", help="分片模式不合并/回收")
    ap.add_argument("--stale-days", type=int, default=0, help="回收多少天未见的自动探针（0=只合并）")
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    args = ap.parse_args(argv)
    limit_max = 500 if args.sharded else 100
    if not 1 <= args.limit <= limit_max:
        print("--limit 必须在 1..%s" % limit_max, file=sys.stderr)
        return 2
    if args.sharded and not 1 <= args.shard_max <= 5000:
        print("--shard-max 必须在 1..5000", file=sys.stderr)
        return 2
    db = args.db or default_db_path()
    if not os.path.isfile(db):
        print("记忆库不存在: %s" % db, file=sys.stderr)
        return 3
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        if args.sharded:
            from memagent.probes import analyze_sharded
            report = analyze_sharded(
                conn, apply=args.apply, limit=args.limit,
                shard_max=args.shard_max, use_llm=not args.no_llm,
                reconcile=not args.no_reconcile, stale_days=args.stale_days)
        else:
            report = (apply_candidates if args.apply else analyze_candidates)(conn, limit=args.limit)
    finally:
        conn.close()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        _print_human(report, args.apply)
    return 0


if __name__ == "__main__":
    sys.exit(main())
