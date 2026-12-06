
# -*- coding: utf-8 -*-
"""记忆体检报告（只读）：整理前后各跑一次，用同一口径对比。

    python scripts/verify_memory.py --db PATH [--out report.md]
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memagent.vcs import VCS, default_db_path  # noqa: E402


def norm(s: str) -> str:
    return "".join(ch.lower() for ch in (s or "") if ch.isalnum())


def collect(db: str) -> dict:
    c = sqlite3.connect("file:" + db.replace("\\", "/") + "?mode=ro", uri=True, timeout=20)
    c.row_factory = sqlite3.Row
    q = lambda sql, *a: c.execute(sql, a).fetchall()
    one = lambda sql, *a: c.execute(sql, a).fetchone()[0]
    out = {"db": db, "size_mb": round(os.path.getsize(db) / 1048576, 2), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}

    out["rows"] = {t: one("SELECT COUNT(*) FROM %s" % t)
                   for t in ("semantic", "episodic", "procedural", "memory_conflict", "entity_alias", "meta")}
    out["semantic_by_status"] = {r[0]: r[1] for r in q("SELECT status,COUNT(*) FROM semantic GROUP BY 1")}
    out["episodic_by_status"] = {r[0]: r[1] for r in q("SELECT status,COUNT(*) FROM episodic GROUP BY 1")}
    out["pending_conflicts"] = one("SELECT COUNT(*) FROM memory_conflict WHERE status='pending'")
    out["dups_exact"] = one("""SELECT COUNT(*) FROM (SELECT 1 FROM semantic GROUP BY entity,relation,value
                               HAVING COUNT(*)>1)""")
    out["dups_norm"] = None
    rows = q("SELECT id,entity,relation,value,status FROM semantic WHERE status='active'")
    seen, norm_dups = {}, 0
    for r in rows:
        k = (norm(r["entity"]), norm(r["relation"]), norm(r["value"]))
        if k in seen:
            norm_dups += 1
        else:
            seen[k] = r["id"]
    out["dups_norm"] = norm_dups
    out["long_rows"] = {
        "semantic_gt120": one("SELECT COUNT(*) FROM semantic WHERE length(value)>120"),
        "semantic_gt300": one("SELECT COUNT(*) FROM semantic WHERE length(value)>300"),
        "episodic_gt400": one("SELECT COUNT(*) FROM episodic WHERE length(summary)>400"),
    }
    out["entities"] = {
        "distinct": one("SELECT COUNT(DISTINCT entity) FROM semantic"),
        "gt40_chars": one("SELECT COUNT(*) FROM semantic WHERE length(entity)>40"),
        "date_like": one("SELECT COUNT(*) FROM semantic WHERE entity LIKE '2026-%' OR entity LIKE '2025-%'"),
    }
    epi = [r["summary"] for r in q("SELECT summary FROM episodic WHERE status='active'")]
    close = 0
    for i in range(len(epi)):
        for j in range(i + 1, len(epi)):
            if SequenceMatcher(None, norm(epi[i]), norm(epi[j])).ratio() >= 0.92:
                close += 1
    out["episodic_near_dups"] = close
    try:
        out["trust"] = {r[0]: r[1] for r in q("SELECT trust,COUNT(*) FROM semantic GROUP BY 1")}
    except sqlite3.DatabaseError:
        out["trust"] = None
    try:
        out["dirty"] = one("SELECT COUNT(*) FROM semantic WHERE dirty=1")
    except sqlite3.DatabaseError:
        out["dirty"] = None
    try:
        out["probes"] = {r[0]: r[1] for r in q("SELECT last_status,COUNT(*) FROM probe GROUP BY 1")}
    except sqlite3.DatabaseError:
        out["probes"] = None
    try:
        out["trap_index"] = one("SELECT COUNT(*) FROM trap_index")
    except sqlite3.DatabaseError:
        out["trap_index"] = None
    try:
        out["deps"] = one("SELECT COUNT(*) FROM vcs_dep")
    except sqlite3.DatabaseError:
        out["deps"] = None
    try:
        v = VCS(c)
        out["vcs"] = {"head": v.head(), "commits": one("SELECT COUNT(*) FROM vcs_commit WHERE id>0"),
                      "versions": one("SELECT COUNT(*) FROM vcs_version"),
                      "branches": [r["name"] for r in q("SELECT name FROM vcs_branch")]}
    except Exception as exc:  # noqa: BLE001
        out["vcs"] = {"error": str(exc)}
    out["integrity"] = one("PRAGMA integrity_check")
    c.close()
    return out


def render(d: dict) -> str:
    L = ["# 记忆体检 · %s" % d["ts"], "", "- 库：%s（%.2f MB）" % (d["db"], d["size_mb"]),
         "- integrity：%s" % d["integrity"], ""]
    L += ["## 规模", "", "| 表 | 行数 |", "|---|---:|"]
    for k, v in d["rows"].items():
        L.append("| %s | %d |" % (k, v))
    L += ["", "## 脏数据", "", "| 指标 | 数值 |", "|---|---:|"]
    L += ["| pending 冲突 | %d |" % d["pending_conflicts"],
          "| 精确重复组 | %d |" % d["dups_exact"],
          "| 归一化后重复 | %d |" % (d["dups_norm"] if d["dups_norm"] is not None else -1),
          "| semantic >120 字 | %d |" % d["long_rows"]["semantic_gt120"],
          "| semantic >300 字 | %d |" % d["long_rows"]["semantic_gt300"],
          "| episodic >400 字 | %d |" % d["long_rows"]["episodic_gt400"],
          "| 近重复 episodic 对 | %d |" % d["episodic_near_dups"],
          "| 实体数 | %d |" % d["entities"]["distinct"],
          "| 实体 >40 字 | %d |" % d["entities"]["gt40_chars"]]
    if d.get("trust"):
        L += ["", "## 信任源", "", "| trust | 条数 |", "|---|---:|"]
        for k, v in d["trust"].items():
            L.append("| %s | %d |" % (k, v))
    L += ["", "## 新机制", ""]
    L += ["- dirty 事实：%s" % d.get("dirty"), "- 探针状态：%s" % d.get("probes"),
          "- 陷阱指纹：%s" % d.get("trap_index"), "- 依赖边：%s" % d.get("deps"),
          "- VCS：%s" % json.dumps(d.get("vcs"), ensure_ascii=False)]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    d = collect(a.db or default_db_path())
    md = render(d)
    print(md)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(md)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(json.dumps(d, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
