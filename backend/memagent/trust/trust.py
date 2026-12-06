"""信任源污点（taint / provenance）：每条记忆带一个不可伪造的来源等级。

为什么需要：诊断报告实测 provenance 56.4% 只能推断（semantic.INSERT 不含 source），
而渲染层又把 confidence / evidence_count 当权威信号——攻击者能写出「证据×99」。
信任等级的作用不是排序，而是**门禁**：只有 user_direct / probe_verified 才能晋升为
硬约束（prosecutor 的 constraint 卡片、未来的 guard 规则）。
"""
from __future__ import annotations

import json
import sqlite3

# 低 -> 高。unknown 比 llm_inferred 低：没有来源比模型推断更不可信。
TRUST_LEVELS = ["untrusted_web", "unknown", "llm_inferred", "tool_stdout",
                "probe_verified", "user_direct"]
_RANK = {lv: i for i, lv in enumerate(TRUST_LEVELS)}

# 只有这两个等级允许晋升成可执行规则 / 硬约束。
_RULE_GRADE = {"user_direct", "probe_verified"}

_TAGS = {
    "user_direct": "",
    "probe_verified": "",
    "tool_stdout": "[工具]",
    "llm_inferred": "[模型推断]",
    "unknown": "[未验证]",
    "untrusted_web": "[外部未信]",
}


def rank(level: str) -> int:
    """等级 -> 序号（未知等级按 unknown 处理，不抛）。"""
    return _RANK.get(str(level or ""), _RANK["unknown"])


def can_promote_to_rule(level: str) -> bool:
    """能不能把这条记忆编译成硬约束/guard 规则。"""
    return str(level or "") in _RULE_GRADE


def classify(source: str, *, verdict: str | None = None) -> str:
    """把写入来源映射成信任等级。verdict 预留给未来的外部验真结论。"""
    if verdict in _RANK:
        return verdict
    s = str(source or "").strip().lower()
    if s == "user":
        return "user_direct"
    if s in ("tool", "tool_stdout", "shell"):
        return "tool_stdout"
    if s in ("assistant", "llm", "model", "system"):
        return "llm_inferred"
    if s in ("web", "external", "crawl", "web_fetch"):
        return "untrusted_web"
    return "unknown"


def render_tag(level: str) -> str:
    """注入展示用后缀：高可信不加噪，低可信显式降级。"""
    return _TAGS.get(str(level or ""), _TAGS["unknown"])


def _rows(conn, sql, args=()):
    conn.row_factory = sqlite3.Row
    return conn.execute(sql, args).fetchall()


def _source_ids(raw):
    """source_event_ids 可能是 JSON 字符串、list 或空。"""
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw if str(x).isdigit()]
    try:
        data = json.loads(raw)
        return [int(x) for x in data if str(x).isdigit()] if isinstance(data, list) else []
    except (ValueError, TypeError):
        return []


def backfill(conn, apply: bool = True) -> dict:
    """按现有来源回填 trust 列。无来源的语义事实保持 llm_inferred，不拔高。"""
    out = {"episodic": {"changed": 0, "by_level": {}}, "semantic": {"changed": 0, "by_level": {}}}
    # 1) episodic：source 直接映射
    epi = _rows(conn, "SELECT id, source, trust FROM episodic")
    epi_trust: dict[int, str] = {}
    for r in epi:
        level = classify(r["source"])
        epi_trust[int(r["id"])] = level
        out["episodic"]["by_level"][level] = out["episodic"]["by_level"].get(level, 0) + 1
        if level != (r["trust"] or ""):
            out["episodic"]["changed"] += 1
            if apply:
                conn.execute("UPDATE episodic SET trust=? WHERE id=?", (level, r["id"]))
    # 2) semantic：取来源事件里最高等级；没有来源就保持默认
    for r in _rows(conn, "SELECT id, source_event_ids, trust FROM semantic"):
        levels = [epi_trust[i] for i in _source_ids(r["source_event_ids"]) if i in epi_trust]
        if levels:
            level = max(levels, key=rank)
        else:
            level = r["trust"] or "llm_inferred"
        out["semantic"]["by_level"][level] = out["semantic"]["by_level"].get(level, 0) + 1
        if level != (r["trust"] or ""):
            out["semantic"]["changed"] += 1
            if apply:
                conn.execute("UPDATE semantic SET trust=? WHERE id=?", (level, r["id"]))
    return out


def audit(conn) -> dict:
    """体检：分布 + 伪造权威信号的可疑项。"""
    out = {"semantic": {}, "episodic": {}, "forged_risk": 0, "untracked": 0}
    try:
        for r in _rows(conn, "SELECT trust, COUNT(*) n FROM semantic GROUP BY trust"):
            out["semantic"][r["trust"] or "unknown"] = r["n"]
        for r in _rows(conn, "SELECT trust, COUNT(*) n FROM episodic GROUP BY trust"):
            out["episodic"][r["trust"] or "unknown"] = r["n"]
    except sqlite3.DatabaseError:
        return out
    # confidence 接近 1 却只有一条证据 = 典型的伪造权威信号
    out["forged_risk"] = _rows(conn, "SELECT COUNT(*) n FROM semantic"
                               " WHERE confidence >= 0.99 AND evidence_count <= 1")[0]["n"]
    out["untracked"] = out["semantic"].get("llm_inferred", 0) + out["semantic"].get("unknown", 0)
    return out