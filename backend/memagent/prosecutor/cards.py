"""对抗式检索：在把记忆注入上下文之前，先找它的麻烦。

普通检索回答「有什么相关记忆」；prosecutor 回答「这条记忆可能哪里不对」。四类卡片：
- constraint（约束）：用户明说过（user_direct）或探针验证过（probe_verified）的
  禁止行为/处理原则/要求——违反代价最高，永远最先注入；
- trap（反例）：traps 指纹精确命中的历史踩坑——最容易被重踩，排第二；
- stale（矛盾）：同一实体同一关系有多条同时 active 的值，或存在已被取代的旧值
  （含与调用方 current_state 不一致的情况）；
- dirty（污染）：semantic.dirty=1——它依赖的底层事实变过，引用前要核实。

排序依据：约束 > 反例 > 矛盾 > 污染。不看「相似度」，因为这几类都是**风险**而不是
**相关性**：约束和反例宁多勿漏，矛盾按实体收敛，脏事实只是提示。

纯读：conflict_cards 只 SELECT（连 trap_index 不存在都只是返回空），可以放心放在
每次注入前；不建表、不写库、不 commit。render_cards 不碰库。
"""
from __future__ import annotations

import sqlite3

from memagent.traps import match as trap_match

#: 注入块标题（与 retrieval/ranker 里的 [记忆] 等标签同一风格）
TITLE = "[⚠️ 潜在冲突与历史反例]"

#: 渲染硬上限（字符数）。注入预算是硬约束，挤掉的是用户真正说的话。
MAX_RENDER_CHARS = 400

#: 卡片类型优先级：越靠前越先注入（同类型内部保持生成顺序）
TYPE_ORDER = ("constraint", "trap", "stale", "dirty")

#: 卡片类型 -> 中文标签（渲染成一行里的 [约束]/[反例]/[矛盾]/[污染]）
TYPE_LABEL = {"constraint": "约束", "trap": "反例", "stale": "矛盾", "dirty": "污染"}

#: 硬约束来源：只认这两类 relation + 两种可信 trust（llm_inferred 的「要求」不注入）
CONSTRAINT_RELATIONS = ("禁止行为", "处理原则", "要求")
CONSTRAINT_TRUSTS = ("user_direct", "probe_verified")

#: 一次最多考察多少个实体（stale 检查按实体发 SQL，防止候选爆炸）
MAX_ENTITIES = 50

#: 单条卡片文本上限：卡片是提示，不是文档；细节让模型自己去查
MAX_CARD_CHARS = 160


def _card(card_type: str, fact_id, text: str) -> dict:
    return {"type": card_type, "text": str(text).strip()[:MAX_CARD_CHARS],
            "fact_id": int(fact_id or 0)}


def conflict_cards(conn, query: str, *, current_state: dict | None = None,
                   limit: int = 6) -> list:
    """返回按 type 优先级排序的冲突卡片：[{"type", "text", "fact_id"}]。

    current_state：调用方此刻相信的「实体 -> 当前值」。它有两个作用：
    1. 给出必须考察的实体（查询里没提到名字的实体也能查 stale）；
    2. 与记忆里的值不一致时直接生成一条矛盾卡（最值得提醒的情况）。
    """
    if not limit or limit <= 0:
        return []
    state = current_state if isinstance(current_state, dict) else {}
    text = query or ""
    trap_hits = trap_match(conn, text, limit=limit)
    entities = _candidate_entities(conn, text, state, {hit["fact_id"] for hit in trap_hits})
    buckets = {
        "constraint": _constraint_cards(conn, limit),
        "trap": [_trap_card(hit) for hit in trap_hits],
        "stale": _stale_cards(conn, entities, state, limit),
        "dirty": _dirty_cards(conn, limit),
    }
    cards, seen = [], set()
    for card_type in TYPE_ORDER:
        for card in buckets.get(card_type, []):
            key = (card["type"], card.get("fact_id"))
            if key in seen:
                continue
            seen.add(key)
            cards.append(card)
            if len(cards) >= limit:
                return cards
    return cards


def _has_column(conn, table: str, column: str) -> bool:
    # table 只接受本模块写死的字面量（semantic），不接受外部输入。
    try:
        return any(row[1] == column for row in conn.execute(f"PRAGMA table_info({table})"))
    except sqlite3.Error:
        return False


def _candidate_entities(conn, query: str, state: dict, trap_fact_ids) -> list:
    """候选实体 = current_state 的键 + 名字出现在 query 里的实体 + 反例所属实体。

    刻意不做语义相似：把「用户」和「用户偏好」判成同一实体需要嵌入模型，而
    prosecutor 必须在离线/无嵌入时也能工作。宁可少查几个实体，也不乱猜。
    """
    entities = {str(key) for key in state}
    folded = (query or "").casefold().strip()
    if folded:
        try:
            rows = conn.execute("SELECT DISTINCT entity FROM semantic WHERE status='active'").fetchall()
        except sqlite3.Error:
            rows = []
        for row in rows:
            entity = str(row[0] or "")
            if len(entity) >= 2 and entity.casefold() in folded:
                entities.add(entity)
    for fact_id in trap_fact_ids:
        try:
            row = conn.execute("SELECT entity FROM semantic WHERE id=?", (int(fact_id),)).fetchone()
        except sqlite3.Error:
            row = None
        if row and row[0]:
            entities.add(str(row[0]))
    return sorted(entities)[:MAX_ENTITIES]


def _constraint_cards(conn, limit: int) -> list:
    """用户明说/探针验证过的硬约束。没有 trust 列的老库不猜，直接不注入。"""
    if not _has_column(conn, "semantic", "trust"):
        return []
    marks = ",".join("?" * len(CONSTRAINT_RELATIONS))
    marks2 = ",".join("?" * len(CONSTRAINT_TRUSTS))
    sql = ("SELECT id, entity, relation, value, trust FROM semantic"
           " WHERE status='active'"
           f" AND relation IN ({marks}) AND trust IN ({marks2})"
           " ORDER BY CASE trust WHEN 'user_direct' THEN 0 ELSE 1 END, id DESC LIMIT ?")
    params = tuple(CONSTRAINT_RELATIONS) + tuple(CONSTRAINT_TRUSTS) + (max(limit, 1),)
    try:
        rows = conn.execute(sql, params).fetchall()
    except sqlite3.Error:
        return []
    cards = []
    for row in rows:
        trust = str(row[4] or "")
        who = "用户明说" if trust == "user_direct" else "探针验证"
        cards.append(_card("constraint", row[0],
                           f"{row[2]}（{who}）：{row[3]}"))
    return cards


def _trap_card(hit: dict) -> dict:
    fingerprint = str(hit.get("fingerprint") or "")
    summary = str(hit.get("summary") or "").strip()
    text = f"历史反例（{fingerprint}）：{summary}" if fingerprint else f"历史反例：{summary}"
    return _card("trap", hit.get("fact_id"), text)


# 天生多值的 relation：原子化后同一实体同一键下有多条 active 是**正常形态**
# （本机环境的多条 env_state、实体的多条关联、多条 lesson/practice），不是矛盾。
# 不排除会让注入侧每轮带上「3 条同时有效的值」这类假矛盾（实测 2026-11-24）。
_MULTI_VALUED_RELATIONS = {
    "env_state", "associated_with", "状态", "lesson", "practice", "preference",
    "偏好", "记忆", "关联", "备注",
}


def _stale_cards(conn, entities: list, state: dict, limit: int) -> list:
    """矛盾卡片：同 (entity, relation) 多条 active 值 / 有被取代的旧值 / 与当前状态不符。"""
    cards, budget = [], max(limit, 1) * 2
    for entity in entities:
        try:
            rows = conn.execute(
                "SELECT id, relation, value, status, superseded_by, valid_to"
                " FROM semantic WHERE entity=? AND status IN ('active','superseded')"
                " ORDER BY id", (entity,)).fetchall()
        except sqlite3.Error:
            continue
        active = {}
        for row in rows:
            if str(row[3]) == "active":
                active.setdefault(str(row[1] or ""), []).append(row)
        for relation, group in active.items():
            if relation.lower() in _MULTI_VALUED_RELATIONS:
                continue
            values = []
            for row in group:
                value = str(row[2] or "").strip()
                if value and value not in values:
                    values.append(value)
            if len(values) > 1:
                cards.append(_card(
                    "stale", group[0][0],
                    f"「{entity}」的「{relation}」有 {len(values)} 条同时有效的值："
                    + " / ".join(values[:3])))
                if len(cards) >= budget:
                    return cards
        for row in rows:
            if str(row[1] or "").lower() in _MULTI_VALUED_RELATIONS:
                continue  # 多值 relation 的旧值不是「被取代」，是原子化换措辞
            status = str(row[3] or "")
            valid_to = str(row[5] or "")
            if status != "superseded" and not valid_to:
                continue
            old_value = str(row[2] or "").strip()
            if not old_value:
                continue
            try:
                successor = int(row[4] or 0)
            except (TypeError, ValueError):
                successor = 0
            new_value = ""
            if successor:
                try:
                    got = conn.execute("SELECT value FROM semantic WHERE id=?", (successor,)).fetchone()
                except sqlite3.Error:
                    got = None
                if got:
                    new_value = str(got[0] or "").strip()
            if new_value and new_value == old_value:
                continue  # 值没变（换措辞/换来源），不是旧值陷阱
            if new_value:
                text = f"「{entity}」的「{row[1]}」旧值「{old_value}」已被新值「{new_value}」取代"
            else:
                text = f"「{entity}」的「{row[1]}」旧值「{old_value}」已失效（无接替记录）"
            cards.append(_card("stale", row[0], text))
            if len(cards) >= budget:
                return cards
        if entity in state and state.get(entity) is not None:
            current = str(state[entity]).strip()
            active_values = []
            for row in rows:
                if str(row[3]) == "active":
                    value = str(row[2] or "").strip()
                    if value and value not in active_values:
                        active_values.append(value)
            if active_values and current and current not in active_values:
                cards.append(_card(
                    "stale", rows[0][0] if rows else 0,
                    f"「{entity}」记忆里是 {' / '.join(active_values[:2])}，"
                    f"当前状态是「{current}」"))
                if len(cards) >= budget:
                    return cards
    return cards


def _dirty_cards(conn, limit: int) -> list:
    """dirty=1 的事实：依赖的底层变过。没有 dirty 列的老库直接跳过。"""
    if not _has_column(conn, "semantic", "dirty"):
        return []
    try:
        rows = conn.execute(
            "SELECT id, entity, relation, value FROM semantic"
            " WHERE dirty=1 AND status='active' ORDER BY id DESC LIMIT ?",
            (max(limit, 1),)).fetchall()
    except sqlite3.Error:
        return []
    return [_card("dirty", row[0],
                  f"「{row[1]}·{row[2]}」的值「{row[3]}」依赖的底层已变更（dirty），引用前先核实")
            for row in rows]
