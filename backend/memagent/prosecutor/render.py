"""卡片渲染：把对抗卡片压成一段可注入的文本块（<=400 字）。

取舍：宁可少给一条，也不许超长。注入预算的每一格都挤掉用户真正说的话，所以
逐行填充、放不下就截断并停止（而不是先拼完再切——切在 block 中间会留下半句话）。
len(render_cards(...)) <= MAX_RENDER_CHARS 是恒成立的硬约束，测试锁死。
"""
from __future__ import annotations

from .cards import MAX_RENDER_CHARS, TITLE, TYPE_LABEL


def render_cards(cards) -> str:
    """把 conflict_cards 的结果渲染成注入块；空输入返回空串（不注入空标题）。"""
    if not cards:
        return ""
    lines = []
    for card in cards:
        if not isinstance(card, dict):
            continue
        text = str(card.get("text") or "").strip()
        if not text:
            continue
        card_type = str(card.get("type") or "")
        label = TYPE_LABEL.get(card_type, card_type or "提示")
        lines.append(f"- [{label}] {text}")
    if not lines:
        return ""
    out = TITLE
    for line in lines:
        candidate = out + "\n" + line
        if len(candidate) <= MAX_RENDER_CHARS:
            out = candidate
            continue
        room = MAX_RENDER_CHARS - len(out) - 1     # 1 = 换行
        if room >= 10:
            out = out + "\n" + line[:room - 1] + "…"
        break
    return out
