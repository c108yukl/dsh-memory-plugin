"""对抗式检索（prosecutor）：注入记忆之前，先替用户找这段记忆的麻烦。

和普通检索互补：检索回答「相关记忆有什么」，prosecutor 回答「这些记忆哪里可能
靠不住」——硬约束（别违反）、历史反例（别重踩）、矛盾事实（别拿旧的当现在）、
脏事实（依赖变过，先核实）。纯读、按风险优先级排序、渲染成 <=400 字的注入块。

    from memagent.prosecutor import conflict_cards, render_cards
    block = render_cards(conflict_cards(store.conn, user_input,
                                        current_state={"本机探针": "python 3.14"}))
    if block:
        prompt += "\n\n" + block

设计取舍见 cards.py 顶部 docstring：卡片优先级是「风险」不是「相关性」，
反例来自 traps 的指纹精确命中（不依赖向量），冲突判断只看同一实体。
"""
from .cards import (CONSTRAINT_RELATIONS, CONSTRAINT_TRUSTS, MAX_CARD_CHARS,
                    MAX_ENTITIES, MAX_RENDER_CHARS, TITLE, TYPE_LABEL, TYPE_ORDER,
                    conflict_cards)
from .render import render_cards

__all__ = ["conflict_cards", "render_cards", "TITLE", "MAX_RENDER_CHARS",
           "TYPE_ORDER", "TYPE_LABEL", "CONSTRAINT_RELATIONS",
           "CONSTRAINT_TRUSTS", "MAX_CARD_CHARS", "MAX_ENTITIES"]
