
"""注入后的「反对派」附加块：历史反例、旧值冲突、脏结论、不可信来源。

为什么单独一块而不是塞进主上下文：
- 主上下文（build_context）按字符预算逐条裁剪，加进来的东西会被挤掉或挤掉别人；
- 这一块是**提示性**的，不参与命中去重与复述识别，出错也不该影响 Memories。
- 全部依赖都是可选的：prosecutor / graph / traps 任一缺失就跳过，不阻断注入。
"""
from __future__ import annotations

import logging
import re

from memagent.core.text import bigram

log = logging.getLogger("memagent.agent.advisory")

MAX_CHARS = 420

# bigram 里不承载主题的通用字对：只靠它们重合不算「与 query 相关」。
_STOP_BIGRAMS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "我", "你", "他", "它", "们",
    "这", "那", "有", "没", "不", "要", "会", "能", "就", "都", "也", "还", "把",
    "被", "让", "给", "对", "从", "到", "而", "并", "但", "如", "果", "因", "为",
    "所", "以", "什", "么", "怎", "何", "现", "在", "可", "以", "一", "个", "时",
    "候", "需", "应", "该", "已", "经", "做", "用", "说", "问", "下", "上", "中",
}


def _relevance(query: str, text: str) -> int:
    """词面相关度：英文/数字锚点各 2 分，中文 bigram 交集各 1 分。

    只用于**过滤**提示块（约束/脏结论），不参与检索排序——提示块每轮固定出现，
    与 query 无关时是纯噪声成本（实测每轮 4 条全局约束 + 3 条全局 DIRTY）。
    """
    q = (query or "").lower()
    t = (text or "").lower()
    if not q or not t:
        return 0
    score = 0
    for tok in set(re.findall(r"[a-z][a-z0-9_.\-]{1,}|[0-9]{2,5}", q)):
        if tok in t:
            score += 2
    # 中文只按汉字 bigram 比：英文词拆出来的字符 bigram（g/i、i/t）会让
    # 「git」和「github」这类词互相假匹配，把无关提示块抬过阈值。
    def _cjk(s: str) -> str:
        return "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff")
    qb = {b for b in bigram(_cjk(q)).split() if b.strip() and b not in _STOP_BIGRAMS}
    tb = set(bigram(_cjk(t)).split())
    score += len(qb & tb)
    return score


def build_advisory(store, query: str, hits=None, max_chars: int = MAX_CHARS) -> str:
    lines: list[str] = []

    # 1) 对抗检索：历史反例 / 旧值 / 硬约束——只保留与本轮 query 有词面交集的卡片。
    # 全局硬约束对无关提问只会稀释注意力（实测每轮固定 4 条：芯片许可证/族群点…），
    # 真正相关的约束在提问里必然带关键词，过滤不会漏。
    try:
        from memagent.prosecutor import conflict_cards
        cards = []
        for c in conflict_cards(store.conn, query, limit=6):
            txt = (c.get("text") or "").strip().replace("\n", " ")
            if txt:
                cards.append((_relevance(query, txt), c.get("type", "?"), txt))
        cards.sort(key=lambda x: x[0], reverse=True)
        # 只保留 >=2 分（一个英文锚点，或两个中文 bigram）：实测 1 个 bigram 的
        # 偶然重合（如「处理」与「处理原则」）足够把无关约束带进来。
        for score, typ, txt in [c for c in cards if c[0] >= 2][:3]:
            lines.append("- [%s] %s" % (typ, txt[:110]))
    except Exception as exc:  # noqa: BLE001
        log.debug("prosecutor skipped: %s", exc)

    # 2) 因果依赖图：输入变了、结论可能过期——同样只提示与 query 或本轮命中相关的
    # 脏结论。依赖是宽匹配推断的（任何提到 env:python 的 lesson 都挂），全量提示会
    # 每轮固定带 3 条无关 DIRTY。
    try:
        from memagent.graph import dirty_context
        injected = {getattr(h, "id", 0) for h in (hits or []) if getattr(h, "kind", "") == "semantic"}
        shown = 0
        for line in dirty_context(store.conn, limit=12):
            m = re.search(r"事实 #(\d+)", line)
            if not m:
                continue
            fid = int(m.group(1))
            row = store.conn.execute(
                "SELECT entity, relation, value FROM semantic WHERE id=?", (fid,)).fetchone()
            txt = " ".join(str(x or "") for x in row) if row else line
            # 只提示「与提问相关」或「本轮已注入」的脏事实：依赖是宽匹配推断的
            # （任何提到 env:python 的 lesson 都挂），按命中文本放行会把无关 DIRTY
            # 每轮带进来（实测固定 3 条：python 版本类）。
            if fid in injected or _relevance(query, txt) >= 2:
                lines.append("- " + line[:110])
                shown += 1
            if shown >= 3:
                break
    except Exception as exc:  # noqa: BLE001
        log.debug("graph skipped: %s", exc)

    # 3) 信任源：不可信来源的事实必须显式降级
    ids = [getattr(h, "id", 0) for h in (hits or []) if getattr(h, "kind", "") == "semantic"]
    if ids:
        try:
            marks = ",".join("?" * len(ids))
            rows = store.conn.execute(
                "SELECT id, trust FROM semantic WHERE id IN (%s)" % marks, tuple(ids)).fetchall()
            bad = [(r[0], r[1]) for r in rows if r[1] in ("untrusted_web", "unknown")]
            if bad:
                lines.append("- [未验证] 本次注入含 %d 条来源不可信的记忆（id=%s），不得当作硬约束"
                             % (len(bad), ",".join(str(i) for i, _ in bad[:5])))
        except Exception as exc:  # noqa: BLE001
            log.debug("trust check skipped: %s", exc)

    if not lines:
        return ""
    parts = ["【冲突与反例提示】"]
    used = len(parts[0])
    for line in lines:
        if used + 1 + len(line) <= max_chars:
            parts.append(line)
            used += 1 + len(line)
    return "\n".join(parts) if len(parts) > 1 else ""
