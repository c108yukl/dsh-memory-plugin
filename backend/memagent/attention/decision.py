"""门控的 SystemOne 决策通道（可选，MEMAGENT_DECISION_ENABLED=1 时启用）。

它在这里只做一件事：**高置信垃圾预筛**。用 noul（二值概率）问「这条输入是否
包含值得跨会话长期保留的信息」，只有概率落在极低尾部（默认 ≤ 0.10）才判
drop；其余一律返回 -1，交回主聊天模型/规则。它从不反向决定「该长期记住」，
因此不会把闲聊提拔进长期记忆，也不会因为一次外部判定挡掉明确偏好。

为什么不用 choice 判 store/working/drop（16 条记忆门控标注集实测，2026-10-22）：
  - 明确偏好「以后回答请保持简洁、分点」被判 working 0.75；
  - 「帮我看看这段代码」被判 store 0.75（假阳性）；
  - 「部署前先跑一遍单元测试」只给 store 0.86，而 noul 只有 0.45。
  choice 的中间档在这类任务上区分力不足，拿它做晋升/拦截都会误伤。
noul 的低尾则很干净：闲聊/进度 0.00~0.03，偏好/事实/经验 0.14~0.92。

为什么按概率而不是 confidence：noul 响应没有 confidence 字段；choice 的
confidence 也不等于最大概率（审核集实测 p=0.91 时 conf=0.81）。阈值只切
极低尾部，不能当成「校准过的把握度」用。

为什么一条一请求：实测把多条样本塞进同一个 state 会互相污染（40 条审核集：
单条 100%，16 条/批 55%），所以这里永远只发当前这一条。
"""
from __future__ import annotations

import logging

from memagent import settings
from memagent.adapters import llm
from memagent.attention.scorers import (
    EXPLICIT_WORDS,
    PREFERENCE_WORDS,
    score_by_rules,
)
from memagent.core.domain import Event, EXPLICIT_TYPES, GREEN_TYPES

log = logging.getLogger("memagent.attention.decision")

_CRITERIA = {
    "true": (
        "包含值得跨会话长期保留的信息：用户的身份/背景/职业/人生阶段；稳定的"
        "偏好、习惯、表达或工作方式；用户明确要求记住的指令或约束；重要且可"
        "复用的事实、结论、决策；安全/隐私/合规要求；可复用的经验教训、排障"
        "方法、环境配置；会长期影响后续协作的项目约定。"
    ),
    "false": (
        "没有跨会话保留价值：寒暄、问候、致谢、表情、语气词、单纯的情绪宣泄、"
        "空泛评价、重复内容；仅当前会话有用的任务进度、临时中间结果、一次性"
        "上下文。注意：负面情绪或差评本身不是 false 的理由——其中若包含具体"
        "事实、偏好或可复用信息，仍判 true。"
    ),
}

_INSTRUCTIONS = (
    "只判断当前这一条输入是否包含值得跨会话长期保留的信息。按 criteria 给"
    " true/false 概率；不要因为语气负面、句子短或口语化就判 false，只看信息"
    "本身是否有长期复用价值。"
)

# 供 CLI 诊断复用（判据是这份模块的一部分，不复制到 main.py 里去）
GATE_CRITERIA = _CRITERIA
GATE_INSTRUCTIONS = _INSTRUCTIONS

# drop 时给的重要性：0.05 决策分 + 0.3 规则分，最高也低于 WORKING_THRESHOLD，
# 保证「长期不写、工作记忆仍留」（pipeline 在门控前已写入 working）。
_DROP_SCORE = 0.05


_CONSTRAINT_WORDS = ("约定", "必须", "只能", "务必", "禁止", "不允许",
                     "规则", "规范", "要求", "不要", "别再")


def _explicitly_marked(content: str) -> bool:
    """显式措辞/约束直接跳过决策：这类文本不该由外部模型一票否决。

    "以后回答请保持简洁" 在 noul 上只有 0.14（接近低尾），单靠阈值迟早会
    被误杀；项目约定「只能标准库 / 数据存 todos.json」更被实测判成 0.04。
    这里按规则词表提前短路，与 attention_gate 的显式类型保底同向。
    """
    text = content.lower()
    return (any(w in text for w in EXPLICIT_WORDS)
            or any(w in text for w in PREFERENCE_WORDS)
            or any(w in text for w in _CONSTRAINT_WORDS))


def explain_event(event: Event) -> dict | None:
    """发一次 noul 判定并给出 drop 时的融合分（CLI 诊断用，不做阈值降级）。"""
    if not settings.DECISION_ENABLED:
        return None
    state = {"content": event.content, "type": event.type,
             "source": event.source, "task_context": event.task_context}
    answer = llm.decide("noul", state, _INSTRUCTIONS, _CRITERIA, question_id="gate")
    if answer is None:
        return None
    probability = max(0.0, min(1.0, float(answer.value)))
    importance = round(_DROP_SCORE * 0.7 + score_by_rules(event) * 0.3, 4)
    return {
        "type": "noul",
        "noul": probability,
        "importance": importance,
        "latency_ms": answer.latency_ms,
        # 长文本即便 noul 很低也不自动采信（见 DECISION_MAX_DROP_CHARS）
        "auto_drop_guard": len(event.content) <= settings.DECISION_MAX_DROP_CHARS,
    }


def decide_event(event: Event) -> dict | None:
    """只在高置信 drop 时返回结果；其余（含所有「值得记」信号）返回 None。

    返回 {"type","noul","importance","latency_ms"}。importance 恒低于
    WORKING_THRESHOLD，调用方按「长期记忆不写、working 保留」处理。
    """
    if not settings.DECISION_ENABLED:
        return None
    if event.type in EXPLICIT_TYPES or event.type in GREEN_TYPES:
        return None
    if _explicitly_marked(event.content):
        return None
    if len(event.content) > settings.DECISION_MAX_DROP_CHARS:
        # 长文本信息密度高，noul 低尾不可靠（实测 100 字项目约定被判 0.04）；
        # 交回主模型，宁可多一次调用也不误杀。
        log.info("decision gate skip long text chars=%d > %d -> fallback",
                 len(event.content), settings.DECISION_MAX_DROP_CHARS)
        return None
    decided = explain_event(event)
    if decided is None:
        log.info("decision gate unavailable -> fallback last_error=%s",
                 llm.decision_last_error()[:160])
        return None
    probability = decided["noul"]
    if probability > settings.DECISION_DROP_THRESHOLD:
        log.info("decision gate noul=%.3f > %.3f -> fallback to main model",
                 probability, settings.DECISION_DROP_THRESHOLD)
        return None
    log.info("decision gate drop noul=%.3f importance=%.2f latency=%.0fms",
             probability, decided["importance"], decided["latency_ms"])
    return decided


def score_by_decision(event: Event) -> float:
    """给 attention_gate 用：返回 drop 的 importance；不适用时返回 -1。

    规则分已经达到 WRITE_THRESHOLD、或文本含显式措辞时不走决策模型——
    规则有充分把握时，多一次外部判定只会增加延迟与误杀风险。
    """
    if score_by_rules(event) >= settings.WRITE_THRESHOLD:
        return -1.0
    if _explicitly_marked(event.content):
        return -1.0
    decided = decide_event(event)
    if decided is None:
        return -1.0
    return float(decided["importance"])