"""排序与上下文构建：分数融合、新近度加成、检索结果注入。

E7 provenance 溯源：build_context 传入 store 时为每条命中读侧计算证据次数 /
距上次验证天数 / 过时标注并注入 meta（不写库）——「我为什么相信这条记忆」
随结果一起暴露给上层；uncertain 命中（低置信表面化）渲染为 [低置信] 前缀。
召回端质量（task-11）：溯源的时间口径改为 semantic 的 last_verified_at（最后一次
独立观测确认时间），valid_from（生效时间）不再冒充验证时间；last_verified_at 为空的
存量行如实渲染「验证时间未知」（未知 ≠ 久未验证，不标 stale）。episodic 仍按
created_at。build_context 的字符预算不再「整条跳过」与最高分命中：第一名若截断后
能单独放进预算就优先放入（正文头尾截断，来源/条件/遮蔽提示保留）；同时把
候选 / 实际注入 / 被预算跳过及原因写进 hit.meta 与可选 diagnostics 出参——
injected 只表示「写进了注入文本」，召回端无法观测模型是否采纳。
P2-1 图式归纳：relation="rule" 的命中由 inject_provenance 注入只读 rule meta，
build_context 渲染为 [规律] 前缀 + (规律·基于N起经历) 证据后缀（检索零改动）。
P2-2 条件上下文：semantic 事实带 validity_context（认识论限定，如「未配异地
备份时雨云不可靠，配了 S3 备份则可用」）时注入只读 meta.vc，build_context 在
既有 provenance 后缀后追加 ｜{条件串}（钳长防吃预算）；无该字段的事实渲染
逐字符不变。注入过滤（按条件裁剪命中）暂缓——既有决策，本任务只做存储与展示。
"""
from __future__ import annotations

import json
import math

from memagent import settings
from memagent.core.clock import iso_to_ts, now_ts
from memagent.core.domain import RetrievalHit
from memagent.core.text import bigram

# build_context 行尾条件串的钳长（P2-2）：条件限定是背景信息不是主内容，
# 超长截断加省略号——防止长 vc 吃掉注入预算挤掉真正相关的记忆
_VC_MAX_CHARS = 60

# 首条命中截断注入时正文至少保留的字符数。低于这个量，截断结果只剩
# 「- (semantic:0.95) 很…」这种残句——与整条跳过一样无法用，宁可让位给后续命中。
_MIN_BODY_CHARS = 24
# 头尾保留式截断的头部占比（与前端 lib/recall-text.js 的 ellipsize 同一取舍：
# 结论/问题常在句尾，尾部多留一点）
_HEAD_RATIO = 0.62


def content_bigram_overlap(query: str, text: str) -> int:
    """共享的内容二元组数量，排除停用词、纯数字和纯标点。"""
    terms = {
        token for token in bigram(query).split()
        if len(token) == 2
        and token not in settings.INJECT_STOP_BIGRAMS
        and not token.isdigit()
        and any(char.isalnum() for char in token)
    }
    return len(terms.intersection(bigram(text).split())) if terms else 0


def format_validity_context(vc: str) -> str:
    """把 validity_context JSON 渲染成人读的条件短串（读侧展示共用：meta.vc、CLI）。

    解析失败 / 非法结构 / 空串一律返回 ""（按无条件限定处理，渲染侧零输出）；
    键顺序固定 生效条件 → 环境 → 失效，段间用「；」。CLI 的 history/inspect
    展示全量串，build_context 侧另有钳长（_VC_MAX_CHARS）。
    """
    if not vc:
        return ""
    try:
        obj = json.loads(vc)
    except (ValueError, TypeError):
        return ""
    if not isinstance(obj, dict):
        return ""
    parts = []
    pre = obj.get("preconditions")
    if isinstance(pre, list) and pre:
        parts.append("生效条件: " + "、".join(str(x) for x in pre))
    env = obj.get("environment")
    if isinstance(env, list) and env:
        parts.append("环境: " + "、".join(str(x) for x in env))
    exp = obj.get("expires_if")
    if isinstance(exp, str) and exp.strip():
        parts.append("失效: " + exp.strip())
    return "；".join(parts)


def recency_boost(created_ts: float, half_life_days: float = 30.0) -> float:
    if not created_ts:
        return 0.0
    days = (now_ts() - created_ts) / 86400.0
    return math.exp(-math.log(2) * max(0.0, days) / half_life_days)


def inject_provenance(h: RetrievalHit, store=None) -> None:
    """Attach the source evidence and verification age for a single hit."""
    _annotate_provenance([h], store)


def _annotate_provenance(hits: list[RetrievalHit], store) -> None:
    for hit in hits:
        if hit.kind == "working":
            hit.meta["ephemeral"] = True
    if store is None:
        return
    fact_ids = {h.id for h in hits if h.kind == "semantic"}
    episode_ids = {h.id for h in hits if h.kind == "episodic"}
    facts, episodes = {}, {}
    if fact_ids:
        repo = store.semantic
        batch = getattr(repo, "recall_provenance", None)
        facts = batch(fact_ids) if batch else {mid: repo.get(mid) for mid in fact_ids}
    if episode_ids:
        repo = store.episodic
        batch = getattr(repo, "recall_provenance", None)
        episodes = (batch(episode_ids) if batch else
                    {mid: episode.created_at for mid in episode_ids if (episode := repo.get(mid))})
    at = now_ts()
    for hit in hits:
        if hit.kind == "semantic":
            for key in ("evidence", "rule", "rule_value", "rule_episodes", "vc"):
                hit.meta.pop(key, None)
        elif hit.kind != "episodic":
            continue
        for key in ("days_since_valid", "verified_unknown", "stale"):
            hit.meta.pop(key, None)
        if hit.kind == "semantic":
            fact = facts.get(hit.id)
            if not fact:
                continue
            hit.meta["evidence"] = fact.evidence_count
            if fact.relation == "rule":
                hit.meta.update(rule=True, rule_value=fact.value,
                                rule_episodes=len(fact.source_event_ids))
            vc = format_validity_context(fact.validity_context)
            if vc:
                hit.meta["vc"] = vc
            anchor = iso_to_ts(fact.last_verified_at or "")
            if anchor <= 0:
                hit.meta["verified_unknown"] = True
                continue
        else:
            if hit.id not in episodes:
                continue
            anchor = iso_to_ts(episodes[hit.id])
        days = max(0.0, (at - anchor) / 86400.0)
        hit.meta["days_since_valid"] = int(days)
        if days > settings.PROVENANCE_STALE_DAYS:
            hit.meta["stale"] = True


def provenance_suffix(h: RetrievalHit) -> str:
    """命中行的溯源后缀（meta 里没有 provenance 键时返回空，保持旧行为）。

    CLI 的 build_context 与 TUI 的检索页共用本函数——展示格式由各自排版，
    数据来源（inject_provenance 注入的 meta）必须同源。
    E8：procedural 技能命中的溯源是使用统计（成功率/用过几次），由 retriever
    的 _match_skills 直接注入 meta，此处只负责渲染。
    """
    if h.meta.get("ephemeral"):
        return "(会话级)"
    if h.meta.get("skill"):
        return (f"(技能·成功率{h.meta.get('success_rate', 0.0):.0%}"
                f"·用过{h.meta.get('usage', 0)}次)")
    if h.meta.get("verified_unknown"):
        # 验证时间未知（存量行未回填）：如实说未知，绝不渲染「验证于」——
        # valid_from 是生效时间不是验证时间，拿它冒充会把「旧」误读成「刚确认过」。
        # 也不加 [久未验证]：未知 ≠ 已过期，无法证伪就不下过时结论。
        if "evidence" in h.meta:
            return f"(证据×{h.meta['evidence']} / 验证时间未知)"
        return "(验证时间未知)"
    if "days_since_valid" not in h.meta:
        return ""
    stale = "[久未验证]" if h.meta.get("stale") else ""
    if "evidence" in h.meta:
        return (f"(证据×{h.meta['evidence']} / "
                f"验证于{h.meta['days_since_valid']}天前){stale}")
    return f"(发生于{h.meta['days_since_valid']}天前){stale}"


_provenance_suffix = provenance_suffix  # 旧私有名兼容别名


def _ellipsize_body(text: str, max_chars: int) -> str:
    """头尾保留式截断（结论常在句尾，尾部多留一点）：`abc…xyz`，总长不超过 max_chars。

    与前端 lib/recall-text.js 的 ellipsizeBody 同一取舍——注入行被预算截断时，
    「因为…所以…」的后半句比中间细节更值钱。
    """
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars == 1:
        return "…"
    if max_chars == 2:
        return f"…{text[-1]}"
    head = max(1, int(max_chars * _HEAD_RATIO))
    tail = max(1, max_chars - head - 1)   # -1 给省略号本身
    return f"{text[:head]}…{text[-tail:]}"


def _fit_budget_line(prefix: str, body: str, fixed_tail: str, soft_tail: str,
                     budget: int) -> tuple[str, str] | None:
    """在 budget 内渲染「前缀 + 头尾截断正文 + 尾部」；放不下最小可用行返回 None。

    尾部拆两层：
    - fixed_tail = 溯源后缀（证据/验证时间）+ 条件串（｜生效条件…）：**必须保留**，
      没有来源与成立条件的事实比没有更危险；
    - soft_tail = 情景遮蔽提示等附加说明：放不下时先丢它，把预算让给正文。
    正文至少保留 _MIN_BODY_CHARS 个字，否则返回 None——注入半行残句与整条跳过等价。
    """
    for tail in (fixed_tail + soft_tail, fixed_tail):
        room = budget - len(prefix) - len(tail)
        if room >= _MIN_BODY_CHARS:
            shown = _ellipsize_body(body, room)
            return f"{prefix}{shown}{tail}", shown
    return None


def build_context(hits: list[RetrievalHit], max_chars: int = 800, store=None,
                  collected: list | None = None,
                  diagnostics: dict | None = None) -> str:
    """把检索结果压缩成可注入上下文的片段。

    E7：传 store 时每条命中注入 provenance 并以行尾后缀带出（证据×N /
    验证于X天前[久未验证]）；uncertain 命中加 [低置信] 前缀——低置信与
    过时是两个正交信号：前者是「这次检索可能不相关」，后者是「这条
    记忆本身可能已过期」。首行结构 `- (kind:score) text` 保持稳定。
    P2-1：relation="rule" 的 semantic 命中不用常规三元组渲染（[entity] rule
    value），改用 `[规律]` 前缀 + 规律原文，行尾证据后缀换成
    `(规律·基于N起经历)`（N=len(source_event_ids)）——规律的证据是参与归纳的
    情景全集，与普通事实的 evidence_count 是两回事。判定依据是 inject_provenance
    注入的只读 meta（rule / rule_value / rule_episodes），store 为 None（无溯源）
    或 TUI 自有排版时保持原样。
    P2-2：semantic 命中带 meta.vc（条件上下文短串）时在既有后缀后追加
    ` ｜{vc}`（钳长 _VC_MAX_CHARS，截断加省略号）——无 vc 的行逐字符不变；
    [规律] 行同样追加（规律也可带成立条件）。

    task-11 召回端质量（向后兼容的加法）：
    - 最高分命中不再整条丢：首条命中若整行超预算、但截断正文后能单独放进
      max_chars，就优先注入截断形式（头尾截断，溯源/条件/遮蔽提示按优先级保留）；
      后续命中维持旧行为——整行放不下就跳过，继续找更短的行（E24/E27：超长行
      不该让尾部记忆/技能全部陪葬）。
    - 诊断：每条命中在 meta 写 injected（True = 这一行真的写进了返回的 context；
      它**不等于模型采纳**——召回端无法观测模型后续是否引用/采信，不提供采纳口径）、
      truncated（正文被预算截断）与 skip_reason（"budget" = 剩余预算放不下整行；
      "min_line" = 首条截断后仍低于最小可用行，连半行都没有）。diagnostics 出参
      汇总 candidates / injected / truncated / skipped / skip_reasons / chars / budget；
      不传出参时输出逐字符不变。
    - collected 语义不变：只收真的进了 context 的命中（含截断形式），顺序同 hits。
    """
    parts: list[str] = []
    total = 0
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({
            # injected 口径：写进本次注入文本 = 真的进了提示词，不是「模型采纳」。
            "candidates": len(hits),
            "injected": 0,
            "truncated": 0,
            "skipped": 0,
            "skip_reasons": {},
            "chars": 0,
            "budget": max_chars,
        })

    def _count_skip(h, reason: str) -> None:
        h.meta["injected"] = False
        h.meta.pop("truncated", None)
        h.meta["skip_reason"] = reason
        if diagnostics is not None:
            diagnostics["skipped"] += 1
            reasons = diagnostics["skip_reasons"]
            reasons[reason] = reasons.get(reason, 0) + 1

    def _count_inject(h, truncated: bool, chars: int) -> None:
        h.meta["injected"] = True
        h.meta.pop("skip_reason", None)
        if truncated:
            h.meta["truncated"] = True
            h.meta["injected_chars"] = chars
        else:
            h.meta.pop("truncated", None)
        if collected is not None:
            collected.append(h)
        if diagnostics is not None:
            diagnostics["injected"] += 1
            if truncated:
                diagnostics["truncated"] += 1

    _annotate_provenance(hits, store)
    for index, h in enumerate(hits):
        h.meta.pop("rendered_body", None)
        h.meta.pop("injected_chars", None)
        flag = "[低置信] " if h.meta.get("uncertain") else ""
        body, suffix = h.text, provenance_suffix(h)
        if h.kind == "semantic" and h.meta.get("rule"):
            flag += "[规律] "
            body = h.meta.get("rule_value") or h.text
            suffix = f"(规律·基于{h.meta.get('rule_episodes', 0)}起经历)"
        prefix = f"- {flag}({h.kind}:{h.score:.2f}) "
        # 溯源后缀与条件串是「来源/条件」，截断时必须保留；遮蔽提示是附加说明，
        # 预算实在不够时先丢它（见 _fit_budget_line）。
        fixed_tail = f" {suffix}" if suffix else ""
        # P2-2 条件上下文：追加在 provenance 后缀之后（meta 无 vc 键 = 无条件
        # 限定 = 既有输出逐字符不变，钳长防长条件吃掉注入预算）
        vc = h.meta.get("vc") or ""
        if vc:
            if len(vc) > _VC_MAX_CHARS:
                vc = vc[:_VC_MAX_CHARS - 1] + "…"
            fixed_tail += f" ｜{vc}"
        # P0-3/9.2.1 情景遮蔽：原文仍注入（可回查），但明确告知这段里有些值已被取代。
        # 只加提示、不删正文——删正文等于二次压缩，正文的其余信息仍有价值。
        soft_tail = ""
        shadowed = h.meta.get("shadowed_values") or []
        if shadowed:
            shown = "、".join(str(v) for v in shadowed[:3])
            if len(shadowed) > 3:
                shown += " 等"
            soft_tail = f" [注：本段中关于「{shown}」的记录已被后续更新取代]"
        line = f"{prefix}{body}{fixed_tail}{soft_tail}"
        separator_chars = int(bool(parts))
        if total + separator_chars + len(line) <= max_chars:
            parts.append(line)
            total += separator_chars + len(line)
            _count_inject(h, truncated=False, chars=len(line))
            continue
        # 首条命中：整行放不下时优先保留截断形式——最相关的一条被整条跳过，
        # 是「预算把最该看的答案丢了」；正文可截，来源/条件不能丢。
        if index == 0:
            fitted = _fit_budget_line(prefix, body, fixed_tail, soft_tail, max_chars)
            if fitted is not None:
                line, shown = fitted
                parts.append(line)
                h.meta["rendered_body"] = shown
                total += len(line)
                _count_inject(h, truncated=True, chars=len(line))
                continue
            _count_skip(h, "min_line")
            continue
        # 后续命中：整行放不下就跳过，继续尝试后面更短的行：一条超长行不该让整段
        # 尾部记忆/技能全部陪葬（E24/E27 的 800 字预算空置根因）。
        _count_skip(h, "budget")
    if diagnostics is not None:
        diagnostics["chars"] = total
    return "\n".join(parts)
