"""SystemOne 结构化决策客户端（阿里云百炼 decision-model-preview）。

与聊天客户端分开的原因：它不是 chat/completions 模型。实测挂在 OpenAI 兼容的
`/chat/completions` 或 Anthropic 的 `/messages` 上都返回
`url error, please check url`（百炼里这个错误码表示**路径不对**），唯一入口是
`POST <base>/systemone`。

协议（2026-10-22 实测补齐，官方文档未写全）：
    {"model": "...", "state": <任意 JSON>, "questions": {<id>: {
        "type": "choice|score|noul", "instructions": "...", "criteria": ...
    }}}
    choice -> criteria 是 dict{选项: 标准}，返回 choice/confidence/probabilities
    score  -> criteria 是 list[str] 有序档位，返回 score(0 基索引期望)/legend/...
    noul   -> criteria 是 dict，key 只能是 true/false，返回 noul 概率（无 confidence）

两个**必须按实测语义消费**的点：
1. confidence 不是最大概率（实测 pass=0.91 时 confidence=0.81），阈值必须按
   confidence 判，不能拿 probabilities 当把握度；
2. score 是 0 基索引的期望值（5 档返回 3.61 表示 4.61 分），要还原成 1 基档位
   需自行 +1。

另外：单个 state 里塞多条样本会互相污染（40 条审核集：单条 100%，16 条/批
55%）。本客户端强制一次只判一个 state，不做批量 API——这是安全约束，不是缺陷。
"""
from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from memagent import settings, token_usage

log = logging.getLogger("memagent.adapters.llm.decision")

LAST_ERROR: str = ""


def _note_error(why: str) -> None:
    global LAST_ERROR
    LAST_ERROR = why


def _note_ok() -> None:
    global LAST_ERROR
    LAST_ERROR = ""


def last_error() -> str:
    return LAST_ERROR


def _scrub(text: object, secret: str) -> str:
    """错误信息压平换行并抹掉密钥（网关错误体可能回显 Authorization）。"""
    out = " ".join(str(text).split())
    return out.replace(secret, "***") if secret else out


@dataclass
class DecisionAnswer:
    """一次 systemone 判定的规范化结果。

    value 按题型取：choice -> 选项名；score -> 0 基索引期望值；noul -> 0~1 概率。
    legend 是 score 的档位原文（与索引一一对应），confidence 对 noul 为 None。
    """
    kind: str
    value: str | float
    confidence: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    legend: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    input_tokens: int = 0


class DecisionClient:
    """最小 systemone 客户端：单题、单 state、无重试（失败由调用方降级）。"""

    def __init__(self, url: str = "", api_key: str = "", model: str = "",
                 timeout: int = 0):
        self.url = (url or settings.DECISION_URL).rstrip("/")
        self.api_key = api_key or settings.DECISION_API_KEY
        self.model = model or settings.DECISION_MODEL
        self.timeout = timeout or settings.DECISION_TIMEOUT
        # 与 cloud_client 同款：无视 HTTPS_PROXY，避免本机代理把 POST 掐断。
        # 这里不强制 IPv4：百炼是国内直连端点，没有 Cloudflare 的 v6 优先问题。
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.url)

    def available(self) -> bool:
        """只做配置检查，不发网络探测（门控路径不应为探测额外付一次往返）。"""
        return self.configured

    def ask(self, state, question_type: str, instructions: str, criteria,
            question_id: str = "q") -> DecisionAnswer | None:
        """发一次单题判定；任何失败返回 None（调用方降级），绝不抛异常。

        criteria 的形态按题型校验：choice/noul 必须是 dict，score 必须是 list。
        这是文档没写、实测报错才暴露的约束——错形态会被服务端 400 拒绝。
        """
        if not self.configured:
            _note_error("decision 未配置（MEMAGENT_DECISION_API_KEY 为空）")
            return None
        if question_type == "choice" and not isinstance(criteria, dict):
            _note_error("choice 的 criteria 必须是 dict{选项: 标准}")
            return None
        if question_type == "score" and not isinstance(criteria, list):
            _note_error("score 的 criteria 必须是 list[str]（有序档位）")
            return None
        if question_type == "noul":
            if not isinstance(criteria, dict) or set(criteria) != {"true", "false"}:
                _note_error("noul 的 criteria 必须是 dict 且 key 只能是 true/false")
                return None
        if question_type not in ("choice", "score", "noul"):
            _note_error(f"未知题型 {question_type!r}")
            return None

        payload = {
            "model": self.model,
            "state": state,
            "questions": {
                question_id: {
                    "type": question_type,
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        }
        data = self._request(payload)
        if data is None:
            return None
        usage = data.get("usage") or {}
        # SystemOne 也是真实模型调用：计入 Token 面板（门控属于写入/编码路径）。
        # 响应通常只回 input_tokens，output 按 0 记；没有 usage 时按 payload 估算。
        with token_usage.ensure_scope("encoding", "attention.decision"):
            token_usage.record_usage(
                usage, model=self.model, channel="decision",
                prompt_text=json.dumps(payload, ensure_ascii=False))
        answers = data.get("answers") or {}
        answer = answers.get(question_id)
        if not isinstance(answer, dict):
            _note_error(f"systemone 响应缺少 answers[{question_id!r}]：{str(data)[:180]}")
            return None
        common = dict(latency_ms=float(data.get("latency_ms") or 0.0),
                      input_tokens=int(usage.get("input_tokens") or 0))
        if question_type == "choice":
            choice = answer.get("choice")
            if not isinstance(choice, str) or not choice:
                _note_error(f"choice 响应缺少 choice：{str(answer)[:180]}")
                return None
            return DecisionAnswer(
                kind="choice", value=choice,
                confidence=_maybe_float(answer.get("confidence")),
                probabilities=_float_map(answer.get("probabilities")), **common)
        if question_type == "score":
            score = _maybe_float(answer.get("score"))
            if score is None:
                _note_error(f"score 响应缺少 score：{str(answer)[:180]}")
                return None
            return DecisionAnswer(
                kind="score", value=score,
                confidence=_maybe_float(answer.get("confidence")),
                probabilities=_float_map(answer.get("probabilities")),
                legend=_legend(answer.get("legend")), **common)
        noul = _maybe_float(answer.get("noul"))
        if noul is None:
            _note_error(f"noul 响应缺少 noul：{str(answer)[:180]}")
            return None
        return DecisionAnswer(
            kind="noul", value=noul,
            probabilities=_float_map(answer.get("probabilities")), **common)

    def _request(self, payload: dict) -> dict | None:
        url = self.url + "/systemone"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        t0 = time.monotonic()
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            _note_ok()
            return obj
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:240]
            finally:
                e.close()
            _note_error(_scrub(f"{url} HTTP {e.code} {e.reason}"
                               + (f" · {detail}" if detail else ""), self.api_key))
            return None
        except Exception as e:                                  # noqa: BLE001
            _note_error(_scrub(f"{url} {type(e).__name__}: {e}", self.api_key))
            return None
        finally:
            log.debug("systemone model=%s %.0fms", self.model,
                      (time.monotonic() - t0) * 1000)


def _maybe_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _float_map(value) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, float] = {}
    for key, val in value.items():
        parsed = _maybe_float(val)
        if parsed is not None:
            out[str(key)] = parsed
    return out


def _legend(value) -> list[str]:
    """score 的 legend 实测返回 {"0": "...", "1": "..."}（不是文档暗示的数组）。

    按数字键排序后取原文，保证 legend[i] 与概率索引 i 对齐；也接受真正的 list。
    """
    if isinstance(value, dict):
        def _key(item):
            try:
                return int(item[0])
            except (TypeError, ValueError):
                return 10 ** 9
        return [str(v) for _, v in sorted(value.items(), key=_key)]
    if isinstance(value, list):
        return [str(x) for x in value]
    return []