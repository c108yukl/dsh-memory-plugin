"""本地 LM Studio 客户端（OpenAI 兼容端点）。

无模型时由适配层选择器自动降级到云端或本地哈希嵌入。
E8：本地请求一律绕过环境代理（ProxyHandler({})）——本机 clash 的 HTTPS_PROXY
会把 localhost 请求劫去代理层空转，LM Studio 没开时「瞬时拒绝连接」被拖成
数秒超时（实测 4s+），绿色通道的本地快车道探测每进程都要付一次这个代价。
"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from memagent import settings, token_usage
from memagent.adapters.llm import embedding_trace
from memagent.adapters.llm.base import LLMClient
# 同包内部复用云端适配的 SSE 解析助手：LM Studio 的流式响应与 OpenAI 兼容网关同格式
from memagent.adapters.llm.cloud_client import _iter_sse, _openai_answer_delta
from memagent.core.vectors import hash_embed

# 类级共享 opener：无代理、直连 localhost
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# 探测预检（socket 层）超时：只判断「端口上有没有东西在听」。LM Studio 在听时
# accept 是毫秒级的，0.3s 绰绰有余。不能放长：本机实测「端口没开」不是拒绝连接
# 而是静默丢包（Windows 防火墙行为），一次 connect 尝试要烧 ~2s，而 localhost
# 会 ::1 与 127.0.0.1 各试一轮 = 4s/次——这正是 E8 修掉代理后残留的探测开销。
# 误判代价可控：LM Studio 真在听却 0.3s 内没 accept 的场景不存在（除非进程假死，
# 那种状态降级到云端反而更对）；预检通过后仍走完整 HTTP /models 探测兜底。
_PROBE_CONNECT_TIMEOUT = 0.3


# 最近一次本地请求失败的原因（与 cloud_client.LAST_ERROR 同一动机：把吞掉的
# HTTP 错误留一句人话下来，否则上层只会说「没有可用模型」）。
LAST_ERROR: str = ""


def _note_error(why: str) -> None:
    global LAST_ERROR
    LAST_ERROR = why


def _note_ok() -> None:
    global LAST_ERROR
    LAST_ERROR = ""


def last_error() -> str:
    return LAST_ERROR


def _record(data, *, model: str, prompt: str, system: str,
            completion: str = "") -> None:
    """本地通道也记账：LM Studio 多数不回 usage，token_usage 会按字符估算。"""
    usage = data.get("usage") if isinstance(data, dict) else None
    token_usage.record_usage(
        usage, model=model, channel="local",
        prompt_text=(system or "") + "\n" + (prompt or ""),
        completion_text=completion or "",
    )


class LocalStudioClient(LLMClient):
    def __init__(self, model: str = "", url: str = "", api_key: str = ""):
        """三个参数都是**可选覆盖**：留空即跟随 settings（默认构造 = 旧行为逐字一致）。

        之所以加覆盖（2026-09-16，模型自动获取轮）：设置页要能「用某个具体模型打一次
        真实请求」来验活——那必须能在不改全局 settings 的前提下指定模型，否则测一个
        模型就得先把配置改过去（测完还得改回来，中途失败就留下半改状态）。
        api_key 的回落写成 `api_key or settings...`，与 CloudClient 同一口径。
        """
        self.model = model or settings.LLM_MODEL
        self.url = (url or settings.LM_STUDIO_URL).rstrip("/")
        self.api_key = api_key or settings.LM_STUDIO_API_KEY

    def _headers(self) -> dict:
        """请求头：基础 JSON；配了 key 才追加 Authorization: Bearer。

        LM Studio 开启「Require API Key」后，无 auth 的请求一律 401——修前
        本地通道整体不可用（_post / chat_stream / available 全被拒）。key 为空
        时不带该键，未启用鉴权的端点行为与旧版逐字节一致。
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post(self, path: str, payload: dict) -> dict | None:
        url = self.url + path
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
        )
        try:
            with _NO_PROXY_OPENER.open(req, timeout=settings.LM_STUDIO_TIMEOUT) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            _note_ok()
            return obj
        except urllib.error.HTTPError as e:
            e.close()
            _note_error(f"{url} HTTP {e.code} {e.reason}")
            return None
        except Exception as e:                              # noqa: BLE001
            _note_error(f"{url} {type(e).__name__}: {e}")
            return None

    def available(self) -> bool:
        # 毫秒级端口预检先行：LM Studio 没开时不发完整 HTTP 探测——后者在本机
        # 实测 ~4s/次（丢包式「不可达」+ localhost 双栈各试一轮），而探测每进程
        # 要在 chat/maint/embed/local 四个独立槽各付一次，冷启动十几秒全是这笔。
        # 预检只连 127.0.0.1（跳过 localhost 的 ::1 第一轮）：LM Studio 默认绑
        # 127.0.0.1，且在听时 accept 毫秒级、不在听时预算到点即弃。预检通过后
        # 仍走 HTTP /models 探测（真实验证服务能答）。
        parts = urlsplit(self.url)
        host = parts.hostname or "localhost"
        port = parts.port or (443 if parts.scheme == "https" else 80)
        probe_host = "127.0.0.1" if host in ("localhost",) else host
        try:
            with socket.create_connection((probe_host, port),
                                          timeout=_PROBE_CONNECT_TIMEOUT):
                pass
        except OSError:
            return False
        return self._post("/models", {"model": ""}) is not None

    def chat(self, prompt: str, system: str = "你是严谨的记忆整理助手。",
             temperature: float = 0.2) -> str | None:
        data = self._post("/chat/completions", {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
        })
        if not data or not data.get("choices"):
            if data:
                _record(data, model=self.model, prompt=prompt, system=system)
            return None
        content = data["choices"][0]["message"].get("content")
        if isinstance(content, str) and content.strip():
            _record(data, model=self.model, prompt=prompt, system=system,
                    completion=content.strip())
            return content.strip()
        _record(data, model=self.model, prompt=prompt, system=system)
        usage = data.get("usage") or {}
        _note_error(
            f"{self.model} 返回 HTTP 200 但 content 为空"
            f"（finish={data['choices'][0].get('finish_reason')}，"
            f"completion_tokens={(usage.get('completion_tokens_details') or {}).get('reasoning_tokens', 0)}"
            f"/{usage.get('completion_tokens', '?')} 花在思考上）：多半是模型的上下文太小"
            f"或输出预算被推理吃光")
        return None

    def chat_stream(self, prompt: str, system: str = "你是严谨的记忆整理助手。",
                    temperature: float = 0.2, on_delta=None) -> str | None:
        """LM Studio 流式聊天：OpenAI 兼容 SSE，增量经 on_delta(kind, text) 推送。

        kind："thinking"（模型自发推理增量）/ "answer"（回答增量）；"reset" 由
        适配层发出，客户端层不产生。同包内部复用云端的 SSE 解析助手（_iter_sse +
        _openai_answer_delta）——LM Studio 流式响应与 OpenAI 兼容网关同格式。
        on_delta 异常不捕获（调用方 UI，崩了让它崩）；HTTP/连接失败、中途断流、
        answer 全空 → None，对齐 chat() 语义。
        """
        req = urllib.request.Request(
            self.url + "/chat/completions",
            data=json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "stream": True,
            }).encode("utf-8"),
            headers=self._headers(),
        )
        try:
            resp = _NO_PROXY_OPENER.open(req, timeout=settings.LM_STUDIO_TIMEOUT)
        except urllib.error.HTTPError as e:
            e.close()
            return None
        except Exception:
            return None
        answer: list[str] = []
        usage: dict = {}
        with resp:
            events = _iter_sse(resp, "openai")
            while True:
                try:
                    event = next(events)
                except StopIteration:
                    break
                except Exception:
                    return None  # 流中途断开：对齐 chat() 的失败语义
                if isinstance(event.get("usage"), dict):
                    usage.update(event["usage"])
                _openai_answer_delta(event, answer, on_delta)
        text = "".join(answer).strip()
        token_usage.record_usage(
            usage, model=self.model, channel="local",
            prompt_text=(system or "") + "\n" + (prompt or ""),
            completion_text=text)
        return text if text else None

    def embed(self, text: str) -> list[float]:
        data = self._post("/embeddings", {"model": self.model, "input": [text]})
        if data:
            usage = data.get("usage") if isinstance(data, dict) else None
            token_usage.record_usage(
                usage, model=self.model, channel="local", prompt_text=text or "")
        vector = embedding_trace.response_vector(data)
        if vector is not None:
            embedding_trace.record("local", dimensions=len(vector))
            return vector
        embedding_trace.record("hash", reason="local_embedding_failed")
        return hash_embed(text, settings.EMBED_FALLBACK_DIM)
