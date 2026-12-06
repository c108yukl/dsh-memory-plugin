"""模型发现与探活：列出各通道可用的模型 / 用指定模型打一次真实请求。

**为什么单独成模块**：`/models` 是 HTTP 调用，而本仓红线是「任何模块不得绕过
`adapters/llm` 发 HTTP」（`tests/unit/test_architecture.py::test_llm_access_only_via_adapter`
按 urllib 字面量扫全仓，只放行 adapters/llm 内部）。设置页要的「自动获取模型」属于
通道级的基础设施动作，不是记忆机制，所以落在这里最合适。

**为什么不能直接复用 `__init__.py` 的 chat()**：那个入口的模型名来自 settings，
是「当前生效配置的模型」。而设置页要问的是「**这些候选模型里**哪一个真能答」——
必须能指定模型而不改全局配置（改过去再改回来，中途失败就留下半改状态）。
故这里用「客户端 + 可选覆盖」直接构造（`LocalStudioClient(model=...)` /
`CloudClient(model=...)`），与适配层同一个 HTTP 实现，不新开一条网络路径。

本地列表优先走 LM Studio 原生 `/api/v0/models`：只有它给出 `state`（loaded /
not-loaded）、`type`（llm / vlm / embeddings）、`loaded_context_length`——
`/v1/models` 只有一个 id 列表，看不出「谁在跑」也看不出「能不能吃这么长的上下文」。
原生端点不可用时回落 `/v1/models`（按 OpenAI 兼容口径照常给出 id）。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from memagent import settings
from memagent.adapters.llm.cloud_client import CloudClient
from memagent.adapters.llm.local_client import LocalStudioClient, _NO_PROXY_OPENER

# 探活用的固定小请求：只求「模型真的会说话」，所以问题短、温度 0、上限小。
# 不用「你好」这类寒暄——小模型的寒暄模板有时不走完整解码路径，答得出不代表能用。
PROBE_PROMPT = "只回答一个数字：1+1 等于几？"
_PROBE_SYSTEM = "你是精确的助手，只回答被问到的内容，不要解释。"

SCOPES = ("local", "cloud", "maint", "embed")


def _cloud_parts(scope: str) -> tuple[str, str, str, str]:
    """(url, api_key, model, protocol)：三种云端口子各自的取值来源。

    maint 与 embed 的 key 在 settings 里有「跟随主通道」的默认（见 settings 的
    os.environ.get 第二参数），这里读到的就是跟随后的结果，不再重复回落逻辑。
    """
    if scope == "maint":
        return (settings.CLOUD_MAINT_URL, settings.CLOUD_MAINT_API_KEY,
                settings.CLOUD_MAINT_MODEL, settings.CLOUD_MAINT_PROTOCOL)
    if scope == "embed":
        return (settings.CLOUD_EMBED_URL, settings.CLOUD_EMBED_API_KEY,
                settings.CLOUD_EMBED_MODEL, "openai")
    return (settings.CLOUD_URL, settings.CLOUD_API_KEY,
            settings.CLOUD_MODEL, settings.CLOUD_PROTOCOL)


def _get_json(url: str, headers: dict, timeout: int) -> tuple[dict | None, str]:
    """GET 一个 JSON 端点，返回 (数据, 错误说明)。错误不抛，交给调用方变成人话。"""
    req = urllib.request.Request(url, headers=headers)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:200]
        finally:
            e.close()
        # 401/403 是「鉴权没配上」，404 多半是「这个网关没有 /models 端点」——
        # 分开说，否则用户会去改一把本来是对的 key。
        return None, f"HTTP {e.code} {e.reason}{(' · ' + detail) if detail else ''}"
    except Exception as e:                                  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    # **HTTP 200 也可能是错误**：LM Studio 打到不存在的路径时回 200 + {"error":…}
    # （实测踩过：直接把 "/api/v0/models" 拼在带 /v1 的 base 上，于是拿到
    # 「成功但零模型」——最难查的那种假成功）。这里统一把「只有 error、没有 data」
    # 当成失败，调用方才有机会回落或如实报错。
    if isinstance(obj, dict) and obj.get("error") and not isinstance(obj.get("data"), list):
        return None, f"端点返回错误：{str(obj['error'])[:200]}"
    return obj, ""


def _looks_like_model_list(data) -> bool:
    """形状校验：OpenAI 式的模型列表必须是 `{"data": [...]}`。"""
    return isinstance(data, dict) and isinstance(data.get("data"), list)


def list_local_models() -> dict:
    """本机 LM Studio 的模型清单（含加载状态与上下文长度）。"""
    client = LocalStudioClient()
    base = client.url
    headers = client._headers()
    # 原生 REST 端点挂在**根**上（/api/v0/models），不在 OpenAI 兼容的 /v1 之下。
    # 直接拼会打到 /v1/api/v0/models —— 而 LM Studio 对未知路径回的是
    # **HTTP 200 + {"error": …}**，不校验形状就会得到「成功但零模型」的假成功。
    root = base[: -len("/v1")] if base.endswith("/v1") else base
    data, err = _get_json(f"{root}/api/v0/models", headers, settings.LM_STUDIO_TIMEOUT)
    source = "api/v0/models"
    if not _looks_like_model_list(data):
        # 老版本 LM Studio 没有原生端点 → 回落 OpenAI 兼容的 /models
        data, err = _get_json(f"{base}/models", headers, settings.LM_STUDIO_TIMEOUT)
        source = "v1/models"
    if not _looks_like_model_list(data):
        return {"ok": False, "scope": "local", "endpoint": base, "models": [],
                "error": _local_hint(err, bool(client.api_key))}
    models = []
    for item in data.get("data") or []:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        models.append({
            "id": item.get("id", ""),
            "state": item.get("state", ""),            # loaded / not-loaded（原生端点才有）
            "type": item.get("type", ""),              # llm / vlm / embeddings
            "arch": item.get("arch", ""),
            "quantization": item.get("quantization", ""),
            "max_context_length": item.get("max_context_length") or 0,
            "loaded_context_length": item.get("loaded_context_length") or 0,
        })
    return {"ok": True, "scope": "local", "endpoint": base, "source": source,
            "models": models, "error": ""}


def _local_hint(err: str, has_key: bool) -> str:
    """把本地探测的失败翻成人话。

    401 且**本进程没配本地 Key** 是最常见的一种：LM Studio 开了「Require API Key」，
    而本机 .env 把 key 写在云端那一组（因为有人拿云端槽指向了本机端点），本地槽是空的
    ——实测踩过，报错只有一句 "HTTP 401"，看不出该去哪儿配。这里直接点名。
    """
    if not err:
        return "LM Studio 无响应（未启动？）"
    if "401" in err and not has_key:
        return err + "（本机 LM Studio 开启了 Require API Key，请在设置页「本地 Key」填入）"
    return err


def list_cloud_models(scope: str = "cloud") -> dict:
    """某个云端通道的模型清单（OpenAI 兼容 GET /models）。

    Anthropic 协议没有 OpenAI 式的 /models 列表端点，直接如实说明，不去猜一个
    列表出来——设置页宁可显示「该协议不支持列举」，也不该给一份可能不存在的模型名。
    """
    url, api_key, _, protocol = _cloud_parts(scope)
    if protocol == "anthropic":
        return {"ok": False, "scope": scope, "endpoint": url, "models": [],
                "error": "anthropic 协议不提供 /models 列表，请手填模型名"}
    if not api_key:
        return {"ok": False, "scope": scope, "endpoint": url, "models": [],
                "error": "该通道未配置 API Key"}
    data, err = _get_json(f"{url.rstrip('/')}/models",
                          {"Authorization": f"Bearer {api_key}"}, settings.CLOUD_TIMEOUT)
    if not _looks_like_model_list(data):
        return {"ok": False, "scope": scope, "endpoint": url, "models": [],
                "error": err or "该网关没有返回模型列表（/models 可能不支持）"}
    ids = [m.get("id", "") for m in (data.get("data") or [])
           if isinstance(m, dict) and m.get("id")]
    return {"ok": True, "scope": scope, "endpoint": url, "models": ids, "error": ""}


def list_models(scope: str = "local") -> dict:
    """统一入口：scope ∈ local / cloud / maint / embed（未知值按 local）。"""
    scope = (scope or "local").strip().lower()
    if scope not in SCOPES:
        scope = "local"
    return list_local_models() if scope == "local" else list_cloud_models(scope)


def test_model(model: str, scope: str = "local") -> dict:
    """用指定模型打一次真实请求，返回耗时与首答（设置页「实测」按钮）。

    这条路径**不改任何全局配置**：模型名以构造参数给到客户端，测完不影响正在跑的
    通道。失败如实回 `error`——包括「模型不存在」这种最常见的错（LM Studio 对
    未加载/未下载的模型名返回 404，正文里带 model_not_found）。
    """
    name = (model or "").strip()
    if not name:
        return {"ok": False, "scope": scope, "model": name, "error": "模型名为空"}
    scope = (scope or "local").strip().lower()
    if scope not in SCOPES:
        scope = "local"
    if scope == "local":
        client = LocalStudioClient(model=name)
    else:
        url, api_key, _, protocol = _cloud_parts(scope)
        if not api_key:
            return {"ok": False, "scope": scope, "model": name,
                    "error": "该通道未配置 API Key"}
        client = CloudClient(url=url, api_key=api_key, model=name, kind="chat",
                             protocol=protocol)
    started = time.monotonic()
    try:
        reply = client.chat(PROBE_PROMPT, system=_PROBE_SYSTEM, temperature=0.0)
    except Exception as e:                                  # noqa: BLE001
        return {"ok": False, "scope": scope, "model": name,
                "error": f"{type(e).__name__}: {e}"}
    latency = round((time.monotonic() - started) * 1000)
    if reply is None:
        return {"ok": False, "scope": scope, "model": name, "latency_ms": latency,
                "error": "请求失败（模型未加载 / 端点在忙 / 无法连接）"}
    return {"ok": True, "scope": scope, "model": name, "latency_ms": latency,
            "reply": reply.strip()[:200], "error": ""}
