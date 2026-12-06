# -*- coding: utf-8 -*-
"""通道连通性诊断测试：全部离线确定性，绝不发真网络。

patch diag.CloudClient / diag.LocalStudioClient 为记录型类桩（可 isinstance 的真类，
非 MagicMock 类本身——参考 test_vendor_protocols.FakeCloud 的做法）；opener 为记录型
假 opener：记录 url/data/headers/timeout，按路由表返回罐头 200 响应或抛 HTTPError。
覆盖：全绿路径、聊天 400 带错误体、嵌入 64 维判 warn、本地不可用 warn、
key 不出现在任何 detail、单项抛异常时 run_diag 转结果项不抛。
"""
from __future__ import annotations

import contextlib
import io
import json
import unittest
import urllib.error
from unittest import mock

from memagent import settings
from memagent.adapters.llm import diag

KEY = "sk-diag-sentinel-9876543210"  # ≥10 字符：掩码 sk-di***3210
MASK = KEY[:5] + "***" + KEY[-4:]

_MODELS_OK = json.dumps({"data": [{"id": "test-model"}]})
_CHAT_OK = json.dumps({"choices": [{"message": {"content": "pong"}}]})
_EMBED_1024 = json.dumps({"data": [{"embedding": [0.1] * 1024}]})
_EMBED_64 = json.dumps({"data": [{"embedding": [0.1] * 64}]})


def _http_error(url: str, status: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, status, "err", None, io.BytesIO(body.encode("utf-8")))


class _Resp:
    """罐头 200 响应（context manager 形状对齐 http.client.HTTPResponse）。"""

    status = 200

    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._body


def _router(calls: list, table: dict):
    """记录型 opener 的响应器：table 按 URL 子串路由，("ok", body) / ("err", code, body)。"""

    def respond(req):
        path = req.full_url.split("//", 1)[-1]
        for key, spec in table.items():
            if key in path:
                if spec[0] == "ok":
                    return _Resp(spec[1])
                raise _http_error(req.full_url, spec[1], spec[2])
        raise AssertionError(f"未预期的请求: {req.full_url}")

    return respond


def _boom_responder(exc: Exception):
    def respond(req):
        raise exc

    return respond


class _FakeLocal:
    """LocalStudioClient 类桩：构造记名，available 返回类级罐头，可构造即抛。"""

    available_result = True
    init_exc = None
    instances: list = []

    def __init__(self):
        type(self).instances.append(self)
        if type(self).init_exc:
            raise type(self).init_exc("本地检查炸了")

    def available(self) -> bool:
        return type(self).available_result


def _fake_cloud(responder) -> tuple[type, list]:
    """CloudClient 类桩工厂：kwargs 缺省时与真类一样回落 settings（测试 patch settings 生效）。"""
    calls: list = []

    class FakeCloud:
        def __init__(self, **kwargs):
            self.url = kwargs.get("url") or settings.CLOUD_URL
            self.api_key = kwargs.get("api_key") or settings.CLOUD_API_KEY
            self.model = kwargs.get("model") or settings.CLOUD_MODEL
            self.embed_model = kwargs.get("embed_model") or settings.CLOUD_EMBED_MODEL
            self.kind = kwargs.get("kind", "chat")
            self.protocol = kwargs.get("protocol", "openai")
            self._opener = _FakeOpener(responder, calls)
            calls.append({"constructed": dict(kwargs)})

    return FakeCloud, calls


class _FakeOpener:
    """记录型 opener：记录请求要素后交给响应器（与 client._opener.open 对齐）。"""

    def __init__(self, responder, calls: list):
        self._responder = responder
        self._calls = calls

    def open(self, req, timeout=None):
        self._calls.append({"url": req.full_url, "timeout": timeout,
                            "data": req.data.decode("utf-8") if req.data else None,
                            "headers": {k.lower(): v for k, v in req.header_items()}})
        return self._responder(req)


def _patch_cloud_keys():
    """三通道 Key 统一 patch 成哨兵（缺省会走「未配置跳过」分支）。"""
    return [mock.patch.object(settings, "CLOUD_API_KEY", KEY),
            mock.patch.object(settings, "CLOUD_MAINT_API_KEY", KEY),
            mock.patch.object(settings, "CLOUD_EMBED_API_KEY", KEY)]


def _run(table=None, responder=None, local_available=True, local_init_exc=None):
    """按路由表（或统一响应器）跑一次 run_diag，返回 (结果, 请求记录)。"""
    if responder is None:
        responder = _router([], table or {})
    FakeCloud, calls = _fake_cloud(responder)
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch.object(diag, "CloudClient", FakeCloud))
        st.enter_context(mock.patch.object(diag, "LocalStudioClient", _FakeLocal))
        st.enter_context(mock.patch.multiple(_FakeLocal, available_result=local_available,
                                             init_exc=local_init_exc, instances=[]))
        for p in _patch_cloud_keys():
            st.enter_context(p)
        results = diag.run_diag()
    return results, [c for c in calls if "url" in c]


class RunDiagAllGreenTest(unittest.TestCase):
    def test_all_green_paths_and_order(self):
        results, calls = _run(table={
            "/models": ("ok", _MODELS_OK),
            "/chat/completions": ("ok", _CHAT_OK),
            "/embeddings": ("ok", _EMBED_1024),
        })
        self.assertEqual([r["name"] for r in results],
                         ["本地 LM Studio", "主聊天 /models", "主聊天对话",
                          "维护通道对话", "云端嵌入"])
        for r in results:
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["level"], "info", r)
            self.assertGreaterEqual(r["latency_ms"], 0.0)
        self.assertIn("pong", results[2]["detail"])          # 对话样例进 detail
        self.assertIn("维度 1024", results[4]["detail"])     # 非 64 维 -> ok
        self.assertIn(f"key {MASK}", results[1]["detail"])   # 配置展示只给掩码
        # 全部请求统一 20s 超时；Bearer 只进请求头（URL 里无密钥）
        self.assertTrue(calls)
        for c in calls:
            self.assertEqual(c["timeout"], 20)
            self.assertNotIn(KEY, c["url"])
        chat = next(c for c in calls if "/chat/completions" in c["url"])
        self.assertEqual(chat["headers"].get("authorization"), f"Bearer {KEY}")
        self.assertIn('"max_tokens": 256', chat["data"])

    def test_models_request_is_get_without_body(self):
        _, calls = _run(table={"/models": ("ok", _MODELS_OK),
                               "/chat/completions": ("ok", _CHAT_OK),
                               "/embeddings": ("ok", _EMBED_1024)})
        models = next(c for c in calls if "/models" in c["url"])
        self.assertIsNone(models["data"])                 # 无请求体 = GET
        self.assertEqual(models["headers"].get("authorization"), f"Bearer {KEY}")

    def test_maintenance_anthropic_uses_messages_path(self):
        with mock.patch.object(settings, "CLOUD_MAINT_PROTOCOL", "anthropic"):
            results, calls = _run(table={
                "/models": ("ok", _MODELS_OK),
                "/chat/completions": ("ok", _CHAT_OK),
                "/messages": ("ok", json.dumps({"content": [{"type": "text", "text": "pong"}]})),
                "/embeddings": ("ok", _EMBED_1024),
            })
        maint = next(c for c in calls if "/messages" in c["url"])
        self.assertEqual(maint["headers"].get("x-api-key"), KEY)
        self.assertNotIn("authorization", maint["headers"])
        self.assertEqual(results[3]["level"], "info")


class RunDiagDegradedTest(unittest.TestCase):
    def test_chat_400_carries_error_body(self):
        err_body = json.dumps({"error": {"message": "模型名大小写错误 Model not found"}},
                              ensure_ascii=False)
        results, _ = _run(table={
            "/models": ("ok", _MODELS_OK),
            "/chat/completions": ("err", 400, err_body),
            "/embeddings": ("ok", _EMBED_1024),
        })
        chat = next(r for r in results if r["name"] == "主聊天对话")
        self.assertFalse(chat["ok"])
        self.assertEqual(chat["level"], "error")
        self.assertIn("HTTP 400", chat["detail"])
        self.assertIn("模型名大小写错误", chat["detail"])
        self.assertLessEqual(len(chat["detail"]), 210)   # 错误体截前 200 字符

    def test_maint_failure_is_warn(self):
        results, _ = _run(table={
            "/models": ("ok", _MODELS_OK),
            "/chat/completions": ("err", 403, "quota exceeded"),
            "/embeddings": ("ok", _EMBED_1024),
        })
        maint = next(r for r in results if r["name"] == "维护通道对话")
        self.assertFalse(maint["ok"])
        self.assertEqual(maint["level"], "warn")          # 维护可降级，不算错
        self.assertIn("403", maint["detail"])

    def test_embed_64_dim_warns_hash_fallback(self):
        results, _ = _run(table={
            "/models": ("ok", _MODELS_OK),
            "/chat/completions": ("ok", _CHAT_OK),
            "/embeddings": ("ok", _EMBED_64),
        })
        emb = next(r for r in results if r["name"] == "云端嵌入")
        self.assertFalse(emb["ok"])
        self.assertEqual(emb["level"], "warn")
        self.assertIn("维度 64", emb["detail"])
        self.assertIn("哈希兜底", emb["detail"])

    def test_embed_bad_status_warns(self):
        results, _ = _run(table={
            "/models": ("ok", _MODELS_OK),
            "/chat/completions": ("ok", _CHAT_OK),
            "/embeddings": ("err", 503, "overloaded"),
        })
        emb = next(r for r in results if r["name"] == "云端嵌入")
        self.assertEqual(emb["level"], "warn")
        self.assertIn("503", emb["detail"])

    def test_local_unavailable_is_warn(self):
        results, _ = _run(table={
            "/models": ("ok", _MODELS_OK),
            "/chat/completions": ("ok", _CHAT_OK),
            "/embeddings": ("ok", _EMBED_1024),
        }, local_available=False)
        local = results[0]
        self.assertEqual(local["name"], "本地 LM Studio")
        self.assertFalse(local["ok"])
        self.assertEqual(local["level"], "warn")          # 没开不算错
        self.assertEqual(results[2]["level"], "info")     # 不影响云端判定

    def test_unconfigured_skips_network(self):
        FakeCloud, calls = _fake_cloud(_boom_responder(AssertionError("不应发网络")))
        with contextlib.ExitStack() as st:
            st.enter_context(mock.patch.object(diag, "CloudClient", FakeCloud))
            st.enter_context(mock.patch.object(diag, "LocalStudioClient", _FakeLocal))
            st.enter_context(mock.patch.multiple(_FakeLocal, available_result=True,
                                                 init_exc=None, instances=[]))
            # 显式清空三通道 Key：本机 .env 可能配了真实 key，不 patch 会走请求分支
            for attr in ("CLOUD_API_KEY", "CLOUD_MAINT_API_KEY", "CLOUD_EMBED_API_KEY"):
                st.enter_context(mock.patch.object(settings, attr, ""))
            results = diag.run_diag()
        self.assertEqual([c for c in calls if "url" in c], [])   # 零网络请求
        self.assertEqual(len(results), 5)
        chat = next(r for r in results if r["name"] == "主聊天对话")
        self.assertEqual(chat["level"], "error")          # 未配置主聊天对话 -> 不算通过
        self.assertIn("未配置", chat["detail"])
        for r in (results[1], results[3], results[4]):
            self.assertEqual(r["level"], "warn")
            self.assertIn("未配置", r["detail"])


class RunDiagRobustnessTest(unittest.TestCase):
    def test_key_never_leaks_into_details(self):
        # 最坏情况：网关错误体回显密钥
        results, _ = _run(table={
            "/models": ("err", 401, f"bad key {KEY}"),
            "/chat/completions": ("err", 401, f'{{"error":{{"message":"{KEY}"}}}}'),
            "/embeddings": ("err", 401, KEY),
        })
        blob = json.dumps(results, ensure_ascii=False)
        self.assertNotIn(KEY, blob)
        self.assertIn("***", next(r for r in results if r["name"] == "主聊天对话")["detail"])

    def test_run_diag_never_raises(self):
        results, _ = _run(responder=_boom_responder(ValueError("network black hole")),
                          local_init_exc=RuntimeError("boom"))
        self.assertEqual(len(results), 5)                 # 单项异常转结果项，不抛
        for r in results:
            self.assertIn(r["level"], ("info", "warn", "error"))
            self.assertIsInstance(r["detail"], str)
            self.assertGreaterEqual(r["latency_ms"], 0.0)
        self.assertIn("检查异常", results[0]["detail"])
        self.assertTrue(all(not r["ok"] for r in results))

    def test_chat_200_without_content_is_error(self):
        results, _ = _run(table={
            "/models": ("ok", _MODELS_OK),
            "/chat/completions": ("ok", json.dumps({"choices": [{"message": {"content": None}}]})),
            "/embeddings": ("ok", _EMBED_1024),
        })
        chat = next(r for r in results if r["name"] == "主聊天对话")
        self.assertFalse(chat["ok"])
        self.assertEqual(chat["level"], "error")
        self.assertIn("无文本内容", chat["detail"])


if __name__ == "__main__":
    unittest.main()
