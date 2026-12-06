# -*- coding: utf-8 -*-
"""厂商协议支持测试：OpenAI 兼容（既有，回归锁定）+ Anthropic Messages API（新增）。

协议形状核实来源（2026-08）：docs.claude.com/en/api/messages（POST /v1/messages、
x-api-key + anthropic-version: 2023-06-01 头、max_tokens 必填、system 顶层独立
字段、响应 content 为块数组）、docs.claude.com/en/api/models-list（GET /v1/models）。

全部离线确定性：mock CloudClient._request（捕获路径/载荷断言请求体形状）或
_opener.open（捕获 urllib Request 断言认证头），适配层用 mock CloudClient 类 /
seed 探测缓存，绝不发真网络。
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
import unittest
from unittest import mock

from memagent import settings
from memagent.adapters import llm as llm_mod
from memagent.adapters.llm.cloud_client import CloudClient
from memagent.core.vectors import hash_embed

ANTHROPIC_KW = {"url": "https://api.anthropic.com/v1", "api_key": "sk-ant-test",
                "model": "claude-test"}


def _fresh_llm() -> object:
    """按路径重新加载适配层模块（隔离 _cache/熔断计数，绕开测试包级 mock）。"""
    spec = importlib.util.spec_from_file_location("llm_vendor_fresh", llm_mod.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class AnthropicChatRequestTest(unittest.TestCase):
    """anthropic 聊天请求形状：/messages 路径、max_tokens 必填、system 独立字段。"""

    def test_chat_payload_shape(self):
        client = CloudClient(kind="chat", protocol="anthropic", **ANTHROPIC_KW)
        body = {"content": [{"type": "text", "text": "ok"}]}
        with mock.patch.object(client, "_request", return_value=body) as req:
            self.assertEqual(client.chat("记住我喜欢茶", system="整理记忆",
                                         temperature=0.1), "ok")
        path, payload = req.call_args[0]
        self.assertEqual(path, "/messages")
        self.assertEqual(payload["model"], "claude-test")
        self.assertEqual(payload["max_tokens"], settings.CLOUD_MAX_TOKENS)  # Anthropic Messages API 必填项
        self.assertEqual(payload["system"], "整理记忆")  # 系统提示是顶层独立字段（无 system role）
        self.assertEqual(payload["messages"],
                         [{"role": "user", "content": "记住我喜欢茶"}])
        self.assertEqual(payload["temperature"], 0.1)

    def test_headers_no_bearer(self):
        client = CloudClient(kind="chat", protocol="anthropic", **ANTHROPIC_KW)
        client._opener = mock.MagicMock()
        ctx = client._opener.open.return_value.__enter__.return_value
        ctx.read.return_value = json.dumps(
            {"content": [{"type": "text", "text": "hi"}]}).encode("utf-8")
        self.assertEqual(client.chat("ping"), "hi")
        req = client._opener.open.call_args[0][0]
        self.assertEqual(req.full_url, "https://api.anthropic.com/v1/messages")
        headers = {name.lower(): value for name, value in req.header_items()}
        self.assertNotIn("authorization", headers)  # 不是 Bearer 认证
        self.assertEqual(headers.get("x-api-key"), "sk-ant-test")
        self.assertEqual(headers.get("anthropic-version"), "2023-06-01")
        self.assertEqual(headers.get("content-type"), "application/json")


class AnthropicResponseTest(unittest.TestCase):
    """响应 content 块数组：只拼接 type=="text"；拼接为空按失败降级返回 None。"""

    def test_text_blocks_joined_skipping_non_text(self):
        client = CloudClient(kind="chat", protocol="anthropic", **ANTHROPIC_KW)
        body = {"content": [{"type": "text", "text": "Hello"},
                            {"type": "thinking", "thinking": "hmm"},
                            {"type": "text", "text": " world"}]}
        with mock.patch.object(client, "_request", return_value=body):
            self.assertEqual(client.chat("ping"), "Hello world")

    def test_empty_content_degrades_to_none(self):
        client = CloudClient(kind="chat", protocol="anthropic", **ANTHROPIC_KW)
        bodies = (None,
                  {"content": []},
                  {"content": [{"type": "text", "text": "   "}]},  # 纯空白等同失败
                  {"content": [{"type": "tool_use", "id": "t", "name": "f",
                                "input": {}}]})  # 思考/工具块耗尽 max_tokens → 无文本
        for body in bodies:
            with mock.patch.object(client, "_request", return_value=body):
                self.assertIsNone(client.chat("ping"))


class AnthropicProbeTest(unittest.TestCase):
    """anthropic 探测：GET /models，失败回落最小 messages 请求。"""

    def test_models_endpoint_probe(self):
        client = CloudClient(kind="chat", protocol="anthropic", **ANTHROPIC_KW)
        with mock.patch.object(client, "_request", return_value={"data": []}) as req:
            self.assertTrue(client.available())
        self.assertEqual(req.call_args[0][0], "/models")

    def test_minimal_messages_fallback_probe(self):
        client = CloudClient(kind="chat", protocol="anthropic", **ANTHROPIC_KW)
        responses = [None, {"content": [{"type": "text", "text": "pong"}]}]
        with mock.patch.object(client, "_request", side_effect=responses) as req:
            self.assertTrue(client.available())
        self.assertEqual(req.call_args_list[0][0][0], "/models")
        path, payload = req.call_args_list[1][0]
        self.assertEqual(path, "/messages")
        self.assertEqual(payload["max_tokens"], 1)

    def test_all_probes_fail(self):
        client = CloudClient(kind="chat", protocol="anthropic", **ANTHROPIC_KW)
        with mock.patch.object(client, "_request", return_value=None):
            self.assertFalse(client.available())


class AnthropicEmbedTest(unittest.TestCase):
    """Anthropic 无嵌入端点：embed/available 绝不发网络，直接本地哈希兜底。"""

    def test_embed_never_touches_network(self):
        client = CloudClient(kind="embed", protocol="anthropic", **ANTHROPIC_KW)
        with mock.patch.object(client, "_request",
                               side_effect=AssertionError("network touched")):
            vec = client.embed("hello")
        self.assertEqual(len(vec), settings.EMBED_FALLBACK_DIM)
        self.assertEqual(vec, hash_embed("hello", settings.EMBED_FALLBACK_DIM))

    def test_embed_available_false_without_network(self):
        client = CloudClient(kind="embed", protocol="anthropic", **ANTHROPIC_KW)
        with mock.patch.object(client, "_request",
                               side_effect=AssertionError("network touched")):
            self.assertFalse(client.available())


class OpenAIRegressionTest(unittest.TestCase):
    """openai 路径回归锁定：载荷/路径/认证头零变化。"""

    def test_chat_payload_unchanged(self):
        client = CloudClient(url="https://gw.test/v1", api_key="k", model="m", kind="chat")
        body = {"choices": [{"message": {"content": "ok"}}]}
        with mock.patch.object(client, "_request", return_value=body) as req:
            self.assertEqual(client.chat("p", system="s", temperature=0.3), "ok")
        path, payload = req.call_args[0]
        self.assertEqual(path, "/chat/completions")
        self.assertEqual(payload, {"model": "m",
                                   "messages": [{"role": "system", "content": "s"},
                                                {"role": "user", "content": "p"}],
                                   "temperature": 0.3,
                                   "max_tokens": settings.CLOUD_MAX_TOKENS})

    def test_bearer_header_and_embeddings_path_unchanged(self):
        client = CloudClient(url="https://gw.test/v1", api_key="k", model="m", kind="embed")
        client._opener = mock.MagicMock()
        ctx = client._opener.open.return_value.__enter__.return_value
        ctx.read.return_value = json.dumps({"data": [{"embedding": [0.1]}]}).encode("utf-8")
        client.embed("x")
        req = client._opener.open.call_args[0][0]
        self.assertEqual(req.full_url, "https://gw.test/v1/embeddings")
        headers = {name.lower(): value for name, value in req.header_items()}
        self.assertEqual(headers.get("authorization"), "Bearer k")
        self.assertNotIn("x-api-key", headers)

    def test_unknown_protocol_falls_back_to_openai(self):
        client = CloudClient(url="https://gw.test/v1", api_key="k", model="m",
                             kind="chat", protocol="mistral")  # 拼错的协议回落 openai
        self.assertEqual(client.protocol, "openai")


class AdapterWiringTest(unittest.TestCase):
    """适配层接线：探测候选携带 protocol、fallback 传递 protocol、名称显式标注。"""

    def setUp(self):
        self.llm = _fresh_llm()

    @staticmethod
    def _make_fake_cloud(chat_result="ok"):
        """可 isinstance 的类桩：记录构造 kwargs，替代 mock.patch 类（MagicMock 非 type，
        会让 _chat_via 的 isinstance 分支直接 TypeError）。"""
        constructed: list[dict] = []

        class FakeCloud:
            def __init__(self, *args, **kwargs):
                constructed.append(kwargs)
                self.configured = True
                self.protocol = kwargs.get("protocol", "openai")

            def available(self):
                return True

            def chat(self, *args, **kwargs):
                return chat_result

        return constructed, FakeCloud

    def test_chat_candidates_carry_main_protocol(self):
        self.llm.reset_probes()
        with mock.patch.object(settings, "CLOUD_PROTOCOL", "anthropic"), \
             mock.patch.object(settings, "CLOUD_API_KEY", "k"), \
             mock.patch.object(self.llm.LocalStudioClient, "available", return_value=False), \
             mock.patch.object(self.llm.CloudClient, "available", return_value=True):
            client = self.llm._pick("chat")
        self.assertIsInstance(client, CloudClient)
        self.assertEqual(client.protocol, "anthropic")

    def test_maint_candidates_carry_maint_protocol(self):
        self.llm.reset_probes()
        with mock.patch.object(settings, "CLOUD_MAINT_PROTOCOL", "anthropic"), \
             mock.patch.object(settings, "CLOUD_MAINT_API_KEY", "k"), \
             mock.patch.object(self.llm.LocalStudioClient, "available", return_value=False), \
             mock.patch.object(self.llm.CloudClient, "available", return_value=True):
            client = self.llm._pick("maint")
        self.assertIsInstance(client, CloudClient)
        self.assertEqual(client.protocol, "anthropic")

    def test_chat_uses_main_protocol_end_to_end(self):
        constructed, FakeCloud = self._make_fake_cloud()
        with mock.patch.object(settings, "CLOUD_PROTOCOL", "anthropic"), \
             mock.patch.object(settings, "CLOUD_API_KEY", "k"), \
             mock.patch.object(self.llm.LocalStudioClient, "available", return_value=False), \
             mock.patch.object(self.llm, "CloudClient", FakeCloud):
            self.assertEqual(self.llm.chat("ping"), "ok")
        # 只有探测构造一次（首个结果即成功，不触发 fallback），protocol 必须带上
        self.assertEqual([c.get("protocol") for c in constructed], ["anthropic"])

    def test_maintenance_chat_uses_maint_protocol_end_to_end(self):
        constructed, FakeCloud = self._make_fake_cloud()
        with mock.patch.object(settings, "CLOUD_MAINT_PROTOCOL", "anthropic"), \
             mock.patch.object(settings, "CLOUD_MAINT_API_KEY", "k"), \
             mock.patch.object(self.llm.LocalStudioClient, "available", return_value=False), \
             mock.patch.object(self.llm, "CloudClient", FakeCloud):
            self.assertEqual(self.llm.maintenance_chat("ping"), "ok")
        self.assertEqual([c.get("protocol") for c in constructed], ["anthropic"])

    def test_protocol_passed_to_fallback_client(self):
        probed = mock.MagicMock()  # 非 CloudClient：跳过熔断计数分支
        probed.chat.return_value = "bad"  # 首结果过不了校验 → 触发备用模型链
        self.llm._cache["chat"].update(client=probed, probed=True, at=time.monotonic())
        constructed, FakeCloud = self._make_fake_cloud(chat_result="ok")
        with mock.patch.object(settings, "CLOUD_FALLBACK_MODELS", "backup-model"), \
             mock.patch.object(self.llm, "CloudClient", FakeCloud):
            out = self.llm._chat_via("chat", "https://x/v1", "key", "primary", "p", "s",
                                     0.2, validate=lambda s: s == "ok", protocol="anthropic")
        self.assertEqual(out, "ok")
        self.assertEqual(constructed[-1]["model"], "backup-model")
        self.assertEqual(constructed[-1]["protocol"], "anthropic")

    def test_fallback_defaults_to_openai_protocol(self):
        probed = mock.MagicMock()
        probed.chat.return_value = "bad"
        self.llm._cache["chat"].update(client=probed, probed=True, at=time.monotonic())
        constructed, FakeCloud = self._make_fake_cloud(chat_result="ok")
        with mock.patch.object(settings, "CLOUD_FALLBACK_MODELS", "backup-model"), \
             mock.patch.object(self.llm, "CloudClient", FakeCloud):
            out = self.llm._chat_via("chat", "https://x/v1", "key", "primary", "p", "s",
                                     0.2, validate=lambda s: s == "ok")
        self.assertEqual(out, "ok")
        self.assertEqual(constructed[-1]["protocol"], "openai")

    def test_client_name_marks_anthropic(self):
        anth = CloudClient(url="https://api.anthropic.com/v1", api_key="k",
                           model="claude-x", kind="chat", protocol="anthropic")
        oai = CloudClient(url="https://gw.test/v1", api_key="k", model="m", kind="chat")
        self.assertEqual(self.llm._client_name(anth),
                         "cloud-anthropic(api.anthropic.com:claude-x)")
        self.assertEqual(self.llm._client_name(oai), "cloud(gw.test:m)")  # openai 维持现状


class ResetProbesTest(unittest.TestCase):
    """reset_probes：清空四槽探测缓存 + chat/embed 熔断计数（供 TUI 改设置后重探）。"""

    def test_reset_clears_slots_and_breakers(self):
        llm = _fresh_llm()
        for kind in ("chat", "maint", "embed", "local"):
            llm._cache[kind].update(client=object(), probed=True, at=123.0)
        llm._chat_failures.update(chat=2, maint=1)
        llm._embed_failures["count"] = 1
        llm.reset_probes()
        for kind in ("chat", "maint", "embed", "local"):
            self.assertEqual(llm._cache[kind],
                             {"client": None, "probed": False, "at": 0.0})
        self.assertEqual(llm._chat_failures, {"chat": 0, "maint": 0})
        self.assertEqual(llm._embed_failures, {"count": 0})

    def test_reset_probes_exported(self):
        self.assertIn("reset_probes", _fresh_llm().__all__)


class OpenCodeGoHeaderTest(unittest.TestCase):
    """OpenCode Go：只对 opencode.ai/inference/ 补 UA 与会话头，其他网关零改动。

    真实网关要求（2026-11 实测）：请求必须带可识别的 User-Agent 与稳定的
    x-opencode-session，否则会按匿名流量处理。这里锁定「补头的条件与取值」，
    避免以后调整 header 逻辑时把别的网关也污染了。
    """

    GO_KW = {"url": "https://opencode.ai/inference/go/openai/v1",
             "api_key": "oc_sk_test", "model": "deepseek-v4.1-flash"}

    def _capture(self, client):
        """让 _request 真正走 urllib 构造 Request 的路径，捕获头（不联网）。"""
        client._opener = mock.MagicMock()
        ctx = client._opener.open.return_value.__enter__.return_value
        ctx.read.return_value = json.dumps(
            {"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
        self.assertEqual(client.chat("ping"), "ok")
        req = client._opener.open.call_args[0][0]
        return {name.lower(): value for name, value in req.header_items()}

    def test_go_request_carries_ua_and_session(self):
        with mock.patch.dict(os.environ, {"MEMAGENT_OPENCODE_SESSION": ""}):
            headers = self._capture(CloudClient(kind="chat", **self.GO_KW))
        self.assertIn("dsh-memory-agent", headers.get("user-agent", ""))
        self.assertEqual(headers.get("x-opencode-session"), "dsh-memory-agent")
        self.assertEqual(headers.get("authorization"), "Bearer oc_sk_test")  # Bearer 认证不变

    def test_session_env_override(self):
        with mock.patch.dict(os.environ, {"MEMAGENT_OPENCODE_SESSION": "dsh:desktop:yuyu"}):
            client = CloudClient(kind="chat", **self.GO_KW)
        self.assertEqual(self._capture(client).get("x-opencode-session"),
                         "dsh:desktop:yuyu")

    def test_console_inference_path_also_carries_headers(self):
        client = CloudClient(kind="chat", url="https://opencode.ai/inference/openai/v1",
                             api_key="k", model="m")
        self.assertIn("x-opencode-session", self._capture(client))

    def test_other_gateways_unchanged(self):
        client = CloudClient(kind="chat", url="https://api.siliconflow.cn/v1",
                             api_key="k", model="m")
        headers = self._capture(client)
        self.assertNotIn("x-opencode-session", headers)
        self.assertNotIn("dsh-memory-agent", headers.get("user-agent", ""))

    def test_opencode_host_without_inference_path_not_matched(self):
        client = CloudClient(kind="chat", url="https://opencode.ai/v1",
                             api_key="k", model="m")
        self.assertNotIn("x-opencode-session", self._capture(client))

    def test_stream_path_carries_headers(self):
        """流式路径是另一处独立构造 headers，必须同样补头（否则只有非流式能用）。"""
        client = CloudClient(kind="chat", **self.GO_KW)
        client._opener = mock.MagicMock()
        client._open_stream("/chat/completions", {"model": "m", "stream": True})
        req = client._opener.open.call_args[0][0]
        headers = {name.lower(): value for name, value in req.header_items()}
        self.assertIn("dsh-memory-agent", headers.get("user-agent", ""))
        self.assertIn("x-opencode-session", headers)

    def test_diag_raw_also_carries_headers(self):
        """诊断 _raw 自己拼 headers，必须复用 _vendor_headers 才不会误报 403。"""
        from memagent.adapters.llm import diag
        client = CloudClient(kind="chat", **self.GO_KW)
        client._opener = mock.MagicMock()
        ctx = client._opener.open.return_value.__enter__.return_value
        ctx.read.return_value = b"{}"
        diag._raw(client, "/models", None)
        req = client._opener.open.call_args[0][0]
        headers = {name.lower(): value for name, value in req.header_items()}
        self.assertIn("dsh-memory-agent", headers.get("user-agent", ""))
        self.assertIn("x-opencode-session", headers)


if __name__ == "__main__":
    unittest.main()
