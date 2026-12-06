# -*- coding: utf-8 -*-
"""流式输出（SSE）+ 思考过程增量测试：全部离线（假 opener / 按字节行迭代的假响应），
绝不发真网络。

覆盖：SSE 解析助手（[DONE] 终止、脏行/非 data 行跳过、anthropic 不受 [DONE]
影响）、openai 流（reasoning_content→thinking、content→answer、顺序正确）、
anthropic 流（thinking_delta/text_delta 分派、非 delta 事件跳过、不主动加
thinking 参数）、HTTP/连接/中途断流 → None、只有思考无 answer → None、
base 默认降级（一次性 answer 增量）、适配层 chat_stream（熔断计数、validate
失败 → reset 信号 + 备用模型重流且 protocol 透传、无 fallback 返回首结果）、
LocalStudioClient 流式。
"""
from __future__ import annotations

import importlib.util
import io
import json
import unittest
import urllib.error
from unittest import mock

from memagent import settings
from memagent.adapters import llm as llm_mod
from memagent.adapters.llm.base import LLMClient
from memagent.adapters.llm.cloud_client import CloudClient, _iter_sse
from memagent.adapters.llm.local_client import LocalStudioClient


def _fresh_llm() -> object:
    """按路径重新加载适配层模块（隔离 _cache/熔断计数，绕开测试包级 mock）。"""
    spec = importlib.util.spec_from_file_location("llm_stream_fresh", llm_mod.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _line(event: dict) -> bytes:
    """一条 SSE data 行（urllib 响应按字节行迭代，CRLF 结尾）。"""
    return b"data: " + json.dumps(event).encode("utf-8") + b"\r\n"


class FakeResp:
    """按字节行迭代的假 SSE 响应（urllib 响应就是文件对象），支持 with 上下文。"""

    def __init__(self, lines):
        self.lines = list(lines)

    def __iter__(self):
        return iter(self.lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """假 opener：open(req, timeout=...) 返回预置响应；预置为异常实例时抛出。"""

    def __init__(self, resp):
        self.resp = resp
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(req)
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp


class _DisconnectResp:
    """流出一半断开：产出一条增量后抛连接异常（模拟中途 reset/读超时）。"""

    def __iter__(self):
        yield _line({"choices": [{"delta": {"content": "部分"}}]})
        raise ConnectionResetError("mid-stream reset")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _StreamStub(LLMClient):
    """适配层测试桩：覆写 chat_stream（非 CloudClient → 不触发熔断计数）。"""

    def __init__(self, text):
        self.text = text

    def available(self):
        return True

    def chat(self, prompt, system="你是严谨的记忆整理助手。", temperature=0.2):
        return self.text

    def embed(self, text):
        return [0.0]

    def chat_stream(self, prompt, system="你是严谨的记忆整理助手。", temperature=0.2,
                    on_delta=None):
        if on_delta is not None and self.text:
            on_delta("answer", self.text)
        return self.text


class _NonStreamStub(LLMClient):
    """不覆写 chat_stream 的桩：验证 base 默认实现的一次性增量降级。"""

    def __init__(self, text):
        self.text = text

    def available(self):
        return True

    def chat(self, prompt, system="你是严谨的记忆整理助手。", temperature=0.2):
        return self.text

    def embed(self, text):
        return [0.0]


class SseParserTest(unittest.TestCase):
    """_iter_sse：data 行产出、[DONE] 终止（openai 语义）、脏行与非 data 行跳过。"""

    def test_openai_done_terminates_early(self):
        events = list(_iter_sse([_line({"a": 1}), b"data: [DONE]\r\n", _line({"b": 2})],
                                "openai"))
        self.assertEqual(events, [{"a": 1}])

    def test_anthropic_ignores_done_sentinel(self):
        events = list(_iter_sse([b"data: [DONE]\r\n", _line({"type": "message_stop"})],
                                "anthropic"))
        self.assertEqual(events, [{"type": "message_stop"}])

    def test_dirty_and_non_data_lines_skipped(self):
        events = list(_iter_sse([b": keepalive\r\n", b"event: ping\r\n", b"id: 1\r\n",
                                 b"retry: 100\r\n", b"\r\n", b"data: not-json\r\n",
                                 b"data: [1, 2]\r\n", _line({"ok": True})], "openai"))
        self.assertEqual(events, [{"ok": True}])

    def test_accepts_str_lines(self):
        events = list(_iter_sse(["data: {\"a\": 1}\n"], "openai"))
        self.assertEqual(events, [{"a": 1}])


class OpenAIStreamTest(unittest.TestCase):
    """openai 协议流式：thinking/answer 增量顺序、[DONE] 终止、payload 形状。"""

    def _client(self, resp):
        client = CloudClient(url="https://gw.test/v1", api_key="k", model="m", kind="chat")
        client._opener = FakeOpener(resp)
        return client

    def test_thinking_answer_order_done_and_dirty_lines(self):
        lines = [
            _line({"choices": [{"delta": {"role": "assistant"}}]}),
            b": keepalive\r\n",
            b"data: not-json\r\n",
            _line({"choices": [{"delta": {"reasoning_content": "先想"}}]}),
            _line({"choices": [{"delta": {"content": "你好"}}]}),
            _line({"choices": [{"delta": {"content": "世界"}}]}),
            b"data: [DONE]\r\n",
            _line({"choices": [{"delta": {"content": "不应出现"}}]}),
        ]
        got = []
        out = self._client(FakeResp(lines)).chat_stream(
            "p", on_delta=lambda k, t: got.append((k, t)))
        self.assertEqual(out, "你好世界")
        self.assertEqual(got, [("thinking", "先想"), ("answer", "你好"),
                               ("answer", "世界")])

    def test_payload_carries_stream_flag(self):
        client = self._client(FakeResp([b"data: [DONE]\r\n"]))
        client.chat_stream("p", system="s", temperature=0.3)
        req = client._opener.requests[0]
        self.assertTrue(req.full_url.endswith("/chat/completions"))
        payload = json.loads(req.data.decode("utf-8"))
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["max_tokens"], settings.CLOUD_MAX_TOKENS)
        self.assertEqual(payload["temperature"], 0.3)
        headers = {name.lower(): value for name, value in req.header_items()}
        self.assertEqual(headers.get("authorization"), "Bearer k")

    def test_thinking_only_returns_none(self):
        lines = [_line({"choices": [{"delta": {"reasoning_content": "只想不做"}}]}),
                 b"data: [DONE]\r\n"]
        got = []
        out = self._client(FakeResp(lines)).chat_stream(
            "p", on_delta=lambda k, t: got.append((k, t)))
        self.assertIsNone(out)  # 只有思考没有 answer → 按失败语义
        self.assertEqual(got, [("thinking", "只想不做")])

    def test_length_finish_appends_truncation_marker(self):
        lines = [
            _line({"choices": [{"delta": {"content": "半截回答"}}]}),
            _line({"choices": [{"delta": {}, "finish_reason": "length"}]}),
            b"data: [DONE]\r\n",
        ]
        out = self._client(FakeResp(lines)).chat_stream("p")
        self.assertTrue(out.startswith("半截回答"))
        self.assertIn("max_tokens", out)


class AnthropicStreamTest(unittest.TestCase):
    """anthropic 协议流式：thinking_delta/text_delta 分派、非 delta 事件跳过。"""

    def _client(self, resp):
        client = CloudClient(url="https://api.anthropic.com/v1", api_key="sk-ant-test",
                             model="claude-test", kind="chat", protocol="anthropic")
        client._opener = FakeOpener(resp)
        return client

    def test_delta_dispatch_skips_non_delta_events(self):
        lines = [
            _line({"type": "message_start", "message": {"id": "m"}}),
            _line({"type": "ping"}),
            _line({"type": "content_block_start", "index": 0,
                   "content_block": {"type": "thinking"}}),
            _line({"type": "content_block_delta", "index": 0,
                   "delta": {"type": "thinking_delta", "thinking": "推理中"}}),
            _line({"type": "content_block_stop", "index": 0}),
            _line({"type": "content_block_start", "index": 1,
                   "content_block": {"type": "text"}}),
            _line({"type": "content_block_delta", "index": 1,
                   "delta": {"type": "text_delta", "text": "答案"}}),
            _line({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
            _line({"type": "message_stop"}),
        ]
        got = []
        client = self._client(FakeResp(lines))
        out = client.chat_stream("p", on_delta=lambda k, t: got.append((k, t)))
        self.assertEqual(out, "答案")
        self.assertEqual(got, [("thinking", "推理中"), ("answer", "答案")])
        payload = json.loads(client._opener.requests[0].data.decode("utf-8"))
        self.assertTrue(payload["stream"])
        self.assertNotIn("thinking", payload)  # 不主动加 thinking 开关参数
        self.assertEqual(payload["max_tokens"], settings.CLOUD_MAX_TOKENS)  # Messages API 必填项
        headers = {name.lower(): value for name, value
                   in client._opener.requests[0].header_items()}
        self.assertEqual(headers.get("x-api-key"), "sk-ant-test")

    def test_thinking_only_returns_none(self):
        lines = [_line({"type": "content_block_delta",
                        "delta": {"type": "thinking_delta", "thinking": "只想不做"}}),
                 _line({"type": "message_stop"})]
        got = []
        out = self._client(FakeResp(lines)).chat_stream(
            "p", on_delta=lambda k, t: got.append((k, t)))
        self.assertIsNone(out)
        self.assertEqual(got, [("thinking", "只想不做")])


class StreamFailureTest(unittest.TestCase):
    """失败语义对齐 chat()：HTTP 错误/连接失败/中途断流 → None。"""

    def _client(self, opener_resp):
        client = CloudClient(url="https://gw.test/v1", api_key="k", model="m", kind="chat")
        client._opener = FakeOpener(opener_resp)
        return client

    def test_http_401_returns_none(self):
        err = urllib.error.HTTPError("https://gw.test/v1/chat/completions", 401,
                                     "Unauthorized", None, io.BytesIO(b""))
        got = []
        out = self._client(err).chat_stream("p", on_delta=lambda k, t: got.append((k, t)))
        self.assertIsNone(out)
        self.assertEqual(got, [])

    def test_connection_error_returns_none(self):
        got = []
        out = self._client(urllib.error.URLError("connection refused")).chat_stream(
            "p", on_delta=lambda k, t: got.append((k, t)))
        self.assertIsNone(out)
        self.assertEqual(got, [])

    def test_midstream_disconnect_returns_none(self):
        got = []
        out = self._client(_DisconnectResp()).chat_stream(
            "p", on_delta=lambda k, t: got.append((k, t)))
        self.assertIsNone(out)


class BaseDefaultStreamTest(unittest.TestCase):
    """base 默认实现：不覆写 chat_stream 的后端获得一次性 answer 增量降级。"""

    def test_single_answer_delta_and_return(self):
        got = []
        stub = _NonStreamStub("一次性结果")
        out = stub.chat_stream("p", on_delta=lambda k, t: got.append((k, t)))
        self.assertEqual(out, "一次性结果")
        self.assertEqual(got, [("answer", "一次性结果")])

    def test_chat_none_emits_nothing(self):
        got = []
        stub = _NonStreamStub(None)
        self.assertIsNone(stub.chat_stream("p",
                                           on_delta=lambda k, t: got.append((k, t))))
        self.assertEqual(got, [])

    def test_no_callback_still_returns_text(self):
        self.assertEqual(_NonStreamStub("text").chat_stream("p"), "text")


class LocalStreamTest(unittest.TestCase):
    """LocalStudioClient 流式：OpenAI SSE 同格式，复用云端解析助手。"""

    def test_stream_deltas_and_return(self):
        lines = [
            _line({"choices": [{"delta": {"role": "assistant"}}]}),
            _line({"choices": [{"delta": {"reasoning_content": "本地想"}}]}),
            _line({"choices": [{"delta": {"content": "本地"}}]}),
            b"data: [DONE]\r\n",
        ]
        got = []
        client = LocalStudioClient()
        with mock.patch("memagent.adapters.llm.local_client._NO_PROXY_OPENER",
                        FakeOpener(FakeResp(lines))):
            out = client.chat_stream("p", on_delta=lambda k, t: got.append((k, t)))
        self.assertEqual(out, "本地")
        self.assertEqual(got, [("thinking", "本地想"), ("answer", "本地")])

    def test_payload_carries_stream_flag(self):
        opener = FakeOpener(FakeResp([b"data: [DONE]\r\n"]))
        client = LocalStudioClient()
        with mock.patch("memagent.adapters.llm.local_client._NO_PROXY_OPENER", opener):
            client.chat_stream("p")
        req = opener.requests[0]
        self.assertTrue(json.loads(req.data.decode("utf-8"))["stream"])

    def test_http_error_returns_none(self):
        err = urllib.error.HTTPError("http://localhost:1234/v1/chat/completions", 500,
                                     "boom", None, io.BytesIO(b""))
        client = LocalStudioClient()
        with mock.patch("memagent.adapters.llm.local_client._NO_PROXY_OPENER",
                        FakeOpener(err)):
            self.assertIsNone(client.chat_stream("p"))


class AdapterChatStreamTest(unittest.TestCase):
    """模块级 chat_stream：熔断计数与 fallback 链逐行对齐 _chat_via 语义。"""

    def setUp(self):
        self.llm = _fresh_llm()

    @staticmethod
    def _cloud_client(resp):
        """真 CloudClient（isinstance 判定需要）+ 假 opener，绝不发真网络。"""
        client = CloudClient(url="https://gw.test/v1", api_key="k", model="m", kind="chat")
        client._opener = FakeOpener(resp)
        return client

    def test_breaker_trips_after_two_failures(self):
        client = self._cloud_client(urllib.error.URLError("down"))
        with mock.patch.object(self.llm, "_pick", return_value=client):
            self.assertIsNone(self.llm.chat_stream("p"))
            self.assertEqual(self.llm._chat_failures["chat"], 1)  # 首败未熔断
            self.assertIsNone(self.llm.chat_stream("p"))
        # 连续 2 次（CHAT_BREAKER_N）失败：槽置空直到探测 TTL 过期，计数清零
        self.assertIsNone(self.llm._cache["chat"]["client"])
        self.assertTrue(self.llm._cache["chat"]["probed"])
        self.assertEqual(self.llm._chat_failures["chat"], 0)

    def test_success_clears_failure_count(self):
        self.llm._chat_failures["chat"] = 1
        client = self._cloud_client(FakeResp([
            _line({"choices": [{"delta": {"content": "好"}}]}), b"data: [DONE]\r\n"]))
        with mock.patch.object(self.llm, "_pick", return_value=client):
            self.assertEqual(self.llm.chat_stream("p"), "好")
        self.assertEqual(self.llm._chat_failures["chat"], 0)

    def test_validate_failure_resets_and_reflows_fallback(self):
        deltas = []
        constructed = []

        class FakeCloud:
            def __init__(self, *args, **kwargs):
                constructed.append(kwargs)
                self.configured = True

            def chat_stream(self, prompt, system="...", temperature=0.2, on_delta=None):
                if on_delta:
                    on_delta("answer", "good")
                return "good"

        with mock.patch.object(self.llm, "_pick", return_value=_StreamStub("bad")), \
             mock.patch.object(settings, "CLOUD_FALLBACK_MODELS", "backup-model"), \
             mock.patch.object(settings, "CLOUD_MODEL", "primary"), \
             mock.patch.object(settings, "CLOUD_PROTOCOL", "anthropic"), \
             mock.patch.object(self.llm, "CloudClient", FakeCloud):
            out = self.llm.chat_stream("p", validate=lambda s: s == "good",
                                       on_delta=lambda k, t: deltas.append((k, t)))
        self.assertEqual(out, "good")
        # 首答案 → reset（作废已渲染输出）→ 备用模型重流的新答案
        self.assertEqual(deltas, [("answer", "bad"), ("reset", ""), ("answer", "good")])
        self.assertEqual(constructed[0]["model"], "backup-model")
        self.assertEqual(constructed[0]["protocol"], "anthropic")  # protocol 必须透传
        self.assertEqual(constructed[0]["kind"], "chat")

    def test_all_fallbacks_fail_returns_first(self):
        deltas = []

        class FakeCloud:
            def __init__(self, *args, **kwargs):
                self.configured = True

            def chat_stream(self, *args, **kwargs):
                return None

        with mock.patch.object(self.llm, "_pick", return_value=_StreamStub("bad")), \
             mock.patch.object(settings, "CLOUD_FALLBACK_MODELS", "backup-model"), \
             mock.patch.object(settings, "CLOUD_MODEL", "primary"), \
             mock.patch.object(self.llm, "CloudClient", FakeCloud):
            out = self.llm.chat_stream("p", validate=lambda s: False,
                                       on_delta=lambda k, t: deltas.append((k, t)))
        self.assertEqual(out, "bad")  # 全败交还首个结果，由调用方自行降级
        self.assertIn(("reset", ""), deltas)

    def test_no_fallback_models_returns_first(self):
        with mock.patch.object(self.llm, "_pick", return_value=_StreamStub("bad")), \
             mock.patch.object(settings, "CLOUD_FALLBACK_MODELS", ""):
            out = self.llm.chat_stream("p", validate=lambda s: False)
        self.assertEqual(out, "bad")

    def test_validate_pass_emits_no_reset(self):
        deltas = []
        with mock.patch.object(self.llm, "_pick", return_value=_StreamStub("good")):
            out = self.llm.chat_stream("p", validate=lambda s: s == "good",
                                       on_delta=lambda k, t: deltas.append((k, t)))
        self.assertEqual(out, "good")
        self.assertEqual(deltas, [("answer", "good")])

    def test_none_result_no_reset(self):
        deltas = []
        with mock.patch.object(self.llm, "_pick", return_value=_StreamStub(None)):
            self.assertIsNone(self.llm.chat_stream(
                "p", validate=lambda s: True,
                on_delta=lambda k, t: deltas.append((k, t))))
        self.assertEqual(deltas, [])

    def test_no_available_client_returns_none(self):
        with mock.patch.object(self.llm, "_pick", return_value=None):
            self.assertIsNone(self.llm.chat_stream("p"))

    def test_chat_stream_exported(self):
        self.assertIn("chat_stream", self.llm.__all__)


if __name__ == "__main__":
    unittest.main()
