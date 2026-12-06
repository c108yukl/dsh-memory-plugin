"""只读网页抓取适配器（工具 web_fetch 的 HTTP 落点）。

为什么放在 adapters 而不是 toolkit：项目的 AST 守护要求 HTTP 只出现在适配层，
工具层只做参数校验与结果渲染。这里不引入第三方依赖：urllib + 正则。

安全边界：
- 只允许 http/https；
- 默认拒绝 localhost / 环回 / 私网 / 链路本地 / 保留地址（防 SSRF 打内网面板）；
- 响应体硬上限 WEB_FETCH_MAX_BYTES，超时 WEB_FETCH_TIMEOUT；
- 只取文本，HTML 去 script/style/标签后返回，二进制内容拒绝。
"""
from __future__ import annotations

import gzip
import html
import io
import ipaddress
import re
import socket
import urllib.error
import urllib.request
from urllib.parse import urlparse

from memagent import settings


class WebFetchError(Exception):
    """抓取失败（参数/网络/内容类型）：由工具层转成 ToolError 回填给模型。"""


_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_BREAK_RE = re.compile(r"</?(?:br|p|div|li|tr|h[1-6]|section|article|header|footer)\b[^>]*>",
                       re.IGNORECASE)
_SPACE_RE = re.compile(r"[ \t\f\v]+")
_BLANK_RE = re.compile(r"\n{3,}")


def _assert_public_host(host: str) -> None:
    """拒绝内网/环回/保留地址。DNS 多答案全部检查，任一命中即拒绝。"""
    if not host:
        raise WebFetchError("URL 缺少主机名")
    lowered = host.lower().strip(".")
    if lowered in ("localhost",) or lowered.endswith(".localhost") or lowered.endswith(".local"):
        raise WebFetchError("已拒绝：不允许抓取本机/局域网地址")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as exc:
        raise WebFetchError(f"域名解析失败：{host}（{exc}）") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_multicast or ip.is_reserved or ip.is_unspecified):
            raise WebFetchError(f"已拒绝：{host} 解析到非公网地址 {ip}（防 SSRF）")


def _decode(body: bytes, content_type: str) -> str:
    charset = ""
    match = re.search(r"charset=([\w.-]+)", content_type or "", re.IGNORECASE)
    if match:
        charset = match.group(1)
    for enc in (charset, "utf-8", "gb18030", "latin-1"):
        if not enc:
            continue
        try:
            return body.decode(enc, errors="strict")
        except (LookupError, UnicodeDecodeError):
            continue
    return body.decode("utf-8", errors="replace")


def html_to_text(raw: str) -> tuple[str, str]:
    """HTML -> (title, 纯文本)。够用即可：去脚本/样式/注释/标签，保留段落换行。"""
    title_match = _TITLE_RE.search(raw)
    title = html.unescape(_TAG_RE.sub("", title_match.group(1))).strip() if title_match else ""
    text = _SCRIPT_RE.sub(" ", raw)
    text = _COMMENT_RE.sub(" ", text)
    text = _BREAK_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _SPACE_RE.sub(" ", text)
    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return title, _BLANK_RE.sub("\n\n", text).strip()


def fetch_text(url: str, max_chars: int | None = None,
               timeout: int | None = None) -> dict:
    """抓取一个公网 URL，返回 {url,status,title,text,truncated,content_type}。

    失败抛 WebFetchError（工具层转 ok=False）。只接受文本类响应；HTML 自动转纯文本。
    """
    raw_url = (url or "").strip()
    if not raw_url:
        raise WebFetchError("URL 不能为空")
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https"):
        raise WebFetchError("只允许 http/https URL")
    if not parsed.hostname:
        raise WebFetchError("URL 缺少主机名")
    _assert_public_host(parsed.hostname)

    limit_chars = max_chars or settings.WEB_FETCH_MAX_CHARS
    max_bytes = settings.WEB_FETCH_MAX_BYTES
    req = urllib.request.Request(raw_url, headers={
        "User-Agent": "memagent/1.8 (+local web_fetch)",
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout or settings.WEB_FETCH_TIMEOUT) as resp:
            status = getattr(resp, "status", 200)
            content_type = resp.headers.get("Content-Type", "")
            encoding = (resp.headers.get("Content-Encoding") or "").lower()
            raw = resp.read(max_bytes + 1)
            truncated_bytes = len(raw) > max_bytes
            if "gzip" in encoding:
                try:
                    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                        body = gz.read(max_bytes + 1)
                except (OSError, EOFError) as exc:
                    raise WebFetchError(f"gzip 解压失败：{exc}") from exc
                if len(body) > max_bytes:
                    truncated_bytes = True
                    body = body[:max_bytes]
            else:
                body = raw[:max_bytes]
    except urllib.error.HTTPError as exc:
        raise WebFetchError(f"HTTP {exc.code} {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise WebFetchError(f"网络请求失败：{exc}") from exc

    lower_type = (content_type or "").lower()
    if lower_type and not any(t in lower_type for t in
                              ("text/", "html", "json", "xml", "javascript")):
        raise WebFetchError(f"已拒绝：非文本响应（{content_type}）")

    text = _decode(body, content_type)
    title, plain = html_to_text(text) if ("html" in lower_type or "<html" in text[:500].lower()) \
        else ("", text.strip())
    truncated_chars = len(plain) > limit_chars
    if truncated_chars:
        plain = plain[:limit_chars]
    return {
        "url": raw_url,
        "status": status,
        "title": title,
        "text": plain,
        "truncated": truncated_bytes or truncated_chars,
        "content_type": content_type,
    }