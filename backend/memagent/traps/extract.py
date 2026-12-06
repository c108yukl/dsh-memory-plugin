"""负知识指纹抽取：把「踩过的坑」变成可精确匹配的标识符集合。

为什么不用向量
--------------
教训的价值在**具体标识符**：fts5vocab、WinError 2、端口 7890、memory.db-wal。
向量相似度会把「SQLite 索引损坏」和「Docker 镜像损坏」判成相似，而真正要命的是
「我当时就是被 fts5vocab 这个表坑过」。所以指纹是确定性字符串规则：命中即命中，
不命中即不命中，不做语义近似，也不依赖嵌入模型是否可用（离线/无向量库也能用）。

六类指纹（统一去重、限长 120、按首次出现顺序）
1. 反引号标识符 / 代码片段：反引号包住的东西就是「用户特意圈出来的具体物」
2. SQL 关键字组合与 SQLite 报错短语：CREATE VIRTUAL TABLE、database is locked
3. 异常名：OperationalError / DatabaseError / WinError / FileNotFoundError
4. 错误码与端口：winerror:2 / errno:2 / http:404 / port:7890
5. 文件路径：盘符路径、绝对路径、带已知后缀的相对路径（分隔符归一为 /）
6. 库内部符号：fts5vocab / docid / rowid / mtime / autoincrement / .db-wal

边界：宁可漏抽，不可乱抽
------------------------
指纹在 match 阶段是 OR 查询，一个高频泛词（如 "update"）会命中所有教训、把注入
预算挤满。所以规则只收「几乎不可能是普通叙述」的形态：多词 SQL 短语、异常类名、
带分隔符的路径、带数字的错误码、反引号圈出的内容。普通中文/英文词一律不收。
"""
from __future__ import annotations

import re

MAX_FINGERPRINT = 120
MAX_FINGERPRINTS = 60

#: 反引号内容（不许跨行；代码块里的长命令也能整体作为一个指纹）
_BACKTICK_RE = re.compile(r"`([^`\n]{1,120})`")

#: SQL 关键字组合 / SQLite 报错短语。只收多词、几乎不会出现在叙述里的组合。
_SQL_PHRASES = (
    "create virtual table", "create table", "create index", "create trigger",
    "drop table", "alter table", "insert or replace", "insert or ignore",
    "pragma table_info", "on conflict", "group by", "order by", "left join",
    "inner join", "union all", "with recursive", "savepoint", "external content",
    "no such table", "no such column", "no such function",
    "database is locked", "database disk image is malformed",
    "unique constraint failed", "malformed match expression",
    "cannot start a transaction within a transaction",
)
_SQL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(" + "|".join(p.replace(" ", r"\s+") for p in _SQL_PHRASES)
    + r")(?![A-Za-z0-9_])", re.I)

#: 异常名：Python 真异常都以大写开头且以 Error/Exception/Warning 结尾
_EXC_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning|Exit))\b")

#: 错误码：WinError 2 / errno: 2 / 错误码 404 / code=-101
_CODE_RE = re.compile(
    r"(?:\b(?P<tag>WinError|winerror|errno|Errno|ERROR|error)\b"
    r"|(?P<cjk>错误码|错误代码|返回码)"
    r"|\b(?P<code>code|Code)\b)\s*[:：=#]?\s*(?P<num>-?\d{1,5})(?![\d.])")

#: HTTP 状态码（和「通用错误码」分开：语义是「服务器说」而不是「系统报」）
_HTTP_RE = re.compile(r"(?:\bHTTP\b|\bhttp\b|\bstatus\b|状态码)\s*[:：=]?\s*([1-5]\d{2})(?![\d.])")

#: 端口：端口 7890 / port:7890 / port 7890
_PORT_RE = re.compile(r"(?:端口|\bport\b|\bPORT\b)\s*[:：=]?\s*(\d{2,5})(?!\d)")

#: host:port 形式（代理/本地服务最常见的写法）
_HOSTPORT_RE = re.compile(
    r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[?::1\]?)\s*:\s*(\d{2,5})(?!\d)", re.I)

#: Windows 盘符路径：允许空格（本仓库路径就带空格），遇中文/引号停
_WIN_PATH_RE = re.compile(r"\b([A-Za-z]:[\\/][A-Za-z0-9_.\\/ ()@#$%^&+={}\[\],~!\-]+)")

#: 绝对路径（/usr/local/... 或 ./a/b、../a/b）：不吞空格，够用且不误伤
_POSIX_PATH_RE = re.compile(r"(?<![\w./-])((?:/{1,2}|\.{1,2}/)[\w.@+-]+(?:/[\w.@+-]+)+)")

#: 带已知后缀的相对路径：tests/unit/test_x.py、data/memory.db
_REL_PATH_RE = re.compile(
    r"(?<![\w./-])((?:[\w.@+-]+/)+[\w.@+-]+\.(?:py|db|sqlite\d?|json|md|toml|ya?ml|txt|log|sh|ps1|bat|cfg|ini|env|lock))\b")

#: SQLite 内部符号（库内部名，普通叙述几乎不会出现）
_SQLITE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(fts5vocab|fts5|docid|rowid|mtime|autoincrement|content_rowid"
    r"|unindexed|journal_mode|sqlite_sequence|sqlite_master)(?![A-Za-z0-9_])", re.I)

#: SQLite 附属文件后缀（.db-wal / .db-shm / .db-journal）——保留点号以便整词命中
_DB_SUFFIX_RE = re.compile(r"(\.db-(?:wal|shm|journal))\b", re.I)

#: 路径归一后要去掉的尾部标点
_PATH_TAIL = " \t.,;:)]}】》。；，、！？!?"


def _norm_path(path: str) -> str:
    """路径归一：分隔符统一为 /、折叠重复斜杠、去掉尾部标点。"""
    text = (path or "").replace("\\", "/")
    text = re.sub(r"/{2,}", "/", text)
    return text.strip().rstrip(_PATH_TAIL)


def _iter_candidates(raw: str):
    """按固定顺序产出候选指纹（顺序即最终列表顺序，保证可复现）。"""
    for match in _BACKTICK_RE.finditer(raw):
        yield match.group(1)
    for match in _SQL_RE.finditer(raw):
        yield re.sub(r"\s+", " ", match.group(1).lower())
    for match in _EXC_RE.finditer(raw):
        yield match.group(1)
    for match in _CODE_RE.finditer(raw):
        tag = (match.group("tag") or "").lower()
        if tag.startswith("win"):
            yield "winerror:" + match.group("num")
        elif tag == "errno":
            yield "errno:" + match.group("num")
        else:
            yield "code:" + match.group("num")
    for match in _HTTP_RE.finditer(raw):
        yield "http:" + match.group(1)
    for match in _PORT_RE.finditer(raw):
        yield "port:" + match.group(1)
    for match in _HOSTPORT_RE.finditer(raw):
        yield "port:" + match.group(1)
    for match in _WIN_PATH_RE.finditer(raw):
        yield _norm_path(match.group(1))
    for match in _POSIX_PATH_RE.finditer(raw):
        yield _norm_path(match.group(1))
    for match in _REL_PATH_RE.finditer(raw):
        yield _norm_path(match.group(1))
    for match in _SQLITE_TOKEN_RE.finditer(raw):
        yield match.group(1).lower()
    for match in _DB_SUFFIX_RE.finditer(raw):
        yield match.group(1).lower()


def extract_fingerprints(text: str) -> list:
    """从一段文本抽指纹，返回去重后的字符串列表（最多 60 条）。

    纯函数、无 IO、无状态：同一段文本永远得到同一组指纹（顺序也稳定）——这是
    「指纹可复现」的前提：索引昨天建、查询今天跑，两边必须能对账。
    """
    if not text:
        return []
    raw = str(text)
    seen, out = set(), []
    for candidate in _iter_candidates(raw):
        token = re.sub(r"\s+", " ", str(candidate or "")).strip().strip('"\'')
        if len(token) > MAX_FINGERPRINT:
            token = token[:MAX_FINGERPRINT].rstrip()
        if len(token) < 2 or not any(ch.isalnum() for ch in token):
            continue
        key = token.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(token)
        if len(out) >= MAX_FINGERPRINTS:
            break
    return out
