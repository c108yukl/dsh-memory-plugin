"""最小外发过滤器：只有「本机可验证的环境断言」才允许进入维护模型请求。

为什么必须本地先筛
------------------
分片分析会把记忆事实拼进维护模型的提示词。长期记忆里除环境状态外，还躺着个人
偏好、身份、私密关系、凭据和用户目录路径——请求一旦发出就不可撤回。这里采用
**默认拒绝**的白名单：

1. 关系名必须命中环境词表（版本 / OS / 主机名 / CPU / GPU / 磁盘 / 环境变量 /
   端口 / 命令），个人偏好、身份、家庭关系等关系名直接拒绝；
2. 值里必须真的能抽出一条可被本机只读检查验证的断言，抽不出来就不外发；
3. 外发内容只含「来源 id + 关系 + 断言片段 + 可信度」——**entity 一律不发送**
   （可能是昵称、人名或私密分组），断言片段再做路径 / 邮箱 / 密钥 / 长 token /
   手机号脱敏。

规则分析（autogen）仍在本地读全部事实，因此少送不会降低确定性探针的覆盖率；
LLM 只负责在安全子集上补充候选。宁可漏掉一条候选，也不能把私人内容送出去。

接口
----
select_env_facts(facts) -> list[dict]：可外发事实的安全副本（id/relation/claims/trust）
render_fact_line(item) -> str：拼进提示词的一行
external_text(fact) -> str：单条事实最终会外发的文本（空串 = 拒绝外发），供测试/审计
"""
from __future__ import annotations

import re

from .autogen import REMOTE_MARKERS
from .core import ENTITY

#: 单条事实外发文本的字符上限（与旧 FACT_VALUE_CHARS 同量级）。
MAX_TEXT_CHARS = 320
#: 单条断言片段的字符上限。
MAX_CLAIM_CHARS = 160
#: 单条事实最多带几条断言片段。
MAX_CLAIMS = 6

#: 关系名白名单（小写包含匹配）。刻意不包含「偏好 / 身份 / 关系 / 路径 / 地址」
#: 这类可能承载私人信息的关系；宁可漏送，不可外发。
_ENV_RELATION_HINTS = (
    # 版本 / 运行时 / 工具
    "版本", "version", "运行时", "runtime", "安装", "已装", "软件", "工具", "命令",
    # 操作系统
    "操作系统", "系统版本", "os", "内核", "kernel", "windows", "linux",
    # 主机
    "主机名", "计算机名", "hostname", "电脑名", "computer name",
    # 硬件
    "cpu", "处理器", "线程", "核心", "内存", "memory",
    "显卡", "显存", "gpu", "vram", "图形处理器", "nvidia",
    "磁盘", "盘符", "硬盘", "空间", "disk", "storage", "存储",
    # 环境变量 / 端口
    "环境变量", "env", "端口", "监听", "服务",
    # 通用环境状态
    "环境", "env_state", "状态", "fact",
)

#: 关系名/实体名里出现这些词，整条事实拒绝外发（连关系名都不发）。
_PRIVATE_RELATION_WORDS = (
    "喜欢", "偏好", "讨厌", "反感", "习惯", "身份", "生日", "年龄", "住址",
    "地址", "手机", "电话", "邮箱", "密码", "口令", "密钥", "凭据", "证件",
    "账号", "账户", "银行卡", "身份证", "护照", "家人", "老婆", "老公",
    "妻子", "丈夫", "女朋友", "男朋友", "朋友", "孩子", "父亲", "母亲",
    "私密", "秘密", "联系人", "聊天", "token", "api_key", "apikey",
    "secret", "password", "passwd", "authorization", "cookie", "session",
)

#: 断言片段里出现这些词也丢弃该片段（防止正则的有限上下文把私人文字带出去）。
#: 刻意不含 token/password 等词：环境变量名本身可能叫 HF_TOKEN，只有「是否设置」
#: 是安全的，真正的值由 _scrub 兜底。
_PRIVATE_CLAIM_WORDS = (
    "喜欢", "偏好", "讨厌", "反感", "习惯", "身份", "生日", "年龄", "住址",
    "地址", "手机号", "电话", "邮箱", "密码", "口令", "密钥", "凭据", "证件",
    "账号", "账户", "银行卡", "身份证", "护照", "家人", "老婆", "老公",
    "妻子", "丈夫", "女朋友", "男朋友", "孩子", "父亲", "母亲", "私密",
    "秘密", "联系人", "聊天记录",
)

# ---- 断言片段的正则 ----------------------------------------------------------
# 全部设计成「短匹配」：不允许跨句、不允许大段模糊上下文，避免把人物/私事一起
# 圈进片段。版本、硬盘、GPU 显存等模式都带明确的单位/工具名。

_VERSION_RE = re.compile(
    r"(?i)\b(?:python3?|node(?:\.js)?|git|java|ffmpeg|uv|dsh|npm|pnpm|pwsh|"
    r"powershell|go|rustc|gcc|cargo|cuda|nvidia-smi)\b"
    r"(?:\s*(?:版本|version))?\s*(?:[:=：]|为|是)?\s*v?\d+(?:\.\d+)*(?:\.x)?")
_STANDALONE_VERSION_RE = re.compile(
    r"^\s*v?\d+(?:\.\d+){1,3}(?:-[0-9A-Za-z.]+)?\s*$")
_OS_RE = re.compile(
    r"(?i)\b(?:windows|linux|macos|darwin|ubuntu|debian|centos|wsl)\s*\d+")
_BUILD_RE = re.compile(r"(?i)\bbuild\s*\d+(?:\.\d+){1,2}\b")
_HOSTNAME_RE = re.compile(
    r"(?i)(?:主机名|计算机名|hostname|computer\s*name)\s*[:：]?\s*"
    r"([A-Za-z0-9][A-Za-z0-9_.-]{1,})")
_HOSTNAME_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,}$")
_CPU_RE = re.compile(r"(?i)\d+\s*核\s*\d+\s*线程|\d+\s*(?:个)?(?:逻辑)?\s*"
                     r"(?:cpu|核心|cores?|threads?|线程)")
_CPU_VALUE_RE = re.compile(r"^\d{1,4}(?:\s*(?:核|线程|个逻辑CPU|logical\s*cpu|"
                           r"cores?|threads?))?$")
_GPU_NAME_RE = re.compile(
    r"(?i)\b(?:nvidia\s+)?(?:geforce\s+)?(?:rtx|gtx|radeon|arc)\s*"
    r"\d{3,4}(?:\s*(?:ti|super|laptop|mobile))?")
_GPU_MEM_RE = re.compile(r"(?i)\b\d+(?:\.\d+)?\s*(?:mib|gib|gb|mb)\b")
_GPU_MEM_VALUE_RE = re.compile(
    r"(?i)^\d+(?:\.\d+)?\s*(?:mib|gib|gb|mb)$")
_DISK_RE = re.compile(
    r"(?i)([A-Za-z])\s*盘(?:符)?(?:空间|占用|已用|使用率)?\s*[:：]?\s*"
    r"\d{1,3}(?:\.\d+)?\s*%")
_DISK_VALUE_RE = re.compile(r"^\d{1,3}(?:\.\d+)?\s*%$")
#: 环境变量断言只允许「变量名 + 状态词」之间的分隔符：不允许任意上下文，
#: 否则 OPENAI_API_KEY=sk-xxx 已设置 里的密钥会被当成「上下文」一起带出去。
_ENV_RE = re.compile(
    r"\b[A-Z][A-Z0-9_]{2,}\b\s*(?:状态)?\s*[:：=]?\s*"
    r"(?:已设置|未设置|已定义|未定义)")
_ENV_RE_2 = re.compile(
    r"(?:已设置|未设置|已定义|未定义)\s*(?:状态)?\s*[:：=]?\s*"
    r"\b[A-Z][A-Z0-9_]{2,}\b")
_ABSENT_CMD_RE = re.compile(
    r"(?i)(?:未安装|没有安装|没装|未装|无)\s*[A-Za-z][A-Za-z0-9_./+-]*")

# ---- 脱敏 -------------------------------------------------------------------
_SCRUB_RULES = (
    # password=xxx / token: xxx 之类先把值抹掉，避免「键名保留、值外泄」。
    (re.compile(r"(?i)\b(password|passwd|pwd|token|secret|api[_-]?key|"
                r"access[_-]?key|authorization)\b\s*[:=：]\s*\S+"),
     r"\1=[已脱敏]"),
    (re.compile(r"(?i)\b(?:sk|pk|ghp|gho|ghu|ghs|github_pat|xox[baprs]|akia)"
                r"[-_a-z0-9]{6,}\b"), "[密钥已脱敏]"),
    (re.compile(r"[A-Za-z]:[\\/][^\s，。；;、,)\]}]*"), "[路径已脱敏]"),
    (re.compile(r"(?i)(?:/home/|/users/|~/|\\\\[^\\\s]+\\)[^\s，。；;、,)\]}]*"),
     "[路径已脱敏]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[邮箱已脱敏]"),
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[号码已脱敏]"),
    (re.compile(r"\b[A-Za-z0-9+/_-]{40,}={0,2}\b"), "[令牌已脱敏]"),
)

def _norm(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _has_hint(text: str, hints) -> bool:
    low = (text or "").lower()
    return any(hint in low for hint in hints)


def _relation_allowed(relation: str) -> bool:
    return _has_hint(relation, _ENV_RELATION_HINTS)


def _contains_any(text: str, words) -> bool:
    low = (text or "").lower()
    return any(word in low for word in words)


def _is_remote(value: str) -> bool:
    low = (value or "").lower()
    return any(marker in low for marker in REMOTE_MARKERS)


def _scrub(text: str) -> str:
    """抹掉路径/邮箱/密钥/长 token/手机号；顺序从具体到泛化。"""
    out = str(text or "")
    for pattern, replacement in _SCRUB_RULES:
        out = pattern.sub(replacement, out)
    return out


def _claim_ok(claim: str) -> str:
    """片段级安全闸：长度、私密词、脱敏后再确认还有内容。"""
    claim = _norm(claim)
    if not claim or len(claim) > MAX_CLAIM_CHARS:
        return ""
    if _contains_any(claim, _PRIVATE_CLAIM_WORDS):
        return ""
    claim = _norm(_scrub(claim))
    if len(claim) < 2:
        return ""
    return claim


def _standalone_claim(value: str, relation: str) -> str:
    """「entity/relation 说明工具、value 只写值」的短事实（如 git | 版本 | 2.54.0）。"""
    if _has_hint(relation, ("版本", "version")) and _STANDALONE_VERSION_RE.match(value):
        return value
    if _has_hint(relation, ("操作系统", "系统版本", "os", "内核", "kernel")):
        if re.fullmatch(r"(?i)(?:windows|linux|macos|darwin)\s*\d+(?:\.\d+){0,2}",
                        value) or re.fullmatch(r"\d+(?:\.\d+){1,3}", value):
            return value
    if _has_hint(relation, ("主机名", "计算机名", "hostname", "电脑名",
                            "computer name")) and _HOSTNAME_VALUE_RE.match(value):
        return value
    if _has_hint(relation, ("cpu", "处理器", "线程", "核心")) and _CPU_VALUE_RE.match(value):
        return value
    if _has_hint(relation, ("显卡", "显存", "gpu", "vram", "图形处理器")) \
            and _GPU_MEM_VALUE_RE.match(value):
        return value
    if _has_hint(relation, ("磁盘", "盘符", "硬盘", "空间", "disk", "storage", "存储")) \
            and _DISK_VALUE_RE.match(value):
        return value
    return ""


def env_claims(fact: dict) -> list:
    """抽出一条事实里可外发的环境断言片段；返回空列表表示整条不应外发。"""
    relation = _norm(fact.get("relation"))
    value = _norm(fact.get("value"))
    if not value or _is_remote(value):
        return []
    claims = []
    patterns = [_VERSION_RE, _OS_RE, _BUILD_RE, _HOSTNAME_RE, _CPU_RE,
                _GPU_NAME_RE, _GPU_MEM_VALUE_RE, _DISK_RE, _ENV_RE,
                _ENV_RE_2, _ABSENT_CMD_RE]
    # 显存/内存的「数字+单位」只在硬件关系下才算环境断言，避免把磁盘剩余
    # 空间的「22.1GB」误当成显存送出去。
    if _has_hint(relation, ("显存", "显卡", "gpu", "vram", "内存", "memory")):
        patterns.append(_GPU_MEM_RE)
    for pattern in patterns:
        for match in pattern.finditer(value):
            claims.append(match.group(0))
    standalone = _standalone_claim(value, relation)
    if standalone:
        claims.append(standalone)
    out, seen = [], set()
    for raw in claims:
        claim = _claim_ok(raw)
        if not claim:
            continue
        key = claim.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(claim)
        if len(out) >= MAX_CLAIMS:
            break
    return out


def safe_env_fact(fact: dict) -> dict | None:
    """把一条事实转换成可外发副本；不属于「本机可验证环境断言」时返回 None。"""
    entity = _norm(fact.get("entity"))
    relation = _norm(fact.get("relation"))
    if entity == ENTITY or "本机探针" in entity:
        return None              # 探针自身观测是结果，不是待验断言
    if _contains_any(entity, _PRIVATE_RELATION_WORDS):
        return None
    if _contains_any(relation, _PRIVATE_RELATION_WORDS):
        return None
    if not _relation_allowed(relation):
        return None
    claims = env_claims(fact)
    if not claims:
        return None
    # Simple version facts often store the tool as the entity and only the
    # version in the value. Preserve the known tool name, never the raw entity.
    tool = entity.lower()
    if tool in {"python", "python3", "node", "node.js", "git", "uv", "npm", "pnpm",
                "java", "ffmpeg", "dsh", "pwsh", "powershell", "go", "rustc", "gcc", "cargo"}:
        claims = [f"{tool} {claim}" if _STANDALONE_VERSION_RE.fullmatch(claim) else claim
                  for claim in claims]
    try:
        fact_id = int(fact.get("id") or 0)
    except (TypeError, ValueError):
        fact_id = 0
    if fact_id <= 0:
        return None
    return {
        "id": fact_id,
        "relation": _norm(_scrub(relation))[:80],
        "claims": claims,
        "trust": _norm(fact.get("trust")) or "unknown",
    }


def select_env_facts(facts) -> list:
    """批量筛出可外发事实（保持输入顺序）。"""
    out = []
    for fact in facts or []:
        item = safe_env_fact(fact)
        if item is not None:
            out.append(item)
    return out


def render_fact_line(item: dict) -> str:
    """提示词里的一行：#id + 关系 + 断言片段 + 可信度。"""
    text = "；".join(item.get("claims") or [])
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "…"
    return (f"#{int(item.get('id') or 0)}\t{item.get('relation') or ''}"
            f" | {text} | {item.get('trust') or 'unknown'}")


def external_text(fact: dict) -> str:
    """单条事实最终会外发的文本；空串 = 被本地闸门拒绝。"""
    item = safe_env_fact(fact)
    return render_fact_line(item) if item is not None else ""
