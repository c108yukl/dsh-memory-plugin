"""从语义记忆里挖掘「可验证的断言」，自动生成探针候选。

为什么需要它
------------
探针能治好「记忆过期」，但手工写探针要求人先意识到哪条记忆可验证。真正
可持续的做法是让系统自己读记忆：版本号、主机名、CPU 线程数、显卡、磁盘占用、
明确路径、环境变量开关、以及「本机没有装 X」这类断言，都有确定的本地检查方式。
本模块只做「提取 + 去重 + 生成候选」，执行仍交给 core.run_all——探针执行路径
保持唯一。

安全边界
--------
- **只收可判真假的断言**：教程/经验（lesson/practice）、带「经常/可能」的概率
  表述、远程主机的版本、含占位符的路径一律跳过；宁可漏，不可把「某台远程机器
  是 node 22」写成「本机是 node 22」。
- **绝不因为低置信就跳过**：低置信恰恰是最该验证的；source 字段保留事实 id，
  人能看到这条探针是从哪句话长出来的。
- **幂等**：探针名由 target 决定；重跑分析只更新自动生成的探针（origin=autogen），
  不碰手工/seed 探针。已有同类探针时返回 covered，不制造重复巡检。
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from typing import Iterable

from memagent.core.clock import now_iso

from .core import DEFAULT_TTL, ENTITY, list_probes, register, touch_analyzed

AUTOGEN_PREFIX = "自动·"
AUTOGEN_ORIGIN = "autogen"
MAX_CANDIDATES = 40
MAX_PATH_CANDIDATES = 12
MAX_PATHS_PER_FACT = 2

#: 这些信任级别的事实是「人说/工具量/探针证过」，不做关系白名单也值得验。
STRONG_TRUST = frozenset({"user_direct", "tool_stdout", "probe_verified"})

#: 关系名里出现这些词，说明它本身就是在陈述环境状态。
CLAIM_RELATION_HINTS = (
    "版本", "操作系统", "主机名", "主机", "显卡", "显存", "cpu", "内存",
    "路径", "存放位置", "安装位置", "安装方式", "目录", "磁盘", "空间状态",
    "环境变量", "端口", "监听", "服务",
)
ENV_RELATIONS = frozenset({"env_state", "fact", "状态", "环境状态"})

#: 远程上下文标记：同一句话里的版本/硬件可能是另一台机器的。路径规则不看它
#: （本地盘符路径不可能是远程 Linux 的 /root），版本/OS/CPU/GPU 规则一定要看。
REMOTE_MARKERS = (
    "ssh 主机", "ssh主机", "远程主机", "远程服务器", "跳板机", "y 上",
    "root@", "/root/", "debian 13", "远程机器",
)

#: 工具名 -> (正则, 版本命令)。命令只读且不改变系统状态。
_TOOL_SPECS = {
    "python": (r"python", "python"),
    "node": (r"node(?:\.js)?", "node"),
    "git": (r"git", "git"),
    "java": (r"java", "java"),
    "ffmpeg": (r"ffmpeg", "ffmpeg -version"),
    "uv": (r"uv", "uv"),
    "dsh": (r"dsh", "dsh"),
    "npm": (r"npm", "npm"),
    "pnpm": (r"pnpm", "pnpm"),
    "pwsh": (r"pwsh", "pwsh"),
    "powershell": (r"powershell", "powershell"),
    "go": (r"go", "go"),
    "rustc": (r"rustc", "rustc"),
    "gcc": (r"gcc", "gcc"),
    "cargo": (r"cargo", "cargo"),
}

_VERSION_RE = {
    tool: re.compile(
        r"(?i)\b" + token + r"\b(?:\s*(?:版本|version))?\s*(?:[:=]|为|是)?\s*"
        r"v?(\d+(?:\.\d+)*(?:\.x)?)"
        r"(?:\s*[（(]\s*v?(\d+(?:\.\d+){1,3})\s*[）)])?")
    for tool, (token, _cmd) in _TOOL_SPECS.items()
}

_STANDALONE_VERSION_RE = re.compile(
    r"^\s*v?(\d+(?:\.\d+){1,3}(?:-[0-9A-Za-z.]+)?)")
_OS_RE = re.compile(
    r"(?i)windows\s*(\d+)[^。；\n]{0,40}?build\s*(\d+(?:\.\d+){1,2})")
_HOST_RE = re.compile(
    r"(?i)(?:主机名|hostname|计算机名)\s*[:：]?\s*([A-Za-z0-9][A-Za-z0-9_-]{2,})")
_CPU_RE = re.compile(r"(?i)(\d+)\s*核\s*(\d+)\s*线程")
_GPU_RE = re.compile(
    r"(?i)\b(?:nvidia\s+)?(?:geforce\s+)?(rtx|gtx|radeon)\s*(\d{3,4})"
    r"(?:\s*(ti|super|laptop|mobile))?")
_GPU_MEM_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*(mib|gib|gb|mb)")
_DISK_RE = re.compile(r"([A-Za-z])\s*盘[^0-9；;。\n]{0,12}?(\d{1,3}(?:\.\d+)?)\s*%")
_DRIVE_PATH_RE = re.compile(r"(?<![A-Za-z0-9+.-])([A-Za-z]:[\\/])")
_ENV_SET_RE = re.compile(
    r"\b([A-Z][A-Z0-9_]{2,})\b[^。；\n]{0,16}?(已设置|未设置|已定义|未定义)")
_ENV_SET_RE_2 = re.compile(
    r"(已设置|未设置|已定义|未定义)[^。；\n]{0,10}?\b([A-Z][A-Z0-9_]{2,})\b")
_ABSENT_CMD_RE = re.compile(r"无\s*([A-Za-z][A-Za-z0-9_./-]*)")
_NOT_INSTALLED_RE = re.compile(r"(?:未安装|没有安装|没装)\s*([A-Za-z][A-Za-z0-9_./-]*)")

#: 只把已知工具名变成 command_exists 探针，避免从「无 xyz」里生成垃圾检查。
KNOWN_COMMANDS = frozenset({
    "gcc", "g++", "cl", "clang", "cargo", "go", "rustc", "docker", "kubectl",
    "ffprobe", "magick", "convert", "yarn", "bun", "deno", "jq", "gh",
    "git-lfs", "node-gyp", "cmake", "make", "ninja", "nvcc", "uv", "uvicorn",
})

_RULE_ORDER = {
    "version": 0, "os_build": 1, "hostname": 2, "cpu_threads": 3,
    "gpu_name": 4, "gpu_memory": 5, "disk_usage": 6, "env_var": 7,
    "command_absent": 8, "path_exists": 9, "llm": 50,
}
_RULE_LABEL = {
    "version": "版本", "os_build": "系统版本", "hostname": "主机名",
    "cpu_threads": "CPU 线程", "gpu_name": "GPU 型号", "gpu_memory": "GPU 显存",
    "disk_usage": "磁盘占用", "env_var": "环境变量", "command_absent": "命令缺失",
    "path_exists": "路径存在", "llm": "LLM 分析",
}


def _norm(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _preview(value: str, limit: int = 80) -> str:
    text = _norm(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _is_remote(value: str) -> bool:
    low = str(value or "").lower()
    return any(marker in low for marker in REMOTE_MARKERS)


def _relation_is_claim(relation: str) -> bool:
    low = (relation or "").lower()
    if low in ENV_RELATIONS:
        return True
    return any(hint in (relation or "").lower() for hint in CLAIM_RELATION_HINTS)


def _eligible(fact: dict) -> bool:
    entity = _norm(fact.get("entity"))
    relation = _norm(fact.get("relation"))
    trust = _norm(fact.get("trust")).lower()
    if not _norm(fact.get("value")):
        return False
    if entity == ENTITY or "本机探针" in entity:
        return False          # 探针自己写出的事实是观测结果，不是待验断言
    if trust in STRONG_TRUST:
        return True
    return _relation_is_claim(relation)


def _reason(fact: dict, why: str) -> str:
    trust = _norm(fact.get("trust")) or "unknown"
    return f"记忆 #{fact.get('id')}（{trust}）{why}：{_preview(fact.get('value'))}"


def _fact_id(fact: dict) -> int:
    try:
        return int(fact.get("id") or 0)
    except (TypeError, ValueError):
        return 0


def _merge_candidate(bucket: dict, candidate: dict, fact: dict) -> None:
    """同一 (kind,target) 只留一条；合并来源，必要时升级期望值。"""
    key = candidate["_key"]
    current = bucket.get(key)
    if current is None:
        bucket[key] = candidate
        return
    ids = set(current.get("sourceIds") or [])
    ids.add(_fact_id(fact))
    current["sourceIds"] = sorted(i for i in ids if i)
    if candidate["rule"] != current["rule"]:
        current["sourceIds"] = sorted(i for i in ids if i)
        return
    # 版本越具体越好（24.17.0 优于 24），显卡显存 MiB 量法优于 8GB 标称，
    # 其余规则以新事实为准（语义库按 id 递增，新事实通常更新）。
    better = False
    if candidate["rule"] == "version":
        better = (candidate["expect"].count("."), len(candidate["expect"])) > \
                 (current["expect"].count("."), len(current["expect"]))
    elif candidate["rule"] == "gpu_memory":
        better = ("mib" in candidate["expect"].lower()
                  and "mib" not in current["expect"].lower())
    elif candidate["rule"] not in ("path_exists",):
        better = _fact_id(fact) >= max(current.get("sourceIds") or [0])
    if better:
        current["expect"] = candidate["expect"]
        current["reason"] = candidate["reason"]


def _version_candidates(fact: dict) -> list:
    value = _norm(fact.get("value"))
    if not value or _is_remote(value):
        return []
    found = []
    for tool, regex in _VERSION_RE.items():
        match = regex.search(value)
        if not match:
            continue
        raw = match.group(2) or match.group(1)
        version = raw.strip().lower().lstrip("v")
        if version.endswith(".x"):
            version = version[:-2]
        if not re.search(r"\d", version):
            continue
        found.append({
            "name": f"{AUTOGEN_PREFIX}{tool} 版本",
            "kind": "cmd_version",
            "target": _TOOL_SPECS[tool][1],
            "expect": version,
            "ttlSeconds": DEFAULT_TTL,
            "rule": "version",
            "reason": _reason(fact, f"声称 {tool} {version}"),
            "sourceIds": [_fact_id(fact)],
            "_key": ("cmd_version", _TOOL_SPECS[tool][1].strip().lower()),
        })
    if found:
        return found

    # 版本单独成句的事实：entity/relation 说明工具（如「git / 版本」= 2.54.0）。
    hay = (_norm(fact.get("entity")) + " " + _norm(fact.get("relation"))).lower()
    tool = None
    for name in _TOOL_SPECS:
        if re.search(r"\b" + re.escape(name) + r"\b", hay):
            tool = name
            break
    if tool is None:
        return []
    match = _STANDALONE_VERSION_RE.match(value)
    if not match:
        return []
    version = match.group(1).strip().lower().lstrip("v")
    return [{
        "name": f"{AUTOGEN_PREFIX}{tool} 版本",
        "kind": "cmd_version",
        "target": _TOOL_SPECS[tool][1],
        "expect": version,
        "ttlSeconds": DEFAULT_TTL,
        "rule": "version",
        "reason": _reason(fact, f"声称 {tool} 版本 {version}"),
        "sourceIds": [_fact_id(fact)],
        "_key": ("cmd_version", _TOOL_SPECS[tool][1].strip().lower()),
    }]


def _os_candidate(fact: dict):
    value = _norm(fact.get("value"))
    if _is_remote(value):
        return None
    match = _OS_RE.search(value)
    if not match:
        return None
    release, build = match.group(1), match.group(2)
    return {
        "name": f"{AUTOGEN_PREFIX}Windows 版本",
        "kind": "os_version",
        "target": "",
        "expect": build,
        "ttlSeconds": 86400,
        "rule": "os_build",
        "reason": _reason(fact, f"声称 Windows {release} build {build}"),
        "sourceIds": [_fact_id(fact)],
        "_key": ("os_version", ""),
    }


def _hostname_candidate(fact: dict):
    value = _norm(fact.get("value"))
    if _is_remote(value):
        return None
    match = _HOST_RE.search(value)
    if not match:
        return None
    host = match.group(1).strip().lower()
    return {
        "name": f"{AUTOGEN_PREFIX}主机名",
        "kind": "hostname",
        "target": "",
        "expect": host,
        "ttlSeconds": 86400,
        "rule": "hostname",
        "reason": _reason(fact, f"声称主机名 {host}"),
        "sourceIds": [_fact_id(fact)],
        "_key": ("hostname", ""),
    }


def _cpu_candidate(fact: dict):
    value = _norm(fact.get("value"))
    if _is_remote(value):
        return None
    match = _CPU_RE.search(value)
    if not match:
        return None
    threads = int(match.group(2))
    return {
        "name": f"{AUTOGEN_PREFIX}CPU 线程数",
        "kind": "cpu_count",
        "target": "",
        "expect": str(threads),
        "ttlSeconds": 86400,
        "rule": "cpu_threads",
        "reason": _reason(fact, f"声称 {match.group(1)} 核 {threads} 线程"),
        "sourceIds": [_fact_id(fact)],
        "_key": ("cpu_count", ""),
    }


def _gpu_memory_from_region(region: str):
    for match in _GPU_MEM_RE.finditer(region):
        unit = match.group(2).lower()
        before = region[max(0, match.start() - 10):match.start()]
        after = region[match.end():match.end() + 8]
        context = (before + after).lower()
        if "内存" in after and "显存" not in after:
            continue              # 「16GB 内存」不是显存
        if unit in ("gb", "gib") and "显存" not in context and "vram" not in context:
            continue              # 标称 8GB 只认显存/VRAM 语境
        number = match.group(1)
        suffix = "MiB" if unit in ("mib",) else ("GiB" if unit in ("gib",) else "GB")
        return f"{number}{suffix}"
    return None


def _gpu_candidates(fact: dict) -> list:
    value = _norm(fact.get("value"))
    if _is_remote(value):
        return []
    out = []
    match = _GPU_RE.search(value)
    if match:
        brand = match.group(1).upper()
        suffix = (match.group(3) or "").strip()
        name = f"{brand} {match.group(2)}"
        if suffix:
            name += " " + suffix.title()
        out.append({
            "name": f"{AUTOGEN_PREFIX}GPU 型号",
            "kind": "gpu_info",
            "target": "name",
            "expect": name,
            "ttlSeconds": 86400,
            "rule": "gpu_name",
            "reason": _reason(fact, f"声称显卡 {name}"),
            "sourceIds": [_fact_id(fact)],
            "_key": ("gpu_info", "name"),
        })
        memory = _gpu_memory_from_region(value[match.start():match.start() + 120])
        if memory:
            out.append({
                "name": f"{AUTOGEN_PREFIX}GPU 显存",
                "kind": "gpu_info",
                "target": "memory.total",
                "expect": memory,
                "ttlSeconds": 86400,
                "rule": "gpu_memory",
                "reason": _reason(fact, f"声称显存 {memory}"),
                "sourceIds": [_fact_id(fact)],
                "_key": ("gpu_info", "memory.total"),
            })
    if not out and "显存" in _norm(fact.get("relation")):
        memory = _GPU_MEM_RE.search(value)
        if memory:
            unit = memory.group(2).lower()
            suffix = "MiB" if unit == "mib" else ("GiB" if unit == "gib" else "GB")
            out.append({
                "name": f"{AUTOGEN_PREFIX}GPU 显存",
                "kind": "gpu_info",
                "target": "memory.total",
                "expect": f"{memory.group(1)}{suffix}",
                "ttlSeconds": 86400,
                "rule": "gpu_memory",
                "reason": _reason(fact, f"声称显存 {memory.group(1)}{suffix}"),
                "sourceIds": [_fact_id(fact)],
                "_key": ("gpu_info", "memory.total"),
            })
    return out


def _disk_candidates(fact: dict) -> list:
    value = _norm(fact.get("value"))
    if _is_remote(value):
        return []
    out = []
    for match in _DISK_RE.finditer(value):
        drive = match.group(1).upper()
        percent = match.group(2)
        out.append({
            "name": f"{AUTOGEN_PREFIX}{drive} 盘用量",
            "kind": "disk_usage",
            "target": f"{drive}:",
            "expect": percent,
            "ttlSeconds": 1800,
            "rule": "disk_usage",
            "reason": _reason(fact, f"声称 {drive} 盘已用 {percent}%"),
            "sourceIds": [_fact_id(fact)],
            "_key": ("disk_usage", f"{drive}:".lower()),
        })
    return out


def _path_allowed(fact: dict) -> bool:
    entity = _norm(fact.get("entity"))
    relation = _norm(fact.get("relation"))
    trust = _norm(fact.get("trust")).lower()
    if entity == ENTITY or "本机探针" in entity:
        return False
    if any(hint in relation.lower() for hint in CLAIM_RELATION_HINTS):
        return True
    if trust in STRONG_TRUST:
        return True
    return _relation_is_claim(relation)


def _extract_paths(value: str) -> list:
    out, seen = [], set()
    for match in _DRIVE_PATH_RE.finditer(value):
        start = match.start(1)
        i = match.end()
        while i < len(value):
            ch = value[i]
            if ord(ch) < 128 and (ch.isalnum() or ch in " ._-\\/:"):
                i += 1
            else:
                break
        raw = value[start:i].strip().rstrip(" .,;:")
        if len(raw) < 4 or not _DRIVE_PATH_RE.match(raw):
            continue
        if any(ch in raw for ch in '*?<>|"'):
            continue
        if i < len(value) and value[i] in "*?<>|…":
            continue              # 占位符/通配符（如 projects\\**.jsonl）
        if "..." in raw or "…" in raw:
            continue
        key = raw.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(raw)
    return out


def _path_candidates(fact: dict, remaining: int) -> list:
    if remaining <= 0 or not _path_allowed(fact):
        return []
    value = _norm(fact.get("value"))
    out = []
    for path in _extract_paths(value)[:MAX_PATHS_PER_FACT]:
        normalized = path.lower()
        tail = normalized.rstrip("\\/").replace("/", "\\").split("\\")[-1] or "根目录"
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:6]
        out.append({
            "name": f"{AUTOGEN_PREFIX}路径 {tail[:24]} #{digest}",
            "kind": "path_exists",
            "target": path,
            "expect": "exists",
            "ttlSeconds": DEFAULT_TTL,
            "rule": "path_exists",
            "reason": _reason(fact, "提到路径"),
            "sourceIds": [_fact_id(fact)],
            "_key": ("path_exists", normalized),
        })
        if len(out) >= remaining:
            break
    return out


def _env_candidates(fact: dict) -> list:
    value = _norm(fact.get("value"))
    if _is_remote(value):
        return []
    matches = []
    for regex, order in ((_ENV_SET_RE, (1, 2)), (_ENV_SET_RE_2, (2, 1))):
        for match in regex.finditer(value):
            name = match.group(order[0])
            state = match.group(order[1])
            matches.append((name, state))
    out = []
    for name, state in matches:
        unset = state in ("未设置", "未定义")
        out.append({
            "name": f"{AUTOGEN_PREFIX}环境变量 {name}",
            "kind": "env_var",
            "target": name,
            "expect": "unset" if unset else "set",
            "ttlSeconds": DEFAULT_TTL,
            "rule": "env_var",
            "reason": _reason(fact, f"声称 {name} {state}"),
            "sourceIds": [_fact_id(fact)],
            "_key": ("env_var", name),
        })
    return out


def _command_candidates(fact: dict) -> list:
    value = _norm(fact.get("value"))
    if _is_remote(value):
        return []
    names = []
    for match in _ABSENT_CMD_RE.finditer(value):
        names.extend(re.split(r"[/、,，\s]+", match.group(1)))
    for match in _NOT_INSTALLED_RE.finditer(value):
        names.extend(re.split(r"[/、,，\s]+", match.group(1)))
    out, seen = [], set()
    for raw in names:
        name = raw.strip().lower()
        if not name or name in seen or name not in KNOWN_COMMANDS:
            continue
        seen.add(name)
        out.append({
            "name": f"{AUTOGEN_PREFIX}命令 {name} 不存在",
            "kind": "command_exists",
            "target": name,
            "expect": "missing",
            "ttlSeconds": 86400,
            "rule": "command_absent",
            "reason": _reason(fact, f"声称没有安装 {name}"),
            "sourceIds": [_fact_id(fact)],
            "_key": ("command_exists", name),
        })
    return out


def _active_facts(conn, limit: int | None = None) -> list:
    """读 active 语义事实，按 id 升序返回。

    limit 非空时只取「最近 limit 条」（SQL 按 id 倒序取再翻转）：分片分析的
    工作预算必须能挡住「库很大但只写 1 条候选」时仍全表扫描 + 逐片调模型，
    同时优先看最新事实（它们更接近当前环境）。默认 None = 全量，向后兼容。
    """
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='semantic'").fetchone()
    except sqlite3.Error:
        return []
    if not exists:
        return []
    cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(semantic)")}
    trust = "trust" if "trust" in cols else "'unknown'"
    sql = (f"SELECT id,entity,relation,value,confidence,{trust} AS trust"
           " FROM semantic WHERE status='active' ORDER BY id")
    if limit is not None:
        sql += " DESC LIMIT ?"
        rows = list(conn.execute(sql, (max(0, int(limit)),)).fetchall())
        rows.reverse()
        return [dict(row) for row in rows]
    rows = conn.execute(sql).fetchall()
    return [dict(row) for row in rows]


def _probe_key(kind: str, target: str):
    return (str(kind or "").lower(), str(target or "").strip().lower())


def _existing_index(probes: Iterable[dict]) -> dict:
    index = {}
    for probe in probes:
        index.setdefault(_probe_key(probe.get("kind"), probe.get("target")), probe)
    return index


def active_facts(conn, *, limit: int | None = None) -> list:
    """公开读取入口：status=active 的语义事实（不含摘要/归档）。

    limit 非空时只读最近 limit 条（按 id 倒序取、升序返回），供分片分析在
    「扫描预算」内做增量分析；默认 None = 全量，保持旧调用方语义。
    """
    return _active_facts(conn, limit=limit)


def _candidates_from_eligible(eligible: list, *, limit: int = MAX_CANDIDATES) -> dict:
    """从一批已过滤事实提取规则候选；分片分析也复用这一条路径。

    返回 {candidates, eligible, available}：
    - eligible 是输入事实里真正适合做探针的数量；
    - available 是去重后的候选总数（截断前），分片合并时用于统计；
    - candidates 里带内部 _key，交给 plan_candidates/apply_planned 使用。
    """
    bucket, path_count = {}, 0
    for fact in eligible:
        for candidate in _version_candidates(fact):
            _merge_candidate(bucket, candidate, fact)
        for candidate in (_os_candidate(fact), _hostname_candidate(fact),
                          _cpu_candidate(fact)):
            if candidate:
                _merge_candidate(bucket, candidate, fact)
        for candidate in _gpu_candidates(fact):
            _merge_candidate(bucket, candidate, fact)
        for candidate in _disk_candidates(fact):
            _merge_candidate(bucket, candidate, fact)
        for candidate in _env_candidates(fact):
            _merge_candidate(bucket, candidate, fact)
        for candidate in _command_candidates(fact):
            _merge_candidate(bucket, candidate, fact)
        for candidate in _path_candidates(fact, MAX_PATH_CANDIDATES - path_count):
            _merge_candidate(bucket, candidate, fact)
            path_count += 1

    candidates = list(bucket.values())
    candidates.sort(key=lambda c: (_RULE_ORDER.get(c["rule"], 99), c["name"].lower()))
    available = len(candidates)
    if limit is not None:
        candidates = candidates[:max(1, int(limit))]
    return {"candidates": candidates, "eligible": len(eligible), "available": available}


def candidates_from_facts(facts, *, limit: int = MAX_CANDIDATES) -> dict:
    """从任意事实列表提取规则候选（不读库、不校验已有探针）。

    sharded 分析按分片调用它；单次分析的 path 上限只作用于当前这一片，
    最终由调用方按 (kind,target) 全局合并，不会因为分片漏掉路径项。
    """
    eligible = [fact for fact in facts if _eligible(fact)]
    return _candidates_from_eligible(eligible, limit=limit)


def _clean_candidate(candidate: dict) -> dict:
    return {k: v for k, v in candidate.items() if not k.startswith("_")}


def plan_candidates(conn, candidates: list) -> tuple[list, list, list]:
    """把候选对到现有探针：返回 (可写候选, 已覆盖候选, 见到的 autogen id 列表)。

    规则与旧 analyze 完全一致：同类手写/seed 探针优先（covered），同类自动
    探针更新（update），没有才 create。返回的 autogen id 用于在分析完成后刷新
    last_analyzed_at——即使本轮没有改动，也说明「这一轮看见它了」。
    """
    existing = _existing_index(list_probes(conn))
    actionable, covered, seen = [], [], []
    for candidate in candidates:
        item = dict(candidate)
        key = item.get("_key") or _probe_key(item.get("kind"), item.get("target"))
        item["_key"] = key
        probe = existing.get(key)
        item["action"] = "create"
        if probe is not None:
            item["existingId"] = int(probe.get("id") or 0)
            item["existingName"] = probe.get("name") or ""
            if probe.get("origin") == AUTOGEN_ORIGIN:
                seen.append(int(probe.get("id") or 0))
                same = (_norm(probe.get("expect")) == _norm(item.get("expect"))
                        and _norm(probe.get("name")) == _norm(item.get("name")))
                item["action"] = "covered" if same else "update"
            else:
                item["action"] = "covered"
                item["coveredBy"] = "manual"
        if item["action"] == "covered":
            # 不重复追加同一句说明（候选可能先从 shard 合并过一次）。
            note = (f"已有同类探针 #{item.get('existingId')} "
                    f"{item.get('existingName')}")
            if note not in str(item.get("reason") or ""):
                item["reason"] = (str(item.get("reason") or "") + "；" + note).lstrip("；")
            covered.append(_clean_candidate(item))
        else:
            actionable.append(item)
    return actionable, covered, sorted(set(i for i in seen if i))


def apply_planned(conn, candidates: list, *, analyzed_at: str = "") -> dict:
    """登记 plan_candidates 的结果，并刷新所有被看见的自动探针时间戳。

    与 analyze()/apply() 的差别：候选已经由分片分析构造好（可能混有 LLM 项），
    这里不再重新扫描记忆。返回 {applied, covered, seen, analyzedAt}。
    """
    actionable, covered, seen = plan_candidates(conn, candidates)
    at = analyzed_at or now_iso()
    applied = []
    for candidate in actionable:
        name = candidate.get("existingName") if candidate.get("action") == "update" else ""
        name = name or candidate["name"]
        # update 时保留旧 source：同一探针可能先后被不同事实/分片提出，来源链
        # 不应因为一次重分析而丢掉更早的证据。
        source_ids = [str(i) for i in candidate.get("sourceIds") or [] if str(i)]
        if candidate.get("action") == "update" and candidate.get("existingId"):
            row = conn.execute("SELECT source FROM probe WHERE id=?",
                               (int(candidate["existingId"]),)).fetchone()
            old_ids = [x.strip() for x in str(row[0] if row else "").split(",") if x.strip()]
            source_ids = sorted(set(old_ids) | set(source_ids),
                                key=lambda x: int(x) if x.isdigit() else 0)
        if candidate.get("action") == "create":
            # name 唯一：不同 (kind,target) 的候选若撞上已有探针名，追加稳定短哈希
            # 改名，绝不能因为重名把手工探针更新成自动项。
            clash = conn.execute("SELECT id FROM probe WHERE name=?", (name,)).fetchone()
            if clash is not None:
                digest = hashlib.sha1(
                    (str(candidate.get("kind") or "") + "|"
                     + str(candidate.get("target") or "") + "|" + name).encode("utf-8")
                ).hexdigest()[:6]
                name = (name[:70] + " #" + digest) if len(name) > 70 else name + " #" + digest
        probe_id = register(
            conn, name, candidate["kind"], candidate.get("target") or "",
            candidate.get("expect") or "",
            ttl_seconds=int(candidate.get("ttlSeconds") or DEFAULT_TTL),
            source=",".join(source_ids),
            origin=AUTOGEN_ORIGIN, analyzed_at=at)
        applied.append({
            "id": probe_id, "name": name, "kind": candidate["kind"],
            "target": candidate.get("target") or "",
            "expect": candidate.get("expect") or "",
            "action": candidate.get("action") or "create",
            "sourceIds": candidate.get("sourceIds") or [],
            "analyzedAt": at,
        })
    for probe_id in seen:
        touch_analyzed(conn, probe_id, at)
    return {"applied": applied, "covered": covered, "seen": seen, "analyzedAt": at}


def analyze(conn, *, limit: int = MAX_CANDIDATES) -> dict:
    """分析语义记忆，返回探针候选（不写库）。

    返回结构（驼峰，直接给 DSH 插件）：
      analyzed: {facts, eligible}
      candidates: [{name,kind,target,expect,ttlSeconds,rule,reason,sourceIds,action,existing...}]
      covered: 已有同类探针而跳过的候选（含 existingId/existingName）
      stats: {candidates, available, covered, rules}
    """
    facts = _active_facts(conn)
    built = candidates_from_facts(facts, limit=limit)
    actionable, covered, _seen = plan_candidates(conn, built["candidates"])

    rules = {}
    for candidate in actionable:
        rules[candidate["rule"]] = rules.get(candidate["rule"], 0) + 1
    clean = [_clean_candidate(candidate) for candidate in actionable]
    return {
        "generatedAt": now_iso(),
        "analyzed": {"facts": len(facts), "eligible": built["eligible"]},
        "candidates": clean,
        "covered": covered,
        "stats": {
            "candidates": len(clean), "available": built["available"],
            "covered": len(covered), "rules": rules,
        },
    }


def apply(conn, *, limit: int = MAX_CANDIDATES) -> dict:
    """分析并登记候选；只更新 origin=autogen 的同类探针，不动手工探针。

    返回 analyze() 的完整结果，多一个 applied 列表与 stats.applied。
    重复调用幂等：第二次应全部进 covered（除非事实变了）。
    """
    report = analyze(conn, limit=limit)
    applied = []
    for candidate in report["candidates"]:
        name = candidate["name"]
        if candidate.get("action") == "update" and candidate.get("existingName"):
            # 名字算法升级时也要更新同一条，而不是留下旧探针 + 新建一条。
            name = candidate["existingName"]
        existing_row = conn.execute("SELECT id FROM probe WHERE name=?", (name,)).fetchone()
        actual_action = "update" if existing_row else "create"
        probe_id = register(
            conn, name, candidate["kind"], candidate["target"], candidate["expect"],
            ttl_seconds=int(candidate.get("ttlSeconds") or DEFAULT_TTL),
            source=",".join(str(i) for i in candidate.get("sourceIds") or []),
            origin=AUTOGEN_ORIGIN, analyzed_at=now_iso())
        applied.append({
            "id": probe_id, "name": name, "kind": candidate["kind"],
            "target": candidate["target"], "expect": candidate["expect"],
            "action": actual_action,
            "sourceIds": candidate.get("sourceIds") or [],
        })
    report["applied"] = applied
    report["stats"]["applied"] = len(applied)
    report["stats"]["created"] = sum(1 for row in applied if row["action"] == "create")
    report["stats"]["updated"] = sum(1 for row in applied if row["action"] == "update")
    return report


def dumps(report: dict) -> str:
    """给 CLI 用的稳定 JSON。"""
    return json.dumps(report, ensure_ascii=False, indent=1)
