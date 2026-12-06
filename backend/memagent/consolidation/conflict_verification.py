"""Local evidence used by the Agent conflict action."""
from __future__ import annotations

import re
from pathlib import Path
from subprocess import TimeoutExpired

from memagent.probes.autogen import KNOWN_COMMANDS, _TOOL_SPECS, candidates_from_facts
from memagent.probes.kinds import KINDS

_PERSONAL = re.compile(
    r"偏好|喜欢|讨厌|习惯|风格|回应方式|称呼|身份|生日|preference|prefers?|dislikes?|habit|style|identity|instruction",
    re.I,
)
_PATH_RELATION = re.compile(r"路径|目录|文件|地址|path|directory|file|location", re.I)
_SINGLE_PROBES = {"cmd_version", "cpu_count", "os_version", "hostname"}
_VERSION_COMMANDS = KNOWN_COMMANDS | {command for _, command in _TOOL_SPECS.values()}
_VERSION = re.compile(r"(?<![\d.])\d+(?:\.\d+){1,4}(?![\d.])")


def requires_user(*relations: str) -> bool:
    return any(_PERSONAL.search(relation or "") for relation in relations)


def _local_path(value: str) -> Path | None:
    value = value.strip().strip('"`')
    if (value.startswith(("//", "\\\\")) or len(value) > 1024
            or any(ch in value for ch in "\n\r\x00*?<>|")):
        return None
    path = Path(value)
    return path if path.is_absolute() else None


def _path_exists(path: Path) -> bool:
    try:
        path.stat()
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _single_probe(fact):
    candidates = candidates_from_facts([{
        "id": fact.id, "entity": fact.entity, "relation": fact.relation, "value": fact.value,
        "confidence": fact.confidence, "trust": "user_direct",
    }])["candidates"]
    supported = [c for c in candidates if c["kind"] in _SINGLE_PROBES]
    return supported[0] if len(supported) == 1 else None


def verify_conflict(old, new) -> tuple[str, str]:
    """Choose a side only when a read-only observation distinguishes them."""
    if requires_user(old.relation, new.relation):
        return "", "个人偏好或指令请由用户裁决"
    if old.validity_context or new.validity_context:
        return "", "两条事实有适用条件，需要先确认核验场景"
    if (old.entity.casefold(), old.relation.casefold()) != (new.entity.casefold(), new.relation.casefold()):
        return "", "两条记录的实体或字段不同，需要进一步核实"
    try:
        paths = (_local_path(old.value), _local_path(new.value))
        if _PATH_RELATION.search(old.relation) and all(paths):
            old_ok, new_ok = map(_path_exists, paths)
            note = "本机路径检查：旧路径%s，新路径%s" % (
                "存在" if old_ok else "不存在", "存在" if new_ok else "不存在")
        else:
            a, b = _single_probe(old), _single_probe(new)
            if not a or not b or (a["kind"], a["target"]) != (b["kind"], b["target"]):
                return "", "没有找到可以同时核验两条说法的本机证据"
            kind, target = a["kind"], a["target"]
            if kind == "cmd_version" and target not in _VERSION_COMMANDS:
                return "", "此命令没有可用的版本核验"
            if kind == "cmd_version":
                status, observed = KINDS[kind](target, "", 5)
                versions = _VERSION.findall(observed) if status == "ok" else []
                if not versions:
                    return "", "本机命令未返回可核验的版本"
                old_ok, new_ok = (c["expect"].lower().lstrip("v") == versions[0] for c in (a, b))
            else:
                checks = [KINDS[kind](target, c["expect"], 5) for c in (a, b)]
                old_ok, new_ok = (status == "ok" for status, _ in checks)
                observed = checks[1][1]
            note = f"本机探针 {kind}，观察值 {str(observed)[:120]}"
    except (OSError, RuntimeError, ValueError, TimeoutExpired):
        return "", "本机核验未完成，请确认路径权限或运行环境"
    if old_ok == new_ok:
        return "", note + "。当前证据不足以区分两个值"
    return ("keep-old" if old_ok else "accept-new"), note
