"""分片分析记忆 -> 探针：在最小外发与有限预算下安全分析任意规模的语义库。

三条硬边界
----------
1. **最小外发**：模型请求先在本地过 privacy 白名单，只送「本机可验证的环境断言」
   （版本 / OS / 主机名 / CPU / GPU / 磁盘 / 环境变量 / 命令）。个人偏好、身份、
   私密关系、凭据、用户目录路径不出本机；工具名仅从白名单映射，原始实体名不发送。
   确定性规则仍在本地读全部 active 事实，因此少送不影响规则候选的覆盖。
2. **状态语义可区分**：合法空数组 = 「空候选」而不是错误；JSON 非法、部分候选
   被丢弃、维护通道不可用、调用预算耗尽各有独立状态，不能混成一个 error。
3. **预算分离**：limit 只是「最多写多少条候选」，不是扫描预算；扫描条数
   （scan_limit）、分片数（max_shards）、模型调用次数（max_llm_calls）是独立的
   工作预算，避免 limit=1 仍全库扫描并逐片调模型。

回收安全
--------
只有「覆盖完整」——没有被扫描/分片预算截断、LLM 未请求或每次分片分析都成功
（ok/empty/skipped）——才允许按 stale_days 自动归档长期未见的自动探针。部分分片
失败、LLM 不可用或候选被部分丢弃时只合并重复项，不做按时间回收；手工/seed 探针
在任何路径下都不会被自动归档（只归档 origin=autogen）。回收只标记不删除。

每次分析写 probe_analysis_run / probe_analysis_shard 审计行，probe 行记录
created_at / updated_at / last_analyzed_at / archived_at，供面板回答「什么时候
分析的、这条探针多久没被看见了」。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Iterable

from memagent import settings, token_usage
from memagent.adapters import llm
from memagent.core.clock import iso_to_ts, now_iso, now_ts

from . import privacy
from .autogen import (AUTOGEN_ORIGIN, AUTOGEN_PREFIX, KNOWN_COMMANDS,
                      _TOOL_SPECS, _clean_candidate, _norm, _probe_key,
                      active_facts, apply_planned, candidates_from_facts,
                      plan_candidates)
from .core import DEFAULT_TTL, archive_probe, list_probes
from .kinds import KIND_NEEDS_TARGET, KINDS
from .schema import (add_shard, ensure_tables, finalize_run, finish_shard,
                     latest_run, list_runs, new_run)

DEFAULT_SHARD_MAX = getattr(settings, "PROBE_ANALYSIS_SHARD_MAX", 500)
DEFAULT_SHARD_CHARS = getattr(settings, "PROBE_ANALYSIS_SHARD_CHARS", 48000)
DEFAULT_MAX_CANDIDATES = getattr(settings, "PROBE_ANALYSIS_MAX_CANDIDATES", 100)
DEFAULT_USE_LLM = bool(getattr(settings, "PROBE_ANALYSIS_LLM", True))
DEFAULT_STALE_DAYS = int(getattr(settings, "PROBE_RECYCLE_STALE_DAYS", 0) or 0)


def _env_int(name: str, default: int, low: int, high: int) -> int:
    """预算类常量的环境变量入口（settings.py 以后补同名配置时也兼容）。"""
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


#: 扫描预算：一次分析最多看多少条 active 事实（0 = 不限）。默认 1000：库再大也只
#: 做「最近事实」的增量窗口，同时把模型调用天然限制在少数分片内。被截断时覆盖率
#: 不完整，本轮不会按 stale 自动归档（见 analyze_sharded 的 coverage）。
DEFAULT_SCAN_LIMIT = getattr(
    settings, "PROBE_ANALYSIS_SCAN_LIMIT",
    _env_int("MEMAGENT_PROBE_ANALYSIS_SCAN_LIMIT", 1000, 0, 200000))
#: 分片预算：一次分析最多处理多少片（0 = 不限）。shard_max 调小后不会无限跑。
DEFAULT_MAX_SHARDS = getattr(
    settings, "PROBE_ANALYSIS_MAX_SHARDS",
    _env_int("MEMAGENT_PROBE_ANALYSIS_MAX_SHARDS", 12, 0, 500))
#: 模型调用预算：一次分析最多调用维护通道几次（0 = 不调用，负数/None 用默认）。
#: 默认 6 次：定期维护是后台任务，不能因为分片多就把成本放大到不可控。
DEFAULT_MAX_LLM_CALLS = getattr(
    settings, "PROBE_ANALYSIS_MAX_LLM_CALLS",
    _env_int("MEMAGENT_PROBE_ANALYSIS_MAX_LLM_CALLS", 6, 0, 500))

#: 分片 LLM 状态里哪些算「这一片分析完整」：ok/empty/skipped 都没有失败，也没有
#: 被预算截断。unavailable/disabled 只在整轮开关层出现，不会由 _llm_shard 返回。
LLM_SUCCESS_STATES = frozenset({"ok", "empty", "skipped", "reused"})
LLM_BENIGN_STATES = frozenset(LLM_SUCCESS_STATES | {"disabled", "unavailable"})

FACT_VALUE_CHARS = 320
LLM_MAX_PER_SHARD = 20
_BAD_TARGET = re.compile(r"[<>*?|\"…]|https?://", re.I)
#: LLM 只能生成「已登记的安全命令」：cmd_version 会真的 exec 目标，不能让
#: 模型自由发明目标或附加参数（例如 python -c ...）。
_SAFE_COMMANDS = frozenset(_TOOL_SPECS) | frozenset(KNOWN_COMMANDS) | frozenset({
    "python3", "pip", "pip3", "pythonw", "py",
})
_COMMAND_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_LOCAL_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})

_KIND_HINTS = {
    "cmd_version": "target=命令名（如 python / node / git），expect=版本子串",
    "path_exists": "target=本机绝对路径，expect=exists/missing",
    "file_hash": "target=本机文件路径，expect=sha256 前缀（可空）",
    "port_listening": "target=端口或 host:port，expect=listening/closed",
    "git_branch": "target=仓库目录（空=当前目录），expect=分支名",
    "env_var": "target=环境变量名，expect=set/unset",
    "hostname": "target=空，expect=主机名（小写）",
    "os_version": "target=空，expect=platform.version() 的 build 子串",
    "cpu_count": "target=空，expect=逻辑 CPU 数",
    "gpu_info": "target=name 或 memory.total，expect=型号/显存",
    "disk_usage": "target=盘符（如 C:），expect=已用百分比，允许正负 5pp",
    "command_exists": "target=命令名，expect=exists/missing",
}
_KIND_TTL = {
    "disk_usage": 1800,
    "cmd_version": DEFAULT_TTL,
    "path_exists": DEFAULT_TTL,
    "file_hash": DEFAULT_TTL,
    "port_listening": 300,
    "git_branch": DEFAULT_TTL,
    "env_var": DEFAULT_TTL,
    "command_exists": 86400,
    "hostname": 86400,
    "os_version": 86400,
    "cpu_count": 86400,
    "gpu_info": 86400,
}

_LLM_SYSTEM = (
    "你是记忆系统的探针设计器。你的任务是从给出的本机环境断言里找出可以被本地"
    "只读检查验证真假的断言，并输出结构化探针候选。只输出 JSON，不输出解释、"
    "Markdown 围栏或多余文字。"
)

_LLM_PROMPT = """下面是从长期记忆库中**本地筛选并脱敏**后的本机环境断言（每行一条）。
这些行只包含可被本机只读探针验证的环境信息（版本 / OS / 主机名 / CPU / GPU /
磁盘 / 环境变量 / 命令）；不要尝试还原或推测被省略的人名、路径、账号等未提供的信息。

请找出其中可以被本机只读探针验证的断言，生成探针候选。

可用 kind（不能用其它值）：
{kinds}

硬性要求：
1. 只输出一个 JSON 数组，不要 Markdown 围栏、不要解释。每项字段：
   name / kind / target / expect / ttlSeconds / reason / sourceFactIds。
2. kind 必须是上面列出的值；需要 target 的 kind 必须给 target。
3. sourceFactIds 必须引用下面真实出现过的事实编号（整数数组），不要编造。
4. 忽略远程主机（ssh/跳板机/远程服务器）、概率表述、URL、占位符路径；不要为
   未出现在行里的事实编写探针。
5. 同一 (kind,target) 只输出一次；每片最多 {max_items} 条。
6. expect 用探针可比较的短字符串；版本尽量精确，磁盘百分比不带 %。
7. 没有可验证断言时输出空数组 []（这也是合法结果，不会被视为出错）。

环境事实（#{start_id}..#{end_id}，共 {count} 条；每行 = 编号 | 关系 | 断言片段 | 可信度）：
{facts}
"""

def _fact_line(fact: dict) -> str:
    """只用于分片字符预算估算；真正外发的行由 privacy.render_fact_line 生成。"""
    entity = _norm(fact.get("entity"))
    relation = _norm(fact.get("relation"))
    value = _norm(fact.get("value"))
    if len(value) > FACT_VALUE_CHARS:
        value = value[:FACT_VALUE_CHARS] + "…"
    trust = _norm(fact.get("trust")) or "unknown"
    return f"#{int(fact.get('id') or 0)}\t{entity} | {relation} | {value} | {trust}"


def _shards(facts: list, *, max_items: int, max_chars: int) -> list:
    """按条数 + 字符数把事实切成连续分片；每片至少一条，保持 id 顺序。"""
    max_items = max(1, int(max_items))
    max_chars = max(1000, int(max_chars))
    out, current, chars = [], [], 0
    for fact in facts:
        cost = len(_fact_line(fact)) + 2
        if current and (len(current) >= max_items or chars + cost > max_chars):
            out.append(current)
            current, chars = [], 0
        current.append(fact)
        chars += cost
    if current:
        out.append(current)
    return out


def _parse_llm_json(raw: str) -> list | None:
    """从模型输出里提取 JSON 数组；lenient 解析，但严格区分「坏输出」和「空结果」。

    返回 None = 输出不是合法 JSON 数组（invalid）；返回 [] = 合法空数组
    （模型明确表示「没有候选」，属于 ok 的一种，不能当错误）。容忍代码围栏和
    前后解释文字，但只接受顶层数组，或 {"probes": [...]} / {"candidates": [...]}。
    """
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*\x60\x60\x60$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict):
        for key in ("probes", "candidates"):
            wrapped = data.get(key)
            if isinstance(wrapped, list):
                return wrapped
        return None
    return data if isinstance(data, list) else None


def _safe_ttl(value, kind: str) -> int:
    default = int(_KIND_TTL.get(kind, DEFAULT_TTL))
    try:
        ttl = int(value)
    except (TypeError, ValueError):
        ttl = default
    return max(60, min(7 * 86400, ttl))


def _candidate_from_llm(item: dict, shard_ids: set[int]) -> dict | None:
    """校验 LLM 的一个候选；不合法直接丢弃（宁可少一条，不写坏探针）。"""
    if not isinstance(item, dict):
        return None
    kind = _norm(item.get("kind")).lower()
    if kind not in KINDS:
        return None
    target = _norm(item.get("target"))
    expect = _norm(item.get("expect"))
    if kind in KIND_NEEDS_TARGET and not target:
        return None
    if _BAD_TARGET.search(target):
        return None
    if kind == "cmd_version":
        cmd = target.lower()
        # 只允许已知安全命令的裸命令名；带参数/路径/管道的目标一律拒绝，
        # 因为 checker 会真的执行它。
        if not _COMMAND_RE.fullmatch(target) or cmd not in _SAFE_COMMANDS:
            return None
        target = cmd
    elif kind == "command_exists":
        target = target.lower()
        if not _COMMAND_RE.fullmatch(target):
            return None
    elif kind == "port_listening":
        # 探针只连本机端口；模型提议远程 host 一律视为越界。
        host = target.rsplit(":", 1)[0].strip("[]").lower() if ":" in target else ""
        if host not in _LOCAL_HOSTS:
            return None
    if kind in ("cmd_version", "os_version", "cpu_count", "gpu_info", "disk_usage",
                "hostname", "git_branch") and not expect:
        return None
    if kind == "port_listening" and expect and expect.lower() not in (
            "listening", "closed", "open", "down", "监听", "未监听"):
        return None
    if kind == "path_exists" and expect and expect.lower() not in (
            "exists", "missing", "存在", "不存在"):
        return None
    if kind == "env_var" and expect and expect.lower() not in (
            "set", "unset", "已设置", "未设置"):
        return None
    if kind == "command_exists" and expect and expect.lower() not in (
            "exists", "missing", "存在", "不存在"):
        return None
    if kind == "disk_usage":
        expect = expect.rstrip("%").strip()   # 模型常带 %；checker 只比较数字
    supplied_ids = item.get("sourceFactIds") or item.get("sourceIds") or []
    if not isinstance(supplied_ids, list):
        return None
    source_ids = []
    for raw in supplied_ids:
        if isinstance(raw, str) and re.fullmatch(r"#?[0-9]{1,15}", raw):
            raw = int(raw.lstrip("#"))
        if type(raw) is not int:
            continue
        fid = raw
        if fid in shard_ids and fid not in source_ids:
            source_ids.append(fid)
    if not source_ids:
        return None
    name = _norm(item.get("name"))
    if not name:
        name = f"{kind} {target or expect}"
    name = f"{AUTOGEN_PREFIX}LLM·{name}"
    if len(name) > 80:
        name = name[:77] + "…"
    reason = _norm(item.get("reason"))[:240]
    return {
        "name": name,
        "kind": kind,
        "target": target,
        "expect": expect,
        "ttlSeconds": _safe_ttl(item.get("ttlSeconds"), kind),
        "rule": "llm",
        "reason": f"LLM 分析记忆 #{','.join(str(i) for i in source_ids)}"
                  + (f"：{reason}" if reason else ""),
        "sourceIds": source_ids,
        "origin": AUTOGEN_ORIGIN,
        "_key": _probe_key(kind, target),
    }


def _merge_global(bucket: dict, candidate: dict) -> None:
    """跨分片合并候选：确定性规则优先于 LLM，来源 id 取并集。"""
    key = candidate.get("_key") or _probe_key(candidate.get("kind"), candidate.get("target"))
    candidate["_key"] = key
    current = bucket.get(key)
    if current is None:
        bucket[key] = candidate
        return
    ids = set(current.get("sourceIds") or []) | set(candidate.get("sourceIds") or [])
    current["sourceIds"] = sorted(i for i in ids if i)
    if current.get("rule") == "llm" and candidate.get("rule") != "llm":
        candidate["sourceIds"] = current["sourceIds"]
        bucket[key] = candidate
    elif current.get("rule") != "llm" and candidate.get("rule") == "llm":
        note = "也由 LLM 从相同事实提出"
        if note not in str(current.get("reason") or ""):
            current["reason"] = (str(current.get("reason") or "") + "；" + note).lstrip("；")


def _llm_shard(selected: list, *, max_candidates: int) -> tuple[list, str, str, int]:
    """对一片事实调用维护通道；返回 (候选, 状态, 错误文本, 实际外发条数)。

    状态：ok / empty（合法空数组）/ partial（部分候选被丢弃）/ invalid（输出不是
    合法 JSON 数组）/ error（通道异常或无文本）/ skipped（本地闸门后无可外发事实）。
    绝不抛异常；请求体只由 privacy 白名单渲染，绝不把原始事实直接拼进去。
    """
    sent = len(selected)
    if not selected:
        return [], "skipped", "", 0
    start_id = int(selected[0].get("id") or 0)
    end_id = int(selected[-1].get("id") or 0)
    try:
        kinds_text = "\n".join(
            f"- {kind}: {_KIND_HINTS.get(kind, '')}"
            + ("（target 必填）" if kind in KIND_NEEDS_TARGET else "")
            for kind in sorted(KINDS))
        prompt = _LLM_PROMPT.format(
            kinds=kinds_text, max_items=max(1, int(max_candidates)),
            start_id=start_id, end_id=end_id, count=sent,
            facts="\n".join(privacy.render_fact_line(f) for f in selected))
        raw = llm.maintenance_chat(
            prompt, system=_LLM_SYSTEM, temperature=0.1,
            # 合法空数组 [] 也是有效输出；只有「不是 JSON 数组」才触发 fallback。
            validate=lambda text: _parse_llm_json(text) is not None)
    except Exception as exc:
        return [], "error", f"{type(exc).__name__}: {exc}"[:300], sent
    if not raw:
        return [], "error", "维护通道未返回文本（未配置/网络失败/输出为空）", sent
    items = _parse_llm_json(raw)
    if items is None:
        return [], "invalid", "模型输出不是合法 JSON 数组", sent
    if not items:
        return [], "empty", "", sent
    shard_ids = {int(f.get("id") or 0) for f in selected}
    bucket, dropped = {}, 0
    for item in items:
        candidate = _candidate_from_llm(item, shard_ids)
        if candidate is None:
            dropped += 1
            continue
        _merge_global(bucket, candidate)
    if dropped:
        return list(bucket.values()), "partial", f"丢弃 {dropped} 条不合法候选", sent
    if len(items) >= max_candidates:
        return list(bucket.values()), "capped", "", sent
    return list(bucket.values()), "ok", "", sent


def _fact_fingerprints(selected, originals, max_candidates):
    # Include the effective model configuration and the exact text sent, but
    # exclude access counters, timestamps and secrets.
    namespace = (_LLM_SYSTEM, _LLM_PROMPT, sorted(_KIND_HINTS.items()), max_candidates,
                 settings.CLOUD_MAINT_URL, settings.CLOUD_MAINT_MODEL, settings.CLOUD_MAINT_PROTOCOL,
                 settings.CLOUD_FALLBACK_MODELS, settings.LOCAL_LLM)
    return {fact["id"]: hashlib.sha256(json.dumps(
        [namespace, privacy.render_fact_line(fact), originals[fact["id"]]],
        ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        for fact in selected}


def _cached_facts(conn, fingerprints):
    if not fingerprints:
        return {}
    cached = {}
    ids = list(fingerprints)
    for start in range(0, len(ids), 500):
        batch = ids[start:start + 500]
        for fid, fingerprint, payload in conn.execute(
                "SELECT fact_id,fingerprint,candidates FROM probe_analysis_fact WHERE fact_id IN ("
                + ",".join("?" for _ in batch) + ")", batch):
            if fingerprint != fingerprints[fid]:
                continue
            try:
                candidates = json.loads(payload)
                if all(all(fingerprints.get(source_id) == signature
                           for source_id, signature in candidate.pop("sourceFingerprints"))
                       for candidate in candidates):
                    cached[fid] = _clean_candidates(candidates)
            except (ValueError, TypeError, KeyError):
                continue
    return cached


def _remember_analysis(conn, selected, fingerprints, candidates, *, complete):
    by_id = {}
    for candidate in candidates:
        sources = candidate["sourceIds"]
        saved = {**_clean_candidate(candidate),
                 "sourceFingerprints": [(fid, fingerprints[fid]) for fid in sources]}
        for fid in sources:
            by_id.setdefault(fid, []).append(saved)
    conn.executemany("""INSERT INTO probe_analysis_fact VALUES (?,?,?)
        ON CONFLICT(fact_id) DO UPDATE SET fingerprint=excluded.fingerprint,candidates=excluded.candidates""",
        [(fid, fingerprints[fid], json.dumps(by_id.get(fid, []), ensure_ascii=False))
         for fid in (fact["id"] for fact in selected) if complete or fid in by_id])
    conn.commit()

def _clean_candidates(candidates: Iterable[dict]) -> list:
    return [_clean_candidate(c) for c in candidates]


def _rules(candidates: Iterable[dict]) -> dict:
    out = {}
    for candidate in candidates:
        rule = candidate.get("rule") or "llm"
        out[rule] = out.get(rule, 0) + 1
    return out


def _run_view(run: dict | None) -> dict | None:
    """把 schema 的下划线行转成插件驼峰契约（时间戳全部保留 ISO 字符串）。"""
    if not run:
        return None
    keys = {
        "id": "runId", "started_at": "startedAt", "finished_at": "finishedAt",
        "status": "status", "shard_size": "shardSize", "fact_count": "factCount",
        "shard_count": "shardCount", "eligible_count": "eligibleCount",
        "candidate_count": "candidateCount", "applied_count": "appliedCount",
        "llm_status": "llmStatus", "model": "model", "error": "error",
    }
    view = {out: run.get(src) for src, out in keys.items()}
    view["shards"] = []
    for shard in run.get("shards") or []:
        view["shards"].append({
            "index": int(shard.get("shard_index") or 0),
            "firstFactId": int(shard.get("first_fact_id") or 0),
            "lastFactId": int(shard.get("last_fact_id") or 0),
            "factCount": int(shard.get("fact_count") or 0),
            "status": shard.get("status") or "",
            "startedAt": shard.get("started_at") or "",
            "finishedAt": shard.get("finished_at") or "",
            "candidateCount": int(shard.get("candidate_count") or 0),
            "llmStatus": shard.get("llm_status") or "",
            "error": shard.get("error") or "",
        })
    return view


def latest_analysis(conn) -> dict | None:
    """最近一次分片分析（含分片时间戳）；没跑过返回 None。"""
    return _run_view(latest_run(conn))


def analysis_runs(conn, *, limit: int = 20) -> list:
    """最近 N 次分析运行（不含分片），用于面板显示历史。"""
    return [_run_view({**run, "shards": []}) for run in list_runs(conn, limit=limit)]


def reconcile_probes(conn, *, seen_keys=None, stale_days: int | None = None,
                     now: str = "", coverage_complete: bool = True) -> dict:
    """回收探针：合并重复 (kind,target)、归档长期未被分析看见的自动项。

    - 重复项：保留手工/seed（其次最老 id），**只归档 origin=autogen 的重复项**；
      全是手工探针的重复组一律不动。绝不物理删除，历史 env_state 事实仍能解释。
    - 长期未见：仅 origin=autogen、last_analyzed_at/created_at 超过 stale_days
      且本轮分析没有看见的项。按时间回收需要「本轮看见哪些」（seen_keys）和
      「覆盖完整」（coverage_complete）同时成立，否则只合并重复项。
    - 手写/seed 探针永远不会被自动归档（合并与按时间回收两条路径都不会）。
    """
    ensure_tables(conn)
    at = now or now_iso()
    requested = DEFAULT_STALE_DAYS if stale_days is None else int(stale_days)
    # 误归档一条还能跑的探针，比少回收一条的代价大得多：不知道本轮覆盖是否完整
    # 时（无 seen_keys / 分析被预算截断 / 分片失败 / LLM 不可用）一律只合并。
    if seen_keys is None:
        days, stale_blocked = 0, "no_seen_keys"
    elif not coverage_complete:
        days, stale_blocked = 0, "coverage_incomplete"
    elif requested <= 0:
        days, stale_blocked = 0, "stale_days_zero"
    else:
        days, stale_blocked = requested, ""
    rows = list_probes(conn, include_archived=True)
    active = [p for p in rows if not str(p.get("archived_at") or "")]
    groups: dict = {}
    for probe in active:
        key = _probe_key(probe.get("kind"), probe.get("target"))
        groups.setdefault(key, []).append(probe)

    archived, merged_sources = [], 0
    archived_ids = set()

    def _id_sort(values):
        return ",".join(sorted(set(str(v) for v in values if str(v).strip()),
                               key=lambda x: int(x) if x.isdigit() else 0))

    for key, group in groups.items():
        if len(group) < 2:
            continue
        # 保留项优先手工/seed，其次最老 id；重复项里只有 origin=autogen 的允许
        # 归档——全是手工探针的重复组不自动动（手工项永不被自动归档）。
        keeper = min(group, key=lambda p: (0 if p.get("origin") != AUTOGEN_ORIGIN else 1,
                                           int(p.get("id") or 0)))
        keeper_id = int(keeper.get("id") or 0)
        duplicates = [p for p in group
                      if int(p.get("id") or 0) != keeper_id
                      and p.get("origin") == AUTOGEN_ORIGIN]
        if not duplicates:
            continue
        ids = set()
        old_merged = set()
        for probe in group:
            ids.update(str(x).strip() for x in str(probe.get("source") or "").split(",")
                       if str(x).strip())
            old_merged.update(x.strip() for x in str(probe.get("merged_from") or "").split(",")
                              if x.strip())
        merged_ids = [str(p.get("id")) for p in duplicates]
        # 合并链取全组旧 merged_from 的并集，而不是只看保留项：重复项可能自己也
        # 是上一轮合并过的，丢掉它会切断历史。
        keep_merged = _id_sort(old_merged | set(merged_ids))
        for probe in duplicates:
            duplicate_id = int(probe.get("id") or 0)
            if archive_probe(conn, duplicate_id,
                             reason=f"合并到 #{keeper_id}（重复 {key[0]}:{key[1] or '-'}）",
                             merged_from=keep_merged):
                archived.append({"id": duplicate_id, "mergedInto": keeper_id,
                                 "kind": key[0], "target": key[1], "at": at})
                archived_ids.add(duplicate_id)
        conn.execute(
            "UPDATE probe SET source=?, merged_from=?, updated_at=? WHERE id=?",
            (",".join(sorted(ids, key=lambda x: int(x) if x.isdigit() else 0)),
             keep_merged, at, keeper_id))
        merged_sources += 1
    conn.commit()

    stale = []
    if days > 0:
        cutoff = now_ts() - days * 86400
        for probe in active:
            pid = int(probe.get("id") or 0)
            if pid in archived_ids or str(probe.get("archived_at") or ""):
                continue
            if probe.get("origin") != AUTOGEN_ORIGIN:
                continue              # 手写/seed 探针永不自动归档
            key = _probe_key(probe.get("kind"), probe.get("target"))
            if key in seen_keys:
                continue
            last = str(probe.get("last_analyzed_at") or probe.get("created_at") or "")
            if last and iso_to_ts(last) and iso_to_ts(last) < cutoff:
                if archive_probe(conn, pid,
                                 reason=f"连续 {days} 天未被分析看见（last_analyzed_at={last}）"):
                    stale.append({"id": pid, "kind": str(probe.get("kind") or ""),
                                  "target": str(probe.get("target") or ""), "at": at})
                    archived_ids.add(pid)
    return {
        "timestamp": at,
        "staleDays": days,
        "staleAllowed": days > 0,
        "staleBlockedReason": stale_blocked,
        "coverageComplete": bool(coverage_complete),
        "mergedGroups": merged_sources,
        "archived": archived,
        "staleArchived": stale,
        "archivedCount": len(archived) + len(stale),
    }

def _active_fact_count(conn) -> int:
    """active 语义事实总数（只读；缺表/异常时按 0 处理）。"""
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='semantic'").fetchone()
        if not exists:
            return 0
        row = conn.execute("SELECT COUNT(*) FROM semantic WHERE status='active'").fetchone()
        return int(row[0] or 0) if row is not None else 0
    except Exception:                  # noqa: BLE001 - 统计失败不能拖垮分析
        return 0


def _budget_view(*, candidate_limit: int, scan_limit: int, max_shards: int,
                 max_llm_calls: int, facts_scanned: int, shards_processed: int,
                 llm_calls_used: int) -> dict:
    """工作预算的显式快照（0 = 不限 / 不调用），让面板能解释「为什么没全扫」。"""
    return {
        "candidateLimit": int(candidate_limit),   # 候选写入上限（旧 limit 语义）
        "scanLimit": int(scan_limit),             # 事实扫描上限，0 = 不限
        "maxShards": int(max_shards),             # 分片处理上限，0 = 不限
        "maxLlmCalls": int(max_llm_calls),        # 模型调用上限，0 = 本轮不调用
        "factsScanned": int(facts_scanned),
        "shardsProcessed": int(shards_processed),
        "llmCallsUsed": int(llm_calls_used),
    }


def _coverage_view(*, want_llm: bool, llm_available: bool, llm_probe_skipped: bool,
                   llm_states: list, scan_truncated: bool, shard_truncated: bool,
                   facts_total: int, facts_scanned: int, shards_planned: int,
                   shards_processed: int, llm_calls_used: int,
                   llm_facts: int) -> dict:
    """覆盖率快照：complete=False 时禁止按 stale 自动归档（见 reconcile_probes）。

    「完整」= 没有被扫描/分片预算截断，且（若请求了 LLM）每一片都成功返回：
    ok / empty（合法空数组）/ skipped（本地白名单后无可外发事实）。LLM 不可用、
    输出非法、部分候选被丢弃、调用预算耗尽都算不完整。
    """
    counts: dict = {}
    for state in llm_states:
        counts[state] = counts.get(state, 0) + 1
    reasons = []
    if scan_truncated:
        reasons.append("scan_truncated")
    if shard_truncated:
        reasons.append("shard_truncated")
    if want_llm:
        if llm_probe_skipped:
            reasons.append("llm_call_budget")
        elif not llm_available:
            reasons.append("llm_unavailable")
        else:
            for state in ("budget", "invalid", "error", "partial", "capped"):
                if counts.get(state):
                    reasons.append(f"llm_{state}")
    # 没有可分析分片（空库）时不存在「没覆盖到的来源」，覆盖率按完整处理。
    if int(shards_planned) <= 0:
        reasons = []
    complete = not reasons
    return {
        "complete": complete,
        "staleAllowed": complete,
        "reasons": reasons,
        "factsTotal": int(facts_total),
        "factsScanned": int(facts_scanned),
        "scanTruncated": bool(scan_truncated),
        "shardsPlanned": int(shards_planned),
        "shardsProcessed": int(shards_processed),
        "shardsTruncated": bool(shard_truncated),
        "llmRequested": bool(want_llm),
        "llmAvailable": bool(llm_available),
        "llmCalls": int(llm_calls_used),
        "llmFacts": int(llm_facts),
        "llmStates": counts,
    }


@token_usage.scoped("probe", "probe.analysis")
def analyze_sharded(conn, *, apply: bool = False, limit: int | None = None,
                    shard_max: int | None = None, shard_chars: int | None = None,
                    use_llm: bool | None = None, reconcile: bool = True,
                    stale_days: int | None = None, scan_limit: int | None = None,
                    max_shards: int | None = None,
                    max_llm_calls: int | None = None) -> dict:
    """分片分析 active 语义事实，生成规则 + LLM 候选；可选写入并回收。

    - 默认 dry-run（apply=False）：仍会写分析运行/分片审计行，但不动 probe 表；
    - apply=True：走 autogen.apply_planned（不覆盖手工探针），可顺带 reconcile；
    - **limit 只是候选写入上限**，不是扫描预算；扫描条数、分片数、模型调用次数
      分别由 scan_limit / max_shards / max_llm_calls 控制（None = 默认值，
      scan_limit 与 max_shards 传 0 表示不限，max_llm_calls 传 0 表示本轮不调用）；
    - LLM 请求只含 privacy 白名单筛出的本机环境断言；合法空数组、非法 JSON、
      部分候选、通道异常分别记状态，规则候选始终照常生成；
    - reconcile 只有在 coverage.complete=True 时才按 stale_days 回收自动探针；
    - 返回值同时兼容旧 autogen 的字段（candidates/covered/stats/analyzed）。
    """
    ensure_tables(conn)
    max_candidates = int(limit or DEFAULT_MAX_CANDIDATES)
    max_candidates = max(1, min(500, max_candidates))
    shard_size = int(shard_max or DEFAULT_SHARD_MAX)
    shard_size = max(1, min(5000, shard_size))
    shard_chars = int(shard_chars or DEFAULT_SHARD_CHARS)
    shard_chars = max(4000, min(200000, shard_chars))
    want_llm = DEFAULT_USE_LLM if use_llm is None else bool(use_llm)

    scan_cap = DEFAULT_SCAN_LIMIT if scan_limit is None else int(scan_limit)
    scan_cap = max(0, scan_cap)
    shard_cap = DEFAULT_MAX_SHARDS if max_shards is None else int(max_shards)
    shard_cap = max(0, shard_cap)
    llm_call_cap = DEFAULT_MAX_LLM_CALLS if max_llm_calls is None else int(max_llm_calls)
    llm_call_cap = max(0, llm_call_cap)

    # 扫描预算：只取最近 scan_cap 条（多取一条用来判断是否被截断），把「库很大」
    # 变成「最近的增量窗口」；截断后 coverage 不完整，本轮不做按时间回收。
    facts_total = _active_fact_count(conn)
    fetch_limit = (scan_cap + 1) if scan_cap else None
    facts = active_facts(conn, limit=fetch_limit)
    scan_truncated = bool(scan_cap and len(facts) > scan_cap)
    if scan_truncated:
        facts = facts[-scan_cap:]
    shards_planned = _shards(facts, max_items=shard_size, max_chars=shard_chars)
    shard_truncated = bool(shard_cap and len(shards_planned) > shard_cap)
    shards = shards_planned[:shard_cap] if shard_truncated else shards_planned

    run_id = new_run(conn, shard_size=shard_size, fact_count=len(facts),
                     shard_count=len(shards_planned),
                     llm_status="pending" if want_llm else "disabled",
                     model=str(getattr(settings, "CLOUD_MAINT_MODEL", "") or ""))
    started = now_iso()
    budget = _budget_view(candidate_limit=max_candidates, scan_limit=scan_cap,
                          max_shards=shard_cap, max_llm_calls=llm_call_cap,
                          facts_scanned=len(facts), shards_processed=0,
                          llm_calls_used=0)
    if not shards:
        finished = now_iso()
        finalize_run(conn, run_id, status="empty", eligible_count=0,
                     candidate_count=0, applied_count=0,
                     llm_status="empty" if want_llm else "disabled")
        done = _run_view(latest_run(conn)) or {}
        coverage = _coverage_view(
            want_llm=want_llm, llm_available=False, llm_probe_skipped=False,
            llm_states=[], scan_truncated=scan_truncated,
            shard_truncated=shard_truncated, facts_total=facts_total,
            facts_scanned=len(facts), shards_planned=len(shards_planned),
            shards_processed=0, llm_calls_used=0, llm_facts=0)
        return {
            "generatedAt": started, "finishedAt": finished,
            "analyzed": {"facts": len(facts), "factsTotal": facts_total,
                         "eligible": 0, "shards": 0, "shardSize": shard_size,
                         "shardChars": shard_chars, "llmFacts": 0},
            "candidates": [], "covered": [], "applied": [],
            "stats": {"candidates": 0, "covered": 0, "applied": 0, "rules": {},
                      "shards": 0, "llm": "empty" if want_llm else "disabled",
                      "llmStates": {}},
            "analysis": done, "shards": [], "reconcile": None,
            "coverage": coverage, "budget": budget,
            "timestamps": {"startedAt": started, "finishedAt": finished},
        }

    # 调用预算为 0 时连可用性探活都不做（探活本身也可能是一次网络请求）。
    selected_shards = [privacy.select_env_facts(shard) if want_llm else [] for shard in shards]
    per_shard_limit = min(LLM_MAX_PER_SHARD, max_candidates)
    originals = {fact["id"]: [fact.get(field) for field in ("entity", "relation", "value", "trust")]
                 for fact in facts}
    fingerprints = _fact_fingerprints([fact for shard in selected_shards for fact in shard],
                                     originals, per_shard_limit)
    cached = _cached_facts(conn, fingerprints)
    needs_llm = any(fid not in cached for fid in fingerprints)
    llm_probe_skipped = bool(needs_llm and llm_call_cap == 0)
    llm_available = want_llm and not needs_llm
    if needs_llm and not llm_probe_skipped:
        try:
            llm_available = bool(llm.maintenance_available())
        except Exception:              # noqa: BLE001 - 探活失败按不可用降级
            llm_available = False

    bucket: dict = {}
    eligible_total = 0
    llm_facts_total = 0
    llm_calls_used = 0
    reused_total = 0
    shard_views = []
    llm_states = []
    try:
        for index, shard in enumerate(shards):
            first_id = int(shard[0].get("id") or 0) if shard else 0
            last_id = int(shard[-1].get("id") or 0) if shard else 0
            add_shard(conn, run_id, index, first_fact_id=first_id,
                      last_fact_id=last_id, fact_count=len(shard),
                      llm_status="pending" if want_llm and llm_available else "skipped")
            built = candidates_from_facts(shard, limit=max_candidates)
            eligible_total += int(built.get("eligible") or 0)
            for candidate in built.get("candidates") or []:
                _merge_global(bucket, candidate)
            llm_candidates, llm_status, llm_error = [], "disabled", ""
            shard_llm_facts = 0
            selected = selected_shards[index]
            fresh = [fact for fact in selected if fact["id"] not in cached]
            reused = len(selected) - len(fresh)
            if want_llm:
                for fact in selected:
                    for candidate in cached.get(fact["id"], []):
                        _merge_global(bucket, {**candidate})
                reused_total += reused
                if not fresh:
                    llm_status = "reused" if reused else "skipped"
                elif llm_probe_skipped:
                    llm_status = "budget"
                    llm_error = f"LLM 调用预算为 0（max_llm_calls={llm_call_cap}）"
                elif not llm_available:
                    llm_status = "unavailable"
                elif llm_calls_used >= llm_call_cap:
                    llm_status = "budget"
                    llm_error = f"LLM 调用预算已用完（max_llm_calls={llm_call_cap}）"
                else:
                    llm_candidates, llm_status, llm_error, shard_llm_facts = _llm_shard(
                        fresh, max_candidates=per_shard_limit)
                    if llm_status != "skipped":
                        llm_calls_used += 1
                    llm_facts_total += int(shard_llm_facts)
                    if llm_status in ("ok", "empty", "capped"):
                        _remember_analysis(conn, fresh, fingerprints, llm_candidates,
                                           complete=llm_status != "capped")
                    for candidate in llm_candidates:
                        _merge_global(bucket, candidate)
            llm_states.append(llm_status)
            if llm_status in LLM_BENIGN_STATES:
                status = "ok"
            elif llm_status in ("partial", "budget", "capped"):
                status = "partial"
            elif built.get("candidates"):
                status = "degraded"
            else:
                status = "error"
            finish_shard(conn, run_id, index, status=status,
                         candidate_count=len(built.get("candidates") or [])
                         + len(llm_candidates), llm_status=llm_status,
                         error=llm_error)
            shard_views.append({"index": index, "firstFactId": first_id,
                                "lastFactId": last_id, "factCount": len(shard),
                                "llmFacts": shard_llm_facts, "reusedFacts": reused,
                                "status": status, "llmStatus": llm_status,
                                "candidateCount": len(built.get("candidates") or [])
                                + len(llm_candidates), "error": llm_error})
    except Exception as exc:
        finalize_run(conn, run_id, status="error", eligible_count=eligible_total,
                     candidate_count=len(bucket), applied_count=0,
                     llm_status="error", error=f"{type(exc).__name__}: {exc}"[:1000])
        raise

    merged_all = list(bucket.values())
    # 回收的「本轮看见」以截断前的全部候选为准：候选上限只是写入门槛，
    # 不能让排在 100 名之外的旧探针被误判成「再没被分析看见」。
    seen_keys = {_probe_key(c.get("kind"), c.get("target")) for c in merged_all}
    merged_all.sort(key=lambda c: (0 if c.get("rule") != "llm" else 1,
                                   c.get("name", "").lower()))
    merged = merged_all[:max_candidates]
    actionable, covered, _seen = plan_candidates(conn, merged)
    coverage = _coverage_view(
        want_llm=want_llm, llm_available=llm_available,
        llm_probe_skipped=llm_probe_skipped, llm_states=llm_states,
        scan_truncated=scan_truncated, shard_truncated=shard_truncated,
        facts_total=facts_total, facts_scanned=len(facts),
        shards_planned=len(shards_planned), shards_processed=len(shards),
        llm_calls_used=llm_calls_used, llm_facts=llm_facts_total)
    applied, reconcile_report = [], None
    if apply:
        applied_report = apply_planned(conn, merged, analyzed_at=now_iso())
        applied = applied_report.get("applied") or []
        covered = applied_report.get("covered") or []
        if reconcile:
            reconcile_report = reconcile_probes(
                conn, seen_keys=seen_keys, stale_days=stale_days,
                coverage_complete=coverage["complete"])
    finished = now_iso()
    if not want_llm:
        run_status, run_llm = "ok", "disabled"
    elif not llm_available:
        run_status = "ok"
        run_llm = "budget" if llm_probe_skipped else "unavailable"
    else:
        success = [s for s in llm_states if s in LLM_SUCCESS_STATES]
        if llm_states and len(success) == len(llm_states):
            run_status, run_llm = "ok", "ok"
        elif success:
            run_status, run_llm = "partial", "partial"
        elif llm_states and all(s in ("budget", "skipped") for s in llm_states):
            run_status, run_llm = "ok", "budget"
        elif any(s in ("partial", "capped") for s in llm_states):
            run_status, run_llm = "partial", "partial"
        else:
            run_status, run_llm = "degraded", "error"
    finalize_run(conn, run_id, status=run_status, eligible_count=eligible_total,
                 candidate_count=len(merged), applied_count=len(applied),
                 llm_status=run_llm,
                 error="; ".join(s["error"] for s in shard_views if s.get("error"))[:1000])
    done = _run_view(latest_run(conn)) or {}
    rules = _rules(actionable)
    budget = _budget_view(candidate_limit=max_candidates, scan_limit=scan_cap,
                          max_shards=shard_cap, max_llm_calls=llm_call_cap,
                          facts_scanned=len(facts), shards_processed=len(shards),
                          llm_calls_used=llm_calls_used)
    return {
        "generatedAt": started,
        "finishedAt": finished,
        "analyzed": {"facts": len(facts), "factsTotal": facts_total,
                     "eligible": eligible_total, "shards": len(shards),
                     "shardSize": shard_size, "shardChars": shard_chars, "reusedFacts": reused_total,
                     "llmFacts": llm_facts_total},
        "candidates": _clean_candidates(actionable),
        "covered": covered,
        "applied": applied,
        "stats": {
            "candidates": len(actionable), "covered": len(covered),
            "applied": len(applied), "rules": rules,
            "shards": len(shards), "llm": run_llm,
            "llmStates": coverage["llmStates"],
        },
        "analysis": done,
        "shards": shard_views,
        "reconcile": reconcile_report,
        "coverage": coverage,
        "budget": budget,
        "timestamps": {"startedAt": started, "finishedAt": finished},
    }


def maintain(conn, **kwargs) -> dict:
    """定期维护入口：分片分析 + 写入 + 回收（默认 apply=True）。"""
    kwargs.setdefault("apply", True)
    kwargs.setdefault("reconcile", True)
    return analyze_sharded(conn, **kwargs)
