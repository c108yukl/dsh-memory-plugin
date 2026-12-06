"""探针维护契约：最小外发、状态语义、工作预算、回收安全。

全部用 tmp_path 最小库 + fake LLM；测试不联网、不碰生产库、不执行真实探针
（只登记配置）。覆盖：
1. LLM 请求只含本机环境断言（捕获请求断言私密内容不出现）；
2. 合法空数组 = ok（empty）、非法 JSON = invalid、部分候选 = partial 三者可区分；
3. 分片失败 / LLM 不可用 / 部分候选时不按 stale 自动归档；手工探针永不自动归档；
4. limit 只是候选写入上限，扫描/分片/模型调用由独立预算控制。
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from memagent.probes import analysis, ensure_tables, list_probes, register
from memagent.probes.analysis import analyze_sharded, reconcile_probes

DDL = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL, relation TEXT NOT NULL, value TEXT NOT NULL,
    confidence REAL DEFAULT 0, valid_from TEXT NOT NULL, valid_to TEXT DEFAULT '',
    status TEXT DEFAULT 'active', evidence_count INTEGER DEFAULT 1,
    superseded_by INTEGER DEFAULT 0, trust TEXT NOT NULL DEFAULT 'llm_inferred',
    dirty INTEGER NOT NULL DEFAULT 0);
"""

OLD = "2020-01-01T00:00:00+00:00"


@pytest.fixture()
def conn(tmp_path):
    db = sqlite3.connect(str(tmp_path / "contract.db"))
    db.row_factory = sqlite3.Row
    db.executescript(DDL)
    yield db
    db.close()


def _add(conn, fact_id, entity, relation, value, trust="user_direct"):
    conn.execute(
        "INSERT INTO semantic(id,entity,relation,value,confidence,valid_from,status,trust)"
        " VALUES(?,?,?,?,?,?,?,?)",
        (fact_id, entity, relation, value, 1.0, "2026-11-29", "active", trust))
    conn.commit()


def _add_env_facts(conn):
    """一组典型的「可验证本机环境」事实（写入 7 条）。"""
    _add(conn, 1, "小鱼的本机", "python 版本", "python 3.14.6")
    _add(conn, 2, "本机开发环境", "操作系统版本", "windows 11(build 10.0.26300 以上)")
    _add(conn, 3, "本机环境", "主机名", "主机名 desktop-lc6os75", trust="llm_inferred")
    _add(conn, 4, "本机", "显存", "NVIDIA RTX 5060 Laptop 8151 MiB", trust="tool_stdout")
    _add(conn, 5, "本机", "磁盘空间",
         "C 盘空间 92.6% 已用（剩 22.1GB）；D 盘 95.8%", trust="tool_stdout")
    _add(conn, 6, "环境", "环境变量", "MEMAGENT_HOME 未设置", trust="tool_stdout")
    _add(conn, 7, "本机", "cpu", "16 核 32 线程")


def _add_private_facts(conn, start=101):
    """一组绝不能外发的私密/身份/凭据/路径事实。"""
    _add(conn, start, "用户", "偏好", "喜欢吃辣，讨厌香菜")
    _add(conn, start + 1, "用户", "身份",
         "我叫张三，家住北京市朝阳区，手机 13800138000")
    _add(conn, start + 2, "家庭", "关系", "老婆叫李四，生日 1990-03-05")
    _add(conn, start + 3, "API", "凭据", "sk-abcdef123456 password=hunter2")
    _add(conn, start + 4, "项目", "路径", "C:\\Users\\bob\\secret\\config.json")
    _add(conn, start + 5, "用户", "邮箱", "zhangsan@example.com")


class _FakeLLM:
    """捕获请求的假维护通道：默认对每次调用返回合法空数组。"""

    def __init__(self, replies=None, available=True):
        self.prompts = []
        self.validators = []
        self.calls = 0
        self.available = available
        self._replies = list(replies) if replies is not None else []

    def maintenance_available(self):
        return self.available

    def maintenance_chat(self, prompt, system="", temperature=0.0, validate=None):
        self.calls += 1
        self.prompts.append(prompt)
        self.validators.append(validate)
        if not self._replies:
            return "[]"
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _patch_llm(monkeypatch, fake):
    monkeypatch.setattr(analysis.llm, "maintenance_available", fake.maintenance_available)
    monkeypatch.setattr(analysis.llm, "maintenance_chat", fake.maintenance_chat)


def _seed_old_probes(conn):
    """一条很旧的自动探针 + 一条同样旧的手工探针（都不会被本轮分析看见）。"""
    ensure_tables(conn)
    auto = register(conn, "自动旧项", "path_exists", "Z:\\old", "exists",
                    origin="autogen")
    manual = register(conn, "手写项", "path_exists", "Y:\\manual", "exists")
    conn.execute("UPDATE probe SET last_analyzed_at=? WHERE id IN (?,?)", (OLD, auto, manual))
    conn.commit()
    return auto, manual


# ---------------------------------------------------------------------------
# 1) 最小外发：模型请求只含本机环境断言
# ---------------------------------------------------------------------------

def test_llm_request_only_carries_local_env_facts(conn, monkeypatch):
    _add_env_facts(conn)
    _add_private_facts(conn)
    fake = _FakeLLM()
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, use_llm=True, shard_max=500)

    assert fake.calls == 1, "有环境事实时应调用一次维护通道"
    prompt = fake.prompts[0]
    # 环境断言确实发出去了（LLM 仍能设计探针）。
    assert "3.14.6" in prompt
    assert "desktop-lc6os75" in prompt
    assert "MEMAGENT_HOME" in prompt
    # 私人内容一个都不许出现。
    for leaked in ("喜欢吃辣", "讨厌香菜", "张三", "朝阳区", "13800138000",
                   "李四", "1990-03-05", "hunter2", "sk-abcdef123456",
                   "bob", "config.json", "zhangsan@example.com", "老婆"):
        assert leaked not in prompt, f"私密内容外发了: {leaked}"
    # entity 一律不外发（可能含昵称）。
    assert "小鱼" not in prompt
    # 外发条数 = 环境事实条数；私密事实被本地闸门挡掉。
    assert report["coverage"]["llmFacts"] == 7
    assert report["coverage"]["llmCalls"] == 1


def test_mixed_shards_only_env_shards_reach_model(conn, monkeypatch):
    _add_env_facts(conn)            # 7 条环境事实
    _add_private_facts(conn)        # 6 条私密事实
    fake = _FakeLLM()
    _patch_llm(monkeypatch, fake)

    # 每条事实一片；显式给足分片/调用预算，验证「只有环境分片才调用模型」。
    report = analyze_sharded(conn, use_llm=True, shard_max=1, max_llm_calls=20,
                             max_shards=20)

    assert fake.calls == 7, "只有含环境事实的分片才允许调用模型"
    assert report["stats"]["llmStates"] == {"empty": 7, "skipped": 6}
    for prompt in fake.prompts:
        for leaked in ("喜欢吃辣", "张三", "李四", "13800138000",
                       "sk-abcdef123456", "bob", "zhangsan@example.com"):
            assert leaked not in prompt


def test_private_only_memory_never_calls_model(conn, monkeypatch):
    _add_private_facts(conn)
    fake = _FakeLLM()
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, use_llm=True)

    assert fake.calls == 0, "没有环境事实时不应发模型请求"
    assert report["stats"]["llmStates"] == {"skipped": 1}
    assert report["analysis"]["llmStatus"] == "ok"
    assert report["coverage"]["complete"] is True


# ---------------------------------------------------------------------------
# 2) 空数组 / 非法 JSON / 部分候选
# ---------------------------------------------------------------------------

def test_parse_tristate():
    assert analysis._parse_llm_json("[]") == []
    assert analysis._parse_llm_json('{"probes": []}') == []
    assert analysis._parse_llm_json("不是 JSON，抱歉") is None
    assert analysis._parse_llm_json('{"foo": 1}') is None
    assert analysis._parse_llm_json("") is None


def test_empty_array_is_ok_not_error(conn, monkeypatch):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    fake = _FakeLLM(replies=["[]"])          # 合法空数组
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, use_llm=True)

    assert report["shards"][0]["llmStatus"] == "empty"
    assert report["stats"]["llmStates"] == {"empty": 1}
    assert report["analysis"]["llmStatus"] == "ok"
    assert report["analysis"]["status"] == "ok"
    assert report["shards"][0]["error"] == ""
    assert report["coverage"]["complete"] is True
    # 规则候选照常生成：空数组只说明「模型没补充」，不是失败。
    assert report["stats"]["applied"] >= 1
    # 通道的 validate 回调必须把 [] 视为合法输出，否则会白白触发备用模型重试。
    validator = fake.validators[0]
    assert validator("[]") is True
    assert validator('{"probes": []}') is True
    assert validator("这不是 JSON") is False


def test_invalid_json_is_distinguished_from_empty(conn, monkeypatch):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    fake = _FakeLLM(replies=["抱歉，我无法输出 JSON {oops"])
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, use_llm=True)

    assert report["shards"][0]["llmStatus"] == "invalid"
    assert report["stats"]["llmStates"] == {"invalid": 1}
    assert report["analysis"]["llmStatus"] == "error"
    assert report["analysis"]["status"] == "degraded"
    assert "JSON" in report["shards"][0]["error"]
    assert report["coverage"]["complete"] is False
    assert "llm_invalid" in report["coverage"]["reasons"]
    # 规则候选仍写入，分析不整体失败。
    assert report["stats"]["applied"] >= 1


def test_partial_candidates_keep_valid_ones_and_block_stale(conn, monkeypatch):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    auto, manual = _seed_old_probes(conn)
    fake = _FakeLLM(replies=[json.dumps([
        {"kind": "cmd_version", "target": "python", "expect": "3.14.6",
         "reason": "记忆说 python 3.14.6", "sourceFactIds": [1]},
        {"kind": "bogus_kind", "target": "x", "expect": "1", "sourceFactIds": [1]},
    ])])
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, use_llm=True, stale_days=30)

    assert report["shards"][0]["llmStatus"] == "partial"
    assert report["stats"]["llmStates"] == {"partial": 1}
    assert "丢弃 1 条" in report["shards"][0]["error"]
    # 合法候选保留并写入。
    assert any(p["kind"] == "cmd_version" for p in list_probes(conn))
    # 覆盖不完整（部分候选被丢弃）→ 不按 stale 回收。
    assert report["coverage"]["complete"] is False
    assert "llm_partial" in report["coverage"]["reasons"]
    assert report["reconcile"]["staleAllowed"] is False
    assert report["reconcile"]["staleBlockedReason"] == "coverage_incomplete"
    active_ids = {p["id"] for p in list_probes(conn)}
    assert {auto, manual} <= active_ids


# ---------------------------------------------------------------------------
# 3) 降级不误回收 / 手工探针永不自动归档
# ---------------------------------------------------------------------------

def test_llm_unavailable_blocks_stale_archive(conn, monkeypatch):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    auto, manual = _seed_old_probes(conn)
    fake = _FakeLLM(available=False)
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, use_llm=True, stale_days=30)

    assert report["analysis"]["llmStatus"] == "unavailable"
    assert report["coverage"]["complete"] is False
    assert "llm_unavailable" in report["coverage"]["reasons"]
    assert report["reconcile"]["staleAllowed"] is False
    active_ids = {p["id"] for p in list_probes(conn)}
    assert {auto, manual} <= active_ids, "LLM 不可用时不得按 stale 自动归档"


def test_partial_shard_failure_blocks_stale_archive(conn, monkeypatch):
    # 两条事实 + shard_max=1 → 两片；第一片通道异常，第二片合法空数组。
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    _add(conn, 2, "本机", "git 版本", "git 2.54.0")
    auto, manual = _seed_old_probes(conn)
    fake = _FakeLLM(replies=[RuntimeError("网关超时"), "[]"])
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, use_llm=True, shard_max=1, stale_days=30)

    assert fake.calls == 2
    assert {s["llmStatus"] for s in report["shards"]} == {"error", "empty"}
    assert report["coverage"]["complete"] is False
    assert "llm_error" in report["coverage"]["reasons"]
    assert report["reconcile"]["staleAllowed"] is False
    active_ids = {p["id"] for p in list_probes(conn)}
    assert {auto, manual} <= active_ids, "部分分片失败时不得按 stale 自动归档"


def test_complete_coverage_archives_stale_autogen_but_not_manual(conn, monkeypatch):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    auto, manual = _seed_old_probes(conn)
    fake = _FakeLLM()                          # 每片都返回合法空数组 = 覆盖完整
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, use_llm=True, stale_days=30)

    assert report["coverage"]["complete"] is True
    assert report["coverage"]["reasons"] == []
    assert report["reconcile"]["staleAllowed"] is True
    assert report["reconcile"]["staleDays"] == 30
    active_ids = {p["id"] for p in list_probes(conn)}
    assert auto not in active_ids, "覆盖完整时长期未见的自动探针应被回收"
    assert manual in active_ids, "手工探针永不自动归档"


def test_empty_library_is_complete_and_does_not_reconcile(conn, monkeypatch):
    auto, manual = _seed_old_probes(conn)          # 只有探针、没有语义事实
    fake = _FakeLLM()
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, use_llm=True, stale_days=30)

    assert report["analysis"]["status"] == "empty"
    assert report["coverage"]["complete"] is True
    assert report["coverage"]["reasons"] == []
    assert report["reconcile"] is None, "空库不触发回收，避免把旧自动探针误删"
    assert fake.calls == 0
    active_ids = {p["id"] for p in list_probes(conn)}
    assert {auto, manual} <= active_ids


def test_reconcile_without_seen_keys_only_merges(conn):
    auto, manual = _seed_old_probes(conn)

    report = reconcile_probes(conn, stale_days=30)   # 手工回收：没有本轮覆盖信息

    assert report["archivedCount"] == 0
    assert report["staleBlockedReason"] == "no_seen_keys"
    active_ids = {p["id"] for p in list_probes(conn)}
    assert {auto, manual} <= active_ids


def test_reconcile_never_archives_manual_duplicates(conn):
    ensure_tables(conn)
    first = register(conn, "手写 A", "path_exists", "C:\\", "exists")
    second = register(conn, "手写 B", "path_exists", "c:\\", "exists")
    report = reconcile_probes(conn)
    assert report["archivedCount"] == 0
    assert report["mergedGroups"] == 0
    assert len(list_probes(conn)) == 2, "两条手工项都不许被自动归档"

    # 手工 keeper + 自动重复项：只归档自动项，手工项不动。
    auto = register(conn, "自动 C", "path_exists", "C:\\", "exists", origin="autogen")
    report = reconcile_probes(conn)
    assert report["archivedCount"] == 1
    active_ids = {p["id"] for p in list_probes(conn)}
    assert {first, second} <= active_ids
    assert auto not in active_ids


# ---------------------------------------------------------------------------
# 4) limit 只是候选写入上限；扫描/分片/模型调用是独立预算
# ---------------------------------------------------------------------------

def test_limit_is_candidate_budget_not_scan_budget(conn, monkeypatch):
    for i in range(1, 61):
        _add(conn, i, "本机", "python 版本", f"python 3.{i}.0")
    fake = _FakeLLM()
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, apply=True, limit=1, shard_max=10, use_llm=True)

    # limit=1 只限制写入的候选数，不决定扫描多少事实 / 调用几次模型。
    assert report["budget"]["candidateLimit"] == 1
    assert len(report["applied"]) <= 1
    assert report["budget"]["scanLimit"] == analysis.DEFAULT_SCAN_LIMIT
    assert report["analyzed"]["facts"] == 60
    expected_calls = min(len(report["shards"]), analysis.DEFAULT_MAX_LLM_CALLS)
    assert fake.calls == expected_calls
    assert report["budget"]["llmCallsUsed"] == expected_calls


def test_explicit_work_budget_caps_scan_shards_and_llm_calls(conn, monkeypatch):
    for i in range(1, 41):
        _add(conn, i, "本机", "python 版本", f"python 3.{i}.0")
    fake = _FakeLLM()
    _patch_llm(monkeypatch, fake)

    report = analyze_sharded(conn, limit=2, shard_max=3, scan_limit=8,
                             max_llm_calls=2, use_llm=True)

    # 扫描预算：只看最近 8 条（id 33..40），而不是全库 40 条。
    assert report["analyzed"]["facts"] == 8
    assert report["analyzed"]["factsTotal"] == 40
    assert report["coverage"]["scanTruncated"] is True
    assert report["shards"][0]["firstFactId"] == 33
    # 分片预算：8 条 / 每片 3 = 3 片，模型调用预算只有 2 次。
    assert report["budget"]["scanLimit"] == 8
    assert report["budget"]["maxShards"] == analysis.DEFAULT_MAX_SHARDS
    assert len(report["shards"]) == 3
    assert fake.calls == 2
    assert report["budget"]["llmCallsUsed"] == 2
    assert report["stats"]["llmStates"] == {"empty": 2, "budget": 1}
    # 工作预算被用尽 → 覆盖不完整 → 不做按时间回收。
    assert report["coverage"]["complete"] is False
    assert {"scan_truncated", "llm_budget"} <= set(report["coverage"]["reasons"])


def test_zero_llm_call_budget_skips_probe_and_model(conn, monkeypatch):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    fake = _FakeLLM()
    _patch_llm(monkeypatch, fake)

    def _boom():
        raise AssertionError("max_llm_calls=0 时不应探活维护通道")

    monkeypatch.setattr(analysis.llm, "maintenance_available", _boom)
    report = analyze_sharded(conn, apply=True, use_llm=True, max_llm_calls=0)

    assert fake.calls == 0
    assert report["analysis"]["llmStatus"] == "budget"
    assert report["stats"]["llmStates"] == {"budget": 1}
    assert report["coverage"]["complete"] is False
    assert "llm_call_budget" in report["coverage"]["reasons"]
    # 规则候选照常写入。
    assert report["stats"]["applied"] >= 1
