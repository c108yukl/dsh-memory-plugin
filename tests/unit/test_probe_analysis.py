"""分片探针分析：分片边界、LLM 候选、时间戳、回收合并的回归测试。

所有 LLM 调用都用 monkeypatch 替换，测试不联网；数据库用 tmp_path 最小库。
"""
from __future__ import annotations

import json
import sqlite3

import pytest

from memagent.probes import ensure_tables, list_probes, register
from memagent.probes.autogen import apply_planned
from memagent.probes.analysis import (analyze_sharded, latest_analysis,
                                      reconcile_probes)

DDL = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL, relation TEXT NOT NULL, value TEXT NOT NULL,
    confidence REAL DEFAULT 0, valid_from TEXT NOT NULL, valid_to TEXT DEFAULT '',
    status TEXT DEFAULT 'active', evidence_count INTEGER DEFAULT 1,
    superseded_by INTEGER DEFAULT 0, trust TEXT NOT NULL DEFAULT 'llm_inferred',
    dirty INTEGER NOT NULL DEFAULT 0);
"""


@pytest.fixture()
def conn(tmp_path):
    db = sqlite3.connect(str(tmp_path / "analysis.db"))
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


def test_status_read_does_not_create_analysis_tables(conn):
    # 插件启动时 probes.status 会先探一次上次分析；空库不能因此产生写操作。
    assert latest_analysis(conn) is None
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='probe_analysis_run'"
    ).fetchone()
    assert row is None


def test_sharded_analysis_records_runs_shards_and_timestamps(conn):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    _add(conn, 2, "本机", "git 版本", "git 2.54.0")
    _add(conn, 3, "本机", "磁盘空间", "C 盘空间 92.6% 已用", trust="tool_stdout")
    _add(conn, 4, "教程", "lesson", "不要为教程生成探针")
    _add(conn, 5, "本机", "node 版本", "node 24.17.0")

    report = analyze_sharded(conn, apply=True, limit=20, shard_max=2,
                             use_llm=False, reconcile=True)
    assert report["analyzed"]["facts"] == 5
    assert report["analyzed"]["shards"] == 3
    assert report["stats"]["applied"] >= 3
    assert len(report["candidates"]) >= 3
    assert report["timestamps"]["startedAt"]
    assert report["timestamps"]["finishedAt"]

    probes = list_probes(conn)
    assert len(probes) >= 3
    for probe in probes:
        assert probe["created_at"]
        assert probe["updated_at"]
        assert probe["last_analyzed_at"]
        assert probe["origin"] == "autogen"

    latest = latest_analysis(conn)
    assert latest is not None
    assert latest["status"] == "ok"
    assert latest["llmStatus"] == "disabled"
    assert len(latest["shards"]) == 3
    assert latest["startedAt"] and latest["finishedAt"]
    for shard in latest["shards"]:
        assert shard["startedAt"] and shard["finishedAt"]
        assert shard["status"] == "ok"


def test_llm_candidates_are_applied_with_source_ids(conn, monkeypatch):
    _add(conn, 7, "本机开发环境", "python 版本", "python 3.14.6")
    from memagent.probes import analysis

    monkeypatch.setattr(analysis.llm, "maintenance_available", lambda: True)
    monkeypatch.setattr(analysis.llm, "maintenance_chat", lambda *a, **kw: json.dumps([{
        "name": "python 版本",
        "kind": "cmd_version",
        "target": "python",
        "expect": "3.14.6",
        "ttlSeconds": 3600,
        "reason": "记忆说 python 是 3.14.6",
        "sourceFactIds": [7],
    }], ensure_ascii=False))

    report = analyze_sharded(conn, apply=True, limit=20, shard_max=500,
                             use_llm=True, reconcile=True)
    assert report["analysis"]["llmStatus"] == "ok"
    assert report["stats"]["applied"] >= 1
    probes = [p for p in list_probes(conn) if p["source"] == "7"]
    assert probes, "LLM 候选应写入带来源的探针"
    probe = probes[0]
    assert probe["last_analyzed_at"]
    # 规则层也从同一事实生成了候选，按 (kind,target) 合并后确定性规则优先；
    # LLM 的贡献体现在来源被合并进同一条探针，而不是多出一条重复探针。
    assert report["shards"][0]["llmStatus"] == "ok"
    assert len([p for p in list_probes(conn) if p["kind"] == "cmd_version"]) == 1


def test_llm_invalid_candidates_are_dropped_without_writing(conn, monkeypatch):
    _add(conn, 1, "本机", "python 版本", "python 3.14.6")
    from memagent.probes import analysis

    monkeypatch.setattr(analysis.llm, "maintenance_available", lambda: True)
    monkeypatch.setattr(analysis.llm, "maintenance_chat", lambda *a, **kw: json.dumps([
        {"kind": "bogus_kind", "target": "x", "expect": "1", "sourceFactIds": [1]},
        {"kind": "cmd_version", "target": "", "expect": "3.14.6", "sourceFactIds": [1]},
        {"kind": "cmd_version", "target": "python", "expect": "3.14.6", "sourceFactIds": []},
        {"kind": "cmd_version", "target": "python", "expect": "3.14.6", "sourceFactIds": [999]},
        # 安全边界：命令目标必须是无参数的安全命令名，端口只能连本机。
        {"kind": "cmd_version", "target": "python -c \"print(1)\"",
         "expect": "3.14.6", "sourceFactIds": [1]},
        {"kind": "cmd_version", "target": "calc", "expect": "1",
         "sourceFactIds": [1]},
        {"kind": "port_listening", "target": "example.com:443",
         "expect": "listening", "sourceFactIds": [1]},
    ]))

    report = analyze_sharded(conn, apply=True, limit=20, use_llm=True,
                             reconcile=False)
    # 规则分析仍会生成 python 版本；LLM 的候选项全不合法（含越界命令/远程端口），
    # 不能有 source 为空或绕过校验的 LLM 项。
    assert all(c.get("rule") != "llm" for c in report["candidates"])
    assert report["analysis"]["llmStatus"] in ("partial", "degraded", "ok")
    assert not [p for p in list_probes(conn) if p["origin"] == "autogen"
                and not p.get("source")]


def test_llm_unavailable_falls_back_to_rules(conn, monkeypatch):
    _add(conn, 1, "本机", "git 版本", "git 2.54.0")
    from memagent.probes import analysis

    monkeypatch.setattr(analysis.llm, "maintenance_available", lambda: False)
    monkeypatch.setattr(analysis.llm, "maintenance_chat",
                        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("不应调用")))
    report = analyze_sharded(conn, apply=True, limit=20, use_llm=True)
    assert report["analysis"]["llmStatus"] == "unavailable"
    assert report["stats"]["applied"] >= 1
    assert list_probes(conn)[0]["last_analyzed_at"]


def test_model_skips_unchanged_facts_and_rechecks_changed_content(conn, monkeypatch):
    from memagent.probes import analysis

    _add(conn, 1, "git", "版本", "2.54.0")
    _add(conn, 2, "python", "版本", "3.14.6")
    prompts, probes = [], []
    monkeypatch.setattr(analysis.llm, "maintenance_available", lambda: probes.append(True) or True)

    def chat(prompt, **_kwargs):
        prompts.append(prompt)
        return '[{"kind":"cmd_version","target":"git","expect":"2.54.0","sourceFactIds":["#1"]}]'

    monkeypatch.setattr(analysis.llm, "maintenance_chat", chat)
    first = analyze_sharded(conn, apply=True)
    assert first["analyzed"]["llmFacts"] == 2
    assert "git 2.54.0" in prompts[0]
    second = analyze_sharded(conn, apply=True)
    assert second["analyzed"]["reusedFacts"] == 2
    assert second["budget"]["llmCallsUsed"] == 0 and second["coverage"]["complete"]
    assert len(prompts) == len(probes) == 1

    conn.execute("UPDATE semantic SET value='2.55.0' WHERE id=1")
    conn.commit()
    monkeypatch.setattr(analysis.llm, "maintenance_chat", lambda prompt, **_: prompts.append(prompt) or '[]')
    third = analyze_sharded(conn, apply=True)
    assert third["analyzed"]["llmFacts"] == third["analyzed"]["reusedFacts"] == 1
    assert "git 2.55.0" in prompts[1] and "python 3.14.6" not in prompts[1]
    assert any(p["kind"] == "cmd_version" and p["expect"] == "2.55.0" for p in list_probes(conn))


def test_reconcile_merges_duplicate_autogen_probes(conn):
    ensure_tables(conn)
    first = register(conn, "自动 A", "path_exists", "C:\\", "exists",
                     source="1", origin="autogen")
    second = register(conn, "自动 B", "path_exists", "c:\\", "exists",
                      source="2", origin="autogen")
    assert first != second
    conn.execute("UPDATE probe SET merged_from='10' WHERE id=?", (first,))
    conn.execute("UPDATE probe SET merged_from='11' WHERE id=?", (second,))
    conn.commit()
    report = reconcile_probes(conn)
    assert report["mergedGroups"] == 1
    assert report["archivedCount"] == 1
    active = list_probes(conn)
    assert len(active) == 1
    assert active[0]["source"] == "1,2"
    chain = set(str(active[0]["merged_from"]).split(","))
    assert {str(second), "10", "11"} <= chain, "合并链必须保留两侧历史"
    archived = list_probes(conn, include_archived=True)
    assert any(p["id"] == second and p["archived_at"] for p in archived)


def test_update_keeps_previous_sources(conn):
    ensure_tables(conn)
    probe_id = register(conn, "自动 python", "cmd_version", "python", "3.13.0",
                        source="1", origin="autogen")
    report = apply_planned(conn, [{
        "name": "自动 python", "kind": "cmd_version", "target": "python",
        "expect": "3.14.6", "ttlSeconds": 3600, "rule": "cmd_version",
        "reason": "新事实", "sourceIds": [2], "_key": ("cmd_version", "python"),
    }])
    assert report["applied"][0]["action"] == "update"
    probe = [p for p in list_probes(conn) if p["id"] == probe_id][0]
    assert probe["source"] == "1,2"


def test_reconcile_archives_stale_autogen_only(conn):
    ensure_tables(conn)
    auto = register(conn, "旧自动", "path_exists", "C:\\", "exists",
                    origin="autogen")
    manual = register(conn, "手写", "path_exists", "D:\\", "exists")
    conn.execute("UPDATE probe SET last_analyzed_at='2020-01-01T00:00:00+00:00'"
                 " WHERE id=?", (auto,))
    conn.commit()
    report = reconcile_probes(conn, seen_keys=set(), stale_days=30)
    assert report["archivedCount"] == 1
    assert all(p["id"] != auto for p in list_probes(conn))
    assert any(p["id"] == manual for p in list_probes(conn))
