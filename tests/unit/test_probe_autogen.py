"""自动从语义记忆分析可验证断言 -> 探针（autogen）单测。

用 tmp_path 最小库，绝不碰 data/memory.db；不执行真实探针（除 apply 只登记），
所以不依赖本机版本/路径/GPU。
"""
from __future__ import annotations

import sqlite3

import pytest

from memagent.probes import list_probes, register
from memagent.probes.autogen import analyze, apply as apply_candidates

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
    db = sqlite3.connect(str(tmp_path / "autogen.db"))
    db.row_factory = sqlite3.Row
    db.executescript(DDL)
    yield db
    db.close()


def _add(conn, fact_id, entity, relation, value, trust="user_direct", status="active"):
    conn.execute(
        "INSERT INTO semantic(id,entity,relation,value,confidence,valid_from,status,trust)"
        " VALUES(?,?,?,?,?,?,?,?)",
        (fact_id, entity, relation, value, 1.0, "2026-11-25", status, trust))
    conn.commit()


def _by_rule(report, rule):
    return [c for c in report["candidates"] if c["rule"] == rule]


def _by_name(report, name):
    return [c for c in report["candidates"] if c["name"] == name]


def test_analyze_extracts_version_os_host_cpu_gpu_disk_path(conn):
    _add(conn, 1, "本机开发环境", "python 版本", "python 3.14.6")
    _add(conn, 2, "本机开发环境", "版本能力适配", "node.js 24.x（v24.17.0）、git 2.54.x、java 17、ffmpeg 9")
    _add(conn, 3, "本机开发环境", "操作系统版本", "windows 11(build 10.0.26300 以上)")
    _add(conn, 4, "本机环境", "fact", "windows 10/11 桌面机,主机名 desktop-lc6os75", trust="llm_inferred")
    _add(conn, 5, "本机", "cpu", "amd ryzen 9 9955hx(16 核 32 线程)")
    _add(conn, 6, "本机", "显存", "NVIDIA RTX 5060 Laptop 8151 MiB", trust="tool_stdout")
    _add(conn, 7, "本机", "磁盘空间", "C 盘空间 92.6% 已用（剩 22.1GB）；D 盘 95.8%；E 盘 78.5%",
         trust="tool_stdout")
    _add(conn, 8, "示例图片集", "存放位置", "c:\\users\\example\\pictures\\1", trust="unknown")

    report = analyze(conn, limit=80)
    versions = {c["name"]: c["expect"] for c in _by_rule(report, "version")}
    assert versions["自动·python 版本"] == "3.14.6"
    assert versions["自动·node 版本"] == "24.17.0", "括号里的精确版本应压过 24.x"
    assert versions["自动·git 版本"] == "2.54"
    assert versions["自动·java 版本"] == "17"
    assert versions["自动·ffmpeg 版本"] == "9"
    assert _by_rule(report, "os_build")[0]["expect"] == "10.0.26300"
    assert _by_rule(report, "hostname")[0]["expect"] == "desktop-lc6os75"
    assert _by_rule(report, "cpu_threads")[0]["expect"] == "32"
    assert _by_rule(report, "gpu_name")[0]["expect"] == "RTX 5060 Laptop"
    assert _by_rule(report, "gpu_memory")[0]["expect"] == "8151MiB"
    disks = {c["target"]: c["expect"] for c in _by_rule(report, "disk_usage")}
    assert disks == {"C:": "92.6", "D:": "95.8", "E:": "78.5"}
    paths = [c for c in _by_rule(report, "path_exists")]
    assert len(paths) == 1 and paths[0]["target"].lower() == "c:\\users\\example\\pictures\\1"
    assert report["analyzed"]["facts"] == 8
    assert report["stats"]["candidates"] == len(report["candidates"])


def test_analyze_skips_remote_lessons_probe_outputs_and_urls(conn):
    _add(conn, 1, "部署记录", "版本", "在 ssh 主机 y 上 node v22.20.0、dsh 0.2.2-rc.1", trust="user_direct")
    _add(conn, 2, "教程", "lesson", "python 3.11 的写法如下", trust="llm_inferred")
    _add(conn, 3, "本机探针", "状态", "python 版本（cmd_version: python）：ok — 3.14.6",
         trust="probe_verified")
    _add(conn, 4, "公众号", "链接", "https://mp.weixin.qq.com/s/abc", trust="user_direct")
    _add(conn, 5, "项目", "路径", "放在 c:\\sample workspace\\<插件名>\\ 下", trust="user_direct")

    report = analyze(conn)
    assert report["candidates"] == []
    assert report["covered"] == []


def test_analyze_command_absent_and_env_var(conn):
    _add(conn, 1, "python", "env_state", "本机开发环境: uv 0.12.5已装, 无gcc/cl/cargo",
         trust="llm_inferred")
    _add(conn, 2, "环境", "环境变量", "MEMAGENT_HOME 未设置", trust="tool_stdout")
    report = analyze(conn)
    absent = {c["target"]: c for c in _by_rule(report, "command_absent")}
    assert set(absent) == {"gcc", "cl", "cargo"}
    assert all(c["expect"] == "missing" for c in absent.values())
    envs = _by_rule(report, "env_var")
    assert len(envs) == 1 and envs[0]["target"] == "MEMAGENT_HOME" and envs[0]["expect"] == "unset"


def test_existing_manual_probe_marks_candidate_covered_without_duplicating(conn):
    register(conn, "python 版本", "cmd_version", "python", "")
    _add(conn, 1, "本机开发环境", "python 版本", "python 3.14.6")
    report = analyze(conn)
    assert report["candidates"] == []
    assert len(report["covered"]) == 1
    covered = report["covered"][0]
    assert covered["coveredBy"] == "manual"
    assert covered["existingId"] > 0
    assert "已有同类探针" in covered["reason"]


def test_apply_is_idempotent_and_preserves_source(conn):
    _add(conn, 7, "本机", "git 版本", "git 2.54.0")
    first = apply_candidates(conn)
    assert first["stats"]["created"] == 1
    probe = [p for p in list_probes(conn) if p["kind"] == "cmd_version"][0]
    assert probe["origin"] == "autogen"
    assert probe["source"] == "7"
    assert probe["expect"] == "2.54.0"

    second = apply_candidates(conn)
    assert second["stats"]["applied"] == 0
    assert second["stats"]["covered"] == 1
    assert len(list_probes(conn)) == 1, "重跑分析不能重复登记"


def test_apply_is_idempotent_for_disk_usage(conn):
    _add(conn, 1, "本机", "磁盘空间", "C 盘空间 92.6% 已用；D 盘 95.8%；E 盘 78.5%",
         trust="tool_stdout")
    first = apply_candidates(conn)
    assert first["stats"]["created"] == 3
    second = apply_candidates(conn)
    assert second["stats"]["applied"] == 0
    assert second["stats"]["covered"] == 3
    assert len(list_probes(conn)) == 3


def test_apply_updates_autogen_probe_when_memory_value_changes(conn):
    _add(conn, 1, "本机", "git 版本", "git 2.54.0")
    apply_candidates(conn)
    old = [p for p in list_probes(conn) if p["kind"] == "cmd_version"][0]
    conn.execute("UPDATE semantic SET status='superseded' WHERE id=1")
    _add(conn, 2, "本机", "git 版本", "git 2.55.0")
    report = apply_candidates(conn)
    assert report["stats"]["updated"] == 1
    probes = [p for p in list_probes(conn) if p["kind"] == "cmd_version"]
    assert len(probes) == 1 and probes[0]["id"] == old["id"]
    assert probes[0]["expect"] == "2.55.0"
    assert probes[0]["source"] == "2"


def test_extreme_paths_are_not_promoted_to_probes(conn):
    for fid, value in enumerate((
        "https://example.com/a/b",
        "http://127.0.0.1:7890 是代理",
        "c:\\users\\example\\pictures\\<name>",
        "c:\\users\\example\\projects\\**\\*.jsonl",
    ), start=1):
        _add(conn, fid, "路径", "路径", value, trust="user_direct")
    report = analyze(conn)
    assert _by_rule(report, "path_exists") == []