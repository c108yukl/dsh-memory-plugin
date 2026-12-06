"""探针（Memory as CI/CD）单测：注册幂等、十二种 kind、绝不抛、TTL、状态同步。

用 tmp_path 建最小库（只建 semantic + semantic_fts），绝不碰 data/memory.db；
探针只用只读命令（python --version / 端口 1）与 tmp_path 里的临时文件，
不联网、不依赖宿主机具体版本号（只断言有版本形态，不断言版本值）。
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import socket
import sqlite3
import subprocess
import sys

import pytest

from memagent.probes import (DEFAULT_TTL, ENTITY, KEY_KINDS, KIND_NEEDS_TARGET,
                             KINDS, RELATION, TRUST, ensure_tables, list_probes,
                             register, run_all, run_one, seed_builtin_probes,
                             sync_state)

DDL = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    entity TEXT NOT NULL, relation TEXT NOT NULL, value TEXT NOT NULL,
    confidence REAL DEFAULT 0, valid_from TEXT NOT NULL, valid_to TEXT DEFAULT '',
    status TEXT DEFAULT 'active', evidence_count INTEGER DEFAULT 1,
    superseded_by INTEGER DEFAULT 0, trust TEXT NOT NULL DEFAULT 'llm_inferred',
    dirty INTEGER NOT NULL DEFAULT 0);
CREATE VIRTUAL TABLE semantic_fts USING fts5(value, content='semantic', content_rowid='id');
"""


@pytest.fixture()
def conn(tmp_path):
    db = sqlite3.connect(str(tmp_path / "probe.db"))
    db.row_factory = sqlite3.Row
    db.executescript(DDL)
    db.commit()
    yield db
    db.close()


def _facts(conn):
    return [dict(row) for row in conn.execute(
        "SELECT id,entity,relation,value,confidence,status,superseded_by,trust"
        " FROM semantic ORDER BY id")]


def test_list_probes_on_fresh_db_creates_table(conn):
    assert list_probes(conn) == []
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "probe" in tables


def test_register_is_idempotent_by_name(conn, tmp_path):
    target = str(tmp_path)
    first = register(conn, "目录存在", "path_exists", target, "exists")
    second = register(conn, "目录存在", "path_exists", target, "exists", ttl_seconds=120)
    assert first == second
    probes = list_probes(conn)
    assert len(probes) == 1
    assert probes[0]["ttl_seconds"] == 120


def test_register_rejects_unknown_kind(conn):
    with pytest.raises(ValueError):
        register(conn, "拼错的探针", "path_exist", "x")
    assert list_probes(conn) == []


def test_path_exists_ok_fail_and_expect_absent(conn, tmp_path):
    here = str(tmp_path)
    gone = str(tmp_path / "nope")
    ok_id = register(conn, "目录在", "path_exists", here)
    assert run_one(conn, ok_id)["status"] == "ok"
    missing_id = register(conn, "文件在", "path_exists", gone)
    assert run_one(conn, missing_id)["status"] == "fail"
    absent_id = register(conn, "确认不存在", "path_exists", gone, "missing")
    assert run_one(conn, absent_id)["status"] == "ok"


def test_file_hash_matches_prefix_and_detects_change(conn, tmp_path):
    path = tmp_path / "payload.txt"
    path.write_text("hello world", encoding="utf-8")
    digest = hashlib.sha256(b"hello world").hexdigest()
    probe_id = register(conn, "文件指纹", "file_hash", str(path), digest[:12])
    got = run_one(conn, probe_id)
    assert got["status"] == "ok" and got["value"] == digest
    changed = register(conn, "文件指纹变了", "file_hash", str(path), digest[12:24])
    assert run_one(conn, changed)["status"] == "fail"


def test_file_hash_on_directory_records_error_without_raising(conn, tmp_path):
    probe_id = register(conn, "目录当文件", "file_hash", str(tmp_path))
    got = run_one(conn, probe_id)          # 绝不抛
    assert got["status"] == "fail"
    assert got["value"].startswith("error: ")
    assert list_probes(conn)[0]["last_status"] == "fail"


def test_env_var_value_is_masked(conn, monkeypatch):
    monkeypatch.delenv("MEMAGENT_PROBE_SECRET", raising=False)
    probe_id = register(conn, "密钥存在", "env_var", "MEMAGENT_PROBE_SECRET")
    got = run_one(conn, probe_id)
    assert got["status"] == "fail" and got["value"] == "未设置"
    monkeypatch.setenv("MEMAGENT_PROBE_SECRET", "s3cr3t-value")
    got = run_one(conn, probe_id)
    assert got["status"] == "ok"
    assert "s3cr3t-value" not in str(got)       # 明文绝不进 last_value/返回值
    assert got["value"] == "已设置(len=12)"
    assert "s3cr3t-value" not in list_probes(conn)[0]["last_value"]
    exact = register(conn, "密钥得相等", "env_var", "MEMAGENT_PROBE_SECRET", "s3cr3t-value")
    assert run_one(conn, exact)["status"] == "ok"


def test_port_listening_detects_closed_port(conn):
    closed = register(conn, "1 端口应关闭", "port_listening", "1", "closed")
    assert run_one(conn, closed)["status"] == "ok"
    wanted = register(conn, "1 端口应监听", "port_listening", "1", "listening")
    assert run_one(conn, wanted)["status"] == "fail"


def test_cmd_version_runs_python(conn):
    probe_id = register(conn, "python 版本", "cmd_version", sys.executable)
    got = run_one(conn, probe_id)
    assert got["status"] == "ok"
    assert re.search(r"\d+\.\d+", got["value"])
    assert got["ms"] < 2000


def test_cmd_version_missing_binary_is_fail_not_crash(conn):
    probe_id = register(conn, "不存在的命令", "cmd_version",
                        "definitely-not-a-real-cmd-xyz-2026")
    got = run_one(conn, probe_id)
    assert got["status"] == "fail"
    assert "error: RuntimeError" in got["value"]


def test_git_branch_reads_current_repo(conn, tmp_path):
    if not shutil.which("git"):
        pytest.skip("宿主机没有 git，跳过 git_branch")
    subprocess.run(["git", "init", "-b", "probe-test", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=Probe test", "-c",
                    "user.email=probe@example.invalid", "-c", "commit.gpgsign=false",
                    "commit", "--allow-empty", "-m", "Fixture"], check=True, capture_output=True)
    probe_id = register(conn, "当前分支", "git_branch", str(tmp_path))
    result = run_one(conn, probe_id)
    assert result["status"] == "ok" and result["value"] == "probe-test"


def test_unknown_kind_and_missing_target_are_skip(conn):
    ensure_tables(conn)
    cur = conn.execute(
        "INSERT INTO probe(name,kind,target,expect,ttl_seconds,last_run,last_status,last_value,created_at)"
        " VALUES('手工坏探针','bogus_kind','x','',0,'','','','')")
    conn.commit()
    assert run_one(conn, int(cur.lastrowid))["status"] == "skip"
    no_target = register(conn, "空 target", "path_exists", "", "")
    assert run_one(conn, no_target)["status"] == "skip"


def test_run_all_only_runs_due_probes(conn, tmp_path):
    probe_id = register(conn, "每轮都跑", "path_exists", str(tmp_path), "", ttl_seconds=0)
    first = run_all(conn)
    assert first["due"] == 1 and first["ok"] == 1 and first["not_due"] == []
    assert first["results"][0]["name"] == "每轮都跑"
    register(conn, "每轮都跑", "path_exists", str(tmp_path), "", ttl_seconds=3600)
    second = run_all(conn)
    assert second["due"] == 0 and second["not_due"] == ["每轮都跑"]
    third = run_all(conn, only_due=False)
    assert third["due"] == 1, "手动巡检应忽略 TTL"
    assert probe_id in [row["id"] for row in third["results"]]


def test_run_all_writes_back_last_result(conn, tmp_path):
    register(conn, "目录存在", "path_exists", str(tmp_path))
    run_all(conn)
    row = list_probes(conn)[0]
    assert row["last_status"] == "ok"
    assert row["last_run"]
    assert row["last_value"] == "exists"


def test_sync_state_writes_probe_verified_fact(conn, tmp_path):
    register(conn, "坏路径", "path_exists", str(tmp_path / "gone"), "", ttl_seconds=0)
    run_all(conn)
    got = sync_state(conn)
    assert got["written"] == 1 and got["skipped"] == 0
    facts = _facts(conn)
    assert len(facts) == 1
    fact = facts[0]
    assert fact["entity"] == ENTITY and fact["relation"] == RELATION
    assert fact["trust"] == TRUST and fact["confidence"] == 0.95
    assert fact["status"] == "active"
    assert "坏路径" in fact["value"] and "fail" in fact["value"]


def test_sync_state_is_idempotent_for_same_observation(conn, tmp_path):
    register(conn, "坏路径", "path_exists", str(tmp_path / "gone"), "", ttl_seconds=0)
    run_all(conn)
    assert sync_state(conn)["written"] == 1
    run_all(conn)                              # 同样的观测再跑一轮
    again = sync_state(conn)
    assert again["written"] == 0 and again["skipped"] == 1
    assert len(_facts(conn)) == 1


def test_sync_state_supersedes_when_status_changes(conn, monkeypatch):
    monkeypatch.delenv("MEMAGENT_PROBE_FLAG", raising=False)
    probe_id = register(conn, "开关状态", "env_var", "MEMAGENT_PROBE_FLAG", "", ttl_seconds=0)
    run_all(conn)
    sync_state(conn)
    old = _facts(conn)[0]
    assert old["status"] == "active" and "未设置" in old["value"]
    monkeypatch.setenv("MEMAGENT_PROBE_FLAG", "1")
    assert run_one(conn, probe_id)["status"] == "ok"     # 环境变了
    got = sync_state(conn)
    assert got["written"] == 1 and got["superseded"] == 1
    facts = _facts(conn)
    new = [fact for fact in facts if fact["status"] == "active"]
    assert len(new) == 1 and "ok" in new[0]["value"]
    retired = [fact for fact in facts if fact["status"] == "superseded"]
    assert len(retired) == 1
    assert retired[0]["superseded_by"] == new[0]["id"]


def test_sync_state_skips_never_run_probe(conn, tmp_path):
    register(conn, "还没跑过", "path_exists", str(tmp_path))
    assert sync_state(conn)["written"] == 0
    assert _facts(conn) == []


def test_sync_state_facts_are_fts_searchable(conn, tmp_path):
    register(conn, "坏路径", "path_exists", str(tmp_path / "gone"), "", ttl_seconds=0)
    run_all(conn)
    sync_state(conn)
    rows = conn.execute("SELECT rowid FROM semantic_fts WHERE semantic_fts MATCH ?",
                        ("坏路径",)).fetchall()
    assert rows, "探针事实写进 semantic 后必须能被 FTS 搜到（否则等于没写）"


def test_seed_builtin_probes_is_idempotent(conn):
    first = seed_builtin_probes(conn, port=7890, drive="D:\\", env_name="MEMAGENT_HOME")
    second = seed_builtin_probes(conn, port=7890, drive="D:\\", env_name="MEMAGENT_HOME")
    assert first == second and len(first) == 5
    probes = list_probes(conn)
    assert len(probes) == 5
    kinds = {probe["name"]: probe["kind"] for probe in probes}
    assert kinds["python 版本"] == "cmd_version"
    assert kinds["node 版本"] == "cmd_version"
    assert kinds["7890 端口监听"] == "port_listening"
    assert kinds["D: 盘存在"] == "path_exists"
    assert kinds["MEMAGENT_HOME 已设置"] == "env_var"
    port_probe = [probe for probe in probes if probe["name"] == "7890 端口监听"][0]
    assert port_probe["ttl_seconds"] == 300, "端口是易变项，TTL 应短于默认 1h"
    version_probe = [probe for probe in probes if probe["name"] == "python 版本"][0]
    assert version_probe["ttl_seconds"] == DEFAULT_TTL


def test_key_kinds_cover_version_and_env(conn):
    assert KEY_KINDS == {"cmd_version", "env_var"}


def test_schema_has_source_and_origin_with_safe_defaults(conn):
    ensure_tables(conn)
    columns = {row[1]: row for row in conn.execute("PRAGMA table_info(probe)")}
    assert columns["source"][4] == "''"
    assert columns["origin"][4] == "'manual'"


def test_old_probe_table_is_migrated_in_place(conn):
    conn.executescript("""
    CREATE TABLE probe (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        kind TEXT NOT NULL,
        target TEXT NOT NULL DEFAULT '',
        expect TEXT NOT NULL DEFAULT '',
        ttl_seconds INTEGER NOT NULL DEFAULT 3600,
        last_run TEXT NOT NULL DEFAULT '',
        last_status TEXT NOT NULL DEFAULT '',
        last_value TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL DEFAULT ''
    );
    INSERT INTO probe(name,kind,target,expect) VALUES('老探针','path_exists','x','');
    """)
    conn.commit()
    probes = list_probes(conn)
    assert len(probes) == 1
    assert probes[0]["source"] == "" and probes[0]["origin"] == "manual"


def test_register_persists_source_and_origin(conn):
    probe_id = register(conn, "自动探针", "path_exists", ".", "exists",
                        source="11,12", origin="autogen")
    probe = list_probes(conn)[0]
    assert probe["id"] == probe_id
    assert probe["source"] == "11,12"
    assert probe["origin"] == "autogen"


def test_hostname_os_version_and_cpu_count_kinds(conn):
    host = register(conn, "本机主机名", "hostname", "", socket.gethostname().lower())
    assert run_one(conn, host)["status"] == "ok"

    os_probe = register(conn, "系统版本", "os_version", "", platform.version())
    got = run_one(conn, os_probe)
    assert got["status"] == "ok" and platform.version() in got["value"]

    cpu = register(conn, "CPU 数", "cpu_count", "", str(os.cpu_count()))
    assert run_one(conn, cpu)["status"] == "ok"
    bad_cpu = register(conn, "CPU 数不对", "cpu_count", "", "999999")
    assert run_one(conn, bad_cpu)["status"] == "fail"


def test_disk_usage_allows_five_point_drift(conn):
    root = os.path.abspath(os.sep)
    usage = shutil.disk_usage(root)
    percent = usage.used / usage.total * 100.0 if usage.total else 0.0
    ok = register(conn, "磁盘占用", "disk_usage", root, f"{percent:.1f}")
    assert run_one(conn, ok)["status"] == "ok"
    bad = register(conn, "磁盘占用差很多", "disk_usage", root, f"{percent + 50:.1f}")
    assert run_one(conn, bad)["status"] == "fail"


def test_command_exists_with_real_and_missing_command(conn):
    present = register(conn, "python 命令存在", "command_exists", "python", "exists")
    if shutil.which("python"):
        assert run_one(conn, present)["status"] == "ok"
    missing = register(conn, "假命令不存在", "command_exists",
                       "definitely-not-a-real-cmd-xyz-2026", "missing")
    assert run_one(conn, missing)["status"] == "ok"
    should_exist = register(conn, "假命令应该存在", "command_exists",
                            "definitely-not-a-real-cmd-xyz-2026", "exists")
    assert run_one(conn, should_exist)["status"] == "fail"


def test_gpu_info_reads_nvidia_smi_when_present(conn):
    if not shutil.which("nvidia-smi"):
        pytest.skip("宿主机没有 nvidia-smi，跳过 gpu_info")
    probe_id = register(conn, "GPU 型号", "gpu_info", "name", "nvidia")
    got = run_one(conn, probe_id)
    assert got["status"] == "ok"
    assert "NVIDIA" in got["value"].upper()


def test_new_kinds_are_registered_and_target_rules_are_explicit(conn):
    assert {"hostname", "os_version", "cpu_count", "gpu_info",
            "disk_usage", "command_exists"} <= set(KINDS)
    assert "command_exists" in KIND_NEEDS_TARGET
    assert "disk_usage" in KIND_NEEDS_TARGET
    assert "hostname" not in KIND_NEEDS_TARGET
    assert "os_version" not in KIND_NEEDS_TARGET
    assert "gpu_info" not in KIND_NEEDS_TARGET


def test_run_one_bad_argument_is_fail_not_raise(conn):
    """传错参数也算「这次检查做不了」，返回 fail 而不是抛异常。"""
    ensure_tables(conn)
    got = run_one(conn, 999999)                     # 不存在的 id
    assert got["status"] == "fail" and got["value"].startswith("error: LookupError")
    got = run_one(conn, object())                   # 不认识的类型
    assert got["status"] == "fail" and got["value"].startswith("error: TypeError")


def test_run_all_survives_dirty_ttl_value(conn, tmp_path):
    ensure_tables(conn)
    conn.execute(
        "INSERT INTO probe(name,kind,target,expect,ttl_seconds,last_run,last_status,last_value,created_at)"
        " VALUES('脏 TTL','path_exists',?,'', 'abc','','','','')", (str(tmp_path),))
    conn.commit()
    got = run_all(conn)                              # int('abc') 不许炸掉整轮巡检
    assert got["due"] == 1 and got["ok"] == 1


def test_sync_state_retires_failure_when_probe_recovers(conn, tmp_path):
    gone = str(tmp_path / "gone")
    register(conn, "临时路径", "path_exists", gone, "", ttl_seconds=0)
    run_all(conn)
    assert sync_state(conn)["written"] == 1
    assert _facts(conn)[0]["status"] == "active"
    # 环境修好了（路径出现）：非关键探针不新增「正常」事实，但旧的失败事实要退役
    register(conn, "临时路径", "path_exists", str(tmp_path), "exists", ttl_seconds=0)
    assert run_one(conn, list_probes(conn)[0])["status"] == "ok"
    got = sync_state(conn)
    assert got["written"] == 0 and got["superseded"] == 1
    assert all(fact["status"] == "superseded" for fact in _facts(conn))
