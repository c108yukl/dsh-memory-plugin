
# -*- coding: utf-8 -*-
"""VCS 单元测试：触发器捕获、事务折叠、分支 overlay、快照/diff/materialize、bisect。"""
import json
import os
import sqlite3

import pytest

from memagent.vcs import VCS

BASE = """
CREATE TABLE semantic (
    id INTEGER PRIMARY KEY AUTOINCREMENT, entity TEXT NOT NULL, relation TEXT NOT NULL,
    value TEXT NOT NULL, confidence REAL DEFAULT 0, valid_from TEXT NOT NULL, valid_to TEXT DEFAULT '',
    status TEXT DEFAULT 'active', evidence_count INTEGER DEFAULT 1, validity_context TEXT NOT NULL DEFAULT '',
    superseded_by INTEGER DEFAULT 0, raw_entity TEXT DEFAULT '', raw_value TEXT DEFAULT '',
    hit_count INTEGER DEFAULT 0, embedding TEXT DEFAULT '[]',
    trust TEXT NOT NULL DEFAULT 'llm_inferred', dirty INTEGER NOT NULL DEFAULT 0);
CREATE TABLE episodic (
    id INTEGER PRIMARY KEY AUTOINCREMENT, summary TEXT NOT NULL, context TEXT DEFAULT '',
    action TEXT DEFAULT '', outcome TEXT DEFAULT '', importance REAL DEFAULT 0, status TEXT DEFAULT 'active',
    source TEXT NOT NULL DEFAULT 'unknown', arousal REAL DEFAULT 0, category TEXT DEFAULT '',
    digest TEXT DEFAULT '', shadowed_values TEXT DEFAULT '[]', is_summary INTEGER DEFAULT 0,
    access_count INTEGER DEFAULT 0, embedding TEXT DEFAULT '[]', trust TEXT NOT NULL DEFAULT 'llm_inferred');
CREATE TABLE procedural (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, trigger TEXT DEFAULT '',
    policy TEXT DEFAULT '', status TEXT DEFAULT 'active', success_count INTEGER DEFAULT 0);
CREATE TABLE memory_conflict (conflict_id INTEGER PRIMARY KEY AUTOINCREMENT, old_id INTEGER NOT NULL,
    new_id INTEGER NOT NULL, status TEXT DEFAULT 'pending', resolution TEXT DEFAULT '', reason TEXT DEFAULT '');
"""


@pytest.fixture()
def vcs(tmp_path):
    db = str(tmp_path / "m.db")
    c = sqlite3.connect(db)
    c.executescript(BASE)
    c.commit()
    c.close()
    v = VCS.open(db)
    v.init()
    yield v
    v.conn.close()


def add_sem(v, entity="user", relation="prefers", value="简洁"):
    return v.conn.execute(
        "INSERT INTO semantic(entity,relation,value,confidence,valid_from) VALUES(?,?,?,0.8,'2026-01-01')",
        (entity, relation, value))


def test_init_idempotent(vcs):
    d1 = vcs.init()
    d2 = vcs.init()
    assert d1["main_branch"] == d2["main_branch"] == 1
    assert vcs._one("SELECT COUNT(*) c FROM vcs_ctx")["c"] == 1
    assert d1["triggers"] >= 12
    assert vcs.verify()["ok"]


def test_insert_creates_auto_commit(vcs):
    add_sem(vcs); vcs.conn.commit()
    log = vcs.log(5)
    assert len(log) == 1 and "semantic.create" in log[0]["message"]
    v = vcs.show(log[0]["id"])["versions"][0]
    assert v["op"] == "create" and v["table_name"] == "semantic"
    payload = json.loads(v["after_json"])
    assert payload["value"] == "简洁"
    assert "embedding" not in payload


def test_counter_only_update_produces_no_commit(vcs):
    add_sem(vcs); vcs.conn.commit()
    n0 = len(vcs.log(50))
    vcs.conn.execute("UPDATE semantic SET hit_count=hit_count+1, embedding='[1,2]'")
    vcs.conn.commit()
    assert len(vcs.log(50)) == n0


def test_value_update_records_before_after(vcs):
    add_sem(vcs); vcs.conn.commit()
    vcs.conn.execute("UPDATE semantic SET value='详细' WHERE id=1")
    vcs.conn.commit()
    c = vcs.log(1)[0]
    vers = vcs.show(c["id"])["versions"]
    assert len(vers) == 1 and vers[0]["op"] == "update"
    assert json.loads(vers[0]["before_json"])["value"] == "简洁"
    assert json.loads(vers[0]["after_json"])["value"] == "详细"


def test_transaction_folds_writes(vcs):
    before = len(vcs.log(100))
    with vcs.transaction("批量写入"):
        for i in range(3):
            add_sem(vcs, value="v%d" % i)
    log = vcs.log(100)
    assert len(log) == before + 1
    assert log[0]["message"] == "批量写入"
    assert json.loads(log[0]["stats"])["versions"] == 3
    assert vcs.head() == log[0]["id"]


def test_transaction_rollback(vcs):
    with pytest.raises(RuntimeError):
        with vcs.transaction("会失败"):
            add_sem(vcs, value="x")
            raise RuntimeError("boom")
    assert vcs._one("SELECT COUNT(*) c FROM semantic")["c"] == 0
    assert vcs._one("SELECT COUNT(*) c FROM vcs_version")["c"] == 0


def test_empty_transaction_leaves_no_commit(vcs):
    n0 = len(vcs.log(100))
    with vcs.transaction("空提交"):
        pass
    assert len(vcs.log(100)) == n0


def test_branch_overlay_merge_reset(vcs):
    add_sem(vcs); vcs.conn.commit()   # id=1 on main
    head = vcs.head()
    vcs.fork("sub-1", scope="subagent")
    rows = vcs.branch_rows("sub-1", "semantic")
    assert 1 in rows and rows[1]["value"] == "简洁"      # 读得到 main
    vcs.shadow_put("sub-1", "semantic", 1, {"value": "分支改"}, op="update")
    vcs.shadow_put("sub-1", "semantic", 99,
                   {"entity": "x", "relation": "y", "value": "新", "valid_from": "2026-01-01"}, op="create")
    assert vcs.branch_rows("sub-1", "semantic")[1]["value"] == "分支改"
    assert vcs.branch_rows("sub-1", "semantic")[99]["value"] == "新"
    # 主库不受影响
    assert vcs.conn.execute("SELECT value FROM semantic WHERE id=1").fetchone()[0] == "简洁"
    d = vcs.branch_diff("sub-1")
    assert len(d["changed"]) == 1 and len(d["added"]) == 1
    r = vcs.merge("sub-1")
    assert r["rows"] == 2 and r["commit"] > head
    assert vcs.conn.execute("SELECT value FROM semantic WHERE id=1").fetchone()[0] == "分支改"
    assert vcs.conn.execute("SELECT COUNT(*) FROM semantic").fetchone()[0] == 2
    # merge 也进了 main 的历史
    assert vcs.head() == r["commit"]
    # reset 只清 overlay
    vcs.fork("sub-2")
    vcs.shadow_put("sub-2", "semantic", 1, {"value": "乱写"})
    assert vcs.reset("sub-2") == 1
    assert vcs.shadow("sub-2") == {}


def test_snapshot_diff_materialize(vcs, tmp_path):
    with vcs.transaction("c1"):
        add_sem(vcs, value="v1")
    c1 = vcs.head()
    with vcs.transaction("c2"):
        vcs.conn.execute("UPDATE semantic SET value='v2' WHERE id=1")
        add_sem(vcs, value="v3", relation="likes")
    c2 = vcs.head()
    s1 = vcs.snapshot(c1)["semantic"]
    assert s1[1]["value"] == "v1" and 2 not in s1
    d = vcs.diff(c1, c2)
    assert len(d["changed"]) == 1 and len(d["added"]) == 1
    out = str(tmp_path / "snap.db")
    vcs.materialize(c2, out)
    c = sqlite3.connect(out)
    vals = sorted(r[0] for r in c.execute("SELECT value FROM semantic"))
    assert vals == ["v2", "v3"]
    assert c.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name LIKE 'vcs_%'").fetchone()[0] == 0
    c.close()


def test_bisect_finds_first_bad(vcs):
    with vcs.transaction("good"):
        add_sem(vcs, value="a")
    good = vcs.head()
    bad = None
    # 用 value 而不是 confidence 制造状态变更：confidence 单独变化属于读侧衰减，
    # 已刻意排除在版本比对之外（见 schema.py 的 _TABLES 注释）。
    for i in range(9):
        with vcs.transaction("step%d" % i):
            vcs.conn.execute("UPDATE semantic SET value=? WHERE id=1", ("v%d" % i,))
        if bad is None and i == 6:
            bad = vcs.head()
    def ok(cid):
        return int(vcs.snapshot(cid)["semantic"][1]["value"][1:]) < 6
    got = vcs.bisect(good, bad, ok)
    assert got == bad


def test_verify_flags_orphans(vcs):
    assert vcs.verify()["ok"]

def test_import_current_state_then_incremental(tmp_path):
    """baseline 导入不触发版本；之后的增量写才产生 commit。"""
    db = str(tmp_path / "b.db")
    c = sqlite3.connect(db)
    c.executescript(BASE)
    c.execute("INSERT INTO semantic(entity,relation,value,confidence,valid_from) VALUES('u','p','v',0.9,'2026-01-01')")
    c.commit(); c.close()
    v = VCS.open(db); v.init()
    cid = v.import_current_state("baseline")
    assert cid == 1 and v.head() == 1
    assert v._one("SELECT COUNT(*) c FROM vcs_version")["c"] == 1
    v.conn.execute("UPDATE semantic SET value='v2' WHERE id=1")
    v.conn.commit()
    assert len(v.log(10)) == 2 and v.head() == 2
    v.conn.close()


def test_store_mounts_vcs(tmp_path, monkeypatch):
    """SqliteStore 默认挂载 VCS；MEMAGENT_VCS=0 时不挂。"""
    from memagent.storage import SqliteStore
    monkeypatch.setenv("MEMAGENT_VCS", "1")
    s1 = SqliteStore(str(tmp_path / "s1.db"))
    assert s1.vcs is not None
    assert s1.conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='trigger'"
                           " AND name LIKE 'vcs_%'").fetchone()[0] >= 12
    s1.conn.close()
    monkeypatch.setenv("MEMAGENT_VCS", "0")
    s2 = SqliteStore(str(tmp_path / "s2.db"))
    assert s2.vcs is None
    s2.conn.close()
