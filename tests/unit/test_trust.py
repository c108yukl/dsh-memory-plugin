# -*- coding: utf-8 -*-
"""trust 单元测试：映射、门禁、回填不拔高、伪造风险计数。"""
import sqlite3

import pytest

from memagent.trust import (TRUST_LEVELS, audit, backfill, can_promote_to_rule,
                            classify, rank, render_tag)

DDL = '''
CREATE TABLE episodic (id INTEGER PRIMARY KEY, source TEXT DEFAULT 'unknown',
    trust TEXT NOT NULL DEFAULT 'llm_inferred');
CREATE TABLE semantic (id INTEGER PRIMARY KEY, entity TEXT, relation TEXT, value TEXT,
    source_event_ids TEXT DEFAULT '[]', trust TEXT NOT NULL DEFAULT 'llm_inferred',
    confidence REAL DEFAULT 0.5, evidence_count INTEGER DEFAULT 1);
'''


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.executescript(DDL)
    return c


def test_classify_mapping():
    assert classify("user") == "user_direct"
    assert classify("tool") == "tool_stdout"
    assert classify("assistant") == "llm_inferred"
    assert classify("web") == "untrusted_web"
    assert classify("???") == "unknown"
    assert classify("x", verdict="probe_verified") == "probe_verified"


def test_rank_and_gate():
    assert rank("user_direct") > rank("probe_verified") > rank("tool_stdout")
    assert rank("unknown") < rank("llm_inferred")
    assert can_promote_to_rule("user_direct") and can_promote_to_rule("probe_verified")
    assert not can_promote_to_rule("llm_inferred")
    assert not can_promote_to_rule("untrusted_web")


def test_render_tag():
    assert render_tag("user_direct") == ""
    assert render_tag("llm_inferred") == "[模型推断]"
    assert render_tag("unknown") == "[未验证]"


def test_backfill_episodic_and_semantic(conn):
    conn.execute("INSERT INTO episodic(id,source) VALUES(1,'user')")
    conn.execute("INSERT INTO episodic(id,source) VALUES(2,'tool')")
    conn.execute("INSERT INTO episodic(id,source) VALUES(3,'assistant')")
    conn.execute("INSERT INTO episodic(id,source) VALUES(4,'mystery')")
    conn.execute("INSERT INTO semantic(id,entity,relation,value,source_event_ids) VALUES(10,'u','p','v','[1]')")
    conn.execute("INSERT INTO semantic(id,entity,relation,value,source_event_ids) VALUES(11,'u','p','no-source','[]')")
    stats = backfill(conn, apply=True)
    assert stats["episodic"]["changed"] == 3   # assistant 本来就是 llm_inferred，不算变更
    got = dict(conn.execute("SELECT id,trust FROM episodic"))
    assert got[1] == "user_direct" and got[2] == "tool_stdout"
    assert got[3] == "llm_inferred" and got[4] == "unknown"
    sem = dict(conn.execute("SELECT id,trust FROM semantic"))
    assert sem[10] == "user_direct"
    assert sem[11] == "llm_inferred"


def test_backfill_dry_run_writes_nothing(conn):
    conn.execute("INSERT INTO episodic(id,source) VALUES(1,'user')")
    stats = backfill(conn, apply=False)
    assert stats["episodic"]["changed"] == 1
    assert conn.execute("SELECT trust FROM episodic WHERE id=1").fetchone()[0] == "llm_inferred"


def test_audit_forged_risk(conn):
    conn.execute("INSERT INTO semantic(id,entity,relation,value,confidence,evidence_count) VALUES(1,'a','b','c',0.999,1)")
    conn.execute("INSERT INTO semantic(id,entity,relation,value,confidence,evidence_count) VALUES(2,'a','b','d',0.999,9)")
    rep = audit(conn)
    assert rep["forged_risk"] == 1
    assert rep["semantic"]["llm_inferred"] == 2
