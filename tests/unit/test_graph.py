# -*- coding: utf-8 -*-
"""graph 单元测试：依赖声明/反查、指纹提取、两跳脏传播。"""
import sqlite3

import pytest

from memagent.graph import (backfill_deps, clear_dirty, declare_dep, dependents_of,
                            deps_of, dirty_context, ensure, infer_deps, mark_dirty)

DDL = '''
CREATE TABLE semantic (id INTEGER PRIMARY KEY, entity TEXT, relation TEXT, value TEXT,
    status TEXT DEFAULT 'active', dirty INTEGER NOT NULL DEFAULT 0);
'''


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.executescript(DDL)
    ensure(c)
    return c


def test_infer_deps():
    refs = infer_deps("python 3.14 and node v24, 端口 7890, 路径 D:\\AI tree, 显存 8GB")
    assert "env:python" in refs and "env:node" in refs
    assert "port:7890" in refs
    assert "vram:8gb" in refs
    assert any(r.startswith("path:d:/") for r in refs)
    assert infer_deps("纯中文没有输入") == []
    assert infer_deps("2026 年 11 月 24 日") == []


def test_declare_and_dependents(conn):
    declare_dep(conn, 5, "env:python")
    declare_dep(conn, 5, "env:python")
    assert len(deps_of(conn, 5)) == 1
    assert dependents_of(conn, "env:python") == [5]


def test_mark_dirty_two_hops(conn):
    conn.execute("INSERT INTO semantic(id,entity,relation,value) VALUES(1,'a','b','c')")
    conn.execute("INSERT INTO semantic(id,entity,relation,value) VALUES(2,'a','b','d')")
    declare_dep(conn, 1, "env:python")
    declare_dep(conn, 2, "fact:1")
    r1 = mark_dirty(conn, "env:python", max_depth=1)
    assert r1["affected"] == [1]
    assert conn.execute("SELECT dirty FROM semantic WHERE id=2").fetchone()[0] == 0
    r2 = mark_dirty(conn, "env:python", max_depth=2)
    assert set(r2["affected"]) == {1, 2}
    assert conn.execute("SELECT dirty FROM semantic WHERE id=2").fetchone()[0] == 1
    assert clear_dirty(conn) == 2


def test_mark_dirty_dry_run(conn):
    conn.execute("INSERT INTO semantic(id,entity,relation,value) VALUES(1,'a','b','c')")
    declare_dep(conn, 1, "port:7890")
    r = mark_dirty(conn, "port:7890", apply=False)
    assert r["affected"] == [1]
    assert conn.execute("SELECT dirty FROM semantic WHERE id=1").fetchone()[0] == 0


def test_dirty_context_and_backfill(conn):
    conn.execute("INSERT INTO semantic(id,entity,relation,value,status,dirty) VALUES(1,'本机','env_state','python 3.14 可用','active',1)")
    declare_dep(conn, 1, "env:python")
    lines = dirty_context(conn)
    assert len(lines) == 1 and "#1" in lines[0] and "env:python" in lines[0]
    rep = backfill_deps(conn, apply=True)
    assert rep["scanned"] >= 1 and rep["declared"] >= 1
