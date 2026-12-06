"""Token 用量计量：作用域、usage 解析、落库与时间段聚合。

测试不联网；CloudClient 的 _request 用假响应替换。所有用例都清空全局队列，
避免不同测试之间串账。
"""
from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest

from memagent import token_usage
from memagent.adapters.llm.cloud_client import CloudClient
from memagent.adapters.llm.decision_client import DecisionClient
from memagent.core.clock import now_dt
from memagent.storage import SqliteStore


@pytest.fixture(autouse=True)
def _clean_queue():
    token_usage.reset_pending()
    yield
    token_usage.reset_pending()


@pytest.fixture()
def store(tmp_path):
    s = SqliteStore(str(tmp_path / "memory.db"))
    yield s
    s.close()


def _rows(conn):
    return [dict(r) for r in conn.execute(
        "SELECT created_at, category, operation, channel, model,"
        " prompt_tokens, completion_tokens, total_tokens, calls, estimated"
        " FROM token_usage ORDER BY id")]


def test_empty_summary_on_old_db_does_not_create_table():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    out = token_usage.summary(conn, "7d")
    assert out["totals"]["total"] == 0
    assert out["series"] == []
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "token_usage" not in tables
    assert token_usage.flush(conn) == 0
    assert "token_usage" not in {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}


def test_flush_empty_queue_is_zero_write(store):
    before = store.conn.total_changes
    assert token_usage.flush(store.conn) == 0
    assert store.conn.total_changes == before


def test_record_flush_and_aggregate(store):
    with token_usage.scope("probe", "probe.analysis"):
        token_usage.record_usage(
            {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
            model="m", channel="cloud", prompt_text="p", completion_text="c")
    with token_usage.scope("encoding", "pipeline.ingest"):
        token_usage.record_usage(
            {"input_tokens": 80, "output_tokens": 20},
            model="claude", channel="cloud", prompt_text="p", completion_text="c")

    assert token_usage.flush(store.conn) == 2
    rows = _rows(store.conn)
    assert [r["category"] for r in rows] == ["probe", "encoding"]
    assert rows[0]["total_tokens"] == 150
    assert rows[1]["total_tokens"] == 100

    out = token_usage.summary(store.conn, "7d")
    assert out["totals"] == {"prompt": 200, "completion": 50, "total": 250,
                             "calls": 2, "estimated": 0}
    assert out["groups"]["probe"]["total"] == 150
    assert out["groups"]["memory"]["total"] == 100
    assert out["groups"]["other"]["total"] == 0
    assert [c["key"] for c in out["categories"]] == ["probe", "encoding"]
    assert sum(s["total"] for s in out["series"]) == 250
    assert sum(s["probe"] for s in out["series"]) == 150
    assert sum(s["memory"] for s in out["series"]) == 100
    assert out["recent"][0]["category"] == "encoding"
    assert out["range"]["bucket"] == "day"


def test_missing_usage_is_estimated(store):
    with token_usage.scope("maintenance", "maintenance.chat"):
        token_usage.record_usage(
            {}, model="local", channel="local",
            prompt_text="中文" * 10, completion_text="答案")
    token_usage.flush(store.conn)
    row = _rows(store.conn)[0]
    assert row["estimated"] == 1
    assert row["prompt_tokens"] >= 10
    assert row["completion_tokens"] >= 1
    out = token_usage.summary(store.conn, "7d")
    assert out["totals"]["estimated"] == 1


def test_scoped_decorator_sets_category_and_operation(store):
    @token_usage.scoped("probe", "probe.custom")
    def work():
        token_usage.record_usage(
            {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            model="m", channel="cloud")

    work()
    token_usage.flush(store.conn)
    row = _rows(store.conn)[0]
    assert row["category"] == "probe"
    assert row["operation"] == "probe.custom"


def test_nested_scope_overrides_outer(store):
    with token_usage.scope("retrieval", "retrieval.embed"):
        with token_usage.scope("encoding", "pipeline.ingest"):
            token_usage.record_usage(
                {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                model="m", channel="cloud")
    token_usage.flush(store.conn)
    assert _rows(store.conn)[0]["category"] == "encoding"


def test_hour_and_day_buckets(store):
    now = now_dt()
    def insert(at, category, total):
        store.conn.execute(
            "INSERT INTO token_usage(created_at, category, operation, channel, model,"
            " prompt_tokens, completion_tokens, total_tokens, calls, estimated)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (at.isoformat(timespec="seconds"), category, "op", "cloud", "m",
             total, 0, total, 1, 0))
    insert(now - timedelta(hours=1), "probe", 10)
    insert(now - timedelta(days=1), "encoding", 20)
    store.conn.commit()

    out = token_usage.summary(store.conn, "24h")
    assert out["range"]["bucket"] == "hour"
    assert len(out["series"]) == 24
    assert sum(s["total"] for s in out["series"]) == 10
    assert out["totals"]["total"] == 10

    out7 = token_usage.summary(store.conn, "7d")
    assert out7["range"]["bucket"] == "day"
    assert len(out7["series"]) == 7
    assert out7["totals"]["total"] == 30


def test_cloud_client_chat_records_usage(store, monkeypatch):
    client = CloudClient(url="http://127.0.0.1:9", api_key="k", model="m")
    monkeypatch.setattr(client, "_request", lambda path, payload=None: {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
    })
    with token_usage.scope("probe", "probe.analysis"):
        assert client.chat("hi", system="sys") == "ok"
    token_usage.flush(store.conn)
    row = _rows(store.conn)[0]
    assert row["category"] == "probe"
    assert row["channel"] == "cloud"
    assert row["model"] == "m"
    assert row["prompt_tokens"] == 11
    assert row["completion_tokens"] == 4
    assert row["total_tokens"] == 15


def test_decision_client_records_usage(store, monkeypatch):
    client = DecisionClient(url="http://127.0.0.1:9", api_key="k", model="sysone")
    monkeypatch.setattr(client, "_request", lambda payload: {
        "answers": {"gate": {"noul": 0.73}},
        "usage": {"input_tokens": 17},
    })
    answer = client.ask({"text": "hi"}, "noul", "判一下", {"true": "要", "false": "不要"},
                        question_id="gate")
    assert answer is not None and answer.value == 0.73
    token_usage.flush(store.conn)
    row = _rows(store.conn)[0]
    assert row["category"] == "encoding"
    assert row["operation"] == "attention.decision"
    assert row["channel"] == "decision"
    assert row["model"] == "sysone"
    assert row["prompt_tokens"] == 17
    assert row["completion_tokens"] == 0
    assert row["total_tokens"] == 17


def test_cloud_client_embed_records_usage(store, monkeypatch):
    client = CloudClient(url="http://127.0.0.1:9", api_key="k", kind="embed")
    monkeypatch.setattr(client, "_request", lambda path, payload=None: {
        "data": [{"index": 0, "embedding": [0.1, 0.2]}],
        "usage": {"prompt_tokens": 9, "total_tokens": 9},
    })
    with token_usage.scope("retrieval", "retrieval.embed"):
        vec = client.embed("hello")
    assert vec == [0.1, 0.2]
    token_usage.flush(store.conn)
    row = _rows(store.conn)[0]
    assert row["category"] == "retrieval"
    assert row["channel"] == "cloud"
    assert row["total_tokens"] == 9
