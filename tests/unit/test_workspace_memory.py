import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from memagent import backup, settings, token_usage
from memagent.core.domain import SemanticFact
from memagent.storage import SqliteStore
from memagent.storage import full_text
from memagent.storage.workspaces import open_workspace

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "py"))
import memory_bridge
import workspace_memory
sys.path.pop(0)


@pytest.fixture
def root(tmp_path, monkeypatch):
    token_usage.reset_pending()
    monkeypatch.setattr(workspace_memory.llm, "embed_many", lambda texts: [[] for _ in texts])
    with SqliteStore(str(tmp_path / "memory.db")) as store:
        yield store
    token_usage.reset_pending()


def request(root, op, **args):
    return memory_bridge._run_workspace(root, op, args, memory_bridge.HANDLERS.get(op))


def test_agent_verifies_local_path_and_pending_is_searchable(root, tmp_path):
    moved = tmp_path / "new" / "release-test.txt"
    moved.parent.mkdir()
    moved.write_text("example", encoding="utf-8")
    old, _ = root.semantic.upsert(SemanticFact(entity="项目", relation="发布文件路径",
                                              value=str(tmp_path / "old" / moved.name)))
    new, _ = root.semantic.upsert(SemanticFact(entity="项目", relation="发布文件路径",
                                              value=str(moved), status="pending"))
    conflict = root.conflicts.create(old, new)
    assert request(root, "conflicts")["items"][0]["requiresUser"] is False
    assert any(f["id"] == new for f in request(root, "facts", status="all", q=moved.name)["items"])
    assert [fid for fid, _ in full_text.search(root.conn, "semantic", moved.name, 10,
                                              disputed_only=True)] == [new]
    assert new not in [fid for fid, _ in full_text.search(root.conn, "semantic", moved.name, 10)]
    result = request(root, "conflict.resolve", id=conflict, resolution="agent")
    assert (result["status"], result["resolution"]) == ("resolved", "accept-new")
    assert root.semantic.get(old).status == "superseded"
    assert root.semantic.get(new).status == "active"
    assert root.conn.execute("SELECT 1 FROM meta WHERE action='agent_verify'").fetchone()


@pytest.mark.parametrize("relation", ["回应方式", "项目区域"])
def test_agent_leaves_inconclusive_or_personal_conflict_pending(root, relation, monkeypatch):
    from memagent.consolidation import conflict_agent

    old, _ = root.semantic.upsert(SemanticFact(entity="user", relation=relation, value="a"))
    new, _ = root.semantic.upsert(SemanticFact(entity="user", relation=relation, value="b", status="pending"))
    conflict = root.conflicts.create(old, new)
    monkeypatch.setattr(conflict_agent, "adjudicate_conflict",
                        lambda old, new, reason="": {
                            "resolution": "", "confidence": 0.0,
                            "reason": "证据不足，保留待裁决", "channel": "maintenance",
                            "model": "test"})
    assert request(root, "conflicts")["items"][0]["requiresUser"] == (relation == "回应方式")
    result = request(root, "conflict.resolve", id=conflict, resolution="agent")
    assert result["status"] == "pending" and result["evidence"]
    assert root.semantic.get(old).status == "active"
    assert root.semantic.get(new).status == "pending"


def test_agent_resolve_all_uses_llm_and_keeps_deferred(root, tmp_path, monkeypatch):
    from memagent.consolidation import conflict_agent

    moved = tmp_path / "new" / "release-all.txt"
    moved.parent.mkdir()
    moved.write_text("example", encoding="utf-8")
    old_path, _ = root.semantic.upsert(SemanticFact(entity="项目", relation="发布文件路径",
                                                    value=str(tmp_path / "old" / moved.name)))
    new_path, _ = root.semantic.upsert(SemanticFact(entity="项目", relation="发布文件路径",
                                                    value=str(moved), status="pending"))
    path_conflict = root.conflicts.create(old_path, new_path)
    old_pref, _ = root.semantic.upsert(SemanticFact(entity="user", relation="回应方式", value="a"))
    new_pref, _ = root.semantic.upsert(SemanticFact(entity="user", relation="回应方式", value="b",
                                                    status="pending"))
    user_conflict = root.conflicts.create(old_pref, new_pref)
    old_topic, _ = root.semantic.upsert(SemanticFact(entity="user", relation="关注", value="a"))
    new_topic, _ = root.semantic.upsert(SemanticFact(entity="user", relation="关注", value="b",
                                                     status="pending"))
    topic_conflict = root.conflicts.create(old_topic, new_topic)

    calls = []

    def fake_adjudicate(old, new, reason=""):
        calls.append((old.id, new.id))
        if old.id == old_pref:
            return {"resolution": "accept-new", "confidence": 0.91,
                    "reason": "新版本明确更新", "channel": "maintenance", "model": "test"}
        return {"resolution": "", "confidence": 0.4,
                "reason": "置信度不足，保留待裁决", "channel": "maintenance",
                "model": "test"}

    monkeypatch.setattr(conflict_agent, "adjudicate_conflict", fake_adjudicate)

    result = request(root, "conflict.resolve-all")
    assert result["total"] == 3
    assert (result["resolvedByLocal"], result["resolvedByLlm"], result["deferred"],
            result["errors"]) == (1, 1, 1, 0)
    assert (result["resolved"], result["pendingAfter"]) == (2, 1)
    assert result["llmCalls"] == 2
    assert {item["conflictId"] for item in result["items"]} == {
        path_conflict, user_conflict, topic_conflict}
    assert root.semantic.get(old_path).status == "superseded"
    assert root.semantic.get(new_path).status == "active"
    assert root.conflicts.get(path_conflict)["status"] == "resolved"
    assert root.semantic.get(old_pref).status == "superseded"
    assert root.semantic.get(new_pref).status == "active"
    assert root.conflicts.get(user_conflict)["status"] == "resolved"
    assert root.semantic.get(old_topic).status == "active"
    assert root.semantic.get(new_topic).status == "pending"
    assert root.conflicts.get(topic_conflict)["status"] == "pending"
    assert calls == [(old_pref, new_pref), (old_topic, new_topic)]


def test_agent_accepts_new_when_old_was_already_archived(root, monkeypatch):
    from memagent.consolidation import conflict_agent

    old, _ = root.semantic.upsert(SemanticFact(entity="项目", relation="区域", value="华东"))
    root.semantic.set_status(old, "archived")
    new, _ = root.semantic.upsert(SemanticFact(entity="项目", relation="区域", value="华南",
                                               status="pending"))
    conflict = root.conflicts.create(old, new)
    monkeypatch.setattr(conflict_agent, "adjudicate_conflict",
                        lambda old, new, reason="": {
                            "resolution": "accept-new", "confidence": 0.9,
                            "reason": "新值更新", "channel": "maintenance", "model": "test"})
    result = request(root, "conflict.resolve", id=conflict, resolution="agent")
    assert result["status"] == "resolved"
    assert root.semantic.get(old).status == "archived"
    assert root.semantic.get(new).status == "active"


def test_agent_compares_complete_version_from_one_local_observation(root, monkeypatch):
    from memagent.consolidation.conflict_verification import KINDS

    old, _ = root.semantic.upsert(SemanticFact(entity="git", relation="版本", value="2.5"))
    new, _ = root.semantic.upsert(SemanticFact(entity="git", relation="版本", value="2.54.0", status="pending"))
    conflict = root.conflicts.create(old, new)
    calls = []

    def observed(target, expect, timeout):
        calls.append((target, expect, timeout))
        return "ok", "git version 2.54.0"

    monkeypatch.setitem(KINDS, "cmd_version", observed)
    result = request(root, "conflict.resolve", id=conflict, resolution="agent")
    assert result["resolution"] == "accept-new"
    assert calls == [("git", "", 5)]


def test_manual_receipt_origin_and_shard_isolation(root):
    alpha, beta = "a" * 64, "b" * 64
    args = dict(workspaceKey=alpha, sessionId="chat-a", seq=7, operationId="operation-1",
                entity="部署", relation="区域", value="华南")
    assert not request(root, "workspace.status", workspaceKey=alpha, sessionId="chat-a")["exists"]
    assert not Path(root.db_path + ".workspaces").exists()

    receipt = request(root, "workspace.save", **args)
    assert receipt == request(root, "workspace.save", **{**args, "value": "华北"})
    fact = request(root, "fact", workspaceKey=alpha, id=receipt["items"][0]["id"])
    assert fact["fact"]["value"] == "华南"
    assert fact["originEvents"] == [{"sessionId": "chat-a", "seq": 7}]
    assert request(root, "facts", workspaceKey=beta, status="all")["items"] == []
    assert request(root, "facts", status="all")["items"] == []
    assert request(root, "workspace.status", workspaceKey=alpha, sessionId="chat-b")["receipts"] == []


def test_background_turn_validates_quotes_and_counts_real_usage(root, monkeypatch):
    calls = []

    def chat(prompt, **kwargs):
        calls.append((json.loads(prompt), kwargs))
        token_usage.record_usage({"prompt_tokens": 17, "completion_tokens": 5}, model="stub", channel="maint")
        return json.dumps([
            {"entity": "构建", "relation": "工具", "value": "pnpm", "seq": 4, "quote": "项目统一用 pnpm"},
            {"entity": "构建", "relation": "环境", "value": "docker", "seq": 4, "quote": "项目统一用 pnpm"},
            {"entity": "构建", "relation": "工具", "value": "pnpm", "seq": 99, "quote": "项目统一用 pnpm"},
        ])

    monkeypatch.setattr(workspace_memory.llm, "maintenance_chat", chat)
    key = "a" * 64
    args = dict(workspaceKey=key, sessionId="chat-a", turn=1, refreshCard=True, workspaceName="Alpha",
                documents=[{"path": "README.md", "headings": ["构建"]}],
                messages=[{"seq": 4, "text": "项目统一用 pnpm"},
                          {"seq": 5, "text": "api_key: demo-secret-not-allowed"}])
    result = request(root, "workspace.turn", **args)
    assert len(result["items"]) == 1
    assert result == request(root, "workspace.turn", **args)
    assert len(calls) == 1 and calls[0][0] == [{"seq": 4, "text": "项目统一用 pnpm"}]
    assert token_usage.flush(root.conn) == 1
    usage = root.conn.execute("SELECT category, operation, total_tokens FROM token_usage").fetchone()
    assert tuple(usage) == ("auto_memory", "turn_review", 22)
    card = request(root, "workspace.card", workspaceKey=key)["card"]
    assert card["documents"][0]["headings"] == ["构建"]
    assert card["facts"][0]["value"] == "pnpm"
    request(root, "fact.archive", workspaceKey=key, id=result["items"][0]["id"], refreshCard=True)
    assert request(root, "workspace.card", workspaceKey=key)["card"]["facts"] == []


def test_valid_at_handles_old_value_timezone_and_archived_gap(root):
    fact_id, _ = root.semantic.upsert(SemanticFact(entity="发布", relation="环境", value="旧环境",
                                                   valid_from="2025-01-01T00:00:00Z"))
    root.conn.execute("UPDATE semantic SET status='archived',valid_to='2025-02-01T00:00:00Z' WHERE id=?",
                      (fact_id,))
    root.semantic.upsert(SemanticFact(entity="发布", relation="环境", value="新环境", status="pending",
                                      valid_from="2025-01-05T00:00:00Z"))
    root.conn.commit()
    assert request(root, "facts.at", entity="发布", relation="环境",
                   at="2025-02-01T07:59:59+08:00")["items"][0]["value"] == "旧环境"
    assert request(root, "facts.at", entity="发布", at="2025-02-01T08:00:00+08:00")["items"] == []
    request(root, "fact.archive", id=fact_id, restore=True)
    assert request(root, "facts.at", entity="发布", at="2025-02-02T00:00:00Z")["items"] == []
    assert request(root, "facts.at", entity="发布", at="2099-01-01T00:00:00Z")["items"][0]["value"] == "旧环境"
    with pytest.raises(workspace_memory.WorkspaceError, match="时区"):
        request(root, "facts.at", entity="发布", at="2025-01-01")
    root.semantic.upsert(SemanticFact(entity="限期说明", relation="值", value="测试",
                                      valid_from="2025-01-01T00:00:00Z", valid_to="2025-02-01T00:00:00Z"))
    assert request(root, "facts.at", entity="限期说明", at="2025-02-01T00:01:00Z")["items"] == []


def test_manual_secret_and_model_error_leave_no_false_receipt(root, monkeypatch):
    key = "a" * 64
    with pytest.raises(workspace_memory.WorkspaceError, match="凭证"):
        request(root, "workspace.save", workspaceKey=key, sessionId="chat-a", seq=0, operationId="operation-1",
                entity="项目", relation="环境", value="密码：fake-secret")
    monkeypatch.setattr(workspace_memory.llm, "maintenance_chat", lambda *a, **k: None)
    with pytest.raises(workspace_memory.WorkspaceError, match="不可用"):
        request(root, "workspace.turn", workspaceKey=key, sessionId="chat-a", turn=1,
                messages=[{"seq": 0, "text": "项目约定用 pnpm"}])
    with open_workspace(root, key) as shard:
        assert shard.semantic.count() == 0
    assert request(root, "workspace.status", workspaceKey=key, sessionId="chat-a")["receipts"] == []


def test_failed_card_update_rolls_back_archive(root, monkeypatch):
    key = "a" * 64
    saved = request(root, "workspace.save", workspaceKey=key, sessionId="chat-a", seq=1, operationId="operation-1",
                    entity="发布", relation="区域", value="华南")
    fact_id = saved["items"][0]["id"]

    def fail(*_):
        raise RuntimeError("card update failed")

    monkeypatch.setattr(workspace_memory, "refresh_card", fail)
    with pytest.raises(RuntimeError, match="card update failed"):
        request(root, "fact.archive", workspaceKey=key, id=fact_id, refreshCard=True)
    assert request(root, "fact", workspaceKey=key, id=fact_id)["fact"]["status"] == "active"


def test_backup_includes_workspace_data_and_receipts(root, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "BACKUP_DIR", str(tmp_path / "backups"))
    key = "a" * 64
    request(root, "workspace.save", workspaceKey=key, sessionId="chat-a", seq=1, operationId="operation-1",
            entity="发布", relation="区域", value="华南")
    manifest = backup.create_backup(root, include_sessions=False)
    entry = next(item for item in manifest["files"] if item["name"] == f"workspace:{key}")
    assert entry["integrity"] == "ok" and entry["counts"]["semantic"] == 1
    with closing(sqlite3.connect(entry["path"])) as saved:
        assert saved.execute("SELECT COUNT(*) FROM fact_origin").fetchone()[0] == 1
        assert saved.execute("SELECT COUNT(*) FROM workspace_receipt").fetchone()[0] == 1
    backup.create_backup(root, keep=1, include_sessions=False)
    assert not Path(entry["path"]).exists()


def test_lesson_chain_keeps_goal_cause_fix_quote_and_origin(root):
    key = "a" * 64
    args = dict(workspaceKey=key, sessionId="chat-a", seq=8, operationId="lesson-1",
                goal="发布 2.1.0", outcome="failure", cause="漏跑迁移脚本",
                fix="补跑迁移并加发布前检查", lesson="发布前先跑迁移脚本",
                quote="这次发布失败是因为漏跑了迁移脚本")
    result = request(root, "workspace.lesson", **args)
    assert result["status"] == "saved"
    assert result == request(root, "workspace.lesson", **args)
    items = request(root, "episodes", workspaceKey=key, lessons=True, status="all")["items"]
    assert len(items) == 1
    item = items[0]
    assert item["outcome"] == "failure"
    assert item["goal"] == "发布 2.1.0"
    assert item["cause"] == "漏跑迁移脚本"
    assert item["fix"] == "补跑迁移并加发布前检查"
    assert item["lesson"] == "发布前先跑迁移脚本"
    assert item["context"] == "这次发布失败是因为漏跑了迁移脚本"
    assert item["origins"] == [{"sessionId": "chat-a", "seq": 8}]
    assert "下次：发布前先跑迁移脚本" in item["summary"]
    # 成功但带教训的经历也在「失败与教训」视图里（过滤条件是 outcome=failure OR lesson 非空）
    request(root, "workspace.lesson", workspaceKey=key, sessionId="chat-a", seq=9,
            operationId="lesson-2", goal="发布 2.2.0", outcome="success",
            lesson="先跑迁移再发布", quote="这次发布成功")
    assert request(root, "episodes", workspaceKey=key, lessons=True, status="all")["total"] == 2
    assert request(root, "episodes", workspaceKey=key, outcome="success", status="all")["total"] == 1
