"""AI Agent 冲突裁决：解析、阈值、Token 作用域。"""
from memagent import token_usage
from memagent.adapters import llm
from memagent.consolidation import conflict_agent
from memagent.core.domain import SemanticFact


def _facts():
    old = SemanticFact(entity="项目", relation="发布路径", value="old/path",
                       status="active", confidence=0.8, evidence_count=3,
                       valid_from="2026-01-01T00:00:00+00:00")
    new = SemanticFact(entity="项目", relation="发布路径", value="new/path",
                       status="pending", confidence=0.7, evidence_count=1,
                       valid_from="2026-02-01T00:00:00+00:00")
    return old, new


def test_conflict_token_category_is_registered():
    assert token_usage.CATEGORY_LABELS["conflict"] == "AI 冲突裁决"
    assert "conflict" in token_usage.MEMORY_CATEGORIES


def test_adjudicate_parses_json_and_sets_conflict_token_scope(monkeypatch):
    seen = {}

    def fake_chat(prompt, system="", temperature=0.2):
        seen["scope"] = token_usage.current_scope()
        seen["prompt"] = prompt
        return '{"decision":"accept-new","confidence":0.91,"reason":"新路径是当前发布位置"}'

    monkeypatch.setattr(llm, "maintenance_available", lambda: True)
    monkeypatch.setattr(llm, "maintenance_chat", fake_chat)
    result = conflict_agent.adjudicate_conflict(*_facts(), reason="路径不同")

    assert result["resolution"] == "accept-new"
    assert result["confidence"] == 0.91
    assert result["channel"] == "maintenance"
    assert seen["scope"] == ("conflict", "conflict.adjudicate")
    assert "old/path" in seen["prompt"] and "new/path" in seen["prompt"]


def test_parse_decision_accepts_fenced_json():
    parsed = conflict_agent.parse_decision(
        '\x60\x60\x60json\n{"decision":"both","confidence":0.88,"reason":"互补"}\n\x60\x60\x60')
    assert parsed == {"resolution": "both", "confidence": 0.88, "reason": "互补"}


def test_adjudicate_low_confidence_defers(monkeypatch):
    monkeypatch.setattr(llm, "maintenance_available", lambda: True)
    monkeypatch.setattr(
        llm, "maintenance_chat",
        lambda *a, **k: '{"decision":"accept-new","confidence":0.4,"reason":"不确定"}')
    result = conflict_agent.adjudicate_conflict(*_facts())
    assert result["resolution"] == ""
    assert "阈值" in result["reason"] or "置信度" in result["reason"]


def test_adjudicate_bad_output_defers(monkeypatch):
    monkeypatch.setattr(llm, "maintenance_available", lambda: True)
    monkeypatch.setattr(llm, "maintenance_chat", lambda *a, **k: "我觉得应该保留新的")
    result = conflict_agent.adjudicate_conflict(*_facts())
    assert result["resolution"] == ""
    assert "格式" in result["reason"]


def test_adjudicate_model_unavailable_defers(monkeypatch):
    monkeypatch.setattr(llm, "maintenance_available", lambda: False)
    monkeypatch.setattr(llm, "llm_available", lambda: False)
    result = conflict_agent.adjudicate_conflict(*_facts())
    assert result["resolution"] == ""
    assert "不可用" in result["reason"]
