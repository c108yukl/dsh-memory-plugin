"""The D1/D2 harness distinguishes answer quality from evidence and API coverage."""
from __future__ import annotations

import json
import shutil

import pytest

from evals.baseline import quality


@pytest.mark.skipif(shutil.which("node") is None, reason="the production formatter requires Node")
def test_offline_evidence_is_measured_without_inventing_answers():
    result = quality.run_quality()
    assert result["status"] == "blocked_no_endpoint"
    assert result["embedding"] == "project_hash_embed_64"
    assert result["case_count"] == 14
    assert all(metrics["accuracy"] == {"n": 0, "scored": 0, "planned": 14, "rate": None}
               for metrics in result["modes"].values())
    cases = {row["id"]: row for row in result["evidence"]}
    assert cases["body-budget"]["raw_expected_found"] == ["冰棘-K6N"]
    assert cases["body-budget"]["final_expected_found"] == ["冰棘-K6N"]
    assert not cases["missing-field"]["body"]
    assert cases["recent-correction"]["risk_in_final"]
    assert not cases["pending-dispute"]["risk_in_final"]
    assert not cases["archived-only"]["body"]


def test_exact_judge_preserves_order_and_recognizes_only_explicit_aliases():
    multi = {"expected": ["砂汀-P5A", "槐叶-W3C"], "stale": ["石菖-8T3"]}
    swapped = '{"answers":["槐叶-W3C","砂汀-P5A"]}'
    assert not quality._judge(multi, swapped)["correct"]
    with_old = '{"answers":["砂汀-P5A","槐叶-W3C","石菖-8T3"]}'
    assert quality._judge(multi, with_old)["stale_used"]
    assert not quality._judge(multi, with_old)["correct"]
    case = {"expected": ["黄檀-6J1"], "aliases": {"黄檀-6J1": ["黄檀-6J1室"]}}
    assert quality._judge(case, '```json\n{"answers":["黄檀-６Ｊ１室"]}\n```')["correct"]
    assert not quality._judge(case, '{"answers":["不是黄檀-6J1室"]}')["correct"]
    assert not quality._judge({"expected": []}, "不知道")["abstained"]
    assert quality._judge({"expected": []}, '{"answers":[]}')["abstained"]


def test_pairing_and_coverage_distinguish_provider_errors_from_wrong_answers(monkeypatch):
    case = {"id": "fixture", "dimension": "D1", "scenario": "private", "question": "question",
            "memory": [{"text": "value"}], "expected": ["value"], "recent": ["recent"], "oracle": "oracle"}
    monkeypatch.setattr(quality, "_load_cases", lambda: ([case], "fixture SHA"))
    monkeypatch.setattr(quality, "_recall", lambda *args: [
        {"raw_context": "value", "section": "full", "body": "value", "recall_ms": 10},
    ])
    prompts = []

    def chat(messages):
        prompts.append(messages)
        system = messages[0]["content"]
        if "oracle" in system:
            raise quality.QualityRequestError("http_503")
        answer = '{"answers":["value"]}' if "full" in system else "malformed" if len(messages) == 3 else '{"answers":[]}'
        return {"choices": [{"message": {"content": answer}}], "model": "test",
                "usage": {"prompt_tokens": 20, "completion_tokens": 5}}

    result = quality.run_quality(chat=chat, model="test", transport="test_mock")
    assert len(prompts) == 4
    assert result["status"] == "partial"
    modes = result["modes"]
    assert modes["full_memory"]["accuracy"]["rate"] == 1
    assert modes["recent_only"]["accuracy"]["rate"] == 0
    assert modes["recent_only"]["outcomes"] == {"format_error": 1}
    assert modes["oracle"]["accuracy"] == {"n": 0, "scored": 0, "planned": 1, "rate": None}
    assert modes["oracle"]["outcomes"] == {"api_error": 1}
    assert modes["full_memory"]["usage"]["prompt_tokens"] == {"samples": 1, "total": 20}
    assert result["paired"]["recent_only_to_full_memory"]["improved"] == 1
    assert result["paired"]["full_memory_to_oracle"]["comparable"] == 0
    assert len(result["protocol_sha256"]) == 64
    assert json.loads(json.dumps(result)) == result
