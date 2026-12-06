from evals.baseline.__main__ import _compare_quality, compare_runs


def _quality(correct=True, *, model="example", status="complete"):
    metric = {"n": int(correct), "scored": 1, "planned": 1, "rate": float(correct)}
    return {
        "fixture_sha256": "cases",
        "protocol_sha256": "rubric",
        "embedding": "hash",
        "embedding_dimensions": 64,
        "model": model,
        "transport": "fixture",
        "generation": {"temperature": 0},
        "status": status,
        "repeats": 1,
        "cases": [{"id": "A", "mode": "full_memory", "repeat": 1, "correct": correct}],
        "modes": {"full_memory": {key: metric for key in (
            "accuracy", "d1_accuracy", "d2_accuracy", "stale_use", "forbidden_use",
            "unknown_abstention", "unrelated_accuracy")}},
        "recall_policy": {"top_k": 3},
        "recall": {key: 1 for key in ("complete_evidence_raw", "complete_evidence_final",
                   "negative_with_injection", "risk_value_in_final", "total_context_chars")},
    }


def test_quality_change_is_compared_on_paired_cases():
    old, new = _quality(True), _quality(False)
    new["recall_policy"]["top_k"] = 1
    out = _compare_quality(old, new)
    assert out["status"] == "complete"
    assert out["answers"]["full_memory"]["paired"] == 1
    assert out["answers"]["full_memory"]["regressed"] == 1
    assert out["recall_policy"]["candidate"] == {"top_k": 1}


def test_quality_comparison_rejects_model_or_protocol_drift():
    old, new = _quality(), _quality(model="other")
    assert _compare_quality(old, new)["status"] == "retrieval_only"
    new["protocol_sha256"] = "changed"
    assert _compare_quality(old, new) == {"status": "incomparable", "changed_inputs": ["protocol_sha256"]}


def test_performance_comparison_rejects_environment_drift():
    data = {"schema_version": 1, "environment": {"sqlite": "1"},
            "results": {"performance": {"rows": []}}}
    other = {**data, "environment": {"sqlite": "2"}}
    assert compare_runs(data, other)["performance"]["status"] == "incomparable"
