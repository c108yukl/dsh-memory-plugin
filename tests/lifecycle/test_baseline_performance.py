"""Contracts for the isolated performance and association baselines."""
from pathlib import Path


def _performance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "py"))
    from evals.baseline import performance
    return performance


def test_performance_reports_exact_cache_tradeoff(tmp_path, monkeypatch):
    performance = _performance(monkeypatch)
    run = performance.run_performance(tmp_path, queries=2, sizes=((3, 5),),
                                      write_samples=2, cold_samples=1, cache_tradeoff_samples=2)
    row, = run["rows"]
    assert row["episodic_rows"] == 3
    assert row["semantic_rows"] == 5
    for lane in ("vector_only", "hybrid_plugin_recall"):
        assert row[lane]["cold"]["target_found"] == 1
        assert row[lane]["warm"]["target_found"] == 2
        assert row[lane]["warm"]["sql_rows_changed"] == 0
    tradeoff = row["cache_tradeoff"]
    assert tradeoff["identical_ranks_and_scores"] is True
    assert tradeoff["cache_enabled"]["cache"]["bytes"] > 0
    assert tradeoff["cache_disabled"]["cache"]["bytes"] == 0
    assert row["writes"]["episodic_add"]["samples"] == row["writes"]["semantic_insert"]["samples"] == 2
    assert not list(tmp_path.iterdir())


def test_graph_fixture_distinguishes_direct_match_from_association(tmp_path, monkeypatch):
    performance = _performance(monkeypatch)
    monkeypatch.setattr(performance.semantic, "_DEFAULT_FETCH_LIMIT", 12)
    result = performance.run_graph_boundary(tmp_path, samples=1)
    by_count = {row["active_facts"]: row for row in result["rows"]}
    assert by_count[12]["production"]["old_fact_reachable"] is True
    assert by_count[13]["production"]["old_fact_reachable"] is False
    assert by_count[13]["full_fixture"]["old_fact_reachable"] is True
    assert by_count[13]["old_fact_direct_fts"] is True
