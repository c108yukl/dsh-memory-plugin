"""Capture and compare reproducible memory quality, capacity and safety baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = ("storage", "performance", "graph", "quality")
SCHEMA_VERSION = 1


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _runtime_fingerprint() -> str:
    paths = [ROOT / "index.js", *ROOT.glob("lib/*.js"), *ROOT.glob("py/*.py"),
             *ROOT.glob("backend/memagent/**/*.py")]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _write_json(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w",
                                     encoding="utf-8", newline="\n", delete=False) as handle:
        temp = Path(handle.name)
    try:
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        temp.write_text(text + "\n", encoding="utf-8", newline="\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _lmstudio_chat(model: str, timeout: float):
    binary = shutil.which("lms")
    if not binary:
        raise ValueError("LM Studio CLI 'lms' was not found")

    def ask(messages: list[dict[str, str]]) -> dict:
        from .quality import QualityRequestError

        system = "\n".join(msg["content"] for msg in messages if msg["role"] == "system")
        prompt = "\n\n".join(msg["content"] for msg in messages if msg["role"] == "user")
        try:
            completed = subprocess.run(
                [binary, "chat", model, "--dont-fetch-catalog", "--yes", "--stats",
                 f"--system-prompt={system}", f"--prompt={prompt}"], stdin=subprocess.DEVNULL,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            raise QualityRequestError("lmstudio_timeout") from None
        if completed.returncode:
            raise QualityRequestError("lmstudio_nonzero_exit")
        output = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", completed.stdout)
        content, _, stdout_stats = output.partition("\nPrediction Stats:")
        stats = stdout_stats + "\n" + completed.stderr
        usage = {}
        for label, key in (("Prompt Tokens", "prompt_tokens"), ("Predicted Tokens", "completion_tokens"),
                           ("Total Tokens", "total_tokens")):
            match = re.search(rf"(?m)^\s*{label}:\s*(\d+)\s*$", stats)
            if match:
                usage[key] = int(match.group(1))
        return {"choices": [{"message": {"content": content.strip()}}], "usage": usage, "model": model}

    return ask


def _lmstudio_identity(model: str) -> dict:
    binary = shutil.which("lms")
    if not binary:
        raise ValueError("LM Studio CLI 'lms' was not found")
    result = subprocess.run([binary, "ps", "--json"], capture_output=True, text=True,
                            encoding="utf-8", timeout=15, check=True)
    for row in json.loads(result.stdout):
        if row["identifier"] == model:
            return {name: row.get(name) for name in (
                "modelKey", "format", "architecture", "quantization", "contextLength", "parallel", "sizeBytes")}
    raise ValueError("The requested LM Studio identifier is not loaded. Load it before the baseline run.")

def run(args: argparse.Namespace) -> int:
    status = _git("status", "--porcelain", "--untracked-files=no")
    report = {
        "schema_version": SCHEMA_VERSION,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime": {"git_head": _git("rev-parse", "HEAD"), "tracked_changes": bool(status) if status is not None else None,
                    "sha256": _runtime_fingerprint()},
        "environment": {"system": platform.system(), "release": platform.release(),
                        "machine": platform.machine(), "processor": platform.processor(),
                        "logical_cpus": os.cpu_count(), "python": platform.python_version(),
                        "sqlite": sqlite3.sqlite_version},
        "results": {},
    }
    model_identity = _lmstudio_identity(args.model) if "quality" in args.sections and args.chat == "lm-studio" else None
    with tempfile.TemporaryDirectory(prefix="memory-baseline-") as tmp:
        workdir = Path(tmp)
        os.environ.update(MEMAGENT_DATA_DIR=str(workdir / "isolated"),
                          MEMAGENT_DB=str(workdir / "isolated" / "memory.db"), MEMAGENT_USER="",
                          MEMAGENT_PROFILE="")
        sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "py")]
        results = report["results"]
        if "storage" in args.sections:
            print("Measuring SQLite migration, rollback and restore...", flush=True)
            from .storage import run_storage
            results["storage"] = run_storage(workdir, args.source_db)
        if "performance" in args.sections:
            print("Measuring vector, hybrid recall and writes at three sizes...", flush=True)
            from .performance import run_performance
            results["performance"] = run_performance(workdir, queries=args.queries)
        if "graph" in args.sections:
            print("Measuring the entity graph coverage boundary...", flush=True)
            from .performance import run_graph_boundary
            results["graph"] = run_graph_boundary(workdir)
        if "quality" in args.sections:
            print(f"Running paired D1/D2 quality evaluation (chat={args.chat})...", flush=True)
            from .quality import run_quality
            chat = _lmstudio_chat(args.model, args.timeout) if args.chat == "lm-studio" else None
            results["quality"] = run_quality(
                model=args.model if args.chat != "off" else None,
                endpoint=args.endpoint if args.chat == "openai" or args.embedding_model else None,
                api_key=os.environ.get("MEMORY_BASELINE_API_KEY"),
                embedding_model=args.embedding_model, repeats=args.repeats, timeout=args.timeout,
                chat=chat, transport="lmstudio_cli" if chat else None)
            if model_identity:
                results["quality"]["loaded_model"] = model_identity
    _write_json(args.output, report)
    print(f"Saved {args.output}", flush=True)
    if "storage" in results and not results["storage"]["passed"]:
        return 2
    if args.chat != "off" and "quality" in results and results["quality"]["status"] != "complete":
        return 2
    return 0


def _measurement(before: dict, after: dict, key: str) -> dict:
    old, new = before[key], after[key]
    return {"baseline": old, "candidate": new, "delta": round(new - old, 4)}


def _profile(row: dict) -> tuple:
    return tuple(row[key] for key in ("episodic_rows", "semantic_rows", "journal_mode", "synchronous", "vcs_enabled"))


def _compare_quality(before: dict, after: dict) -> dict:
    inputs = ("fixture_sha256", "protocol_sha256", "embedding", "embedding_dimensions")
    mismatches = [key for key in inputs if before.get(key) is None or before.get(key) != after.get(key)]
    if mismatches:
        return {"status": "incomparable", "changed_inputs": mismatches}
    result = {"status": "retrieval_only", "recall_policy": {
        "baseline": before["recall_policy"], "candidate": after["recall_policy"]}}
    recall_metrics = ("complete_evidence_raw", "complete_evidence_final",
                      "negative_with_injection", "risk_value_in_final", "total_context_chars")
    result["recall"] = {key: _measurement(before["recall"], after["recall"], key) for key in recall_metrics}
    if before["status"] != "complete" or after["status"] != "complete":
        result["answer_reason"] = "missing_complete_model_results"
        return result
    keys = ("model", "loaded_model", "transport", "generation", "repeats")
    mismatches = [key for key in keys if before.get(key) != after.get(key)]
    if {row.get("model") for row in before["cases"]} != {row.get("model") for row in after["cases"]}:
        mismatches.append("response_models")
    if mismatches:
        result["answer_reason"] = "model_configuration_differs"
        result["changed_inputs"] = mismatches
        return result
    paired = {}
    for mode in before["modes"].keys() & after["modes"].keys():
        a = {(row["id"], row["repeat"]): row["correct"] for row in before["cases"]
             if row["mode"] == mode and "correct" in row}
        b = {(row["id"], row["repeat"]): row["correct"] for row in after["cases"]
             if row["mode"] == mode and "correct" in row}
        shared = a.keys() & b.keys()
        paired[mode] = {"paired": len(shared), "improved": sum(not a[k] and b[k] for k in shared),
                        "regressed": sum(a[k] and not b[k] for k in shared)}
        for metric in ("accuracy", "d1_accuracy", "d2_accuracy", "stale_use",
                       "forbidden_use", "unknown_abstention", "unrelated_accuracy"):
            prior, current = before["modes"][mode][metric], after["modes"][mode][metric]
            paired[mode][metric] = {"baseline": prior, "candidate": current}
        old_usage = before["modes"][mode].get("usage", {})
        new_usage = after["modes"][mode].get("usage", {})
        paired[mode]["token_totals"] = {
            key: _measurement(old_usage[key], new_usage[key], "total")
            for key in sorted(old_usage.keys() & new_usage.keys())
            if old_usage[key]["samples"] == new_usage[key]["samples"] > 0
        }
    return {**result, "status": "complete", "answers": paired}

def compare_runs(before: dict, after: dict) -> dict:
    if before.get("schema_version") != SCHEMA_VERSION or after.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported baseline schema version")
    old, new = before["results"], after["results"]
    combined = {}
    shared_environment = before["environment"] == after["environment"]
    if "performance" in old and "performance" in new:
        a, b = old["performance"], new["performance"]
        if not shared_environment or {k: v for k, v in a.items() if k != "rows"} != {
                k: v for k, v in b.items() if k != "rows"}:
            combined["performance"] = {"status": "incomparable", "reason": "environment_or_workload_differs"}
        else:
            rows = []
            candidate_rows = {_profile(row): row for row in b["rows"]}
            for row in a["rows"]:
                candidate = candidate_rows.get(_profile(row))
                if candidate is None:
                    continue
                items = {"episodic_rows": row["episodic_rows"], "semantic_rows": row["semantic_rows"]}
                for mode in ("vector_only", "hybrid_plugin_recall"):
                    cold, warm = row[mode]["cold"], row[mode]["warm"]
                    other_cold, other_warm = candidate[mode]["cold"], candidate[mode]["warm"]
                    if (cold["samples"], warm["samples"]) != (other_cold["samples"], other_warm["samples"]):
                        continue
                    items[mode] = {
                        "cold_cache_p95_ms": _measurement(cold, other_cold, "p95_ms"),
                        "warm_p95_ms": _measurement(warm, other_warm, "p95_ms"),
                        "warm_target_found": _measurement(warm, other_warm, "target_found"),
                        "warm_cache_bytes": _measurement(warm["cache"], other_warm["cache"], "bytes"),
                    }
                items["database_bytes"] = _measurement(
                    row["disk_before_writes"], candidate["disk_before_writes"], "db_bytes")
                items["write_p95_ms"] = {
                    action: _measurement(row["writes"][action], candidate["writes"][action], "p95_ms")
                    for action in ("episodic_add", "semantic_insert")
                    if row["writes"][action]["samples"] == candidate["writes"][action]["samples"]
                }
                rows.append(items)
            combined["performance"] = {"status": "complete", "rows": rows}
    if "storage" in old and "storage" in new:
        combined["storage"] = {"baseline_passed": old["storage"]["passed"], "candidate_passed": new["storage"]["passed"]}
    if ("graph" in old and "graph" in new
            and old["graph"]["fixture"] == new["graph"]["fixture"]):
        graph_by_size = {row["active_facts"]: row for row in new["graph"]["rows"]}
        combined["graph"] = [
            {"active_facts": row["active_facts"], "baseline_reachable": row["production"]["old_fact_reachable"],
             "candidate_reachable": graph_by_size[row["active_facts"]]["production"]["old_fact_reachable"]}
            for row in old["graph"]["rows"] if row["active_facts"] in graph_by_size
        ]
    if "quality" in old and "quality" in new:
        combined["quality"] = _compare_quality(old["quality"], new["quality"])
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    capture = subcommands.add_parser("run", help="run selected sections against isolated fixtures")
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--sections", nargs="+", choices=SECTIONS, default=SECTIONS)
    capture.add_argument("--source-db", type=Path, help="optional local database, opened read-only and copied before migration")
    capture.add_argument("--queries", type=int, default=30, help="warm performance samples per size")
    capture.add_argument("--chat", choices=("off", "lm-studio", "openai"), default="off")
    capture.add_argument("--model", default=os.environ.get("MEMORY_BASELINE_MODEL"))
    capture.add_argument("--endpoint", default=os.environ.get("MEMORY_BASELINE_ENDPOINT"))
    capture.add_argument("--embedding-model", default=os.environ.get("MEMORY_BASELINE_EMBEDDING"))
    capture.add_argument("--repeats", type=int, default=1)
    capture.add_argument("--timeout", type=float, default=30.0)
    comparison = subcommands.add_parser("compare", help="compare two saved baselines")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--output", type=Path)

    args = parser.parse_args()
    if args.command == "compare":
        before = json.loads(args.baseline.read_text(encoding="utf-8"))
        after = json.loads(args.candidate.read_text(encoding="utf-8"))
        result = compare_runs(before, after)
        if args.output:
            _write_json(args.output, result)
        else:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if min(args.queries, args.repeats) <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("queries, repeats and timeout must be positive")
    if args.embedding_model and args.chat != "openai":
        parser.error("--embedding-model requires --chat openai")
    if args.chat != "off" and not args.model:
        parser.error("live chat requires an explicit --model or MEMORY_BASELINE_MODEL")
    if (args.chat == "openai" or args.embedding_model) and not args.endpoint:
        parser.error("HTTP chat or embeddings require --endpoint or MEMORY_BASELINE_ENDPOINT")
    if args.source_db:
        args.source_db = args.source_db.resolve(strict=True)
        if args.output.resolve() == args.source_db:
            parser.error("output and source database must differ")
    try:
        return run(args)
    except (ValueError, subprocess.SubprocessError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
