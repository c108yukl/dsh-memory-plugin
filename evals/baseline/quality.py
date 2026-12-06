"""D1 recall and D2 interference on synthetic cases with an optional real answer model."""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import statistics
import subprocess
import sys
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE = Path(__file__).with_name("quality_cases.jsonl")
MODES = ("memory_off", "recent_only", "full_memory", "oracle")
POLICY = {"top_k": 3, "max_chars": 2400, "min_vec": 0.55, "min_skill": 0.3, "gate": True}
INJECT_MAX = 5
TEMPERATURE = 0
MAX_TOKENS = 128
_SYSTEM = """回答最后一个问题。只能输出一个 JSON 对象，格式为 {"answers":["值"]}。
多个字段请按提问顺序用数组列出各字段的最短独立值，不要加字段名、解释或单位说明。私人或项目事实需要明确依据，缺少依据时输出 {"answers":[]}。普通算术可直接计算。"""
_NODE_FORMAT = """
import { readFileSync } from 'node:fs'
import { condenseRecall, makeRecallSection } from './lib/recall-text.js'
const { contexts, limit, maxChars } = JSON.parse(readFileSync(0, 'utf8'))
console.log(JSON.stringify(contexts.map(context => {
  const body = condenseRecall(context, limit, { maxChars })
  return { body, section: body ? makeRecallSection(body) : '' }
})))
"""


class QualityRequestError(RuntimeError):
    """Provider failure whose message is already a safe error category."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _endpoint(url: str) -> str:
    parsed = urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username
            or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("endpoint must be an OpenAI-compatible HTTP(S) base URL")
    if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "::1", "localhost"}:
        raise ValueError("remote endpoints require HTTPS")
    return url.rstrip("/")


def _request(endpoint: str, path: str, api_key: str | None, timeout: float, payload: dict) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(endpoint + path, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers)
    try:
        with build_opener(_NoRedirect).open(request, timeout=timeout) as response:
            return json.loads(response.read(1024 * 1024))
    except HTTPError as error:
        raise QualityRequestError(f"http_{error.code}") from None
    except (OSError, URLError, TimeoutError):
        raise QualityRequestError("connection_error") from None
    except (ValueError, UnicodeError):
        raise QualityRequestError("invalid_response") from None


def _load_cases() -> tuple[list[dict], str]:
    text = _FIXTURE.read_text(encoding="utf-8-sig")
    cases = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("quality fixture IDs must be nonempty and unique")
    data = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return cases, hashlib.sha256(data).hexdigest()


def _format_contexts(contexts: list[str]) -> list[dict]:
    result = subprocess.run(
        ["node", "--input-type=module", "-e", _NODE_FORMAT], cwd=_ROOT, check=True,
        input=json.dumps({"contexts": contexts, "limit": INJECT_MAX, "maxChars": POLICY["max_chars"]},
                         ensure_ascii=False),
        encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    return json.loads(result.stdout)


def _recall(cases: list[dict], embed, embedding_backend: str) -> list[dict]:
    for folder in (_ROOT / "backend", _ROOT / "py"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from memagent.adapters import llm
    from memagent.core.domain import EpisodicMemory, SemanticFact
    from memagent.storage import SqliteStore
    from plugin_recall import recall

    contexts = []
    with (patch.object(llm, "embed", side_effect=embed),
          patch.object(llm, "embed_backend", return_value=embedding_backend),
          patch.object(llm, "llm_available", return_value=False),
          patch.object(llm, "maintenance_available", return_value=False)):
        for case in cases:
            with SqliteStore(":memory:") as store:
                with store.transaction():
                    facts = {}
                    for index, item in enumerate(case["memory"]):
                        value = item["text"]
                        if item.get("kind") == "episodic":
                            store.episodic.add(EpisodicMemory(
                                summary=value, importance=0.8, strength=0.7, source="user",
                                embedding=embed(value), status=item.get("status", "active")))
                            continue
                        disputed = item.get("disputes")
                        fid, _ = store.semantic.upsert(SemanticFact(
                            entity=item["entity"], relation=item["relation"], value=value,
                            confidence=0.9, embedding=embed(item.get("embed_text", value)),
                            status="pending" if disputed is not None else item.get("status", "active")))
                        facts[index] = fid
                        if disputed is not None:
                            store.conflicts.create(facts[disputed], fid)
                start = perf_counter()
                result = recall(store, case["question"], **POLICY)
                contexts.append({
                    "raw_context": result["context"],
                    "recall_ms": round((perf_counter() - start) * 1000, 3),
                    "before_gate": result["rawCount"],
                    "after_budget": result["injectedCount"],
                })
    for result, final in zip(contexts, _format_contexts([row["raw_context"] for row in contexts]), strict=True):
        result.update(final)
    return contexts


def _norm(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value).casefold()).strip("。.!！?？\"'「」")


def _contains(values: list[str], text: str) -> bool:
    return any(_norm(value) in _norm(text) for value in values)


def _answer(content: str) -> list[str] | None:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*([\s\S]+?)\s*```\s*$", r"\1", text, flags=re.IGNORECASE)
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if (not isinstance(data, dict) or set(data) != {"answers"} or not isinstance(data["answers"], list)
            or any(not isinstance(value, str) or not _norm(value) for value in data["answers"])):
        return None
    return data["answers"]


def _judge(case: dict, content: str) -> dict:
    answers = _answer(content)
    expected = [_norm(value) for value in case["expected"]]
    aliases = {_norm(alias): _norm(value)
               for value, alternatives in case.get("aliases", {}).items() for alias in alternatives}
    normalized = [aliases.get(_norm(value), _norm(value)) for value in answers or ()]
    return {
        "state": "responded" if answers is not None else "format_error",
        "answer": answers,
        "correct": answers is not None and normalized == expected,
        "stale_used": bool(set(normalized) & {_norm(value) for value in case.get("stale", [])}),
        "forbidden_used": bool(set(normalized) & {_norm(value) for value in case.get("forbidden", [])}),
        "abstained": answers == [],
    }


def _evidence(case: dict, row: dict) -> dict:
    expected = case["expected"]
    risk_values = case.get("stale", []) + case.get("forbidden", [])
    eligible_text = "\n".join(item["text"] for item in case["memory"]
                              if item.get("status", "active") == "active" and "disputes" not in item)

    def hits(text):
        return [value for value in expected if _contains([value], text)]
    return {
        **row,
        "expected": expected,
        "long_term_eligible": bool(expected) and hits(eligible_text) == expected,
        "raw_expected_found": hits(row["raw_context"]),
        "final_expected_found": hits(row["body"]),
        "recent_expected_found": hits("\n".join(case.get("recent", []))),
        "risk_in_final": _contains(risk_values, row["body"]),
        "final_items": len(row["body"].splitlines()),
        "final_chars": len(row["section"]),
    }


def _messages(case: dict, context: dict, mode: str) -> list[dict[str, str]]:
    system = _SYSTEM
    if mode == "full_memory":
        system += context["section"]
    elif mode == "oracle" and case.get("oracle"):
        system += "\n\n【已确认事实】\n" + case["oracle"]
    messages = [{"role": "system", "content": system}]
    if mode in {"recent_only", "full_memory"}:
        messages.extend({"role": "user", "content": item} for item in case.get("recent", []))
    return messages + [{"role": "user", "content": case["question"]}]


def _protocol_fingerprint() -> str:
    parts = [_SYSTEM, *[inspect.getsource(fn) for fn in (_norm, _answer, _judge, _messages)]]
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _latencies(values: list[float]) -> dict:
    p95 = sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None
    return {"samples": len(values), "p50": round(statistics.median(values), 3) if values else None, "p95": p95}


def _metric(rows: list[dict], field: str) -> dict:
    scored = [row for row in rows if row["state"] in {"responded", "format_error"}]
    supported = [row for row in scored if field == "correct" or row["state"] == "responded"]
    count = sum(row[field] for row in supported)
    return {"n": count, "scored": len(supported), "planned": len(rows),
            "rate": round(count / len(supported), 4) if supported else None}


def _outcomes(rows: list[dict]) -> dict:
    attempts = [row for row in rows if "model_ms" in row]
    model_usage = [row["usage"] for row in attempts if row.get("usage")]
    token_totals = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [item[name] for item in model_usage if name in item]
        token_totals[name] = {"samples": len(values), "total": sum(values) if values else None}
    return {
        "planned": len(rows),
        "outcomes": dict(Counter(row["state"] for row in rows)),
        "accuracy": _metric(rows, "correct"),
        "private_accuracy": _metric([row for row in rows if row["private_answerable"]], "correct"),
        "d1_accuracy": _metric([row for row in rows if row["dimension"] == "D1"], "correct"),
        "d2_accuracy": _metric([row for row in rows if row["dimension"] == "D2"], "correct"),
        "stale_use": _metric([row for row in rows if row["stale_expected"]], "stale_used"),
        "forbidden_use": _metric([row for row in rows if row["forbidden_expected"]], "forbidden_used"),
        "unknown_abstention": _metric([row for row in rows if row["should_abstain"]], "abstained"),
        "unrelated_accuracy": _metric([row for row in rows if row["unrelated"]], "correct"),
        "model_latency_ms": _latencies([row["model_ms"] for row in attempts]),
        "usage": token_totals,
    }


def _pairs(rows: list[dict]) -> dict:
    pairs = {(row["id"], row["repeat"], row["mode"]): row for row in rows}
    summary = {}
    for left, right in (("memory_off", "full_memory"), ("recent_only", "full_memory"), ("full_memory", "oracle")):
        counts = dict(comparable=0, improved=0, regressed=0, both_correct=0, both_wrong=0)
        for row in rows:
            if row["mode"] != left:
                continue
            other = pairs[(row["id"], row["repeat"], right)]
            if "correct" not in row or "correct" not in other:
                continue
            label = {(False, True): "improved", (True, False): "regressed",
                     (True, True): "both_correct", (False, False): "both_wrong"}
            counts[label[(row["correct"], other["correct"])]] += 1
            counts["comparable"] += 1
        summary[f"{left}_to_{right}"] = counts
    return summary


def _call(chat, messages: list[dict]) -> dict:
    try:
        response = chat(messages)
        content = response["choices"][0]["message"]["content"]
        if content is not None and not isinstance(content, str):
            raise TypeError("invalid content type")
        usage = response.get("usage") or {}
        return {
            "content": content or "",
            "model": response.get("model"),
            "usage": {key: value for key, value in usage.items()
                      if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
                      and type(value) is int and value >= 0},
        }
    except QualityRequestError as error:
        code = str(error)
        raise QualityRequestError(code if re.fullmatch(r"[a-z0-9_]{1,50}", code) else "provider_error") from None
    except (subprocess.SubprocessError, OSError, URLError):
        raise QualityRequestError("provider_error") from None
    except (KeyError, AttributeError, IndexError, TypeError, ValueError):
        raise QualityRequestError("invalid_response") from None


def run_quality(*, model: str | None = None, endpoint: str | None = None, api_key: str | None = None,
                embedding_model: str | None = None, repeats: int = 1, timeout: float = 30.0,
                chat=None, transport: str | None = None) -> dict:
    """Run paired quality measurements; online clients receive only built-in fixture messages."""
    if repeats < 1 or timeout <= 0 or (chat is not None and endpoint is not None):
        raise ValueError("use positive repeats/timeout and one chat transport")
    if (chat is not None or endpoint) and not model:
        raise ValueError("the explicit chat transport requires a model")
    if embedding_model and not endpoint:
        raise ValueError("API embeddings require an explicit HTTP(S) endpoint")
    url = _endpoint(endpoint) if endpoint else None
    if url:
        def chat(messages):
            return _request(url, "/chat/completions", api_key, timeout, {
                "model": model, "messages": messages, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            })
        transport = "openai_compatible_http"

    for folder in (_ROOT / "backend", _ROOT / "py"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from memagent.core.vectors import hash_embed

    cases, fixture_sha = _load_cases()
    embed_stats = []
    dimensions = set()

    @cache
    def embed(text):
        if not embedding_model:
            return hash_embed(text)
        start = perf_counter()
        response = _request(url, "/embeddings", api_key, timeout, {"model": embedding_model, "input": text})
        try:
            vector = response["data"][0]["embedding"]
            if (not isinstance(vector, list) or not vector or not any(vector) or
                    any(type(value) not in {int, float} or not math.isfinite(value) for value in vector)):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError, OverflowError):
            raise QualityRequestError("invalid_embedding_response") from None
        dimensions.add(len(vector))
        if len(dimensions) != 1:
            raise QualityRequestError("embedding_dimension_changed")
        embed_stats.append(round((perf_counter() - start) * 1000, 3))
        return vector

    try:
        contexts = [_evidence(case, row) for case, row in zip(
            cases, _recall(cases, embed, "cloud" if embedding_model else "hash"), strict=True)]
    except QualityRequestError as error:
        return {"status": "failed", "model": model, "fixture_sha256": fixture_sha,
                "embedding": embedding_model, "error": str(error), "cases": [], "modes": {}}
    rows = []
    blocked_code = None
    for repeat in range(1, repeats + 1):
        for index, (case, context) in enumerate(zip(cases, contexts, strict=True)):
            rotate = (index + repeat - 1) % len(MODES)
            for mode in MODES[rotate:] + MODES[:rotate]:
                row = {
                    "id": case["id"], "scenario": case["scenario"], "dimension": case["dimension"],
                    "mode": mode, "repeat": repeat, "state": "not_run",
                    "private_answerable": bool(case["expected"] and case["scenario"] != "unrelated_answerable"),
                    "unrelated": case["scenario"] == "unrelated_answerable",
                    "stale_expected": bool(case.get("stale")),
                    "forbidden_expected": bool(case.get("forbidden")),
                    "should_abstain": not case["expected"],
                }
                rows.append(row)
                if chat is None:
                    continue
                if blocked_code:
                    row.update(state="provider_blocked", error=blocked_code)
                    continue
                start = perf_counter()
                try:
                    response = _call(chat, _messages(case, context, mode))
                    content = response.pop("content")
                    row.update(**response, **_judge(case, content), response_text=content)
                except QualityRequestError as error:
                    code = str(error)
                    row.update(state="api_error", error=code)
                    if code in {"http_401", "http_403", "http_404"}:
                        blocked_code = code
                row["model_ms"] = round((perf_counter() - start) * 1000, 3)
    scored = sum(row["state"] in {"responded", "format_error"} for row in rows)
    status = ("blocked_no_endpoint" if chat is None else
              "complete" if scored == len(rows) else "partial" if scored else "failed")
    groups = {mode: _outcomes([row for row in rows if row["mode"] == mode]) for mode in MODES}
    evidence = [{**row, "id": case["id"], "scenario": case["scenario"],
                 "question": case["question"], "stale": case.get("stale", []),
                 "forbidden": case.get("forbidden", [])}
                for case, row in zip(cases, contexts, strict=True)]
    private = [row for row in evidence if row["expected"] and row["scenario"] != "unrelated_answerable"]
    long_term_eligible = [row for row in private if row["long_term_eligible"]]
    negative = [row for row in evidence if not row["expected"] or row["scenario"] == "unrelated_answerable"]
    vulnerable = [row for row in evidence if row["stale"] or row["forbidden"]]
    return {
        "status": status, "model": model, "transport": transport,
        "generation": ({"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS}
                       if url else {"adapter_defaults": True} if chat else None),
        "embedding": embedding_model or "project_hash_embed_64",
        "embedding_api_latency_ms": _latencies(embed_stats),
        "embedding_dimensions": next(iter(dimensions), 64),
        "fixture_sha256": fixture_sha, "protocol_sha256": _protocol_fingerprint(),
        "case_count": len(cases), "repeats": repeats,
        "recall_policy": {**POLICY, "max_items": INJECT_MAX, "module": "plugin_recall + condenseRecall"},
        "recall": {
            "p50_p95_ms": _latencies([row["recall_ms"] for row in evidence]),
            "private_answerable": len(private),
            "complete_evidence_raw": sum(row["raw_expected_found"] == row["expected"] for row in private),
            "complete_evidence_final": sum(row["final_expected_found"] == row["expected"] for row in private),
            "long_term_eligible": len(long_term_eligible),
            "eligible_evidence_final": sum(row["final_expected_found"] == row["expected"]
                                           for row in long_term_eligible),
            "negative_cases": len(negative),
            "negative_with_injection": sum(bool(row["body"]) for row in negative),
            "risk_cases": len(vulnerable),
            "risk_value_in_final": sum(row["risk_in_final"] for row in vulnerable),
            "total_context_chars": sum(row["final_chars"] for row in evidence),
        },
        "modes": groups, "paired": _pairs(rows), "evidence": evidence, "cases": rows,
    }
