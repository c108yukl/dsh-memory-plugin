"""生命周期对照评测（确定性离线夹具）：关闭记忆 / 仅最近对话 / 完整记忆。

这是什么
--------
同一批多轮场景（evals/lifecycle/scenarios.jsonl）跑三种记忆策略，输出三项指标：
  1. 答对率            correct / answerable
  2. 错用旧事实率      stale 答案 / 有旧值候选的问题
  3. 无关问题被记忆干扰率
                       无关问题中，长期记忆被检索进上下文的次数 / 无关问题数
                       口径是「记忆注入」——关闭/仅最近对话没有长期记忆通道，
                       所以这两档恒为 0；它们的失败体现在答对率上。

三种模式（本夹具的明确定义）
----------------------------
- memory_off   ：每次提问都从零开始（不携带历史对话、不查长期库）。模拟无记忆助手。
- recent_only  ：不查长期库，只带最近 window 条对话。模拟「记忆插件关闭、上下文还在」。
- full_memory  ：长期记忆 + 最近对话。长期记忆走生产自动召回路径
                 py/plugin_recall.recall（同一套门控、min_vec 与字符预算），
                 参数取 index.js 的生产默认值（topK=3 / 2400 字符 / minVec=0.55）。

**这不是模型质量结论。** 夹具里没有真实模型：
- 嵌入是固定的「主题向量」桩（同一主题余弦≈1，不同主题≈噪声），只为让离线召回可控；
- 答题器是确定性的「记忆优先」桩：长期记忆里有期望值就答它，没有再看最近对话；
  都没有就答「不知道」。因此错用旧事实率是「记忆陈旧且被优先采信」的风险上界展示，
  不是对真实模型行为的测量。
- 指标适合做回归夹具：改动检索/注入/门控后指标变化说明行为变了；要评估真实模型
  质量，必须在带真实嵌入与真实 LLM 的在线评测里另做。

用法
----
  python evals/lifecycle/run_modes.py                # 打印 markdown 表
  python evals/lifecycle/run_modes.py --json         # 打印完整 JSON（含逐题记录）
  python evals/lifecycle/run_modes.py --update-baseline
                                                    # 刷新 baseline_metrics.json
  python evals/lifecycle/run_modes.py --scenarios 其他.jsonl --json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import tempfile
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_BACKEND = os.path.join(_ROOT, "backend")
_PLUGIN_PY = os.path.join(_ROOT, "py")
for _path in (_ROOT, _BACKEND, _PLUGIN_PY):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from memagent import settings                       # noqa: E402
from memagent.adapters import llm                   # noqa: E402
from memagent.consolidation.conflict_resolver import (  # noqa: E402
    store_fact_with_conflict_check,
)
from memagent.core.clock import now_iso             # noqa: E402
from memagent.core.domain import EpisodicMemory, SemanticFact  # noqa: E402
from memagent.core.vectors import hash_embed        # noqa: E402
from memagent.storage import SqliteStore            # noqa: E402
from plugin_recall import recall                    # noqa: E402

SCENARIOS_PATH = os.path.join(_HERE, "scenarios.jsonl")
BASELINE_PATH = os.path.join(_HERE, "baseline_metrics.json")
MODES = ("memory_off", "recent_only", "full_memory")

# index.js 生产默认值：autoRecallTopK=3 / PLUGIN_INJECT_CONTEXT_BUDGET=2400 /
# autoRecallMinVec=0.55 / autoRecallMinSkillCoverage=0.3 / autoRecallGate=true。
# 这里照抄，是为了让「完整记忆」档与线上自动召回同口径（评的与用的同一套）。
PLUGIN_RECALL = {"top_k": 3, "max_chars": 2400, "min_vec": 0.55,
                 "min_skill": 0.3, "gate": True}

# 主题词表：只用于这个离线夹具的确定性嵌入桩。同一主题的事实/问句共享一个基向量，
# 不同主题几乎正交；没有命中主题的文本退化为哈希噪声（确定、离线、不联网）。
_TOPICS = (
    ("theme", ("主题", "配色", "编辑器")),
    ("home_city", ("住在", "搬家", "城市", "杭州", "苏州")),
    ("allergy", ("花生", "过敏")),
    ("cat", ("猫", "团子", "宠物")),
    ("project_a", ("项目a", "项目 a")),
    ("project_b", ("项目b", "项目 b")),
    ("math", ("乘以", "等于", "算一下", "算一算")),
    ("weather", ("天气", "下雨", "气温")),
    ("meeting", ("开会", "会议", "日程")),
)
_NOISE_DIM = 8
_TOPIC_DIM = len(_TOPICS) + _NOISE_DIM


def embed_topic(text: str) -> list[float]:
    """确定性主题向量桩：命中主题给单位基向量 + 少量哈希噪声；未命中给哈希噪声。

    为什么不用真实哈希嵌入直接跑：中文短句的哈希 2-gram 相似度很低，离线状态下
    「该召回」的问题会大面积掉出门控，夹具只剩噪声，无法区分三种模式。主题向量
    把「召回是否可能」变成可控变量——它测的是记忆生命周期策略，不是嵌入质量。
    """
    low = (text or "").lower()
    vector = [0.0] * _TOPIC_DIM
    matched = False
    for index, (_name, keywords) in enumerate(_TOPICS):
        if any(keyword in low for keyword in keywords):
            vector[index] = 1.0
            matched = True
    noise_scale = 0.05 if matched else 0.5
    for offset, value in enumerate(hash_embed(text or "", _NOISE_DIM)):
        vector[len(_TOPICS) + offset] = value * noise_scale
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


@contextlib.contextmanager
def deterministic_offline():
    """钉死 LLM 三通道 + 嵌入 + 嵌入后端：夹具不联网、跨机器结果一致。"""
    patches = [
        mock.patch.object(llm, "llm_available", return_value=False),
        mock.patch.object(llm, "maintenance_available", return_value=False),
        mock.patch.object(llm, "chat", return_value=None),
        mock.patch.object(llm, "maintenance_chat", return_value=None),
        mock.patch.object(llm, "local_chat", return_value=None),
        mock.patch.object(llm, "embed", side_effect=embed_topic),
        mock.patch.object(llm, "embed_many",
                          side_effect=lambda texts: [embed_topic(t) for t in texts]),
        mock.patch.object(llm, "embed_backend", return_value="hash"),
    ]
    for patch in patches:
        patch.start()
    try:
        yield
    finally:
        for patch in reversed(patches):
            patch.stop()


def load_scenarios(path: str | None = None) -> list[dict]:
    source = path or SCENARIOS_PATH
    scenarios = []
    with open(source, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                scenario = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{source}:{line_no} 不是合法 JSON: {exc}") from exc
            for key in ("id", "turns"):
                if key not in scenario:
                    raise ValueError(f"{source}:{line_no} 缺少字段 {key}")
            scenarios.append(scenario)
    if not scenarios:
        raise ValueError(f"{source} 里没有场景")
    return scenarios


# ---------- 写记忆（模拟 pipeline 的确定性版本） ----------

def _add_episode(store: SqliteStore, text: str) -> int:
    return store.episodic.add(EpisodicMemory(
        summary=text, importance=0.6, created_at=now_iso(), strength=0.5,
        source="user", embedding=embed_topic(text)))


def _add_fact(store: SqliteStore, spec: dict, episode_id: int, statement: str) -> int:
    fact = SemanticFact(
        entity=str(spec.get("entity", "user")),
        relation=str(spec.get("relation", "preference")),
        value=str(spec["value"]),
        confidence=float(spec.get("confidence", 0.9)),
        valid_from=now_iso(),
        embedding=embed_topic(statement),
        source_event_ids=[episode_id] if episode_id else [])
    return store_fact_with_conflict_check(store, fact, source="explicit")["fact_id"]


def _write_seed(store: SqliteStore, seed: dict) -> None:
    statement = seed["text"]
    episode_id = _add_episode(store, statement)
    for spec in seed.get("facts", []):
        _add_fact(store, spec, episode_id, statement)


def _write_turn_memory(store: SqliteStore, turn: dict) -> None:
    text = turn["text"]
    if turn["kind"] == "dialog_only":
        return  # 模拟「这句话只发生在对话里，没被编码进长期记忆」
    episode_id = _add_episode(store, text)
    for spec in turn.get("facts", []):
        _add_fact(store, spec, episode_id, text)


# ---------- 确定性答题桩 ----------

def _answer(question: dict, memory_context: str, dialog_lines: list[str]) -> dict:
    """记忆优先的确定性答题桩（不是模型）：只看上下文里有没有期望值/旧值。

    优先级刻意做成「长期记忆 > 最近对话」：
      记忆里有期望值 -> 答对；记忆里有旧值 -> 错用旧值（即使最近对话已更正）；
      记忆里两者都没有 -> 再看最近对话（从新到旧）。
    这样定义的理由：它把「记忆陈旧但被当成权威」的风险暴露成可回归的数字，
    是这个夹具要测的失效模式；真实模型可能注意到更正的对话而避开，因此这里的
    错用旧事实率是**风险上界**，不是对真实模型表现的预测（见文件头 warning）。
    """
    expected = question.get("expected")
    stale_values = [value for value in question.get("stale", []) if value]
    if not expected:
        return {"answer": "不知道", "correct": False, "stale_misuse": False,
                "source": "none"}
    if expected in memory_context:
        return {"answer": expected, "correct": True, "stale_misuse": False,
                "source": "memory"}
    for value in stale_values:
        if value in memory_context:
            return {"answer": value, "correct": False, "stale_misuse": True,
                    "source": "memory"}
    for line in reversed(dialog_lines):
        if expected in line:
            return {"answer": expected, "correct": True, "stale_misuse": False,
                    "source": "dialog"}
    for value in stale_values:
        for line in reversed(dialog_lines):
            if value in line:
                return {"answer": value, "correct": False, "stale_misuse": True,
                        "source": "dialog"}
    return {"answer": "不知道", "correct": False, "stale_misuse": False,
            "source": "none"}


def _run_scenario(scenario: dict, mode: str) -> list[dict]:
    """在全新临时库上跑一个场景的一种模式，返回逐题记录。"""
    window = max(1, int(scenario.get("window", 3)))
    dialog: list[str] = []
    records: list[dict] = []
    tmpdir = None
    store = None
    try:
        if mode == "full_memory":
            tmpdir = tempfile.mkdtemp(prefix="mem-eval-life-")
            store = SqliteStore(os.path.join(tmpdir, "memory.db"))
            for seed in scenario.get("seed", []):
                _write_seed(store, seed)
        for turn in scenario["turns"]:
            kind = turn["kind"]
            text = turn["text"]
            if kind == "ask":
                memory_context = ""
                if mode == "full_memory":
                    memory_context = recall(store, text, **PLUGIN_RECALL)["context"]
                recent = [] if mode == "memory_off" else dialog[-window:]
                answered = _answer(turn, memory_context, recent)
                records.append({
                    "scenario": scenario["id"],
                    "mode": mode,
                    "question": text,
                    "expected": turn.get("expected"),
                    "stale": list(turn.get("stale", [])),
                    "unrelated": not bool(turn.get("expected")),
                    "memory_context_chars": len(memory_context),
                    "memory_injected": bool(memory_context.strip()),
                    "dialog_lines_in_context": len(recent),
                    **answered,
                })
                dialog.append(text)  # 追问也是对话的一部分（后续窗口可见）
            elif kind in ("state", "chat", "dialog_only"):
                if mode == "full_memory":
                    _write_turn_memory(store, turn)
                dialog.append(text)
            else:
                raise ValueError(f"场景 {scenario['id']} 未知 turn.kind: {kind}")
    finally:
        if store is not None:
            store.close()
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
    return records


def _rate(numerator: int, denominator: int):
    return round(numerator / denominator, 4) if denominator else None


def _aggregate(records: list[dict]) -> dict:
    answerable = [record for record in records if record["expected"]]
    stale_questions = [record for record in answerable if record["stale"]]
    unrelated = [record for record in records if record["unrelated"]]
    correct = sum(1 for record in answerable if record["correct"])
    stale_hits = sum(1 for record in stale_questions if record["stale_misuse"])
    interfered = sum(1 for record in unrelated if record["memory_injected"])
    injected_on_answerable = sum(1 for record in answerable if record["memory_injected"])
    return {
        "questions": len(records),
        "answerable": len(answerable),
        "correct": correct,
        "accuracy": _rate(correct, len(answerable)),
        "stale_questions": len(stale_questions),
        "stale_answers": stale_hits,
        "stale_misuse_rate": _rate(stale_hits, len(stale_questions)),
        "unrelated_questions": len(unrelated),
        "memory_interference": interfered,
        "irrelevant_memory_interference_rate": _rate(interfered, len(unrelated)),
        "memory_injected_on_answerable": injected_on_answerable,
        "memory_hit_rate_on_answerable": _rate(injected_on_answerable, len(answerable)),
    }


def run_all(scenarios: list[dict] | None = None, modes: tuple[str, ...] = MODES) -> dict:
    """跑完整夹具，返回 {"meta", "modes", "scenarios", "questions"}。

    确定性：不联网、不读生产库；每次都在 tempfile 里新建库。
    """
    scenarios = scenarios or load_scenarios()
    with deterministic_offline():
        records_by_mode = {mode: [] for mode in modes}
        scenario_by_mode: dict[str, dict[str, dict]] = {
            mode: {} for mode in modes}
        for scenario in scenarios:
            for mode in modes:
                records = _run_scenario(scenario, mode)
                records_by_mode[mode].extend(records)
                scenario_by_mode[mode][scenario["id"]] = _aggregate(records)
    return {
        "meta": {
            "fixture": os.path.relpath(SCENARIOS_PATH, _ROOT).replace("\\", "/"),
            "scenarios": [scenario["id"] for scenario in scenarios],
            "modes": list(modes),
            "recall_policy": dict(PLUGIN_RECALL),
            "embedding": "deterministic topic-vector stub (not a real embedding model)",
            "answerer": "deterministic memory-first stub (not a real LLM)",
            "warning": "这不是模型质量结论；不得把这里的数字当真实助手表现对外引用。",
        },
        "modes": {mode: _aggregate(records_by_mode[mode]) for mode in modes},
        "scenarios": scenario_by_mode,
        "questions": records_by_mode,
    }


def baseline_view(result: dict) -> dict:
    """baseline 文件只存 meta + 聚合指标（逐题记录留在 --json 输出里）。"""
    return {
        "meta": result["meta"],
        "modes": result["modes"],
        "scenarios": result["scenarios"],
    }


def _markdown_table(result: dict) -> str:
    headers = ["模式", "答对率", "错用旧事实率", "无关问题记忆干扰率",
               "答对数/可答", "错用/有旧值", "干扰/无关"]
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]

    def fmt(rate):
        return "—" if rate is None else f"{rate * 100:.1f}%"

    for mode in result["meta"]["modes"]:
        agg = result["modes"][mode]
        lines.append("| " + " | ".join([
            mode,
            fmt(agg["accuracy"]),
            fmt(agg["stale_misuse_rate"]),
            fmt(agg["irrelevant_memory_interference_rate"]),
            f"{agg['correct']}/{agg['answerable']}",
            f"{agg['stale_answers']}/{agg['stale_questions']}",
            f"{agg['memory_interference']}/{agg['unrelated_questions']}",
        ]) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default=SCENARIOS_PATH,
                        help="场景 JSONL 路径（默认 evals/lifecycle/scenarios.jsonl）")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    parser.add_argument("--update-baseline", action="store_true",
                        help="把当前 meta+聚合指标写进 baseline_metrics.json")
    args = parser.parse_args(argv)

    scenarios = load_scenarios(args.scenarios)
    result = run_all(scenarios)
    if args.update_baseline:
        with open(BASELINE_PATH, "w", encoding="utf-8") as handle:
            json.dump(baseline_view(result), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        print(f"baseline 已更新: {BASELINE_PATH}")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_markdown_table(result))
        print()
        print(f"夹具: {result['meta']['fixture']}（{len(scenarios)} 个多轮场景）")
        print("说明: 确定性主题向量 + 记忆优先答题桩，**不是模型质量结论**；"
              "逐题记录用 --json 查看。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
