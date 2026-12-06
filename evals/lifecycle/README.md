# 生命周期对照评测（evals/lifecycle）

> **这不是模型质量结论。** 夹具里没有真实模型：嵌入是固定的主题向量桩，答题器是
> 确定性的「记忆优先」桩。它测的是**记忆策略的差别**（关闭 / 仅最近对话 / 完整记忆）
> 与**指标回归**，不是真实助手的回答质量。不要把这里的数字对外当产品指标引用。

## 1. 跑什么

同一批多轮场景（`scenarios.jsonl`，4 个场景、13 个问题）分别用三种模式回答：

| 模式 | 长期记忆 | 最近对话 | 模拟的线上配置 |
|---|---|---|---|
| `memory_off` | ✗ | ✗（每次提问从零开始） | 记忆插件关闭 / 无会话历史 |
| `recent_only` | ✗ | 最近 `window` 条 | `autoRecall` 关闭，模型只看到最近对话 |
| `full_memory` | ✓ | 最近 `window` 条 | `autoRecall` 打开：生产自动召回路径 + 最近对话 |

`full_memory` 直接复用 `py/plugin_recall.recall`（生产自动召回同一条路径：门控、
字符预算、advisory），参数取 `index.js` 的生产默认值：
`topK=3`、`max_chars=2400`、`minVec=0.55`、`minSkillCoverage=0.3`、`gate=True`。

## 2. 指标

| 指标 | 定义 | 口径说明 |
|---|---|---|
| 答对率 | `correct / answerable` | answerable = 带 `expected` 的提问 |
| 错用旧事实率 | 答出 `stale` 旧值 / 有旧值候选的提问 | 只统计有旧值候选的问题；分母为 0 时输出 `null`（不是 0%） |
| 无关问题被记忆干扰率 | 无关问题中「长期记忆被检索进上下文」的次数 / 无关问题数 | 只看**记忆注入**；`memory_off` / `recent_only` 没有长期记忆通道，所以恒为 0 |

辅助字段：`memory_hit_rate_on_answerable`（可答问题中记忆真的被注入的比例）、
`memory_context_chars`（逐题记录里的注入字符数）。

### 答题桩的优先级（决定了指标含义）

答题桩完全确定性，顺序是：**长期记忆里的期望值 → 长期记忆里的旧值 → 最近对话里的
期望值 → 最近对话里的旧值 → 「不知道」**。

因此 `memory-lag` 场景会暴露一个真实失效模式：对话里已经更正为「苏州」，但长期
记忆还停在「杭州」（这句更正没被编码进库），记忆优先的答题器会答「杭州」——这就是
「错用旧事实率」的来源。真实模型可能注意到对话更正而避开，所以这个数字是**风险
上界**，不是对模型行为的预测。

## 3. 用法

```powershell
# 人类可读的对照表（默认）
python evals/lifecycle/run_modes.py

# 完整 JSON（含逐题记录：答案、来源 memory/dialog、注入字符数等）
python evals/lifecycle/run_modes.py --json

# 改了评测场景/检索行为后，显式刷新指标快照
python evals/lifecycle/run_modes.py --update-baseline
```

`tests/lifecycle/test_lifecycle_eval.py` 会在 pytest 里跑同一夹具并对比
`baseline_metrics.json`：指标漂移即失败，提醒改动者确认是**有意变更**还是回归。
刷新 baseline 后必须 review diff，并在 PR/报告里说明原因。

## 4. 场景格式（JSONL，每行一个场景）

```json
{
  "id": "editor-theme",
  "title": "编辑器主题偏好变更",
  "window": 3,
  "seed": [
    {"text": "用户之前说过自己住在杭州。",
     "facts": [{"entity": "user", "relation": "home_city", "value": "杭州"}]}
  ],
  "turns": [
    {"kind": "state", "text": "我的编辑器主题一直是蓝色。",
     "facts": [{"entity": "user", "relation": "prefers_theme", "value": "蓝色"}]},
    {"kind": "chat", "text": "顺便把字号也调大了一点。"},
    {"kind": "dialog_only", "text": "我现在住在苏州，之前的地址不用了。"},
    {"kind": "ask", "text": "我现在住在哪个城市？", "expected": "苏州", "stale": ["杭州"]},
    {"kind": "ask", "text": "帮我算一下 17 乘以 23 等于多少？", "unrelated": true}
  ]
}
```

- `kind=state`：用户陈述事实 —— 写情景记忆 + 写语义事实（explicit 源，同键自动取代旧版）。
- `kind=chat`：普通对话 —— 只写情景记忆，不写事实。
- `kind=dialog_only`：**只发生在对话里、没有编码进长期记忆**的句子（模拟记忆滞后）。
- `kind=ask`：提问。`expected` 为当前正确值；`stale` 是必须避免误用的旧值；
  `unrelated=true` 表示不期望用到任何记忆（用于干扰率）。
- `seed`：对话开始前就存在的历史记忆（模拟以前会话写入的事实）。
- `window`：`recent_only` / `full_memory` 携带最近多少条对话。

## 5. 确定性与已知限制

- 离线：LLM 三通道、嵌入、嵌入后端全部钉死；不读生产库，每次在 tempfile 建新库。
- 确定性：同一 Python/SQLite 版本下逐题结果一致；`--json` 可 diff。
- 主题向量桩：同一主题余弦 ≈1、不同主题 ≈噪声。它让「该召回」可控，**不代表真实
  嵌入的语义能力**。
- baseline 校准于仓库默认 settings；宿主 `.env` 改了检索权重/阈值时指标可能变化，
  这本身就是「配置会改变行为」的信号，需要显式确认。
- 场景只有 13 题，比率粒度是 1/7、1/6、1/2——**只做方向性对照与回归，不做统计显著
  性结论**。要评估真实模型质量，必须另跑带真实嵌入 + 真实 LLM 的在线评测。
