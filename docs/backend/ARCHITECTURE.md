# 架构说明

> 回答三个问题：**哪里是做什么的**（职责表）、**谁依赖谁**（依赖规则）、
> **未来在哪里插新东西**（Phase D/E 插入点）。
> 依赖方向由 `tests/unit/test_architecture.py` 静态守护，改结构先改这里。

## 1. 分层总览

依赖只允许**自上而下**（上层用下层，下层不知道上层）：

```
┌─────────────────────────────────────────────────────────────────┐
│ 入口层  main.py(CLI)   memagent/tui.py   memagent/eval/           │  只编排与展示，
│         memagent/agent/（V1.7 记忆原生循环）                       │  不含记忆机制
│         memagent/api/（Phase D ✅ FastAPI，可选 extra）            │
├─────────────────────────────────────────────────────────────────┤
│ 应用编排层                                                        │  一次用户动作 =
│   pipeline.py     写入主管线（CLI 与评测共用的唯一写入口）           │  一组机制的有界编排
│   maintenance.py  reembed / 实体归一 / FTS 重建等迁移（dry-run）   │
│   reports.py      记忆健康报告                                     │
├───────────────────────────┬─────────────────────────────────────┤
│ 记忆机制层                  │ 记忆支撑层                            │
│   attention/    门控打分     │   memory/    三仓储+工作记忆+别名+冲突  │
│   encoding/     三类编码     │              +审计（working 纯内存）   │
│   retrieval/    混合检索     │   learning/  强度模型 + SM-2          │
│   consolidation/ 睡眠巩固    │     （机制层可调支撑层，反之禁止）        │
│   forgetting/   主动遗忘     │                                      │
├───────────────────────────┴─────────────────────────────────────┤
│ 基础设施层  adapters/llm/（LLM 三通道 + 可选 SystemOne 决策入口）  adapters/web_client  storage/base（仓储抽象）│
├─────────────────────────────────────────────────────────────────┤
│ 存储组合根  storage/sqlite_repo.py = SqliteStore（建库+装配全部仓储） │
│            （项目唯一"知道所有仓储"的位置，详见 §5）                 │
├─────────────────────────────────────────────────────────────────┤
│ 纯核心  core/（领域对象 + 时钟/向量/中文分词纯函数）  settings.py    │
│         profiles.py users.py（配置/用户库叶子，零 memagent 依赖）   │
└─────────────────────────────────────────────────────────────────┘
```

**两条特例（有意为之，勿"修复"）**：

1. `storage/sqlite_repo`（组合根）import `memory/*` 仓储——装配是它的职责；
2. 机制层各模块 import `storage`（即 SqliteStore）**仅作类型标注与仓储访问**，
   不在机制层开数据库连接。除此之外机制层不得 import 任何上层模块
   （曾有一次 `consolidation/job.py -> reports` 的反向依赖，已上提到 CLI/TUI 调用方）。

### 1.1 记忆分层总表（数据视角，E8 起正式化）

类比人脑的多层记忆，每层的**写入门槛、寿命、冲突策略、检索优先级各不相同**
（「记忆系统应该有层计划，每层策略不同」——层不是标签，是一组独立参数）：

| 层 | 载体 | 写入门槛 | 寿命（半衰/上限） | 冲突策略 | 检索角色 |
|---|---|---|---|---|---|
| L0 工作记忆 | `memory/working.py` 纯内存 | 无门控（双写，人人有份） | 30 分钟 salience 半衰，24h 蒸发，容量 9 | 无（会话级） | 置顶（`[当下]`），压过一切历史 |
| L1 情景记忆 | episodic 表 | 门控 ≥ WRITE_THRESHOLD(0.50)，显式声明/绿色类型保底 | 30 天强度半衰；**经验类 7 天 + 归档阈值 0.35**（E8 LFU：低频先沉底、访问续命） | 不适用（保留原始事件） | 直接命中（FTS+向量），经验类带 `[经验]` 语义 |
| L2 语义记忆 | semantic 表 | 事件抽取（LLM/规则）或直注入 | 无时间衰减；强度随证据/检索演化（confidence 由 RIF/线索过载调节）；事实可带条件上下文 `validity_context`（P2-2：JSON 认识论限定，只有 LLM 主抽取产出且过白名单，宁缺勿造；注入过滤暂缓） | 显式声明与绿色类型（E8）= explicit 自动取代；模型抽取 conf≥0.8 取代；低置信/巩固 pending 待裁 | 直接命中 + 实体图联想带出；**pending 试用期可检索但分数打折（V1.7 P1）** |
| L2e 环境状态 | semantic 表（relation=env_state） | 绿色类型 `env_statement` 保底 | 随 L2；**最新即正确**——新版自动取代旧版，版本链保留 | explicit 级：无条件取代（V1.6 E8） | 直接命中；key = (工具名, env_state) |
| L3 程序记忆 | procedural 表 | 绿色类型带 outcome（成功/失败是技能沉淀前提）；LLM(local_chat) 识别 + 规则兜底 | 无衰减；success_rate/usage_count 统计演化，policy 可迭代更新（E8） | 同名技能合并统计，policy 新版覆盖 | E8 激活：trigger/policy 文本匹配追加在命中尾部（`[技能]`），带出即续命 |

**试用期转正（V1.7 P1）**：pending 语义事实有**两种语义，转正规则必须分开**——
- A 类·冲突待裁：`memory_conflict` 表有以它为 `new_id` 的 pending 行，新值与已有
  active 事实互斥 → **永不自动转正**（转正即取代旧事实，只能由 `resolve_conflict`
  裁决）。判据 `store.conflicts.pending_for_new(fact_id)`。
- B 类·低置信新事实：巩固蒸馏 / REM 联想产生，与谁都不冲突只是证据不足 →
  **可检索**（否则永远攒不到「被想起」的证据，试用期只进不出——V1.7 开工时的
  死锁），分数按 `PENDING_SCORE_PENALTY` 打折、带 `meta.probation`，靠使用频率
  转正（`hit_count` 累积直接命中次数 ≥ `PROMOTE_MIN_HITS`）。

A 类**不进检索结果**（`retriever.retrieve` 内按 `conflicts.pending_for_new` 过滤）：
它的新值与 active 旧事实互斥，同台只会让消费方同时看到两个矛盾答案；且它按上
永不转正，可检索对它没有任何通路价值。这是语义过滤而非状态过滤——
`RETRIEVABLE_STATUSES` 仍是索引与粗过滤的唯一口径（D2 单点不被破坏）。

转正走 `retrieval/retriever.py::_try_promote`（写回路径内，与再巩固同批）：转正前
用 `semantic.find_conflicts` 复查一次（写入侧只比对 active，pending 不入比对集，
这个空档只能在此刻补查），有冲突则挂待裁维持 pending。两条硬约束：
`hit_count` 与 `evidence_count` 严格分账（检索是「被想起」不是「被观测」，混用即
E6 自增强回路），转正走 `set_status` 绝不走 `upsert` 的 renew 分支。遗忘侧出口在
`forgetting/policies.py::archive_stale_probation`（超 `PROBATION_MAX_DAYS` 且零命中
的 pending 归档）——**试用期不能只进不出**。

**绿色通道（E8）效率红线**：experience / env_statement 写入零云端等待——
门控跳过 LLM 打分（保底已定）、摘要跳过 LLM（原文即最佳）、情感走纯规则；
技能抽取走 `local_chat`（只试本地 LM Studio，不可用规则兜底）。云端只在
嵌入通道出现（20s 超时 + 熔断兜底）。

## 2. 模块职责与依赖一览

| 模块 | 职责（一句话） | 依赖 | 被谁使用 |
|---|---|---|---|
| `core/domain.py` | 领域对象：Event / 三类记忆 / RetrievalHit | 无 | 全部层 |
| `core/clock.py` `text.py` `vectors.py` | 时间、中文 2-gram、哈希嵌入与余弦（纯函数） | 无 | 全部层 |
| `settings.py` | 全部阈值/权重/路径/LLM 三通道配置，根 `.env` 可覆盖；启动时按 `MEMAGENT_USER` 把 `DATA_DIR/DB_PATH` 解析到 `users/<id>/` | profiles, users | 全部层 |
| `config_ops.py` | 配置的**运行时操作**（基础设施层）：快照 / 应用 / 保存到 .env / 热切换配置档 / 探测 / 诊断。存在的理由是**单点定义配置语义**——TUI 设置屏与 Web 控制台共用同一套字段、校验、掩码与「整批拒绝」规则；两处各写一份必然漂移（配置写入有副作用，写错要重启才能回滚）。**布尔开关**（`LOCAL_LLM`/`LOCAL_EMBED`）单列 `BOOLS`：settings 侧是 bool、配置侧是 `"1"/"0"`，直接 setattr 字符串会把 `"0"` 变成真值（开关反着生效）。UI 一律经 `options_for()` / `display_value()` 读写，不自己判断字段类别 | settings, profiles, adapters.llm | 入口层：`tui.py`、`api/app.py` |
| `profiles.py` | 配置档发现与加载：`config/<档名>.env` 覆盖根 `.env`（优先级：真实环境变量 > 档文件 > 根 .env > 内置默认）。`--profile` 由 main.py 在 import settings **之前**预扫描 | 无（**零依赖叶子**，绝不 import 任何 memagent 模块） | settings（import 期）、main.py |
| `users.py` | 多用户隔离库：`data/users/registry.json` + 每用户 `memory.db`；默认用户沿用 `data/memory.db`。`--user` 由 main.py 在 import settings **之前**预扫描；用户 ID 白名单校验（防路径穿越） | 无（**零依赖叶子**） | settings（import 期）、main.py、api |
| `adapters/llm/` | LLM 三通道（chat/maint/embed），本地→云端→离线降级；`decision_client.py` 是可选第四通道（SystemOne `/systemone`，单条 choice/score/noul，默认关、失败静默降级）；`embed_backend()` 零网络只读探测缓存回报嵌入后端（"cloud"/"local"/"hash"，V1.5.1 阈值分档用，未探测保守报 hash；**V1.8.0 起本地客户端默认回报 "hash" 而非 "local"**——LM Studio 多数没装 embedding 模型、`/embeddings` 会失败退哈希，报 "local" 会让检索/注入门槛取 dense 档（0.55/0.65）与实际哈希向量该取的 0.30 档错位；真装了本地嵌入模型才由 `LOCAL_EMBED_DENSE=1` 声明） | core | 机制层、应用层（唯一 LLM 入口） |
| `adapters/web_client.py` | `web_fetch` 的只读 HTTP 落点：公网 http/https、SSRF 拒绝（localhost/私网/保留地址）、体积/超时/字符上限、HTML→纯文本 | settings | agent/toolkit |
| `storage/session_store.py` | 本地会话缓存库（`sessions.db`）：session / session_message 两表，独立于 memory.db；创建/列出/改名/删除/追加/读取，ID 白名单 | settings | agent(会话恢复)、api(会话端点)、main(CLI) |
| `storage/base.py` `sqlite_repo.py` | 仓储抽象；SQLite 建库、备份、迁移日志、装配；默认 WAL+NORMAL（可配置回退）、cache/temp_store、高频过滤列索引 | core, memory | 机制层（类型）、入口层（实例化） |
| `memory/episodic.py` 等 | 三仓储 CRUD + FTS/余弦检索；余弦只读 id/embedding + 进程内 (向量,模长) 缓存（update_embedding/外部提交失效）；aliases/conflicts/meta | core, storage.base | 机制层、应用层 |
| `memory/working.py` | 工作记忆（E3）：纯内存会话级 scratchpad，容量 9 按 salience 淘汰、读取时衰减、超 24h 蒸发 | core, settings | pipeline(门控前双写), retrieval(检索置顶), storage.sqlite_repo(组合根装配) |
| `learning/strength.py` | 可解释强度模型（编码/再巩固/遗忘三处统一调用；E2 含情感唤醒分项与半衰期延长） | core | encoding, retrieval, forgetting |
| `learning/spaced_repetition.py` | SM-2 间隔重复（取时统一走 core.clock，评测可平移） | settings, core | retrieval(隐式复习), consolidation(到期重演), CLI/TUI/eval |
| `attention/` | 重要性门控：规则+LLM 双模，显式声明保底 | adapters, core | pipeline |
| `attention/decision.py` | 可选 SystemOne 预筛（默认关）：只采信 noul ≤ 阈值的低价值判定，working/高概率一律交回主模型；显式措辞与规则高分短路 | adapters, core, settings | attention/gate |
| `attention/emotion.py` | 情感分析：规则+LLM 双模 valence/arousal（E2，唤醒度进强度模型） | adapters | pipeline |
| `encoding/` | 事件→三类记忆；实体归一；LLM 抽取 | adapters, core, learning | pipeline, consolidation |
| `retrieval/` | FTS+向量混合检索、working 命中置顶（E3，同文本直接命中去重、再巩固穿透）、融合排序、命中后再巩固（强度重算 + SM-2 隐式复习；E6 起 semantic 只 touch 置信度不续证 evidence——检索不是新证据）、提取诱发遗忘（E6：回忆过的实体其未被任何通道够到的同实体竞争者降权，被联想带出者零写回不波及）、读侧元认知（E7：低分命中标 meta.uncertain——阈值按嵌入后端分档 `confident_bar` hash 0.30 / 真实嵌入 0.70、build_context 注入 provenance、空检索记 retrieval_gap 审计——只标 meta/写审计，不动作何记忆数据） | adapters, core, learning, memory | CLI/TUI/eval, consolidation(到期重演) |
| `retrieval/activation.py` | 联想激活（E4）：只读 memory 仓储建实体图（实体节点 + 值中精确实体名连边），ACT-R 式两跳扩散纯函数；`spread`/`build_entity_graph` 供巩固 REM 复用（E5 已消费）；P1-3 三路联想种子（semantic 真命中/别名直启/情景实体锚）、P1-1 分池保底组装与融合权重（0.6vec+0.25conf+0.05evidence） | settings, core, storage(类型) | retrieval(联想命中+排序 boost), consolidation(REM 跨簇联想) |
| `retrieval/deep.py` | 深搜模式（P1-4，默认关闭）：LLM 把查询展开 2~3 条线索多路召回（与快搜共用 collect_candidates/finalize_retrieval），按 (kind,id) 合并取最强证据、meta.deep.via 溯源；断路器：线索绝不入库、条目必有库内 id、全程 boost_access=False；LLM 不可用静默降级快搜 | settings, adapters, core, retrieval(retriever) | CLI(--deep)/AgentLoop(/deep)/toolkit(memory_search deep) |
| `consolidation/` | 睡眠巩固（E5 多轮化）：并查集连通分量聚类、NREM×3 蒸馏（高唤醒优先、跨轮同键去重）、REM 跨簇联想（图近嵌入远，保守写回）、冲突分级消解（写入时复用）、SM-2 到期重演、P2-1 第四阶段图式归纳（≥2 条跨时间相似情景 → relation=rule 规律，断路器 + 试用期转正） | encoding, learning, retrieval, storage, memory | pipeline(冲突), CLI/TUI/eval(巩固) |
| `forgetting/` | 强度重算→归档→摘要降级→硬删（干扰论遗忘不在此模块：检索侧 RIF 在 retrieval/，写入侧线索过载在 conflict_resolver，均只降 confidence 有下限，E6） | learning, storage | CLI/TUI/eval |
| `pipeline.py` | **写入主管线** ingest_event：门控前双写 working（E3）→ 门控→情感→编码→冲突，单一入口 | attention, encoding, consolidation, storage | CLI, TUI, eval（评测的就是使用的） |
| `maintenance.py` | 数据迁移：reembed / resolve-entities / rebuild-fts | adapters, encoding, storage | CLI |
| `reports.py` | 记忆健康报告（巩固后由 CLI/TUI 触发生成，含今日回忆清单、REM 联想、检索空缺「我知道我不知道」E7） | storage, learning | CLI/TUI |
| `export_vault.py` | 导出 Obsidian vault 快照（实体/技能/情景 → markdown + [[wiki 链接]]，复用 E4 实体图连边规则；只读单向，快照不回流） | core, retrieval.activation, storage(类型) | CLI |
| `eval/` | 场景 DSL harness + mini golden，四项指标 | 全部业务模块 | CLI（eval 命令） |
| `tui.py` | 全屏交互终端界面（msvcrt/termios + ANSI，零依赖）；V1.5.1 完整呈现 V1.5 机制（命中标签 [当下]/[联想]/[低置信] + ⚠ 低置信示警 + provenance 后缀、巩固 NREM/REM/回忆清单、仓储详情、工作记忆计数），V1.7 跟进：检索页 [试用期 n/N] 转正进度标签、语义行/详情显示命中计数、写入页补 E8 绿色通道类型（任务域输入框，上/下切焦点）、总览/头部试用期计数；V1.7.1 增设「设置」屏（LM Studio/云端协议/URL/Key 掩码/模型/嵌入八项可编辑，A 应用运行时立即生效 + reset_probes 重探，S 合并存 .env 先备份 .bak）与「Agent」屏（内置 V1.7 记忆原生循环：转录 + 注入条数/录入去向调试行 + d 展开上一轮注入全文 + loop.stats 统计） | pipeline, retrieval 等应用层 | main.py tui |
| `agent/` | 记忆原生循环（V1.7 P2，入口层）：injector 前额叶注入 + loop turn 编排 + recorder 静默优先录入（含复述识别）+ tools.remember（模型点名，只收 GREEN_TYPES）。**只编排不含记忆机制**——读侧与检索同一套口径，写侧唯一入口仍是 pipeline.ingest_event。V1.7.3 增 toolkit：文本协议、P2-4 run_command 只读命令沙箱（白名单/argvec/元字符拒绝/退出码淬炼经验）与原生 list_dir/read_file（路径 confinement）工具调用（`<tool_call>` JSON 块，四方言容错解析），8 个记忆工具（查/写/睡眠/遗忘/版本链/冲突查看/统计/健康报告）全是对既有函数的薄封装；工具轮上限 AGENT_TOOL_MAX_ROUNDS、结果预算 AGENT_TOOL_RESULT_MAX_CHARS、执行异常转错误消息回填；流式 ToolStreamFilter 吞没标记段（无标记逐字透传，保 on_delta 同序合同）；工具结果文本并入复述参照系（工具通道不是自增强回路的旁路）；冲突裁决不对模型开放（resolve 不在工具集） | adapters, core, retrieval, pipeline, consolidation, forgetting, reports, storage(类型) | main.py agent, eval（agent_turn 操作） |
| `api/` | HTTP 服务面（Phase D，入口层，与 CLI/TUI/agent 平级）：`create_app()` 装配 FastAPI 应用 + lifespan 管理单例 SqliteStore。**31 个端点全是既有函数的薄封装**——写入 `POST /events`→`pipeline.ingest_event`；检索 `POST /retrieve`→`retrieval.retrieve`/`deep_retrieve`；对话 `POST /agent/turn`→`agent.loop.AgentLoop.turn`（`/agent/turn/stream` 是同函数的 SSE 变体：生成跑在工作线程、增量经队列转出，`thinking` 与 `answer` 分开发帧；`/agent/interrupt` 只置位 `AgentLoop.interrupt_event`，由生成侧在增量边界收尾——**不断连接**，因为断连接不会停下服务端的本地生成）；会话 `GET/POST /sessions` / `GET/PATCH/DELETE /sessions/{id}`→`storage.SessionStore`（独立 `sessions.db`；`/agent/turn` 接受 `session_id` 与 `mode`）；整理 `POST /consolidate`/`POST /forget`→`consolidation`/`forgetting`；`GET /report`→`reports.build_health_report`；状态 `GET /health`/`GET /status`→`adapters.llm` 探测 + 仓储计数；浏览 `GET /memories`→三仓储 `fetch`/`count`；冲突 `GET /conflicts`/`POST /conflicts/resolve`→`conflicts.fetch_all`+`semantic.get`/`conflict_resolver.resolve_conflict`；复习 `GET /repetition`→`learning.SpacedRepetition`；设置 `GET /settings` 与 `POST /settings/apply` / `save` / `profile` / `profile/create` / `profile/delete` / `profile/fill` / `GET /settings/models` / `POST /settings/model-test` / `POST /probe` / `GET /diag`→`config_ops`（与 TUI 设置屏同一实现；模型列举与探活的 HTTP 落在 `adapters/llm/models.py`，api 层仍不发网络）；`GET /`→同源托管 Web 控制台 `webui/console.html`。**零记忆机制**：不自算分数、不改状态、不拼 SQL（AST 守护 + SQL 字面量扫描——所以计数一律走仓储 `count()` 而非本层 SELECT）；**并发**：模块级 `threading.RLock` 串行化全部 store 访问，必须单 worker（根因见 §5.1）。FastAPI 是**可选 extra**（`pip install "memagent[api]"`）：`import memagent.api` 不加载 fastapi，缺依赖时核心与全量测试照常 | fastapi(可选), settings, core(类型), adapters.llm, storage(类型), pipeline, retrieval, agent, reports, consolidation, forgetting, learning, config_ops | 用户（浏览器）、`python -m memagent.api`、`main.py serve` |
| `main.py` | CLI 入口与参数解析（组合根之一：实例化 SqliteStore） | 全部 | 用户 |

## 3. 关键数据流

```
写入  add/ingest_event ─→ 工作记忆双写（E3，门控之前：会话内说过的都进纯内存
                          scratchpad，容量 9 按 salience 淘汰，进程退出即蒸发）
                        ─→ attention 门控打分 ─(低于阈值: 丢弃/仅工作记忆——
                           被拦内容只活在 working，这正是瞬时信息的去处)
                        └→ attention.emotion 情感打分（valence/arousal，双模）
                        └→ encoding 三类编码 ─→ consolidation.conflict_resolver
                            分级消解（显式取代 / conf≥0.8 取代 / pending 挂起）
                            ─→ 线索过载降权（E6：同实体 active 事实 >8 时最旧者
                                每超一条降 0.05，审计 cue_overload）
                            ─→ memory 三仓储落库（+审计）
                            强度含情感分项：W_EMOTION·arousal（写入时即生效），
                            arousal 持久化进 episodic（重算半衰期延长 30→45 天要用）

检索  retrieve ─→ working 命中置顶（E3：当下上下文压过历史，同文本直接命中
                  去重、再巩固穿透到长期情景记忆；超 24h 已蒸发不参与）
              ─→ FTS5 关键词召回 + 向量余弦召回（adapters.llm.embed）
              ─→ 分数融合排序（向量0.6 + 置信/强度/新近）
              ─→ 联想激活（E4）：真直接命中的实体作种子，实体图两跳扩散
                  （激活 = base + Σ 源激活×0.5，base 不参与再传播）；
                  直接命中所挂实体被激活者加排序 boost；激活实体下未直接
                  命中的 active 事实作「联想命中」（meta.associated）追加在
                  直接命中截断之后——只读通道，不占 top_k、不写回
              ─→ 命中写回：强度重算（含情感分项+半衰期延长）+ 访问数+1（再巩固）
              ─→ semantic 命中只 touch 置信度 +0.02（E6：不再 upsert 续证，
                 evidence 只由真实观测累积）；分≥0.6：SM-2 隐式复习
                 （quality=score×5，间隔重排）
              ─→ 试用期转正（V1.7 P1）：B 类 pending 事实按 PENDING_SCORE_PENALTY
                 打折进场、带 meta.probation；直接命中累计 hit_count（与
                 evidence_count 分账），达标 -> set_status(active) + 审计 promote；
                 A 类冲突待裁型不进结果、也不自动转正（出口只有裁决）
              ─→ 提取诱发遗忘（E6 RIF）：回忆过的实体，其同实体、active、且本次
                 不在直接命中也不在联想带出中的竞争事实 confidence -0.01
                 （下限 0.10 不降穿，审计 rif_suppress；可被写入观测续证反转）
              ─→ 元认知 v1（E7，读侧收尾）：top 直接命中最高分 < 0.30 时直接命中
                 与联想命中标 meta.uncertain（working 豁免、联想跟随直接判定，
                 只标 meta 不改分数排序）；build_context 注入 provenance
                 （语义：证据×N + 距上次验证天数；情景：按创建时间；working：
                 会话级；超 90 天标 stale）；检索完全落空记 retrieval_gap 审计
                 → 健康报告「检索空缺」区块（我知道我不知道）

巩固  consolidate ─→ 预处理：取活跃情景，按 arousal 降序稳定排序（E5：高唤醒
                       优先入簇并当簇代表保留原文——消费 E2 产出）
                 ─→ NREM×3（E5 多轮化）：每轮重新聚类（并查集连通分量，相似 ≥0.45
                       连边、超 8 条退回锚点切分）→ LLM 蒸馏语义事实（以上轮蒸馏键
                       为参照跨轮去重；可选，离线跳过）→ 簇摘要替代原始
                       （archived 保留，高唤醒者当代表）
                 ─→ REM（E5「梦」的工程化）：E4 实体图上从本夜触碰实体扩散，收集
                       「图上近邻、嵌入远邻」的跨簇联想对（≤10 条入统计）；
                       仅在线且经 LLM 逐对裁决才写低置信 associated_with 事实
                       （默认 pending），离线只统计不写
                 → SM-2 到期自提示重演 → 健康报告（应用层触发，含今日回忆清单、
                   「REM 联想（昨夜之梦）」与「检索空缺」区块）

Agent  turn（V1.7 P2）─→ injector 前额叶注入：retrieve + build_context（与检索
                       同一套口径，评的与用的是同一个东西），框架侧只裁剪——
                       working 名额压到 2（短文本哈希碰撞噪声）、字符预算 800，
                       真正进提示词的命中打 meta.injected（被预算裁掉撤标）
                 ─→ loop：build_prompt（系统 + 记忆片段 + 最近 6 轮 + 当前输入）
                     → adapters.llm.chat（唯一出口），无模型走离线兜底回复
                 ─→ recorder 静默优先：五类信号（纠正/偏好/身份/指令 → 显式保底；
                     成败/环境 → E8 绿色通道）才敲 pipeline 的门，其余只进 working；
                     回忆请求（「你还记得 X 吗」）豁免指令判定——索取不是写入；
                     复述注入内容不沉淀（整句包含 + 3-gram 容器率 ≥0.6），连
                     working 都不进——自增强回路的第一道闸
                 ─→ tools.remember：模型点名写入，只收 GREEN_TYPES，其他降级走
                     门控；复述注入内容直接拒绝——回路的最后一道闸

遗忘  run_forgetting ─→ learning.strength 重算 → 低强度归档
                    → 摘要降级（原始标 summarized，双向可溯）→ 兜底硬删
```

## 4. LLM 边界（三通道，唯一入口）

任何模块**不得**绕过 `memagent.adapters.llm` 直接发 HTTP：
`chat`（门控/抽取/消解）、`maintenance_chat`（巩固蒸馏/摘要）、`embed`（全部向量）。
每通道独立探测与降级：本地 LM Studio → 云端 → 规则打分/哈希嵌入。
云端通道可选厂商协议（V1.7.1）：`settings.CLOUD_PROTOCOL` / `CLOUD_MAINT_PROTOCOL`
取 "openai"（任意 OpenAI 兼容网关，默认）或 "anthropic"（Messages API：x-api-key +
anthropic-version 头、max_tokens 必填、system 独立字段、content 块数组拼接）；
Anthropic 无嵌入端点——嵌入通道恒为 OpenAI 兼容或本地哈希，anthropic 客户端的
embed 拒绝发网络。`reset_probes()` 供 TUI 设置屏改完配置强制重探。
评测与测试通过 mock 这三个函数获得确定性输出（`tests/__init__.py` 包级默认离线）；
V1.5.1 起只读侧新增 `embed_backend()`（检索路径安全调用：零网络，只读探测缓存，
未探测/过期保守报 "hash"）——它与三函数一并进 mock 体系（三处包级 `__init__` +
`eval/mini.offline_mode` 统一钉死 "hash"，E7 置信阈值在测试里恒取 0.30 兜底档）。

## 5. 组合根（实例化只发生在这几处）

- `storage/sqlite_repo.py::SqliteStore`——建库 + 装配三仓储/别名/冲突/审计/工作记忆（`store.working` 随实例生死），连接只有这一个；
- `main.py` 与 `memagent/tui.py::main()`——进程入口处 `SqliteStore()` 一次、退出关闭；
- `memagent/api/app.py::create_app()`——lifespan 内建一次 `SqliteStore`，应用退出时关闭；
- 机制层函数全部**接收 store 实例**（依赖注入），不自建连接、不读全局单例。

### 5.1 api 层并发约束：单 sqlite 连接 → 单 worker + 模块级 RLock

**根因**：全项目只有一个 sqlite 连接，且以 `check_same_thread=False` 创建
（为 TUI 流式工作线程而设）。多线程并发访问**同一连接上的游标**会互相踩踏——
项目压测实测 2 / 4 / 8 线程的异常率分别是 **10% / 19.6% / 32%**，报
`InterfaceError: bad parameter or other API misuse`、`no more rows available`
一类错误（详见 `docs/STRESS-REPORT-2026-09-10.md`）。

**api 层的防护（两层，缺一不可）**：

1. **模块级 `threading.RLock`**（`memagent/api/app.py::_STORE_LOCK`）串行化**全部**
   store 访问。FastAPI 的同步端点（一律 `def`，**不写 `async def`**）跑在
   anyio 线程池里、天然多线程，锁是必需的，不是可选的。
2. **必须单 worker**（`uvicorn --workers 1`，`python -m memagent.api` 已钉死）。
   多 worker 是进程级并行：每个进程各持一份连接、各有一份工作记忆（纯内存、
   随 store 实例生死），请求落到哪个进程就看到哪份进度，且锁不跨进程。
   启动日志与 README 都写明这条约束。

**边界声明**：本层只在**调用侧**串行化，**不改 store 本身**（换连接池 / 加
per-thread 连接属于另一个方向的工作，不在 api 层边界内）。

## 6. 未来插入点（对应 ROADMAP）

| 计划 | 落点 | 不破坏分层的做法 |
|---|---|---|
| ~~D: FastAPI 服务化~~（✅ 已落地 V1.8，本次不做多用户隔离） | 新建顶层 `memagent/api/`（入口层） | handler 只调 `pipeline.ingest_event` / `retrieval.retrieve` / `agent.loop.AgentLoop` / `consolidation` / `forgetting` / `reports`，与 CLI/TUI 平级（详见 §2 与 §5.1）；FastAPI 走 optional extra，`dependencies` 恒空 |
| D: 定时调度 | 入口层脚本或 api 内后台线程 | 调 `consolidation.consolidate` / `forgetting.run_forgetting`，不进机制层 |
| ~~E3: 工作记忆~~（✅ 已落地 V0.7） | `memory/working.py`（支撑层） | 纯内存、会话作用域；由 `pipeline.ingest_event` 双写、`retrieval.retrieve` 置顶（详见 §2/§3） |
| ~~E4: 联想激活~~（✅ 已落地 V0.8） | `retrieval/activation.py`（机制层） | 只读 memory 仓储建实体图，联想命中（meta.associated）独立追加于直接命中之后，零写回；`build_entity_graph`/`spread` 接口留给 E5 巩固 REM 复用（详见 §2/§3） |
| ~~E5: 巩固多轮化~~（✅ 已落地 V0.9） | `consolidation/cluster.py`（并查集）+ `job.py`（NREM×3 + REM 编排） | 复用既有分层零新增模块：聚类/蒸馏/摘要留在 consolidation，REM 消费 retrieval.activation 的 `build_entity_graph`（机制层横向复用）；统计只加键，报告由应用层触发生成 |
| ~~E2: 情感加权~~（✅ 已落地 V0.6） | `attention/emotion.py` 双模打分 + `learning/strength.py` W_EMOTION 分项 | 强度模型加分项， arousal 走 episodic 持久化，调用方同步传参 |
| ~~E6: 干扰论遗忘~~（✅ 已落地 V0.10） | retrieval/retriever.py（RIF）+ memory/semantic.py（touch/demote/cue_overload）+ consolidation/conflict_resolver.py（写入侧触发） | 零新增模块：RIF 是检索写回路径的伴生步骤（联想带出者不波及，E4 零写回不破）；线索过载挂在写入唯一入口 store_fact_with_conflict_check 之后；均只降 confidence、有 RIF_CONF_FLOOR 下限 |
| ~~E7: 元认知~~（✅ 已落地 V0.11） | `retrieval/retriever.py`（uncertain 标注 + retrieval_gap 审计）+ `retrieval/ranker.py`（build_context provenance）+ `reports.py`（检索空缺区块）+ `eval/harness.py`（元认知校准指标） | 读侧增强不动写路径：排序/门控/冲突/SM-2/RIF/联想零触碰，新增的只有 meta 标注与审计日志；provenance 经可选 store 参数注入，缺省时 build_context 行为不变 |
| ~~E8: 工作经验绿色通道~~（✅ 已落地 V1.6） | `core/domain.py`（GREEN_TYPES 常量）+ `attention/gate.py`（绿色类型保底+跳过 LLM 打分）+ `encoding/semantic_extractor.py`（确定性键构造）+ `encoding/procedural_extractor.py`（local_chat+规则兜底）+ `forgetting/policies.py`（分层归档阈值）+ `retrieval/retriever.py`（技能激活）+ `adapters/llm`（local_chat 快车道 + chat 熔断） | 零新增模块零新表：绿色类型复用显式声明保底与 explicit 取代语义；episodic 仅幂等加 category 列；技能命中仿联想通道「追加不占名额」；分层参数集中在 settings（见 §1.1 总表） |
| ~~P2: 记忆原生循环~~（✅ 已落地 V1.7） | `agent/`（入口层，与 CLI/TUI 平级）+ eval 场景 `agent_loop.jsonl`（跨轮一致性 / 记忆增长率两项新指标） | 框架侧主动注入（injector 复用标准 retrieve+build_context，不另设口径）；静默优先（recorder 只决定「要不要敲门」，编码/门控/冲突/遗忘原样接管）；remember() 只收 GREEN_TYPES，滥用由 E8 宽进严出兜底；自增强防护 = meta.injected 标记 + 复述识别不沉淀，零新防护机制 |

新增模块时：先想清楚它属于哪一层（职责表对号入座），依赖方向测试会拦住放错的位置。

## 7. 守护测试

`tests/unit/test_architecture.py` 用 AST 静态扫描全部 import，断言：

1. `core/` 与 `settings` 不依赖任何 memagent 模块（纯核心）；
2. 基础设施层（adapters/storage.base）只依赖 core；
3. 机制层不得 import 应用编排层（pipeline/reports/maintenance）与入口层（tui/eval/api）；
4. 应用编排层不得 import 入口层；
5. 无人 import `memagent.tui` / `memagent.eval` / `memagent.agent` / `memagent.api`（它们是终点）；
6. `memagent/api/` 专属守护（`TestApiLayer`）：① 下层不得 import api；
   ② api 只许依赖白名单（settings / core / adapters / storage / pipeline /
   retrieval / agent / reports / consolidation / forgetting）；
   ③ api 源码**不得出现 SQL 字面量**（`INSERT` / `UPDATE` / `DELETE` /
   `CREATE TABLE` 等）——零记忆机制的机械探针。

新增反向依赖时测试会给出具体的 `模块 -> 模块` 违规清单。

## 8. FTS 索引维护约束（V1.7 P0-1，实测结论，勿凭直觉改）

`episodic_fts` / `semantic_fts` 是 **external content 表**（`content='主表'`），
行为有三条反直觉之处，全部经过实测（验证方法见 `tests/unit/test_fts_sync.py`）：

1. **INSERT 忽略传入值，回表取主表当前值建索引**。所以传空串清不掉条目；
   好处是内容变更后重新 INSERT 即可刷新索引（`update` 走这条路）。
2. **无法自省索引状态**。裸 `SELECT ... FROM <fts> WHERE rowid=?` 是从 content 表读的，
   主表有这行就查得到，判断不了索引里有没有条目。
3. **删除类操作极易损坏索引**（`DatabaseError: database disk image is malformed`）：
   - 单条 `DELETE FROM <fts> WHERE rowid=?`：条目不存在时损坏
   - `UPDATE <fts> SET ... WHERE rowid=?`：条目不存在或已是空条目时损坏
   - `DELETE FROM <fts>`（全表清空）：主表存在无对应索引条目的行时损坏

**因此确立三条规则：**

| 场景 | 唯一允许写法 |
|---|---|
| 需要索引（新增 / 改内容 / 转回可检索） | `INSERT INTO <fts> (rowid, col) VALUES (?, ?)`（幂等，不膨胀） |
| 取消索引（记忆失效、被取代） | **不做任何动作** |
| 全量重建 | `DROP TABLE` + `CREATE VIRTUAL TABLE`（DDL，安全幂等） |

**代价与抵消**：失效记忆的索引条目删不掉，会占 `search_fts` 的 limit 名额。
实测在「40 条入库后遗忘 30 条」的真实老化场景下，`limit=20` 会把有效记忆
**完全挤掉（0/10）**——这就是「老库检索变差」的根源。抵消手段是
`settings.FTS_CANDIDATE_FACTOR`：候选池放大 3 倍，retriever 侧按
`RETRIEVABLE_STATUSES` 过滤后使用，实测找回 10/10。

**守护**：`tests/unit/test_fts_sync.py` 除行为断言外，有一条静态检查，
禁止仓储源码出现针对单条的 FTS `DELETE` 或 `UPDATE`。

> 顺带修掉的既有缺陷：`maintenance.rebuild_fts` 原用「DELETE 全表 + 重插」，
> 在真实库（存在无索引条目的失效行）上执行会损坏索引。已改为 DROP + CREATE。

## 9. 机制间隐式契约（AST 守护不到，改动前必读）

§7 的 AST 扫描只管**分层依赖**（谁 import 谁）。下面四条是**机制与机制之间**
的约定——它们不体现在 import 上，靠注释和调用顺序维系，AST 一条都抓不到。
V1.7 Agent 循环会同时触碰这四条，改动前先读本节，改完先跑
`tests/unit/test_contracts.py`（该文件的每个测试类 docstring 都写明守护哪条）。

### C1 · arousal 必须三处同步传参

**契约**：`arousal`（情感唤醒度，0~1）必须在**编码 / 再巩固 / 遗忘重算**三处
同步传给 `learning/strength.py::compute_strength(..., arousal=...)`。

| 环节 | 调用点 |
|---|---|
| 编码 | `encoding/episodic_encoder.py::encode_episodic`（初始强度，写入时即生效） |
| 再巩固 | `retrieval/retriever.py::_reinforce`（episodic 分支；working 穿透分支同） |
| 遗忘重算 | `forgetting/decay.py::recompute_strength`（`policies.run_forgetting` 消费） |

**违反了会怎样**：缺一处就出现「写入时高、重算后掉」——同一条记忆在写入瞬间
带情感分项（更抗遗忘），一旦被检索或被遗忘重算就掉回无情感基线，强度曲线出现
不连续的断崖，表现为「情绪记忆莫名其妙先被归档」，且只在老化/重算后才暴露，
单元测试不跑时间旅行就发现不了。

**在哪消费**：`learning/strength.py::compute_strength` 里 arousal 有**双重作用**——
① `W_EMOTION · arousal` 直接加进强度；② 经 `half_life_of()` 延长新近度半衰期
（`×(1+K·arousal)`，arousal=1 时 30→45 天）。两处作用都是 arousal 一分钱一分货，
所以三处调用点必须同参，不能只在一处传。

**守护**：`tests/unit/test_contracts.py::TestC1ArousalThreeCallSites`——
一条 AST 静态检查（三处文件的每个 `compute_strength(...)` 调用都必须带
`arousal=` 关键字）+ 两条行为断言（编码后与 60 天重算后、检索再巩固后，强度
都必须与「手算的含 arousal 参照值」一致）。

> 已知例外（勿"顺手修"）：`forgetting/degrade.py` 建**摘要记忆**时不传 arousal——
> 摘要是多条原始记忆的聚合，没有单一事件可归因的唤醒度，取 0 是有意的。

### C2 · evidence_count 只由真实观测累积

**契约**：`retrieval/retriever.py::_reinforce` 对 semantic 命中**只能**走
`store.semantic.touch_confidence`，**绝不能**走 `store.semantic.upsert` 的
renew 分支。转正（`_try_promote`）同理只能 `set_status`。

**违反了会怎样**：renew 会 `evidence_count + 1`，而 evidence 是联想激活（E4）
base 的输入（`retrieval/activation.py::build_entity_graph`，`1-exp(-n)` 之外
再叠 `0.05·log1p(多余证据)`）。于是形成自增强回路：**检索放大证据 → 证据抬高
激活 → 更易被检索 → 证据再涨**。表现为高频实体在图上无限膨胀、联想命中被少数
hub 实体垄断，且一旦膨胀，任何降权手段都拉不回来（log 饱和只延缓不阻断）。

**在哪消费**：`retrieval/activation.py::build_entity_graph`（base 项）。
正向通道不变——写入侧 `consolidation/conflict_resolver` 经 upsert renew 续证，
那是**真实观测**，该涨。

**守护**：`tests/unit/test_contracts.py::TestC2EvidenceOnlyFromRealObservation`——
检索命中 N 次后 `evidence_count` 不变、`confidence` 上升、`meta` 表无 `renew`
审计（upsert 的 renew 分支会写这条审计，是最直接的探针）、联想图 base 纹丝不动；
对照组：写入一次真实观测，`evidence_count + 1` 且 base 上升（证明指标是灵敏的，
不是恒真的断言）。

### C3 · 联想通道零写回

**契约**：`meta.associated` 的联想命中不 `_reinforce`、不 enroll SM-2、
不动置信度、不累计转正计数（`hit_count`）。联想是**只读通道**。

**违反了会怎样**：把 `top + associated` 一起喂给 `_reinforce` 是最自然的写法，
也是最危险的——联想带出的事实会拿到置信度加成与转正计数，于是「离得近」就能
转正，转正判定（`PROMOTE_MIN_HITS`）被实体图的拓扑结构而非真实需求左右；
RIF 的对照组也会失效（`_suppress_competitors` 靠 "不在 direct 也不在 associated"
界定竞争者，一旦联想也写回，抑制面与零写回承诺自相矛盾）。

**在哪消费**：`retrieval/retriever.py::retrieve` 第 5 步只写回 `top`；
`_suppress_competitors` 依赖 associated 集合做排除。

**守护**：`tests/unit/test_contracts.py::TestC3AssociationChannelIsReadOnly`——
联想带出的事实，其 `confidence` / `evidence_count` / `hit_count` 三者前后全等；
其中 hit_count 用**一条 pending 事实**经联想通道带出来测（active 事实本来就不
计数，用 pending 才能证明断言不是恒真的）；对照组：同一条 pending 事实走**直接
命中**时 `hit_count` 必须 +1。

### C4 · 绿色通道的事实键必须确定性构造

**契约**：`GREEN_TYPES = ("experience", "env_statement")`（`core/domain.py`）的
事实键由**规则**确定性构造，**不能让 LLM 自由命名实体**：
- `env_statement` → `(内容中首个 ASCII 工具名, "env_state")`
- `experience` → `(task_context 任务域, "lesson")`

构造现场是 `encoding/semantic_extractor.py::_green_fact`，它在
`extract_semantic_facts` 里**先于** LLM 分支返回。

**违反了会怎样**：键是 `find_conflicts(entity, relation, value)` 的匹配口径。
让 LLM 命名实体，同一个 ffmpeg 会被写成 "ffmpeg" / "FFmpeg" / "视频转码工具"，
冲突检测落空，**「最新即正确」的取代退化成平行堆积**——环境状态一变再变，
库里躺着七八条互斥的 active 事实，检索时同时喂给模型，且没有任何一条被取代。
E8 的取舍是「键确定性 > 抽取智能」：实体粒度粗到工具名/任务域级是可接受的代价。

**在哪消费**：`encoding/semantic_extractor.py::_green_fact`；
下游是 `consolidation/conflict_resolver`（explicit 源 = 同键新值自动取代）与
`memory/semantic.py::find_conflicts`。

**守护**：`tests/unit/test_contracts.py::TestC4GreenChannelDeterministicKeys`——
同一语义的不同措辞产出同一个键；把 LLM 通道打开并喂一个乱起的名字，产出键仍是
规则构造的（证明绿色分支先于 LLM 返回）；两条不同措辞的环境声明经
`pipeline.ingest_event` 后，active 事实仍只有 1 条且旧版被 superseded（直接测
「取代 vs 平行堆积」这个真实故障）。
