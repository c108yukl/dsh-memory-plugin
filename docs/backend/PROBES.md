# 探针：记忆的可验证断言（Memory as CI/CD）

探针把「记忆里说的环境」变成可重复执行、只读的本地检查。一条探针是一行
`probe(name, kind, target, expect, ttl_seconds, source, origin, last_*)`。

## 手工探针

`seed_builtin_probes` 注册 5 条基础项（python/node 版本、7890 端口、D: 盘、MEMAGENT_HOME）。
CLI / TUI 侧都可以用 `memagent.probes.register` 增删。

## 自动生成（2026-11-25 新增）

`memagent.probes.autogen` 扫描 `semantic` 里 **status=active** 的事实，把可被本地
检查判真假的断言转成候选。设计目标不是「尽可能多生成」，而是**每一条都能说清来源**：

- `source` 记录来源 fact id（逗号分隔），点开探针能看到它从哪句话长出来；
- `origin=autogen` 区分自动项，重跑只更新自己，不覆盖手写/seed 探针；
- 名称由 target 决定，重复分析幂等；已有同类手动探针时进 `covered`，不重复巡检。

### 支持的断言类型

| rule | 来源样子 | 生成探针 | 说明 |
|---|---|---|---|
| version | 「python 3.14.6」「node.js 24.x（v24.17.0）」 | `cmd_version` | 取最具体版本；`ffmpeg` 用 `-version`，其余 `--version` |
| os_build | 「windows 11 build 10.0.26300」 | `os_version` | 比对 `platform.platform()` 的 build 子串 |
| hostname | 「主机名 desktop-lc6os75」 | `hostname` | 忽略大小写，允许子串 |
| cpu_threads | 「16 核 32 线程」 | `cpu_count` | 比对 `os.cpu_count()`，不要拿「16 核」当逻辑 CPU 数 |
| gpu_name | 「NVIDIA RTX 5060 Laptop」 | `gpu_info` target=name | 只调 `nvidia-smi`，不加载模型 |
| gpu_memory | 「8151 MiB」「8GB 显存」 | `gpu_info` target=memory.total | 128MiB 容差（标称 8GB 实际常见 8151MiB） |
| disk_usage | 「C 盘 92.6% 已用」 | `disk_usage` | 百分比 ±5pp 漂移检测，同时报可用 GB |
| env_var | 「MEMAGENT_HOME 未设置」 | `env_var` | 只报是否设置，不落明文 |
| command_absent | 「无 gcc/cl/cargo」 | `command_exists expect=missing` | 只认已知命令白名单 |
| path_exists | 明确的 `C:\\...` / `E:\\...` 路径 | `path_exists` | 拒绝 URL、`<占位符>`、`*` 通配、`...` |

### 明确不生成

- `lesson` / `practice` 关系的教程（除非 trust 是 user_direct/tool_stdout/probe_verified
  且内容本身是明确的本机断言——版本号仍允许）；
- 远程主机上下文（`ssh 主机`、`/root/`、`跳板机` 等）里的版本/CPU/GPU/OS，防止把
  「y 上是 node 22」写成「本机是 node 22」；本地盘符路径不受此限；
- 「经常 / 有时 / 可能」这类概率表述；
- 探针自己写出的 `entity=本机探针` 观测（那是结果，不是待验断言）。

### CLI

```powershell
cd "C:\Projects\012-memory2"
$env:PYTHONIOENCODING="utf-8"
python scripts/autogen_probes.py                 # dry-run：看候选 + 来源 fact id
python scripts/autogen_probes.py --apply         # 登记/更新（幂等）
python scripts/autogen_probes.py --apply --json  # 机读
```

### 插件入口

- `POST /api/memory-agent/memory/probes/autogen`，body `{apply?: bool, limit?: 1..100}`；
  默认 dry-run，前端先预览候选，用户点「全部登记」才写库。
- 记忆库页 → 探针分类 →「分析记忆生成探针」；候选面板显示 rule / kind / expect / 来源。
- 自动探针在列表里带「自动」徽章，并显示 `来源 #...`。

### 执行与回写

`run_all` 按 TTL 巡检（版本/路径 1h、硬件/OS 24h、磁盘 30min），`sync_state` 把
失败项和关键环境项写成 `entity=本机探针, relation=状态, trust=probe_verified` 的事实。
探针定义不进 VCS；观测结果会进 VCS（由 semantic 触发器捕获），因此「环境什么时候变了」
可以追溯。

## 分片 LLM 分析（0.7.0 新增）

规则式 autogen 适合「确定、可预览」的小库；库大之后还要让模型读一遍，才可能发现
规则模板覆盖不到的可验证断言。分片分析在规则候选之上叠加 LLM 候选：

- **双预算切片**：默认每片最多 500 条（`MEMAGENT_PROBE_ANALYSIS_SHARD_MAX`，50..5000）
  且最多 48k 字符（`MEMAGENT_PROBE_ANALYSIS_SHARD_CHARS`）；保持 id 顺序，每片独立
  调用维护通道。条数/字符任一超限就切下一片，所以记忆再多也不会一次性塞给模型。
- **只送 active 事实**：每行只含 id / entity / relation / value（截断 320 字）/ trust。
  LLM 输出必须是 JSON 数组，字段 name/kind/target/expect/ttlSeconds/reason/sourceFactIds；
  kind 必须是内置 12 种，target 必填项缺失、占位符/URL、来源 id 不在本片
  的候选一律丢弃（宁少一条，不写坏探针）。命令目标还必须是已登记的安全裸命令名
  （拒绝参数/管道/任意可执行文件），端口只允许本机 host——LLM 不能把任意命令
  或远程主机写进会自动执行的探针。
- **规则优先**：同一 (kind,target) 的规则候选与 LLM 候选合并，规则候选优先；
  LLM 只补充规则没覆盖的 key，并把来源 fact id 并入探针的 `source`。
- **不覆盖手写探针**：最终写入仍走 `autogen.plan_candidates/apply_planned`，同类
  手写/seed 探针进 covered；名字撞车时自动给候选追加短哈希，绝不让自动项改名覆盖
  手工项。
- **LLM 降级**：维护通道不可用/输出为空/JSON 不合法/部分候选被丢弃，都只记录在
  分片与运行状态里；规则候选照常生成，分析不会整体失败。

### 时间戳与回收

- `probe` 行新增：`created_at`（创建）、`updated_at`（配置更新）、
  `last_analyzed_at`（最近一次被分片分析看见）、`archived_at/archived_reason`
  （回收时间/原因）、`merged_from`（合并进来的旧探针 id）。
- `probe_analysis_run`：每次分析一行，记录 `started_at/finished_at/status/
  shard_size/fact_count/shard_count/eligible_count/candidate_count/applied_count/
  llm_status/model/error`。
- `probe_analysis_shard`：每片一行，记录分片边界 `first_fact_id/last_fact_id`、
  `started_at/finished_at`、候选数、LLM 状态和错误。
- **回收合并**：同一 (kind,target) 的重复探针保留手写/seed（其次最老 id）为 keeper，
  其余归档并把 source/merged_from 并过去；已被 sync_state 写入 semantic 的历史
  观测不会失去解释。`reconcile(stale_days>0)` 还会归档长期未被分析看见的自动项，
  但只在调用方传入本轮 `seen_keys` 时启用（避免手工回收误删）；手写项永不自动归档。
  全部只标记归档，不物理删除。

### 插件入口与定期任务

- `POST /api/memory-agent/memory/probes/analyze`，body：
  `{apply?, limit?, shardMax?, useLlm?, reconcile?, staleDays?}`；默认 dry-run，
  `apply=true` 才写 probe 表。返回 `analysis`（run + 分片时间戳）、`candidates`、
  `applied`、`reconcile`、`timestamps`。
- `POST /api/memory-agent/memory/probes/reconcile`：只做重复项合并（默认
  `staleDays` 不启用；按时间回收只发生在带本轮 `seen_keys` 的定期分析）。
- 记忆库页 → 探针 →「分片分析生成探针（LLM）」「合并重复项」；探针列表直接显示
  创建/更新/最近分析时间，顶部显示上次分析的 run/状态/分片/时间。
- 设置页「探针定期分析」默认开启，每 24h 检查一次：启动时先看
  `latestAnalysis.finishedAt`，过期就补跑；分析期间不重入，结束后再排下一次。
  间隔与每片条数可调；关闭后仍可手动点分片分析。

### CLI

```powershell
cd "C:\Projects\012-memory2"
$env:PYTHONIOENCODING="utf-8"
python backend/scripts/autogen_probes.py --sharded                 # 分片 dry-run（规则 + LLM）
python backend/scripts/autogen_probes.py --sharded --apply         # 登记 + 合并/回收
python backend/scripts/autogen_probes.py --sharded --apply --shard-max 500 --stale-days 30
python backend/scripts/autogen_probes.py --sharded --no-llm --json # 只规则、不上网络
```

环境变量：`MEMAGENT_PROBE_ANALYSIS_SHARD_MAX`（默认 500）、
`MEMAGENT_PROBE_ANALYSIS_SHARD_CHARS`（48000）、
`MEMAGENT_PROBE_ANALYSIS_MAX_CANDIDATES`（100）、
`MEMAGENT_PROBE_ANALYSIS_LLM`（1/0）、
`MEMAGENT_PROBE_RECYCLE_STALE_DAYS`（默认 30；0 = 不做按时间回收）。

## 已知取舍

- **LLM 分析不是可信来源**：它只能提出候选；最终必须落成内置 kind 的确定检查，
  且来源 fact id 必须真实存在。没有来源的 LLM 候选直接丢弃。
- **分片会丢跨片上下文**：同一断言如果分散在两片，规则/LLM 可能各生成一次，由
  (kind,target) 合并兜住；如果两片给出不同 expect，规则层优先，LLM 不覆盖。
- 磁盘百分比是易变项，容差 5pp；它不是备份完整性检查。
- 路径探针只验存在性，不验文件内容/版本；需要内容一致性时用手写 `file_hash`。
- `command_exists` 会补查 `~/.local/bin`、`%APPDATA%\\npm` 等用户目录，因为 DSH
  子进程 PATH 未必包含它们；否则会把「装了但没进 PATH」误判成记忆过期。
- 默认仍是确定性规则生成；LLM 只在分片模式补充候选，且必须落成 `kind/target/expect` 并通过来源/安全校验。无法落成检查的断言宁可不生成。
