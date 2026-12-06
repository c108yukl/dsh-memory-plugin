# 记忆生命周期与验收（MEMORY-LIFECYCLE）

> 适用版本：v0.9.0（基线 c93c86d）。
> 命令约定：`pytest` / `evals` / `tests` 在**仓库根目录**执行；`main.py`、`python -m memagent.vcs` 在 `backend/` 目录执行（与 docs/backend/PROJECT-README.md 一致）。

## 0. 结论先行

- **撤回（archive / expire）只是状态变更**：当前检索不再用它，但当前行、VCS 历史、审计、
  备份都还在。它不是"删除"。
- **备份是整库副本**：恢复旧备份会把备份时刻的"当前值"原样带回来——包括已经撤回的值。
  这一点由 `tests/lifecycle/test_backup_restore.py` 锁定，是本文档要反复强调的事实。
- 因此"忘掉"= **撤回当前值 + 按需清理所有副本 + 恢复演练验证不会复活**。本仓库
  **不提供不可撤销硬删 API**，也不承诺做不到的事。
- 老库（缺 `last_verified_at` / 旧向量元数据）打开时自动补列补表；未知验证时间保持
  空值、不伪造成当前时间。

## 1. 数据副本地图

同一条"事实"可能同时存在于下面 7 类副本里。删除其中一份，其余副本仍可把它带回来。

| # | 副本 | 落地位置 / 形态 | 撤回后是否还在 | 支持手段能否删除 | 恢复旧副本会怎样 |
|---|---|---|---|---|---|
| 1 | 当前行 | `memory.db` 的 `semantic` / `episodic` 行；`status` 为 `active` / `pending` | 还在（`archived` / `deleted`，另写 `valid_to`） | 只能撤回；物理 DELETE 需直接 SQL，且会被 VCS 记一版 | 备份时刻仍 active 的值重新变成当前值 |
| 2 | 历史版本行 | 同一张 `semantic` 表里的多版本（`superseded`，`fetch_history` 可见） | 还在 | 无 API；直接 DELETE 才动行 | 恢复后按备份时刻的状态出现 |
| 3 | VCS 历史 | `vcs_commit` / `vcs_version` / `vcs_blob` / `vcs_ref` 等表 | 还在（撤回本身也会生成 commit） | 只有读侧噪声清理脚本；通用清理不支持 | 备份包含 VCS，恢复后历史一并回来；`materialize` 可把旧状态物化成独立库 |
| 4 | 审计 | `meta` 表（`memory_type/memory_id/action/detail/created_at`） | 还在 | 无 CLI；`DELETE FROM meta` 可删（meta 不被 VCS 版本化） | 备份里同样带审计行 |
| 5 | 整库备份 | `data/backups/memory.<tag>.<ts>.db` + `manifest.<tag>.<ts>.json`（可选 `sessions.*.db`） | 取决于是否清理过备份 | 删文件即可（没有"删除备份"CLI） | **直接复活**：整库替换回去就是备份时刻 |
| 6 | 旧式 `.bak` | `memory.db.<tag>.<ts>.bak`（`store.backup()` / 插件「立即备份」 / 迁移脚本） | 取决于是否清理过 | 删文件即可 | 同上；且不参与 `backup.py` 轮转，最容易漏 |
| 7 | 会话缓存 | `data/sessions.db`（独立库，会话 + 消息时间线） | 还在 | `main.py session delete <session_id>` 支持；删文件=全删 | 如果备份含 sessions，恢复后对话原文也回来 |

派生数据（不是独立真源）：`episodic_fts` / `semantic_fts`、`vector_revision` /
`vector_provenance` / `vector_model_state`、行内 embedding。它们随主行维护
（`main.py rebuild-fts` / `reembed` 可重建），不单独做"忘掉"决策；但删除后的
文本可能残留在 SQLite 空闲页，只有 `VACUUM` 之后才可能被覆盖（仍非安全擦除）。

关键实现事实：

- VCS 只版本化 `semantic` / `episodic` / `procedural` / `memory_conflict` 四张表，
  **`meta`（审计）与 embedding 不版本化**（见 `backend/memagent/vcs/schema.py` 与
  docs/backend/VCS.md §9）。
- VCS 由触发器捕获，**绕过 Python API 直接 SQL DELETE 也会留一条 commit**；旧值仍在
  `vcs_version` 里，可被 `python -m memagent.vcs materialize <commit> out.db` 物化出来。
- `main.py forget` 是"强度重算 → 归档 → 摘要降级/标记 deleted"，**只改状态，不物理 DELETE**
  （`backend/memagent/forgetting/policies.py`）。

## 2. 备份与恢复

### 2.1 两种备份产物

| 产物 | 谁生成 | 内容 | 校验 / 轮转 |
|---|---|---|---|
| 运维级备份 | `python main.py backup --tag <名>` → `backend/memagent/backup.py::create_backup` | `memory.<tag>.<ts>.db`、可选 `sessions.<tag>.<ts>.db`、`manifest.<tag>.<ts>.json` | 每个产物跑 `PRAGMA integrity_check` + 核心表计数，清单写 sha256/bytes/counts；按 `settings.BACKUP_KEEP`（默认 20）轮转已有组 |
| 旧式 `.bak` | `SqliteStore.backup()` / 插件 `POST /backup`（index.js 调 `store.backup('manual')`） | 仅 `memory.db.<tag>.<ts>.bak` | **没有**清单、校验、轮转；`backup.py` 的 `--list` 只统计其体积，不碰它 |

两套产物都使用 SQLite 在线备份 API，源库运行时也能拿到一致快照；但只有运维级备份提供
"三个月后判断哪份能用"所需的尺寸/哈希/表计数。

### 2.2 创建与查看

```powershell
cd backend
python main.py backup --tag before-upgrade      # 默认保留最近 20 组
python main.py backup --keep 5 --tag nightly    # 临时覆盖保留数
python main.py backup --list                   # 组、大小、历史 .bak 数量
```

清单文件字段：`tag / created_at / dir / files[{name,path,bytes,sha256,integrity,counts}] / pruned / keep`。
测试侧可复用 `tests/lifecycle/_support.py::verify_manifest` 按清单逐项断言（文件存在、
大小/sha256 一致、`integrity=ok`、计数非空）。

### 2.3 普通恢复步骤（手工、停机）

1. **停写**：关闭插件/停止调用方，确认没有进程再写这个库。WAL 模式下运行中直接复制
   `memory.db` 可能漏掉 `-wal` 内容或拿到不一致状态——备份请用备份 API（2.2），
   不要热拷贝文件。
2. **选备份并校验**：`python main.py backup --list` 找到目标组；按编号确认 manifest 的
   sha256/bytes/integrity/counts 与文件一致。
3. **给当前库留退路**：把 `data/memory.db`（连同存在的 `memory.db-wal` /
   `memory.db-shm`）改名成 `memory.db.pre-restore-<时间戳>`，**不要删**。
4. **覆盖**：把备份里的 `memory.<tag>.<ts>.db` 复制为 `data/memory.db`。备份产物已切到
   DELETE journal，是单文件，不需要 sidecar；若目录里还留着旧的 `-wal/-shm`，一并挪走。
   如果备份含 `sessions.<tag>.<ts>.db`，同样复制为 `data/sessions.db`（或保留现有会话库，
   视恢复目标而定）。
5. **启动验证**：
   ```powershell
   cd backend
   python main.py status
   python main.py retrieve "要验证的查询"
   python main.py history <entity> <relation>
   python -m memagent.vcs verify
   ```
6. **回滚这次恢复**：再次停写，把第 3 步的 `.pre-restore-<ts>` 及其 sidecar 换回原文件名。

存储路径：默认用户是 `data/memory.db`（可用 `MEMAGENT_DB` 覆盖）；具名用户是
`data/users/<id>/memory.db`；`sessions.db` 在同一个目录。备份目录默认
`data/backups/`（`MEMAGENT_BACKUP_DIR` 可覆盖），多用户时天然落在各自目录。

### 2.4 恢复语义（必须知道）

- 恢复不是"合并"或"回放"，是**整库替换**：备份时刻之后的写入、撤回、冲突裁决全部消失。
- **恢复旧备份会让旧内容回来**：如果备份拍在撤回之前，里面那条事实仍是 `active`，
  恢复后它会重新成为当前值——这正是
  `tests/lifecycle/test_backup_restore.py::test_restoring_pre_retraction_backup_revives_old_value`
  断言的事实；恢复库的 VCS head 也回到备份时刻，撤回之后的新行不见了。
- 已删除/被取代的事实不会"冒充现状"：只要备份里它们的 `status` 是 `deleted` /
  `superseded`，恢复后检索仍不会返回它们——见同文件
  `test_restored_backup_does_not_pose_superseded_or_deleted_as_current`。
- 备份完整性可验证：篡改一个字节或截断文件，清单 sha256 / `integrity_check` 会失败——
  见 `test_manifest_detects_tampered_and_truncated_backup`。

### 2.5 为什么没有 restore CLI

在线替换 SQLite 文件很难保证原子性与连接一致性，仓库刻意只保留"停机 + 手工覆盖文件"的
恢复路径（口径同 docs/DEEP-DIVE.md:373）。测试里的 `restore_backup()` 也只是把产物复制到
**临时空目录**，不碰生产库。

## 3. "忘掉"的范围：哪些能删、哪些不能

### 3.1 支持的操作面

| 操作 | 入口 | 效果 | 可逆？ |
|---|---|---|---|
| 撤回单条事实 | 插件 UI 记忆浏览器 → `POST /memory/fact/archive {id}`（`py/memory_bridge.py::op_fact_archive`） | `semantic.expire`：写 `valid_to`、`status=archived`、同步 FTS、留审计 | 可：同接口 `{id, restore:true}`（仅 `archived` 可恢复） |
| 同键新值取代旧值 | 正常写入路径（`semantic.upsert`） | 旧版 `superseded`、`superseded_by` 指向新版；历史可查 | 可（新值再取代回来） |
| 主动遗忘例程 | `python main.py forget`（危险区 `POST /forget`，需 `confirm:"FORGET"`） | 情景强度重算 → `archived` → 摘要降级或 `status=deleted`；**不物理删** | 可（状态改回，或直接从历史恢复） |
| 删除会话 | `python main.py session delete <session_id>` | 删独立 `sessions.db` 中的会话与消息 | 否（但只影响会话缓存） |
| 备份轮转 | `python main.py backup --keep N` / `BACKUP_KEEP` | 只删本模块命名的 `memory/sessions/manifest` 组，保留最近 N 组 | 否 |
| VCS 读侧噪声清理 | `python scripts/vcs_prune_readside.py --dry-run` / `--apply` | 只删"单条 semantic.update、差异只有 confidence、幅度 ≤0.02"的噪声 commit；apply 前自动 `.bak` | 否（脚本先备份，可回滚文件） |

**不存在**：物理硬删事实的 API、通用 VCS 清理 CLI、审计清理 CLI、备份删除 CLI、一键恢复 CLI、
不可撤销删除。任何"彻底删除"只能靠直接 SQL + 手工删文件，并自行承担第 1 节其余副本。

### 3.2 逐副本可删性

| 副本 | 能删吗 | 怎么删 | 删不掉/会漏的地方 |
|---|---|---|---|
| 当前事实/情景行 | 能"撤回"，不能经 API 物理删 | 撤回走 3.1；物理行只能直接 SQL，且 VCS 会记一版 | 直接 SQL 不是支持路径，需自己清 VCS/备份 |
| 历史版本行 | 不能经 API | 直接 `DELETE FROM semantic WHERE status IN (...)`；VCS 仍记 | 版本链、审计引用、FTS 同步 |
| VCS 历史 | 只有噪声脚本 | 通用清理需手写 SQL：删 `vcs_version`/`vcs_commit`，重建 parent 链与 `vcs_ref('main')`，再 `verify`；`vcs_blob` 无 GC | 没有官方脚本；漏一个副本就复活 |
| 审计 `meta` 行 | 可直接删 | 先 `SELECT` 确认范围，再 `DELETE FROM meta WHERE memory_type=... AND memory_id=...` | meta 还承载工作记忆/其他流水；meta 不被 VCS 版本化，删了就没有别的库内副本 |
| 运维级备份 | 可删 | 删除 `memory.*.db`、`sessions.*.db`、`manifest.*.json` | 仓库外副本、同步盘、系统快照 |
| 旧式 `.bak` | 可删 | 直接删 `data/backups/memory.db.*.bak` | 不在 `backup.py` 轮转内，最容易漏 |
| `sessions.db` | 可删 | `session delete` 单条；删文件=全删 | 对话里可能引用了要忘记的事实原文 |
| FTS / 向量元数据 / embedding | 派生物，随行处理 | `rebuild-fts` / `reembed`；空闲页需 `VACUUM` | 文件系统/SSD 层面无安全擦除保证 |

### 3.3 安全遗忘流程（先撤回 → 再清理历史/备份 → 最后验证不复活）

> 目标不是"删掉一个字节"，而是"让**所有剩余副本**都不再把旧值当现状，并且恢复任何
> 剩余副本都不会复活它"。达不到就如实告诉用户还剩哪些副本，而不是声称已删除。

1. **停写并记录回滚网**：关插件/停止调用方。若为安全先做一份"清理前备份"，必须明确
   它本身也是一份未忘干净的副本——清理成功后要么销毁它，要么放到受控离线介质（当前
   无加密实现，需运维自行保证）。
2. **撤回当前值**：`POST /memory/fact/archive {id}`（或对候选事实运行主动遗忘）。确认：
   - `python main.py history <entity> <relation>` 显示旧值 `status=archived/superseded`、
     `valid_to` 非空；
   - `python main.py retrieve "<查询>"` 不再命中该值（检索只认 `active/pending`）。
3. **清理历史与审计（仅在用户要求"不可复活"时）**：
   - 先确认历史里到底有什么：`python -m memagent.vcs log` / `show <commit>` /
     `materialize <commit> tmp.db`。VCS 没有通用清理 CLI，手写 SQL 前先做运维级备份；
     删除 commit 后必须重建 parent 链和 `vcs_ref('main')`，再跑 `verify`。
   - 审计：先 `SELECT` 出目标 `memory_type/memory_id` 的行，再删。注意 `meta` 里还有工作
     记忆等其他流水，过滤条件错会伤到别的记录。
4. **清理备份与会话**：
   - `python main.py backup --list`，删除所有**拍在撤回之前**的组（含 `manifest`），
     以及不在轮转内的 `memory.db.*.bak`；
   - 会话里含原文的，用 `session delete` 清掉对应会话；
   - 仓库外副本（用户自己拷的文件、同步盘、云备份、系统快照）必须由运维确认，代码管不到。
5. **验证恢复不会复活**：对**每一份剩余副本**做恢复演练——把备份复制到临时空目录、用
   `SqliteStore` 打开（测试工具：`tests/lifecycle/_support.py::restore_backup` +
   `retrievable_hits`），断言目标旧值不在当前检索结果里、也不在 `active_values` 里；
   若 VCS 仍保留，`materialize` 出的历史库只能作为"历史"查看，旧值状态不能是 `active`。
   只要任一副本还能把旧值恢复成当前值，这一步就失败，回到第 3/4 步继续清。
6. **可选的文件系统残留处理**：`VACUUM` / 重建库、删除残留 `-wal/-shm`。这只能减少
   普通文件系统上的残留，**不构成安全擦除**。

### 3.4 测试如何锁定这些事实

- `test_forget_scope.py::test_retraction_is_soft_and_other_copies_survive`：撤回只改状态，
  VCS/审计/备份三份副本仍在。
- `test_forget_scope.py::test_physical_delete_keeps_vcs_and_audit_copies`：直接 SQL DELETE 当前行，
  VCS 历史与审计仍能查到旧值。
- `test_forget_scope.py::test_pruning_backups_only_works_when_no_other_copy_remains`：`keep=1`
  轮转只删本模块组内旧文件；轮转外留一份，恢复它就复活旧值。
- `test_forget_scope.py::test_session_cache_is_a_separate_copy_and_deletable`：会话缓存是独立库，
  可单独删除。
- `test_forget_scope.py::test_forgetting_marks_status_instead_of_physically_deleting`：两次
  `run_forgetting` 只改状态，行数不变。
- `test_backup_restore.py` 五项：清单完整性/恢复往返、superseded/deleted 不冒充现状、
  恢复 pre-retraction 备份旧值复活、sessions 独立产物、篡改/截断可检测。

### 3.5 为什么不做不可撤销硬删

- 误删无法恢复；VCS 与审计是排障、冲突裁决与信任的基础。
- 真正"不可撤销"需要安全擦除、密钥销毁、备份介质管理，超出当前"单个 SQLite 文件 + 普通
  文件备份"的架构；提供半吊子硬删比不提供更危险。
- 现有危险区模式可参考：`POST /forget` 要求 `{"confirm":"FORGET"}`、默认 dry-run 的维护命令
  也要求 `--apply`；但它们的语义仍然是**软删**，不要误读。

## 4. 老库兼容

### 4.1 打开旧库会发生什么

`SqliteStore.__init__` 的顺序是：`executescript(SCHEMA + VECTOR_REVISION_SCHEMA)` →
`_ensure_columns()`（幂等 `ALTER TABLE` 补列）→ `_ensure_vcs()`（建版本表/触发器）。
旧库缺的列按默认值补齐，缺的表自动创建；只有 JSON `embedding` 而没有
`embedding_blob` 的旧行也能检索（读取用 `COALESCE(NULLIF(embedding_blob, X''), embedding)`）。

### 4.2 未知验证时间不被伪造

- 旧行补出来的 `last_verified_at` 是空串 `''`，`validity_context` 也是空串。
  代码把它当"未知"；**不会**回填成打开库的时间，也不会冒充"刚刚验证过"。
- 旧向量元数据缺失：`get_vector_model_state()` 返回 `None`、`vector_provenance` 为空，
  表示"不知道当时用的是什么嵌入模型"；要补齐就显式跑 `python main.py reembed`，而不是猜。
- 检索、备份、恢复对旧库都正常；`test_legacy_db.py` 断言 `last_verified_at == ''`、
  `validity_context == ''`、向量来源记录为空、`vector_model_state` 为 `None`、检索能命中、
  备份恢复后仍保持"未知"。

### 4.3 兼容验收建议

1. **先复制一份老库再打开**：首次打开会自动迁移 schema，这是不可逆的原地变更。
2. 在副本上跑 `python -m pytest tests/lifecycle/test_legacy_db.py -q`（覆盖打开/检索/备份恢复/重建 FTS 的 dry-run）。
3. 老库也走同一套备份：`python main.py backup --tag legacy-before-upgrade`；恢复同第 2.3 节。
4. 迁移/重建类命令（`reembed / rebuild-fts / cleanup-garbage`）自身会先 `store.backup()`，
   但那是旧式 `.bak`，建议另做一份运维级备份再执行。

## 5. 对照评测（evals/lifecycle）

离线、确定性、可重复的三模式对照夹具：同一批 4 个场景 / 13 个问题，分别用
**关闭记忆（memory_off）/ 仅最近对话（recent_only）/ 完整记忆（full_memory）** 作答，
指标包含答对率、错用旧事实率、无关问题被记忆干扰率。`full_memory` 复用生产自动召回
路径（`py/plugin_recall.recall`，参数取 index.js 生产默认值）。

**它不是模型质量结论**：没有真实模型，嵌入是主题向量桩、答题器是确定性"记忆优先"桩。
详见 `evals/lifecycle/README.md`。

```powershell
python evals/lifecycle/run_modes.py                 # 对照表
python evals/lifecycle/run_modes.py --json          # 逐题记录
python evals/lifecycle/run_modes.py --update-baseline
python -m pytest tests/lifecycle/test_lifecycle_eval.py -q
```

`baseline_metrics.json` 是行为回归快照：检索/注入/门控/场景改动导致指标漂移时测试失败，
必须显式 `--update-baseline` 并 review diff，防止"没人发现评测行为悄悄变了"。

## 6. 验收命令

| 工作目录 | 命令 | 期望 |
|---|---|---|
| 仓库根 | `python -m pytest tests/lifecycle -q` | 18 passed（生命周期 5 + 忘掉范围 5 + 老库 2 + 评测 6） |
| 仓库根 | `python -m pytest tests/unit/test_backup.py -q` | 3 passed（既有备份单测不回归） |
| 仓库根 | `python evals/lifecycle/run_modes.py` | 打印三模式对照表 |
| 仓库根 | `python evals/lifecycle/run_modes.py --json` | 输出含 meta/modes/scenarios 的 JSON |
| `backend/` | `python main.py backup --list` | 列出备份组与历史 `.bak` 数量 |
| `backend/` | `python -m memagent.vcs status / verify` | HEAD/提交数/版本数；verify 无错误 |

所有生命周期测试只在 `tempfile` 目录建库，通过 `mock.patch.object(settings, "BACKUP_DIR", ...)`
指向临时备份目录，不读不写生产 `data/`。

## 7. 已知限制

- **没有不可撤销硬删**：撤回是状态；物理删除只能直接 SQL，且会被 VCS 捕获、可能被备份保留。
- **没有 restore CLI**：恢复必须停机手工覆盖文件；插件 UI 的"立即备份"产出旧式 `.bak`（无清单，
  无完整性校验），与运维级备份不是一回事。
- **没有加密/安全擦除**：备份与库都是明文文件；删除后仍有文件系统空闲页、SSD 磨损均衡、
  同步盘历史版本、系统快照等不可控副本。做不到"字节级不可恢复"，文档不承诺。
- **VCS 只覆盖四张内容表**：`meta`（审计）、embedding、向量元数据、`sessions.db` 不在版本里；
  清理时要分别处理。
- **备份是整库替换**：恢复旧备份会撤销备份之后的一切（包括撤回和冲突裁决），并让旧当前值复活。
- **轮转不等于清理**：`BACKUP_KEEP` 只轮转本模块命名的组；旧式 `.bak`、手工副本、轮转外文件
  不受控。
- **WAL 热拷贝不安全**：运行中直接复制 `memory.db` 可能漏 `-wal`；备份请走在线备份 API。
- **多用户**：每个用户独立 `data/users/<id>/` 库与备份目录；清理/恢复要按用户分别执行。
- **老库首次打开会原地迁移 schema**，不可逆；先复制再打开。
- **测试限制**：生命周期/评测全部为离线确定性桩（嵌入、LLM 三通道全桩），不代表真实模型质量；
  对照评测只有 13 题，比率粒度粗，只做方向性对照与回归，不做显著性结论。
- **生产行为**：本次验收只新增离线测试/评测/文档，未新增硬删或在线恢复等高风险线上行为。

## 8. 相关文件索引

- `backend/memagent/backup.py`：运维级备份、清单校验、轮转、`list_backups`。
- `backend/memagent/forgetting/policies.py`：`run_forgetting`（只改状态）。
- `backend/memagent/memory/semantic.py`：`upsert` 取代语义、`expire`、`fetch_history`。
- `backend/memagent/vcs/schema.py` / `vcs/store.py` / `vcs/__main__.py`：版本化触发器与
  `status/log/show/diff/snapshot/materialize/verify` CLI。
- `backend/scripts/vcs_prune_readside.py`：只清读侧 confidence 噪声 commit（自带 `.bak`）。
- `py/memory_bridge.py`：`op_fact_archive`（归档/恢复）、`op_vcs` 等浏览面。
- `backend/memagent/storage/sqlite_repo.py`：schema、列迁移、`_ensure_vcs`。
- `backend/memagent/storage/vector_search.py`：向量版本表与旧 JSON embedding 兜底。
- `tests/lifecycle/_support.py`：临时库事实写入、清单校验、备份恢复、只读检索等夹具。
- `tests/lifecycle/test_backup_restore.py`：备份/恢复/完整性/不冒充现状。
- `tests/lifecycle/test_forget_scope.py`：副本边界与可删性。
- `tests/lifecycle/test_legacy_db.py`：老库打开/检索/备份恢复。
- `tests/lifecycle/test_lifecycle_eval.py`：评测 baseline 与方向性守门。
- `evals/lifecycle/`：`scenarios.jsonl`、`run_modes.py`、`baseline_metrics.json`、`README.md`。
