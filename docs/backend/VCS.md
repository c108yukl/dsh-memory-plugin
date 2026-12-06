# 记忆版本控制（VCS）：把记忆库当 Git 仓库管

> 2026-11-24 落地。目标：记忆库的**每一次状态变更**都可提交、可 diff、可回滚、可二分定位；
> 子代理可以在分支里试错，验收后 squash merge，跑飞直接 drop。
> 代码：`memagent/vcs/`；CLI：`python -m memagent.vcs`；迁移脚本：`scripts/vcs_migrate.py`。

## 1. 为什么不是「把所有东西都版本化」

线上库 25.9 MB 里，真正的内容只有 **74 KB 正文 + 11.27 MB embedding**，其余是审计日志：
`meta` 表 112,192 行，其中 **111,023 行（99.0%）是读侧事件**（retrieve 60,834 /
implicit_review 26,069 / rif_suppress 16,927 / procedural use 6,370），写侧只有 **1,169 行**。

| 口径 | commit | version | 结论 |
|---|---:|---:|---|
| A 只版本化状态变更 | ~1,170 | ~1,772 | 采用 |
| B 连读侧事件也版本化 | 112,193 | 112,795 | 放弃：噪声、体积、无回滚价值 |

**规则：读侧流水留 `meta` 表；只有改变「记忆内容」的写才产生 commit。**

embedding 不进版本库：它是同一段文本的确定性派生，存了只是 150 倍膨胀。需要时按 `text_hash` 重算/外挂。

## 2. 数据模型

```
vcs_branch(id, name UNIQUE, parent_branch, base_commit, scope, status, created_at)
vcs_commit(id, branch_id, parent_id, author, message, ts, schema_version, diff_hash, stats)
vcs_version(id, commit_id, table_name, row_id, op, before_json, after_json, text_hash)
vcs_blob(hash PRIMARY KEY, text)          -- 大文本内容寻址（Python 侧使用）
vcs_ref(name PRIMARY KEY, commit_id)      -- main / 分支 HEAD
vcs_tag(id, name UNIQUE, commit_id, created_at)
vcs_ctx(token=1, commit_id, branch_id, author, message)   -- 当前打开的提交
vcs_dep(id, fact_id, dep_kind, dep_ref, created_at)       -- 因果依赖图（方向 3）
vcs_shadow(branch_id, table_name, row_id, op, payload_json, updated_at)  -- 分支 overlay
vcs_merge_log(id, branch, target, commit_id, rows, conflicts, ts)
```

物化表（semantic / episodic / procedural / memory_conflict）继续是 **main 分支的 HEAD 视图**，
所有既有读路径零改动。

## 3. 触发器：绕过 API 的写也逃不掉

每张被版本化的表挂 3 个触发器（AFTER INSERT / UPDATE / DELETE），用 `json_object()` 把行拍成 payload。
两个关键设计：

1. **UPDATE 的 WHEN 子句只比对内容列**。`hit_count` / `access_count` / `last_access_at` / `strength` / `embedding` 不在比对清单里——
   否则每次 retrieve 都会写一个空 commit（线上一天几千次检索）。
2. **没有打开提交时自动开一个**。触发器先插 `vcs_commit`（message=`auto: semantic.update`），
   再插 `vcs_version`（`last_insert_rowid()`），最后推进 `vcs_ref.main`。
   批量操作走 `vcs.transaction()`，把 N 条写折叠成一个带语义 message 的 commit。

自动提交与 ref 推进的顺序不能颠倒：`INSERT OR REPLACE INTO vcs_ref` 会改写 `last_insert_rowid()`，
先推 ref 会让版本挂到上一条 commit 上（这个 bug 在单测 `test_transaction_rolls_back` 里被反过来抓过）。

## 4. 事务

```python
with vcs.transaction("整理4 冲突收口", author="cleanup") as cid:
    ...  # 块内所有写都进这一个 commit
```

- 成功：算 `diff_hash`、写 `stats`、推进 HEAD。
- 空事务：不留下空 commit。
- 异常：回滚（触发器写入的 vcs 行与业务行一起回滚）。
- `transaction()` 必须是**最外层**事务；它结束时统一 commit。

## 5. 分支（overlay，不复制库）

```python
vcs.fork("sub-1", scope="subagent")          # base = 当前 main HEAD
vcs.branch_rows("sub-1", "semantic")         # main 行 + shadow 覆盖（读侧隔离）
vcs.shadow_put("sub-1", "semantic", 7, {"value": "分支里试错"})
vcs.shadow_delete("sub-1", "semantic", 9)
vcs.branch_diff("sub-1")                     # added / removed / changed
vcs.merge("sub-1")                           # 重放到 main，一条 "merge sub-1: N rows" commit
vcs.reset("sub-1")                           # 丢弃 overlay，main 一个字节没动
```

边界：分支隔离只对**走 VCS API 的写**生效。直接 SQL 写物化表永远落在 main（触发器捕获），
这是刻意的——分支是子代理协作设施，不是数据库多租户。

## 6. 快照 / diff / 物化 / bisect

- `vcs.snapshot(commit)`：按版本流重放出那一刻的完整状态。
- `vcs.diff(a, b)`：两份快照做集合比较，输出 added/removed/changed。
- `vcs.materialize(commit, path)`：把历史状态落成独立只读库（去掉触发器），用于「整理前 vs 整理后」对比评测。
- `vcs.bisect(good, bad, predicate)`：对 commit 区间二分，`predicate(commit)` 返回 True 表示该提交状态仍好。

## 7. CLI

```powershell
python scripts/vcs_migrate.py backup            # 冷备（backup API，线上只读打开）
python scripts/vcs_migrate.py init              # 建表/加列/触发器（幂等）
python scripts/vcs_migrate.py baseline          # 首次接入：把现状导入成 baseline commit
python scripts/vcs_migrate.py status / verify

python -m memagent.vcs log -n 20
python -m memagent.vcs show <commit>
python -m memagent.vcs diff <a> <b>
python -m memagent.vcs materialize <commit> out.db
python -m memagent.vcs branch list|fork|diff|merge|reset
```

## 8. 回滚

- 单条记忆：`metadata: show <commit>` 拿到 before_json，`UPDATE ... WHERE id=?` 即可（会再产生一条 revert commit，历史不丢）。
- 整批整理：`materialize <baseline>` 出旧库，停插件后替换文件（约 30 秒窗口）。
- 分支试错：`reset`，主库无感。

## 9. 已知边界

- 版本化 payload **不含 embedding**，恢复历史时需要重算向量（`maintenance.reembed`）。
- FTS 是 external-content 索引，整理类批量 UPDATE 后需要 `INSERT INTO semantic_fts(semantic_fts) VALUES('rebuild')`（`scripts/cleanup_memory.py` 已自动做）。
- `meta` 表不版本化：它是审计流水，不是状态。
- 触发器带来每次写约 1 条额外 INSERT；实测不改变写入 API 的语义与返回。

## 10. 与七个方向的关系

| 方向 | 依赖 VCS 的地方 |
|---|---|
| 2 信任源污点 | `semantic.trust / episodic.trust` 列；trust 变更同样进版本 |
| 3 因果依赖图 | `vcs_dep`；dirty 标记随 commit 可追溯 |
| 4 分支化记忆 | 本模块主体 |
| 6 探针即 CI | 探针写回的 env_state 事实走同一条版本流 |
| 7 负知识/对抗检索 | 指纹表重建与卡片命中都能对着历史 commit 复核 |
