"""DSH 记忆插件的内置后端 CLI：插件桥与工具调用的唯一入口。

本文件只保留 DSH 插件运行与记忆维护所需命令；TUI、独立 HTTP API、评测入口、
Obsidian 导出、独立 agent 聊天循环均已移除（2026-11-27 收窄范围）。

用法：
  python main.py init                初始化数据库
  python main.py add <内容>          写入一条事件（自动门控+编码）
  python main.py retrieve <问题>     检索相关记忆（--deep 用 LLM 展开查询多路召回）
  python main.py inspect             查看全部记忆
  python main.py consolidate         睡眠巩固（离线整理）
  python main.py forget              主动遗忘（衰减清理）
  python main.py repetition          查看间隔重复队列 / 复习
  python main.py status              LLM 可用性 + 记忆统计
  python main.py test                LLM 通道连通性诊断（五项检查，主聊天对话失败退出码 1）
  python main.py session ...         会话缓存管理（插件工具使用）
  python main.py conflicts ...       冲突裁决
  python main.py backup ...          数据库热备份
  python main.py rebuild-fts ...     FTS 索引重建
  python main.py reembed ...         嵌入回填
  python main.py dedupe-facts ...    跨键近重复事实合并
  python main.py cleanup-garbage ... 存量垃圾清理

全局参数：
  --profile NAME                     切换到配置档 config/NAME.env（覆盖根 .env）
  --user ID                          切到多用户库 data/users/<ID>/memory.db
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# profile 预扫描必须早于 settings 的 import：settings 在 import 时就把配置灌进
# os.environ，而 --profile 决定灌哪个 config/<名>.env（顺序颠倒 = 参数形同虚设）。
from memagent import profiles as _profiles, users as _users

try:
    _users.scan_argv_for_user(sys.argv[1:])
except ValueError as exc:
    print(f"错误：{exc}")
    sys.exit(2)
_profiles.scan_argv_for_profile(sys.argv[1:])

from memagent import settings  # noqa: E402  （必须在 profile 预扫描之后）
from memagent import __version__, logs  # noqa: E402  （运行日志装配：见 memagent/logs.py）
from memagent.adapters import llm
from memagent.consolidation import consolidate
from memagent.consolidation.conflict_resolver import resolve_conflict
from memagent.forgetting import run_forgetting
from memagent.learning import SpacedRepetition
from memagent.maintenance import reembed, resolve_entities
from memagent.pipeline import ingest_event
from memagent.retrieval import build_context, format_validity_context, retrieve
from memagent.retrieval.deep import deep_retrieve
from memagent.storage import SessionStore, SqliteStore


def _storage() -> SqliteStore:
    os.makedirs(settings.DATA_DIR, exist_ok=True)
    return SqliteStore()


def cmd_init(store: SqliteStore, args) -> int:
    store.log("system", 0, "init")
    print(f"数据库已初始化: {settings.DB_PATH}")
    print(f"用户: {settings.ACTIVE_USER}")
    available = llm.llm_available()
    print(f"LLM 可用: {available} ({llm.active_provider()})")
    if not available:
        print("提示: 当前会走离线规则/哈希嵌入；检查配置档与密钥后跑 `test` 诊断")
    return 0


def cmd_add(store: SqliteStore, args) -> int:
    r = ingest_event(store, args.content, source=args.source, type=args.type,
                     task_context=args.context, outcome=args.outcome, use_llm=not args.no_llm)
    print(f"门控打分: importance={r['importance']:.3f}")

    if r["gated"]:
        # E3 双写：两档事件在门控前均已进会话工作记忆（本会话内可检索，进程
        # 退出即蒸发），差别只在长期记忆是否入库——文案如实反映去向。
        if r["reason"] == "dropped":
            print("低价值，不入长期记忆（同在本会话工作记忆中，会话结束蒸发）")
        else:
            print("中等价值，已暂存会话工作记忆（本会话内可检索，会话结束蒸发）")
        return 0

    mem = store.episodic.get(r["episodic_id"])
    print(f"情景记忆已写入: #{r['episodic_id']} [{mem.summary}]")

    for s in r["skipped_facts"]:
        print(f"同键低置信已跳过: {s['value']} (conf={s['confidence']})")
    for f in r["facts"]:
        label = f"#{f['fact_id']} [{f['entity']}] {f['relation']} = {f['value']}"
        if f["action"] == "created":
            print(f"语义记忆新建: {label} (conf={f['confidence']})")
        elif f["action"] == "renewed":
            print(f"语义记忆复证: {label} (证据+1)")
        elif f["action"] == "superseded":
            print(f"语义记忆变更: {label}，取代旧版 {f['superseded']}")
        else:
            print(f"语义记忆待裁: {label}，冲突 {f['conflict_ids']}（旧版保留，可用 conflicts resolve 裁决）")

    for sk in r["skills"]:
        if sk["reused"]:
            print(f"技能已复用: {sk['name']} (使用次数+1)")
        else:
            print(f"技能已沉淀: {sk['name']} <- {sk['policy']}")
    return 0


def cmd_retrieve(store: SqliteStore, args) -> int:
    """检索记忆。P1-4：--deep 走深搜（LLM 展开查询多路召回，慢且消耗一次对话
    调用；只读探索——deep_retrieve 内部恒 boost_access=False，深搜是「查」不是
    「复习」）；默认快搜（行为原样）。深搜离线/失败自动静默降级快搜。"""
    if getattr(args, "deep", False):
        hits = deep_retrieve(store, args.query, top_k=args.top_k)
    else:
        hits = retrieve(store, args.query, top_k=args.top_k)
    disputed = []
    if getattr(args, "include_disputed", False):
        from memagent.storage import full_text
        disputed = full_text.search(store.conn, "semantic", args.query, min(5, args.top_k),
                                    disputed_only=True)
    if not hits and not disputed:
        print("未检索到相关记忆")
        return 0
    if any(h.meta.get("uncertain") for h in hits if h.kind != "working"):
        # E7 检索置信度表面化：top 直接命中最高分低于置信线时显式示警
        print("⚠ 检索置信度低，以下结果可能不相关（feeling-of-knowing: 不确定）")
    if hits:
        print(build_context(hits, max_chars=2000, store=store))
    if disputed:
        print("【待裁决候选 · 不可当作已核验事实】")
        for fid, _ in disputed:
            fact = store.semantic.get(fid)
            if fact and fact.status == "pending":
                print(f"- 待裁决 #{fid} [{fact.entity}] {fact.relation} {fact.value[:400]}")
    return 0


def cmd_inspect(store: SqliteStore, args) -> int:
    episodes = store.episodic.fetch(status="active", limit=200)
    facts = store.semantic.fetch(status="active", limit=200)
    pending = store.semantic.fetch(status="pending", limit=10 ** 9)
    superseded = store.semantic.fetch(status="superseded", limit=10 ** 9)
    skills = store.procedural.fetch()

    print(f"== 情景记忆 ({len(episodes)}) ==")
    for m in episodes:
        tag = f" [摘要<-{m.source_ids}]" if m.is_summary else ""
        print(f"  #{m.id} [{m.strength:.2f}] {m.summary} (次数:{m.access_count}){tag}")
    print(f"== 语义记忆 (活跃 {len(facts)} / 待裁 {len(pending)} / 已取代 {len(superseded)}) ==")
    for f in facts:
        # P2-2：带条件上下文的事实追加条件串（全量显示；无该字段输出逐字符不变）
        vc = format_validity_context(f.validity_context)
        cond = f" 条件:{vc}" if vc else ""
        print(f"  #{f.id} [{f.entity}] {f.relation} = {f.value} (conf={f.confidence}){cond}")
    print(f"== 程序记忆 ({len(skills)}) ==")
    for s in skills:
        print(f"  {s.id} {s.name} 触发:{s.trigger} 策略:{s.policy} 使用:{s.usage_count} 成功:{s.success_rate:.0%}")
    return 0


def cmd_consolidate(store: SqliteStore, args) -> int:
    from memagent.reports import write_health_report
    report = consolidate(store)
    rem = report.get("rem_associations", [])
    print(f"睡眠巩固完成（NREM×{report.get('nrem_rounds', 0)} + REM）: "
          f"聚类={report['clusters']}, 蒸馏事实={report['distilled_facts']}, "
          f"摘要替代={report['summarized']}, REM联想={len(rem)}, REM写入={report.get('rem_facts', 0)}")
    for r in rem[:5]:
        print(f"  💭 [{r['entities'][0]}] × [{r['entities'][1]}]"
              f"（事实 #{r['facts'][0]} ↔ #{r['facts'][1]}，激活 {r['strength']}）")
    if len(rem) > 5:
        print(f"  ...另有 {len(rem) - 5} 条 REM 联想")
    due = report.get("due_reviews", [])
    if due:
        print(f"今日回忆清单（SM-2 重演）: {len(due)} 条")
        for d in due[:10]:
            mark = "✓唤回" if d["recalled"] else "✗遗忘"
            print(f"  [{mark}] #{d['fact_id']} [{d['entity']}] {d['relation']} = {d['value']}"
                  f" (下次间隔 {d['interval_days']} 天)")
    try:
        print(f"健康报告: {write_health_report(store)}")
    except Exception as e:  # 报告失败不阻断巩固结果
        print(f"健康报告生成失败: {e!r}")
    return 0


def cmd_forget(store: SqliteStore, args) -> int:
    report = run_forgetting(store)
    print(f"遗忘完成: 归档={report['archived']}, 硬删={report['deleted']}, "
          f"活跃={report['episodic_active']}")
    return 0


def cmd_repetition(store: SqliteStore, args) -> int:
    sr = SpacedRepetition(store.conn)
    if args.review is not None:  # 显式判断：--review 0 也要走存在性校验，不能当 falsy 跳过
        if not store.semantic.get(args.review):
            print(f"记忆 #{args.review} 不存在，已拒绝记录复习（防幽灵排期）")
            return 1
        info = sr.review(args.review, args.quality)
        print(f"复习已记录: #{info['memory_id']} 下次 {info['due_at']} (间隔 {info['interval_days']} 天, 难度 {info['ease']:.2f})")
        return 0
    due = sr.due()
    print(f"今日到期复习: {len(due)} 条")
    for mem_id in due:
        fact = store.semantic.get(mem_id)
        if fact:
            print(f"  #{mem_id} [{fact.entity}] {fact.relation} = {fact.value}")
    for row in sr.status():
        print(f"  计划: #{row['memory_id']} 间隔={row['interval_days']}天 下次={row['due_at']}")
    return 0


def cmd_reembed(store: SqliteStore, args) -> int:
    report = reembed(store, dry_run=not args.apply, batch_size=args.batch_size)
    if report["dry_run"]:
        print(f"[dry-run] 情景记忆 {report['episodic_total']} 条，维度分布 {report['episodic_dims']}")
        print(f"[dry-run] 语义记忆 {report['semantic_total']} 条，维度分布 {report['semantic_dims']}")
        print("加 --apply 执行回填（自动备份到 data/backups/）")
        return 0
    print(f"已重嵌入 {report['embedded']} 条；维度一致: {report['dim_consistent']}")
    print(f"维度分布(情景/语义): {report['episodic_dims_after']} / {report['semantic_dims_after']}")
    if report["failed"]:
        print(f"失败 {len(report['failed'])} 条: {report['failed'][:5]}")
    print(f"备份: {report['backup_path']}")
    return 0


def cmd_alias(store: SqliteStore, args) -> int:
    if args.alias_cmd == "add":
        existing = store.aliases.as_map().get(args.alias)
        if existing == args.canonical:
            print(f"别名已存在且指向一致，无需添加: {args.alias} -> {args.canonical}")
            return 0
        if not store.aliases.add(args.alias, args.canonical):
            print(f"别名已存在且指向不同实体，未修改: {args.alias}（现指向 {existing}）")
            return 1
        print(f"别名已添加: {args.alias} -> {args.canonical}")
    elif args.alias_cmd == "remove":
        print(f"{'已删除' if store.aliases.remove(args.alias) else '别名不存在'}: {args.alias}")
    else:  # list
        rows = store.aliases.fetch_all()
        print(f"别名表 ({len(rows)} 条):")
        for r in rows:
            print(f"  {r['alias']} -> {r['canonical']} ({r['source']})")
    return 0


def cmd_resolve_entities(store: SqliteStore, args) -> int:
    report = resolve_entities(store, dry_run=not args.apply)
    print(f"别名表: {report['aliases']} 条")
    if report["dry_run"]:
        print(f"[dry-run] 将归一 {len(report['changes'])} 条:")
        for ch in report["changes"][:20]:
            print(f"  #{ch['id']} [{ch['entity']}]{ch['relation']} -> [{ch['new_entity']}]{ch['new_relation']}")
        print("加 --apply 执行归一（自动备份）")
        return 0
    print(f"已归一 {report['affected']} 条，合并精确重复 {report.get('merged_duplicates', 0)} 条")
    print(f"备份: {report['backup_path']}")
    return 0


def cmd_history(store: SqliteStore, args) -> int:
    facts = store.semantic.fetch_history(args.entity, args.relation)
    if not facts:
        print(f"没有 [{args.entity}] 的记忆")
        return 0
    print(f"== [{args.entity}] 版本链 ==")
    for f in facts:
        period = f"{f.valid_from} ~ {f.valid_to or '今'}"
        extra = f" <-被#{f.superseded_by}取代" if f.superseded_by else ""
        evidence = f" 证据x{f.evidence_count}" if f.evidence_count > 1 else ""
        # P2-2：带条件上下文的事实追加条件串（跟随行内后缀风格；无该字段输出不变）
        vc = format_validity_context(f.validity_context)
        cond = f" 条件:{vc}" if vc else ""
        print(f"  #{f.id} [{f.status}] {f.relation} = {f.value} ({period}){evidence}{extra}{cond}")
    return 0


def cmd_conflicts(store: SqliteStore, args) -> int:
    if args.conflicts_cmd == "resolve":
        row = resolve_conflict(store, args.conflict_id, args.resolution)
        if row is None:
            print(f"冲突 #{args.conflict_id} 不存在或已裁决")
            return 1
        print(f"已裁决 #{args.conflict_id}: {args.resolution} (旧#{row['old_id']} / 新#{row['new_id']})")
        return 0
    rows = store.conflicts.fetch_all(status="pending")
    print(f"待裁决冲突 ({len(rows)} 条):")
    for r in rows:
        old, new = store.semantic.get(r["old_id"]), store.semantic.get(r["new_id"])
        print(f"  #{r['conflict_id']} [{r['created_at']}] "
              f"旧#{r['old_id']}:{old.value if old else '?'} vs 新#{r['new_id']}:{new.value if new else '?'}")
        print(f"      resolve --accept-new 新版生效 | resolve --keep-old 保留旧版 | resolve --both 误报共存")
    return 0


def cmd_backup(store: SqliteStore, args) -> int:
    from memagent.backup import create_backup, list_backups
    if args.list_backups:
        rep = list_backups()
        print(f"备份目录: {rep['dir']}（保留最近 {rep['keep']} 组）")
        if not rep["groups"]:
            print("  （还没有本模块产生的备份）")
        for g in rep["groups"]:
            print(f"  {g['ts']}  {g['bytes'] / 1048576:6.2f} MB  {'  '.join(g['files'])}")
        print(f"历史 .bak（不参与轮转）: {len(rep['legacy'])} 个 / "
              f"{rep['legacy_bytes'] / 1048576:.1f} MB")
        return 0
    rep = create_backup(store, tag=args.tag, keep=args.keep)
    print(f"备份完成 -> {rep['manifest_path']}")
    for f in rep["files"]:
        print(f"  {f['name']}: {f['path']}")
        print(f"    {f['bytes'] / 1048576:.2f} MB  sha256={f['sha256'][:16]}…  "
              f"integrity={f['integrity']}")
        print("    " + "  ".join(f"{k}={v}" for k, v in f["counts"].items()))
    if rep["pruned"]:
        print(f"  轮转清理 {len(rep['pruned'])} 个旧文件")
    print(f"  保留最近 {rep['keep']} 组")
    return 0


def cmd_report(store: SqliteStore, args) -> int:
    from memagent.reports import build_health_report
    print(build_health_report(store))
    return 0


def cmd_rebuild_fts(store: SqliteStore, args) -> int:
    from memagent.maintenance import rebuild_fts
    report = rebuild_fts(store, dry_run=not args.apply)
    if report["dry_run"]:
        print(f"[dry-run] 将重建 FTS 索引：情景 {report['episodic']} 条 / 语义 {report['semantic']} 条")
        print("加 --apply 执行（自动备份）")
        return 0
    print(f"FTS 已重建（情景 {report['episodic']} / 语义 {report['semantic']}），备份: {report['backup_path']}")
    return 0


def cmd_dedupe_facts(store: SqliteStore, args) -> int:
    """B1 存量治理：跨键近重复的 active 语义事实按并查集归簇合并，每组留一份。"""
    from memagent.maintenance import dedupe_facts
    report = dedupe_facts(store, dry_run=not args.apply)
    if report["dry_run"]:
        print(f"[dry-run] active 语义事实 {report['total_active']} 条，"
              f"近重复组 {len(report['groups'])} 个（{report['affected']} 条将被并入 keeper）：")
        for g in report["groups"]:
            k = g["keeper"]
            print(f"  keeper #{k['id']} [{k['entity']}/{k['relation']}] {k['value']} "
                  f"(evidence={k['evidence_count']})")
            for a in g["absorbed"]:
                print(f"    <- #{a['id']} [{a['entity']}/{a['relation']}] {a['value']} "
                      f"(evidence={a['evidence_count']})")
        print("加 --apply 执行（自动备份）")
        return 0
    print(f"近重复合并完成：{report['affected']} 条并入 {len(report['groups'])} 个 keeper，"
          f"备份: {report['backup_path']}")
    return 0


def _load_cleanup_plan(raw: str) -> dict:
    """--plan 的两种形态：JSON 字符串或 JSON 文件路径（命中现有路径按文件读）。"""
    if os.path.isfile(raw):
        with open(raw, encoding="utf-8") as f:
            text = f.read()
    else:
        text = raw
    try:
        plan = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"--plan 既不是存在的文件，也无法按 JSON 解析: {e}") from None
    if not isinstance(plan, dict):
        raise SystemExit("--plan 须为 JSON 对象（清理清单 dict），收到 "
                         f"{type(plan).__name__}")
    return plan


def cmd_cleanup_garbage(store: SqliteStore, args) -> int:
    """P0-3 存量垃圾清理：按显式清单归档垃圾行/修正 category（默认 dry-run）。"""
    from memagent.maintenance import cleanup_garbage
    report = cleanup_garbage(store, _load_cleanup_plan(args.plan), apply=args.apply)
    kind_label = {"episodic": "情景", "semantic": "语义", "procedural": "技能"}
    if report["dry_run"]:
        print(f"[dry-run] 将归档 {report['archived']} 条，修正 category {report['fix_category']} 条，"
              f"skipped {report['skipped_count']} 条")
        for ch in report["changes"]:
            if ch["action"] == "archive":
                # 情景行带 category 一起示出（本次垃圾多为误标 experience 层，便于人工复核）
                cat = (f", category={ch['current_category']!r}"
                       if "current_category" in ch else "")
                print(f"  将归档 {kind_label[ch['kind']]} #{ch['id']} "
                      f"[status={ch['current_status']}{cat}] -> archived")
            else:
                print(f"  将修正 {kind_label[ch['kind']]} #{ch['id']} category "
                      f"{ch['current_category']!r} -> {ch['target']!r} (status={ch['current_status']})")
        for s in report["skipped"]:
            print(f"  跳过 {kind_label[s['kind']]} #{s['id']}: {s['reason']}")
        print("dry-run 未写入；确认后加 --apply 执行（执行前自动热备份）")
        return 0
    if report.get("backup_path"):
        print(f"备份: {report['backup_path']}")
    else:
        # 幂等复跑：目标行均已处于目标状态，cleanup_garbage 早退不产生 backup_path——
        # 此分支不是异常，是幂等语义的正常输出（V1.5.2 教训：CLI 入口最容易漏测）
        print("无待执行变更（均已处于目标状态），未备份未写入")
    print(f"已归档 {report['archived']} 条，修正 category {report['fix_category']} 条，"
          f"skipped {report['skipped_count']} 条")
    for s in report["skipped"]:
        print(f"  跳过 {kind_label[s['kind']]} #{s['id']}: {s['reason']}")
    return 0


def _mask_key(key: str) -> str:
    """key 显示掩码：只给前 6 位 + 省略号；过短（前 6 位≈全部）只给 ***。

    绝不打印完整 key——status 是用户会贴进聊天记录/issue 的输出。
    """
    return f"{key[:6]}…" if len(key) > 6 else "***"


def cmd_status(store: SqliteStore, args) -> int:
    episodes = store.episodic.count("active")
    facts = store.semantic.count("active")
    print(f"LLM: {'可用' if llm.llm_available() else '不可用(本地哈希嵌入模式)'}")
    print(f"服务商: {llm.active_provider()}")
    if settings.DECISION_ENABLED:
        print(f"决策模型: 启用 ({settings.DECISION_MODEL}，drop 阈值 "
              f"{settings.DECISION_DROP_THRESHOLD:.2f})")
    else:
        print("决策模型: 未启用")
    print(f"配置档: {settings.ACTIVE_PROFILE or '（未指定，只用根 .env）'}")
    print(f"用户: {settings.ACTIVE_USER}（多用户库: {settings.DB_PATH}）")
    key = settings.LM_STUDIO_API_KEY
    print(f"本地模型: {settings.LM_STUDIO_URL} | "
          f"{settings.LLM_MODEL or '(由 LM Studio 默认模型处理)'} | "
          f"key {'已配置 ' + _mask_key(key) if key else '未配置'}")
    print(f"情景记忆(活跃): {episodes}  语义记忆(活跃): {facts}")
    try:
        sessions = SessionStore()
        try:
            print(f"会话缓存: {sessions.count()} 个（{sessions.db_path}）")
        finally:
            sessions.close()
    except Exception as exc:  # noqa: BLE001
        print(f"会话缓存: 不可用（{exc}）")
    print(f"数据文件: {settings.DB_PATH}")
    return 0


def cmd_profile(store: SqliteStore, args) -> int:
    """配置档管理：列出 / 检查 / 补全 config/*.env，标出当前生效项。

    生效判定对 settings.ACTIVE_PROFILE（即 MEMAGENT_PROFILE）：它是 --profile /
    export / 根 .env 默认档三者合流后的结果，与实际加载的配置一一对应。
    """
    if args.profile_cmd == "list":
        names = _profiles.available_profiles()
        active = settings.ACTIVE_PROFILE
        if names:
            print(f"可用配置档 ({len(names)} 个；config/<名>.env = 一份完整独立配置):")
            for name in names:
                missing = _profiles.missing_keys(name)
                mark = " [生效中]" if name == active else ""
                warn = f"  ⚠ 缺 {len(missing)} 个通道键（缺的按内置默认生效）" if missing else ""
                print(f"  {name}{mark}{warn}")
        else:
            print("没有可用配置档（把 <名>.env 放进 config/，例如 config/local.env）")
        if not active:
            print("当前未指定配置档（默认档 = 只用根 .env）；用 --profile NAME 切换")
        elif active not in names:
            print(f"警告: 生效档 {active} 在 config/ 下没有对应文件——"
                  f"实际加载的是根 .env，请新建该档或改回默认")
        return 0
    if args.profile_cmd == "check":
        # 缺键不报错、只会安静地用内置默认值，所以要能主动查一遍（脚本化巡检用）
        names = _profiles.available_profiles()
        bad = {n: _profiles.missing_keys(n) for n in names if _profiles.missing_keys(n)}
        for name, keys in bad.items():
            print(f"{name}: 缺 {len(keys)} 个 -> {', '.join(keys)}")
        if not bad:
            print(f"全部 {len(names)} 个档都完整（通道键齐备）")
        return 1 if bad else 0
    if args.profile_cmd == "fill":
        from memagent import config_ops
        targets = [args.name] if args.name else _profiles.available_profiles()
        if not targets:
            print("没有可补全的档")
            return 1
        rc = 0
        for name in targets:
            res = config_ops.fill_profile(name)
            if not res.get("ok"):
                print(f"{name}: 失败 - {res.get('error')}")
                rc = 1
            elif not res.get("added"):
                print(f"{name}: 已完整，无需补全")
            else:
                print(f"{name}: 已补 {len(res['added'])} 个键 -> {res['path']}")
                for line in res["added"]:
                    print(f"    {line}")
        return rc
    print(f"未知的 profile 动作: {args.profile_cmd}")
    return 1


def cmd_user(args) -> int:
    """多用户库管理：每用户一个独立 SQLite 文件，默认用户沿用旧库。"""
    base = settings.BASE_DATA_DIR
    if args.user_cmd == "list":
        try:
            rows = _users.list_users(base)
        except RuntimeError as exc:
            print(f"错误: {exc}")
            return 2
        print(f"数据根: {base}")
        for entry in rows:
            mark = " [当前]" if entry["id"] == settings.ACTIVE_USER else ""
            state = "已初始化" if entry["db_exists"] else "未初始化（跑 init）"
            print(f"  {entry['id']:<12} {entry['name']}{mark}  {state}  {entry['db_path']}")
        print("切换: python main.py --user <ID> <命令>（--user 须写在子命令之前）")
        return 0
    if args.user_cmd == "create":
        try:
            entry = _users.create_user(base, args.name, args.user_id)
        except (ValueError, RuntimeError) as exc:
            print(f"创建失败: {exc}")
            return 1
        store = SqliteStore(entry["db_path"])
        try:
            store.log("system", 0, "user_create", f"{entry['id']} {entry['name']}")
            print(f"用户已创建: {entry['id']}（{entry['name']}）")
            print(f"数据库: {entry['db_path']}")
        finally:
            store.close()
        print(f"可直接使用: python main.py --user {entry['id']} status")
        return 0
    if args.user_cmd == "info":
        uid = (args.user_id or settings.ACTIVE_USER).strip()
        try:
            entry = _users.get_user(base, uid)
        except (ValueError, RuntimeError) as exc:
            print(f"错误: {exc}")
            return 2
        if entry is None:
            print(f"用户不存在: {uid}（用 `user create` 创建）")
            return 1
        print(f"用户: {entry['id']}（{entry['name']}）")
        print(f"数据库: {entry['db_path']}  {'已初始化' if entry['db_exists'] else '未初始化'}")
        if entry["db_exists"]:
            store = SqliteStore(entry["db_path"])
            try:
                print(f"情景记忆(活跃): {store.episodic.count('active')}  "
                      f"语义记忆(活跃): {store.semantic.count('active')}  "
                      f"技能: {store.procedural.count()}")
            finally:
                store.close()
        return 0
    print(f"未知的 user 动作: {args.user_cmd}")
    return 1


def cmd_session(args) -> int:
    """本地会话缓存管理：list / show / new / rename / delete。"""
    sessions = SessionStore()
    try:
        if args.session_cmd == "list":
            rows = sessions.list(limit=100)
            print(f"会话库: {sessions.db_path}  共 {sessions.count()} 个")
            for s in rows:
                preview = (s.get("last_message") or "").replace("\n", " ")[:40]
                print(f"  {s['id']:<32} {s['title'][:30]:<30} "
                      f"{s['message_count']:>3} 条  {s['updated_at'][:16]}  {preview}")
            return 0
        if args.session_cmd == "new":
            s = sessions.create(args.title or "")
            print(f"已新建会话: {s['id']}（{s['title']}）")
            return 0
        sid = getattr(args, "session_id", "")
        if args.session_cmd == "show":
            s = sessions.get(sid)
            if not s:
                print(f"会话不存在: {sid}")
                return 1
            print(f"会话: {s['id']}（{s['title']}，{s['updated_at']}）")
            for m in sessions.messages(sid, limit=500):
                text = m["content"].replace("\n", " ")
                print(f"  [{m['role']}] {text[:300]}")
            return 0
        if args.session_cmd == "rename":
            s = sessions.rename(sid, args.title)
            print(f"已改名: {s['id']} -> {s['title']}")
            return 0
        if args.session_cmd == "delete":
            ok = sessions.delete(sid)
            print(f"{'已删除' if ok else '不存在'}会话: {sid}")
            return 0 if ok else 1
        print(f"未知的 session 动作: {args.session_cmd}")
        return 1
    except ValueError as exc:
        print(f"错误: {exc}")
        return 2
    finally:
        sessions.close()


def cmd_test(store: SqliteStore, args) -> int:
    """通道连通性诊断：五项检查逐行输出，主聊天对话通过即退出码 0（脚本可判定）。"""
    from memagent.adapters.llm.diag import run_diag
    mark = {"info": "OK ", "warn": "WARN", "error": "ERR "}
    results = run_diag()
    for r in results:
        print(f"[{mark[r['level']]}] {r['name']} ({r['latency_ms'] / 1000:.1f}s): {r['detail']}")
    n = {"info": 0, "warn": 0, "error": 0}
    for r in results:
        n[r["level"]] += 1
    chat_ok = next(r["ok"] for r in results if r["name"] == "主聊天对话")
    print(f"汇总: {n['info']} 正常 / {n['warn']} 告警 / {n['error']} 失败"
          + ("" if chat_ok else "（主聊天对话未通过，退出码 1）"))
    return 0 if chat_ok else 1


def _positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"须为正整数，收到 {value!r}")
    return n


def _build_parser() -> argparse.ArgumentParser:
    """CLI 参数解析（P1-4 从 main() 抽出为模块级函数：单测可直接 parse_args
    验证旗标，不必跑起整个入口；行为与原内联构造逐行一致）。"""
    parser = argparse.ArgumentParser(description="memory-agent: 类脑持续学习记忆系统")
    # 全局 --profile：真正的加载已发生在文件顶部（settings import 之前），这里
    # 注册只为让 argparse 接受该旗标并在 --help 里说明可用档（dispatch 不再消费它）。
    _names = _profiles.available_profiles()
    parser.add_argument("--profile", metavar="NAME", default=None,
                        help="配置档：加载 config/<NAME>.env（一份完整独立配置，"
                             "不叠加根 .env）。可用: "
                             + ("、".join(_names) if _names else "无"))
    parser.add_argument("--user", metavar="ID", default=None,
                        help="多用户库：切到 data/users/<ID>/memory.db（默认用户沿用 "
                             "data/memory.db）。--user 须写在子命令之前")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="初始化数据库")
    p_add = sub.add_parser("add", help="写入一条事件")
    p_add.add_argument("content")
    p_add.add_argument("--source", default="user")
    p_add.add_argument("--type", default="observation")
    p_add.add_argument("--context", default="")
    p_add.add_argument("--outcome", default="", choices=["", "success", "failure"])
    p_add.add_argument("--no-llm", action="store_true", help="禁用 LLM 打分")

    p_ret = sub.add_parser("retrieve", help="检索记忆")
    p_ret.add_argument("query")
    p_ret.add_argument("--top-k", type=_positive_int, default=settings.RETRIEVE_TOP_K,
                       help="返回条数（正整数；负数会触发列表反向切片，已禁止）")
    p_ret.add_argument("--deep", action="store_true",
                       help="深搜：用 LLM 展开查询多路召回（慢且消耗一次对话调用；"
                            "只读不写回，LLM 不可用时自动降级普通检索）")
    p_ret.add_argument("--include-disputed", action="store_true", help="另列匹配的待裁决事实")

    sub.add_parser("inspect", help="查看全部记忆")
    sub.add_parser("consolidate", help="睡眠巩固")
    sub.add_parser("forget", help="主动遗忘")

    p_rep = sub.add_parser("repetition", help="间隔重复队列")
    p_rep.add_argument("--review", type=int, help="复习某条语义记忆的 id")
    p_rep.add_argument("--quality", type=int, default=4, choices=range(6),
                       help="回忆质量 0~5（越界会扭曲 SM-2 曲线，已禁止）")

    sub.add_parser("status", help="系统状态")
    sub.add_parser("test", help="LLM 通道连通性诊断（五项检查，主聊天对话失败退出码 1）")

    p_prof = sub.add_parser("profile", help="配置档管理（config/<名>.env，每档一份完整配置）")
    p_prof_sub = p_prof.add_subparsers(dest="profile_cmd", required=True)
    p_prof_sub.add_parser("list", help="列出可用配置档，标出生效项与缺键")
    p_prof_sub.add_parser("check", help="检查各档的完整性（缺通道键即非零退出）")
    p_prof_fill = p_prof_sub.add_parser("fill", help="补全档里缺失的通道键（末尾追加）")
    p_prof_fill.add_argument("name", nargs="?", default="",
                             help="要补全的档名；省略 = 全部档")

    p_user = sub.add_parser("user", help="多用户库管理（每用户独立 SQLite 文件）")
    p_user_sub = p_user.add_subparsers(dest="user_cmd", required=True)
    p_user_sub.add_parser("list", help="列出用户、库路径与初始化状态")
    p_user_create = p_user_sub.add_parser("create", help="创建用户并初始化数据库")
    p_user_create.add_argument("name", help="显示名（如 Alice / 张三）")
    p_user_create.add_argument("--id", dest="user_id", default=None,
                               help="ASCII 用户 ID（默认取 name；中文名必须显式给 --id）")
    p_user_info = p_user_sub.add_parser("info", help="查看某用户与记忆统计")
    p_user_info.add_argument("user_id", nargs="?", default="",
                             help="省略 = 当前 --user（默认 default）")

    p_sess = sub.add_parser("session", help="本地会话缓存管理（sessions.db）")
    p_sess_sub = p_sess.add_subparsers(dest="session_cmd", required=True)
    p_sess_sub.add_parser("list", help="列出会话")
    p_sess_new = p_sess_sub.add_parser("new", help="新建会话")
    p_sess_new.add_argument("title", nargs="?", default="", help="标题（可选）")
    p_sess_show = p_sess_sub.add_parser("show", help="查看会话消息")
    p_sess_show.add_argument("session_id")
    p_sess_rename = p_sess_sub.add_parser("rename", help="重命名会话")
    p_sess_rename.add_argument("session_id")
    p_sess_rename.add_argument("title")
    p_sess_del = p_sess_sub.add_parser("delete", help="删除会话及其消息")
    p_sess_del.add_argument("session_id")


    p_ree = sub.add_parser("reembed", help="嵌入回填（统一向量维度）")
    p_ree.add_argument("--apply", action="store_true", help="执行回填（默认 dry-run）")
    p_ree.add_argument("--batch-size", type=_positive_int, default=50)

    p_alias = sub.add_parser("alias", help="实体别名表管理")
    p_alias_sub = p_alias.add_subparsers(dest="alias_cmd", required=True)
    p_add_alias = p_alias_sub.add_parser("add")
    p_add_alias.add_argument("alias")
    p_add_alias.add_argument("canonical")
    p_alias_sub.add_parser("remove").add_argument("alias")
    p_alias_sub.add_parser("list")

    p_res = sub.add_parser("resolve-entities", help="实体归一迁移")
    p_res.add_argument("--apply", action="store_true", help="执行归一（默认 dry-run）")

    p_fts = sub.add_parser("rebuild-fts", help="FTS 索引重建为中文 2-gram 分词")
    p_fts.add_argument("--apply", action="store_true", help="执行重建（默认 dry-run）")

    p_dedup = sub.add_parser("dedupe-facts", help="语义事实跨键近重复合并（B1 存量治理）")
    p_dedup.add_argument("--apply", action="store_true", help="执行合并（默认 dry-run）")

    p_clean = sub.add_parser("cleanup-garbage",
                             help="存量垃圾清理（P0-3：按显式清单归档/修正，默认 dry-run）")
    p_clean.add_argument("--plan", required=True,
                         help="清理清单：JSON 字符串或 JSON 文件路径（archive_episodic / "
                              "fix_episodic_category / archive_semantic / archive_procedural "
                              "四个动作键可选）")
    p_clean.add_argument("--apply", action="store_true",
                         help="执行清理（默认 dry-run；执行前自动热备份到 data/backups/）")

    p_bak = sub.add_parser("backup",
                           help="数据库热备份（在线 API + 完整性校验 + 清单 + 轮转）")
    p_bak.add_argument("--tag", default="manual", help="备份标签（进文件名，默认 manual）")
    p_bak.add_argument("--keep", type=_positive_int, default=None,
                       help="保留最近几组（默认 settings.BACKUP_KEEP）")
    p_bak.add_argument("--list", dest="list_backups", action="store_true",
                       help="只列出已有备份，不创建")

    p_his = sub.add_parser("history", help="查看事实版本链")
    p_his.add_argument("entity")
    p_his.add_argument("relation", nargs="?", default=None)

    p_conf = sub.add_parser("conflicts", help="冲突裁决")
    p_conf_sub = p_conf.add_subparsers(dest="conflicts_cmd")
    p_res2 = p_conf_sub.add_parser("resolve")
    p_res2.add_argument("conflict_id", type=int)
    p_res2.add_argument("--accept-new", dest="resolution", action="store_const",
                        const="accept-new", default=None)
    p_res2.add_argument("--keep-old", dest="resolution", action="store_const",
                        const="keep-old")
    p_res2.add_argument("--both", dest="resolution", action="store_const",
                        const="both", help="判定误报：双方共存（互补事实同时生效，不取代）")
    p_conf_sub.add_parser("list")

    sub.add_parser("report", help="输出记忆健康报告")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    # 档名拼错要当场报错，不能安静地退回根 .env —— 旧行为下 `--profile clodu` 会
    # 「成功」启动并加载另一套配置，用户以为切换生效了，实际跑的是默认档。
    if args.profile and not _profiles.profile_exists(args.profile):
        names = _profiles.available_profiles()
        print(f"错误：配置档 {args.profile} 不存在（config/{args.profile}.env）")
        print("可用档: " + ("、".join(names) if names else "（无）")
              + "；省略 --profile 即用默认档（根 .env）")
        return 2
    logs.setup()
    log = logs.get("cli")
    log.info("memagent %s cmd=%s profile=%r data_dir=%s", __version__,
             args.cmd, settings.ACTIVE_PROFILE, settings.DATA_DIR)
    if args.cmd == "user":
        # 用户管理自管库连接（可能操作非当前用户的库），不预开当前档的 store
        return cmd_user(args)
    if args.cmd == "session":
        # 会话库独立于 memory.db，自管连接
        return cmd_session(args)
    store = _storage()
    try:
        handler = {
            "init": cmd_init,
            "add": cmd_add, "retrieve": cmd_retrieve,
            "inspect": cmd_inspect, "consolidate": cmd_consolidate,
            "forget": cmd_forget, "repetition": cmd_repetition, "status": cmd_status,
            "test": cmd_test, "profile": cmd_profile,
            "reembed": cmd_reembed, "alias": cmd_alias, "resolve-entities": cmd_resolve_entities,
            "history": cmd_history, "conflicts": cmd_conflicts,
            "report": cmd_report, "rebuild-fts": cmd_rebuild_fts,
            "dedupe-facts": cmd_dedupe_facts,
            "cleanup-garbage": cmd_cleanup_garbage,
            "backup": cmd_backup,
        }[args.cmd]
        return handler(store, args)
    finally:
        # 把本进程里 LLM 客户端记录的 usage 落盘；空队列不会碰库。
        try:
            from memagent import token_usage
            token_usage.flush(store.conn)
        except Exception as exc:  # noqa: BLE001 - 计量失败不能盖住命令本身的错误
            log.warning("token usage flush failed: %s", exc)
        store.close()


if __name__ == "__main__":
    sys.exit(main())
