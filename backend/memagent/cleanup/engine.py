# -*- coding: utf-8 -*-
"""记忆整理引擎：把「脏」存量收敛成可检索、不自相矛盾的干净库。

五个批次（run_all 按此顺序跑，每一步单独幂等）：

    1. normalize_entities  实体归一（同义 / 子串 / 前缀后缀）
    2. atomicize           巨型语义行原子化（一段话拆成可独立检索的事实）
    3. dedupe              三张表的重复行归档（语义 / 情景 / 程序）
    4. resolve_conflicts   pending 冲突自动收口（集合关系 both，单值关系取新版）
    5. classify_trust      信任源回填（委托 memagent.trust，缺失时返回 error 不崩）

设计约束（与 ARCHITECTURE.md 的分层一致）：

- 只用标准库：sqlite3 / re / unicodedata / difflib / collections / datetime。
- 不管理事务：本模块只执行 SQL，绝不 commit / rollback。调用方用
  vcs.transaction("整理…", author="cleanup") 把整批写折叠成一个 commit，
  失败时整体回滚；脚本 scripts/cleanup_memory.py 就是逐批这么用的。
- apply=False 一行都不写：所有写路径都在 if apply 之后。同一份数据上
  dry-run 与 apply 的统计数字必须一致（统计按「将要做的事」算，而不是按
  「已经做过的事」算）。
- 不碰 FTS：本模块只改基表；external-content FTS5 索引不会自动跟随，跑完
  apply 后由调用方统一 rebuild（脚本 --apply 分支已含）。只做 dry-run 则无需重建。
- 所有 SQL 参数化；表名列名只来自本文件常量，不接受外部输入。

为什么整理引擎要独立成包：maintenance.py 里的 cleanup-garbage 是
「人工给清单、执行器照单动作」，需要人先判断哪些是垃圾；本引擎是「给定规则、
批量收敛」，五个步骤可以一次性跑完并整体回滚，适合作为一次性迁移 / 定期维护。
两者的共同底线是：可审计（进 VCS commit）、可重放（幂等）、dry-run 零写入。
"""
from __future__ import annotations

import difflib
import re
import sqlite3
import unicodedata
from collections import Counter
from datetime import datetime, timezone

# 集合关系：同一 (entity, relation) 上允许多值共存（互补偏好被粗粒度键误配）。
# 与 consolidation.resolve_conflict 的 both 裁决语义一致：判定为误报，
# 两条各自 active，不建立 supersede 链接。
SET_RELATIONS = frozenset({
    "prefers", "associated_with", "喜欢", "关注", "习惯", "回应方式",
})

# 原子化：短于此长度的段视为碎片丢弃（"好的。" / "是。" 这类不构成独立事实）。
MIN_SEGMENT_LEN = 8

# 情景近重复阈值：normalize 之后 difflib 相似度 >= 0.92 视为同一条。
NEAR_DUP_RATIO = 0.92

_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_SPLIT_RE = re.compile(r"[。；;\n]")
_WS_RE = re.compile(r"\s+")

_SEMANTIC_CHILD_COLUMNS = (
    "valid_to", "raw_entity", "raw_value", "evidence_count",
    "validity_context", "trust", "dirty",
)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    """UTC ISO 时间（与项目内 core.clock.now_iso 同格式，避免跨模块依赖）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fetch(conn, sql: str, args=()) -> list[dict]:
    """把查询结果变成 dict 列表。

    不依赖 conn.row_factory：生产连接是 sqlite3.Row，测试里可能是默认 tuple，
    两种都能按列名取值。所有读路径统一走这里。
    """
    cur = conn.execute(sql, args)
    names = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(names, row)) for row in cur.fetchall()]


def _columns(conn, table: str) -> set[str]:
    """表的现有列集合。用于对「最小表结构」的测试库保持宽容（如缺 trust 列）。"""
    return {r[1] for r in conn.execute("PRAGMA table_info(%s)" % table)}


def _norm_value(text: str) -> str:
    """值归一：NFKC（全半角）+ 小写 + 去标点 + 去空白。

    比 encoding.entity_resolver.normalize_value 更狠一点：去重场景下
    "简洁，直接" 与 "简洁直接" 必须是同一个值，否则每轮整理都清不掉。
    """
    s = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(ch for ch in s
                   if not ch.isspace() and unicodedata.category(ch)[0] != "P")


# 通用词缀：同层可合并的（项目号前缀、项目后缀）与跨层不可合并的（产品前缀）。
# 2026-11-24 收紧口径：只允许剥掉这三类词缀后「完全相同」的实体合并；子串包含
# 一律不合并（git / git推送网络、ssh / ssh key、抓取工具 / 网页抓取工具 都是不同实体）。
_PROJECT_PREFIXES = ("005-",)
_LEVEL_PREFIXES = ("dsh-",)       # 产品/层级前缀：剥掉后同键只说明「层级不同」，不合并
_GENERIC_SUFFIXES = ("项目",)

# 子串包含被拒绝时，把「通用修饰词」与「完全不同的词」分开标注，方便人工复核。
_QUALIFIER_EXTRAS = frozenset({
    "测试", "运维", "交付", "网页", "本机", "桌面", "线上", "本地", "远程",
    "旧版", "新版", "说明", "记录", "环境", "系统", "配置", "版本", "数据",
    "脚本", "文档", "key", "p0", "四个", "四个p0",
})


def _base_text(name: str) -> str:
    """NFKC（全半角归一）+ 去全部空白 + 小写。"""
    s = unicodedata.normalize("NFKC", name or "")
    return _WS_RE.sub("", s).lower()


def _strip_affixes(s: str, prefixes, suffixes) -> str:
    """反复剥通用词缀（前缀 / 后缀各剥一次为一轮，直到剥不动）。"""
    changed = True
    while changed and s:
        changed = False
        for suf in suffixes:
            if s.endswith(suf) and len(s) > len(suf):
                s = s[:-len(suf)]
                changed = True
                break
        for pre in prefixes:
            if s.startswith(pre) and len(s) > len(pre):
                s = s[len(pre):]
                changed = True
                break
    return s


def normalize_entity_key(name: str) -> str:
    """同层归一化键：NFKC + 小写 + 去空白 + 去 "项目" 后缀 + 去 "005-" 前缀。

    例：" 005-AI  Tree 项目 " -> "aitree"；"AI tree" -> "aitree"。
    归一化后为空（纯标点/空白）的实体不参与合并——否则会把一堆垃圾串并到一起。
    注意：这里**不剥 dsh-**；跨层级比较见 _comparison_key / _level_marker。
    """
    return _strip_affixes(_base_text(name), _PROJECT_PREFIXES, _GENERIC_SUFFIXES)


def _comparison_key(name: str) -> str:
    """比较键：在同层键基础上再剥产品层级前缀（dsh-），只用于发现候选组。

    发现候选后还要按 _level_marker 分层：跨层（有 dsh- 与没有 dsh-）不合并，
    只把层级不同的成员记入 rejected（reason='different-level'）。
    """
    return _strip_affixes(_base_text(name),
                          _PROJECT_PREFIXES + _LEVEL_PREFIXES,
                          _GENERIC_SUFFIXES)


def _level_marker(name: str) -> int:
    """0 = 普通项目实体；1 = 带产品层级前缀（dsh-）的实体。"""
    base = _base_text(name)
    return 1 if any(base.startswith(pre) for pre in _LEVEL_PREFIXES) else 0


def _affix_extra(short_key: str, long_key: str) -> str:
    """long_key 去掉 short_key 之后剩下的部分（给 rejected 归因用）。"""
    return long_key.replace(short_key, "", 1)


class _DSU:
    """并查集：把「两两可合并」的关系闭包成连通分量。"""

    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ---------------------------------------------------------------------------
# 1) 实体归一
# ---------------------------------------------------------------------------
def normalize_entities(conn, apply: bool = False) -> dict:
    """把同义实体收敛到一个 canonical，并登记进 entity_alias。

    2026-11-24 收紧口径（线上真实库 review 后确认，宁可漏合不可错合）：
    - 只合并「比较键完全相同」的实体。比较键 = NFKC + 小写 + 去空白，再反复
      剥通用词缀：项目号前缀 005-、项目后缀 项目、产品层级前缀 dsh-；
    - **不再做子串包含合并**：git / git推送网络、ssh / ssh key、抓取工具 /
      网页抓取工具这类只共享前缀/后缀的实体一律不合并；
    - 剥掉 dsh- 后若只差这一层前缀，视为不同层级（different-level）不合并；
      同层成员之间才合并；
    - 组内任一实体已有 manual entity_alias（source 非 cleanup-v1）且指向别的
      canonical：整组跳过，rejected 标 manual-alias；
    - canonical 只按 status in ('active','pending') 的行数投票（archived /
      superseded 不参与），再比更短、字典序小；
    - 日期长句实体（以 2026-11-24 这类日期开头）维持不动，列 detail.needs_review。

    detail.rejected 是本轮「被拒绝合并」的实体清单，reason 取值：
      qualifier      —— 只差一个通用修饰词（测试/运维/交付/网页/本机/key…）；
      different-level—— 只差产品层级前缀（dsh-），不是同一层实体；
      not-equal      —— 子串包含但多出来的词是实义内容（如 统一契约 / 推送网络）；
      manual-alias   —— 人工别名指向别的 canonical，整组跳过。
    """
    rows = _fetch(conn, "SELECT entity, relation, status FROM semantic")
    counts: dict[str, int] = {}       # 全量行数：决定要改写多少行
    live: dict[str, int] = {}         # active/pending 行数：canonical 投票
    relations: dict[str, set] = {}
    for r in rows:
        entity = r["entity"]
        if not entity:
            continue
        counts[entity] = counts.get(entity, 0) + 1
        if (r["status"] or "") in ("active", "pending"):
            live[entity] = live.get(entity, 0) + 1
        relations.setdefault(entity, set()).add(r["relation"] or "")

    needs_review = sorted(e for e in counts if _DATE_PREFIX_RE.match(e.strip()))
    review_set = set(needs_review)
    normal = [e for e in counts if e not in review_set]
    cmp_keys = {e: _comparison_key(e) for e in normal}

    # 已有别名先读出来：manual 的用于「整组跳过」，任何来源的都用于去重计数
    existing_aliases: set[str] = set()
    manual_alias: dict[str, str] = {}
    try:
        for r in _fetch(conn, "SELECT alias, canonical, source FROM entity_alias"):
            existing_aliases.add(r["alias"])
            if (r["source"] or "") != "cleanup-v1":
                manual_alias[r["alias"]] = r["canonical"]
    except sqlite3.DatabaseError:
        pass                              # 没有别名表也不影响实体改写

    rejected: dict[str, dict] = {}

    def _reject(entity: str, candidate, reason: str, **extra) -> None:
        if entity in rejected or not entity:
            return
        entry = {"entity": entity, "candidate": candidate, "reason": reason}
        entry.update(extra)
        rejected[entity] = entry

    # ---- 1) 比较键完全相同 -> 候选组（只剥词缀，不做子串包含）----
    clusters: dict[str, list] = {}
    for e in normal:
        if cmp_keys[e]:
            clusters.setdefault(cmp_keys[e], []).append(e)

    alias_map: dict[str, str] = {}
    groups: list[dict] = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        plain = [e for e in members if _level_marker(e) == 0]
        leveled = [e for e in members if _level_marker(e) != 0]
        if len(plain) >= len(leveled):
            merge_members, reject_members = plain, leveled
        else:
            merge_members, reject_members = leveled, plain
        if len(merge_members) < 2:
            for e in reject_members:
                _reject(e, None, "different-level")
            continue

        merge_members.sort(key=lambda e: (-live.get(e, 0), len(e), e))
        canonical = merge_members[0]

        # 人工别名冲突：整组跳过（人工决定优先于自动归一）
        conflict = [e for e in merge_members
                    if e in manual_alias and manual_alias[e] != canonical]
        if conflict:
            for e in merge_members:
                _reject(e, canonical, "manual-alias",
                        manual_canonical=manual_alias.get(e, ""))
            for e in reject_members:
                _reject(e, canonical, "different-level")
            continue

        for e in reject_members:
            _reject(e, canonical, "different-level")
        group_rows = sum(counts[e] for e in merge_members)
        for e in merge_members:
            if e != canonical:
                alias_map[e] = canonical
        groups.append({
            "canonical": canonical,
            "members": merge_members,
            "rows": group_rows,
            "reason": "exact-key",
        })

    # ---- 2) 子串包含：一律不合并，只登记 rejected 及原因 ----
    by_relation: dict[str, list] = {}
    for e in normal:
        if e in alias_map:
            continue
        for rel in relations[e]:
            by_relation.setdefault(rel, []).append(e)
    for members in by_relation.values():
        ordered = sorted(set(members),
                         key=lambda e: (len(normalize_entity_key(e)), e))
        for i, a in enumerate(ordered):
            ka = normalize_entity_key(a)
            if not ka:
                continue
            for b in ordered[i + 1:]:
                kb = normalize_entity_key(b)
                if len(kb) - len(ka) > 4:
                    break                    # 已按长度排序，后面只会更长
                if kb == ka or ka not in kb:
                    continue
                if b in alias_map or b in rejected:
                    continue
                if _level_marker(a) != _level_marker(b):
                    _reject(b, a, "different-level")
                    continue
                extra = _affix_extra(ka, kb)
                _reject(b, a, "qualifier" if extra in _QUALIFIER_EXTRAS else "not-equal")

    groups.sort(key=lambda g: (-g["rows"], g["canonical"]))
    rejected_list = sorted(rejected.values(), key=lambda x: (x["reason"], x["entity"]))

    rows_changed = sum(counts[e] for e in alias_map)
    new_aliases = {a: c for a, c in alias_map.items() if a not in existing_aliases}
    aliases = len(new_aliases)

    if apply:
        inserted = 0
        stamp = _now_iso()
        for alias, canonical in new_aliases.items():
            cur = conn.execute(
                "INSERT OR IGNORE INTO entity_alias(alias, canonical, created_at, source)"
                " VALUES(?,?,?,'cleanup-v1')", (alias, canonical, stamp))
            inserted += max(cur.rowcount or 0, 0)
        aliases = inserted
        changed = 0
        for alias, canonical in alias_map.items():
            cur = conn.execute("UPDATE semantic SET entity=? WHERE entity=?",
                               (canonical, alias))
            changed += max(cur.rowcount or 0, 0)
        rows_changed = changed

    return {
        "aliases": aliases,
        "rows_changed": rows_changed,
        "groups": groups,
        "detail": {"needs_review": needs_review, "rejected": rejected_list},
    }


# ---------------------------------------------------------------------------
# 2) 巨型行原子化
# ---------------------------------------------------------------------------
def atomicize(conn, min_len: int = 200, apply: bool = False) -> dict:
    """把超长语义行按句切开，一段一个子事实（子行可独立检索/命中）。

    只拆 status='active' 且长度 >= min_len 的行。为什么不拆 pending /
    archived：pending 是试用期事实，拆成子行并置 active 等于绕过转正通道；
    archived/superseded 已经死了，拆出来又把它们复活。这是「不扩权」的安全边界。

    子行：confidence=min(父, 0.7)（拆出来的段只保留部分语境，信心必须封顶），
    evidence_count / validity_context / trust / dirty 继承（同一份证据、同一环境
    前提、同一信任来源），raw_value 留空（段的原文就是它自己，不再是压缩前原文），
    父行 status='archived'、superseded_by 指向第一个子行（版本链可回溯）。
    保留 >= 8 字的段；切完不足 2 段则不拆（不制造碎片行）。
    """
    have = _columns(conn, "semantic")
    rows = _fetch(
        conn,
        "SELECT * FROM semantic WHERE status='active' AND LENGTH(value) >= ?"
        " ORDER BY id", (int(min_len),))

    rows_split = 0
    children = 0
    for row in rows:
        segments = [seg.strip() for seg in _SPLIT_RE.split(row["value"] or "")]
        segments = [seg for seg in segments if len(seg) >= MIN_SEGMENT_LEN]
        if len(segments) < 2:
            continue
        rows_split += 1
        children += len(segments)
        if not apply:
            continue

        child_ids: list[int] = []
        for seg in segments:
            data = {
                "entity": row["entity"],
                "relation": row["relation"],
                "value": seg,
                "confidence": min(float(row.get("confidence") or 0.0), 0.7),
                "valid_from": row.get("valid_from") or _now_iso(),
                "status": "active",
            }
            for col in _SEMANTIC_CHILD_COLUMNS:
                if col not in have:
                    continue
                if col == "raw_value":
                    data[col] = ""                       # 契约：子行 raw_value 留空
                elif col == "evidence_count":
                    data[col] = int(row.get(col) or 1)
                elif col == "dirty":
                    data[col] = int(row.get(col) or 0)
                elif col == "trust":
                    data[col] = row.get(col) or "llm_inferred"
                elif col == "validity_context":
                    data[col] = row.get(col) or ""
                else:                                    # valid_to / raw_entity
                    data[col] = row.get(col) or ""
            cols = [c for c in data if c in have]
            cur = conn.execute(
                "INSERT INTO semantic(%s) VALUES(%s)"
                % (",".join(cols), ",".join("?" * len(cols))),
                tuple(data[c] for c in cols))
            child_ids.append(cur.lastrowid)

        if "superseded_by" in have:
            conn.execute(
                "UPDATE semantic SET status='archived', superseded_by=? WHERE id=?",
                (child_ids[0], row["id"]))
        else:
            conn.execute("UPDATE semantic SET status='archived' WHERE id=?",
                         (row["id"],))

    return {"rows_split": rows_split, "children": children}


# ---------------------------------------------------------------------------
# 3) 去重
# ---------------------------------------------------------------------------
def _dedupe_semantic(conn, apply: bool) -> int:
    """同 (entity, relation) 下归一化值相同的行只留一条。

    keeper：confidence 最高，同分 id 最大（最新一次观测最可信）。
    archived 行不参与（不能把已死的行选成 keeper）；pending 参与，因为试用期
    事实与 active 事实同键同值时也是真重复，归档它不影响转正通道。
    """
    rows = _fetch(
        conn,
        "SELECT id, entity, relation, value, confidence FROM semantic"
        " WHERE status IN ('active','pending') ORDER BY id")
    groups: dict[tuple, list] = {}
    for r in rows:
        norm = _norm_value(r["value"])
        if not norm:
            continue                      # 纯标点值不参与，避免把垃圾串并成一组
        groups.setdefault((r["entity"], r["relation"], norm), []).append(r)

    dups = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda r: (float(r["confidence"] or 0.0), r["id"]),
                     reverse=True)
        for r in members[1:]:
            dups += 1
            if apply:
                conn.execute("UPDATE semantic SET status='archived' WHERE id=?",
                             (r["id"],))
    return dups


def _dedupe_episodic(conn, apply: bool) -> int:
    """情景记忆去重：同 source 下归一化摘要相同，或 difflib 相似度 >= 0.92。

    实现要点：
    - 先按 (source, 归一化摘要) 精确分组（绝大多数重复在这里就抓到了）；
    - 再做近重复：按长度升序扫描 + 长度比 < 0.8 提前 break（ratio 0.92 要求
      两端长度差有上界，长度离得远的对不必算），先用 Counter 交集算一个
      上界过滤，只有可能达标的对才真正跑 SequenceMatcher；
    - source 不同的行绝不合并：同一句话来自 user 与 tool 是两条独立证据。
    保留 id 最大的一条（最近一次观测），其余 status='archived'。
    """
    rows = _fetch(
        conn,
        "SELECT id, summary, source FROM episodic"
        " WHERE status IN ('active','pending') ORDER BY id")
    norm = {r["id"]: _norm_value(r["summary"]) for r in rows}
    source = {r["id"]: (r["source"] or "") for r in rows}
    dsu = _DSU()
    for r in rows:
        dsu.find(r["id"])

    # 精确重复
    exact: dict[tuple, list] = {}
    for rid, n in norm.items():
        if n:
            exact.setdefault((source[rid], n), []).append(rid)
    for members in exact.values():
        for rid in members[1:]:
            dsu.union(members[0], rid)

    # 近重复
    by_source: dict[str, list] = {}
    for rid, n in norm.items():
        if n:
            by_source.setdefault(source[rid], []).append(rid)
    for ids in by_source.values():
        ids.sort(key=lambda rid: (len(norm[rid]), rid))
        lengths = {rid: len(norm[rid]) for rid in ids}
        counters = {rid: Counter(norm[rid]) for rid in ids}
        total = len(ids)
        for i in range(total):
            a = ids[i]
            na, ca, la = norm[a], counters[a], lengths[a]
            for j in range(i + 1, total):
                b = ids[j]
                lb = lengths[b]
                if la * 5 < lb * 4:
                    break                 # 长度差过大，ratio 不可能 >= 0.92
                if dsu.find(a) == dsu.find(b):
                    continue
                cb = counters[b]
                upper = sum((ca & cb).values())
                if 2.0 * upper / (la + lb) < NEAR_DUP_RATIO:
                    continue              # 字符多重集上界都不够，不必算 ratio
                if difflib.SequenceMatcher(
                        None, na, norm[b], autojunk=False).ratio() >= NEAR_DUP_RATIO:
                    dsu.union(a, b)

    components: dict = {}
    for rid, n in norm.items():
        if n:
            components.setdefault(dsu.find(rid), []).append(rid)

    dups = 0
    for members in components.values():
        if len(members) < 2:
            continue
        keeper = max(members)
        for rid in members:
            if rid == keeper:
                continue
            dups += 1
            if apply:
                conn.execute("UPDATE episodic SET status='archived' WHERE id=?",
                             (rid,))
    return dups


def _dedupe_procedural(conn, apply: bool) -> int:
    """程序记忆去重：name+trigger 相同只留 success_rate 最高的一条。"""
    rows = _fetch(
        conn, "SELECT id, name, trigger, success_rate, status FROM procedural")
    groups: dict[tuple, list] = {}
    for r in rows:
        if (r["status"] or "") == "archived":
            continue
        groups.setdefault((r["name"] or "", r["trigger"] or ""), []).append(r)

    dups = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        members.sort(key=lambda r: (float(r["success_rate"] or 0.0), r["id"]),
                     reverse=True)
        for r in members[1:]:
            dups += 1
            if apply:
                conn.execute("UPDATE procedural SET status='archived' WHERE id=?",
                             (r["id"],))
    return dups


def dedupe(conn, apply: bool = False) -> dict:
    """三张表去重。返回各表归档行数与合计 merged（幂等：重复跑不会重复计数）。"""
    semantic_dups = _dedupe_semantic(conn, apply)
    episodic_dups = _dedupe_episodic(conn, apply)
    procedural_dups = _dedupe_procedural(conn, apply)
    return {
        "semantic_dups": semantic_dups,
        "episodic_dups": episodic_dups,
        "procedural_dups": procedural_dups,
        "merged": semantic_dups + episodic_dups + procedural_dups,
    }


# ---------------------------------------------------------------------------
# 4) 冲突收口
# ---------------------------------------------------------------------------
def _pick_keeper(old: dict, new: dict) -> dict:
    """单值关系二选一：valid_from 更新者胜；同时（或缺失）比 id。"""
    v_old = str(old.get("valid_from") or "")
    v_new = str(new.get("valid_from") or "")
    if v_new > v_old:
        return new
    if v_old > v_new:
        return old
    return new if int(new["id"]) > int(old["id"]) else old


def resolve_conflicts(conn, apply: bool = False) -> dict:
    """把待裁冲突（memory_conflict.status='pending'）按规则自动收口到 0。

    两个分支：
    - 集合关系（SET_RELATIONS）：判定为粗粒度键误报，双方共存（resolution='both'）。
      **只维持现状、绝不复活**：当前 status='active' 的一侧保持 active（不写
      status），已非 active 的一侧保持原状（不写 status、不清 superseded_by）。
      这条边界来自线上真实数据：44 条 pending 全是 associated_with/prefers，
      新行 0 条 active、旧行 40/44 active；旧实现无条件两侧置 active 会把 4 条
      已被取代/归档的旧结论复活。
    - 单值关系：valid_from 更新（或 id 更大）的一行是 keeper。keeper 本来就
      active 时留 active（不写 status），loser 置 superseded + superseded_by；
      keeper 已非 active 时两行都保持原状（不复活），只在 detail.needs_review
      里登记，交人工判断。
    - 任一侧语义行已不存在：resolution='stale'（冲突记录的是已消失的行，
      不是数据矛盾）。

    判据用 relation 而不是 conflict_type——conflict_type 目前只有
    value_conflict 一类，真正决定「能不能共存」的是关系语义。

    返回 by_resolution 里额外给集合关系的两个细分计数（口径是「冲突条数」）：
    - both_kept_active：至少有一侧原本就 active 并被维持（0 表示两侧都休眠）；
    - both_left_dormant：至少有一侧非 active 且保持原状（0 表示两侧都活跃）。
    两者都为 1 时说明一活一休眠；都为 0 只在空数据/异常时出现。
    """
    pending = _fetch(
        conn,
        "SELECT * FROM memory_conflict WHERE status='pending' ORDER BY conflict_id")
    by_resolution: dict[str, int] = {"both_kept_active": 0, "both_left_dormant": 0}
    applied = 0
    needs_review: list[dict] = []
    stamp = _now_iso()

    def _bump(name: str) -> None:
        by_resolution[name] = by_resolution.get(name, 0) + 1

    def _resolve_row(conflict_id: int, resolution: str) -> None:
        conn.execute(
            "UPDATE memory_conflict SET status='resolved', resolved_at=?,"
            " resolution=? WHERE conflict_id=?",
            (stamp, resolution, conflict_id))

    for conflict in pending:
        old = _fetch(conn, "SELECT * FROM semantic WHERE id=?",
                     (conflict["old_id"],))
        new = _fetch(conn, "SELECT * FROM semantic WHERE id=?",
                     (conflict["new_id"],))
        old_row = old[0] if old else None
        new_row = new[0] if new else None

        if old_row is None or new_row is None or conflict["old_id"] == conflict["new_id"]:
            resolution = "stale"
            _bump(resolution)
            if apply:
                _resolve_row(conflict["conflict_id"], resolution)
            applied += 1
            continue

        relation = str(new_row.get("relation") or old_row.get("relation") or "")
        if relation.strip().lower() in SET_RELATIONS:
            _bump("both")
            old_active = str(old_row.get("status") or "") == "active"
            new_active = str(new_row.get("status") or "") == "active"
            if old_active or new_active:
                by_resolution["both_kept_active"] += 1
            if not (old_active and new_active):
                by_resolution["both_left_dormant"] += 1
            # 关键：不写 semantic。active 的维持 active，休眠的保持原状。
            if apply:
                _resolve_row(conflict["conflict_id"], "both")
            applied += 1
            continue

        keeper = _pick_keeper(old_row, new_row)
        loser = new_row if keeper is old_row else old_row
        resolution = "accept-new" if int(keeper["id"]) == int(new_row["id"]) else "keep-old"
        _bump(resolution)

        keeper_status = str(keeper.get("status") or "")
        if keeper_status != "active":
            # 第二处复活口子：keeper 已非 active 时不许强行置回 active。
            # 两行都保持原状，冲突只登记裁决结果 + 交人工复核。
            needs_review.append({
                "conflict_id": conflict["conflict_id"],
                "resolution": resolution,
                "keeper_id": int(keeper["id"]),
                "keeper_status": keeper_status,
                "reason": "keeper 已非 active，保持原状避免复活，需人工确认",
            })
            if apply:
                _resolve_row(conflict["conflict_id"], resolution)
            applied += 1
            continue

        if apply:
            # keeper 本来就是 active：不写 status（避免无意义更新）。
            updates: dict = {}
            loser_status = str(loser.get("status") or "")
            if loser_status in ("active", "pending"):
                updates["status"] = "superseded"
            if int(loser.get("superseded_by") or 0) != int(keeper["id"]):
                updates["superseded_by"] = int(keeper["id"])
            if updates:
                sets = ", ".join("%s=?" % col for col in updates)
                conn.execute("UPDATE semantic SET %s WHERE id=?" % sets,
                             tuple(updates.values()) + (loser["id"],))
            _resolve_row(conflict["conflict_id"], resolution)
        applied += 1

    return {
        "pending_before": len(pending),
        "resolved": applied,
        "by_resolution": by_resolution,
        "detail": {"needs_review": needs_review},
    }


# ---------------------------------------------------------------------------
# 5) 信任源回填（委托 memagent.trust）
# ---------------------------------------------------------------------------
def _trust_counts(conn, table: str) -> dict:
    """按 trust 级别统计当前分布；没有 trust 列的最小表返回 {}。"""
    try:
        rows = _fetch(conn, "SELECT trust, COUNT(*) AS n FROM %s GROUP BY trust"
                      % table)
    except sqlite3.DatabaseError:
        return {}
    return {str(r["trust"]): int(r["n"]) for r in rows}


def classify_trust(conn, apply: bool = False) -> dict:
    """回填 semantic / episodic 的 trust 级别。

    真正的映射规则属于 memagent.trust（信任源污点模块），本函数只负责委托：
    backfill(conn, apply=...) 自带 dry-run 语义。trust 包尚未落地或
    backfill 抛错时返回 {"semantic": {}, "episodic": {}, "error": ...}，
    绝不拖垮整理主流程——信任分级是增强项，不是整理的前置条件。
    """
    try:
        from memagent.trust.trust import backfill          # 首选：包内模块
    except Exception:
        try:
            from memagent.trust import backfill            # 兼容包级导出
        except Exception as exc:                           # noqa: BLE001
            return {"semantic": {}, "episodic": {},
                    "error": "trust 包不可用：%s" % exc}

    try:
        result = backfill(conn, apply=bool(apply))
    except Exception as exc:                               # noqa: BLE001
        return {"semantic": {}, "episodic": {},
                "error": "trust.backfill 失败：%s" % exc}

    out: dict = {}
    for table in ("semantic", "episodic"):
        part = result.get(table) if isinstance(result, dict) else None
        out[table] = part if isinstance(part, dict) else _trust_counts(conn, table)
    out["backfill"] = result
    out["applied"] = bool(apply)
    return out


# ---------------------------------------------------------------------------
# 6) 一把梭
# ---------------------------------------------------------------------------
def run_all(conn, apply: bool = False) -> dict:
    """按 1→5 顺序跑完整整理，返回各步统计（apply 透传给每一步）。

    顺序不可换：先归一实体（后面按 entity 分组的判据才一致）→ 再拆巨型行
    （拆出来的子行参与去重）→ 去重 → 冲突收口（在干净数据上裁决）→ 信任回填
    （覆盖前面所有写过的行，包括新子行）。

    异常不吞：整理是一批原子操作，任何一步意外失败都应让调用方的事务回滚，
    而不是留下半成品 + 一份好看的报告。
    """
    return {
        "apply": bool(apply),
        "normalize_entities": normalize_entities(conn, apply=apply),
        "atomicize": atomicize(conn, apply=apply),
        "dedupe": dedupe(conn, apply=apply),
        "resolve_conflicts": resolve_conflicts(conn, apply=apply),
        "classify_trust": classify_trust(conn, apply=apply),
    }
