"""冲突消解：写入时即判定，同实体同关系不同取值按来源分级处理。

策略（错不如旧——自动覆盖只发生在高可信来源）：
- explicit（用户显式指令/偏好声明）          -> 新版生效，旧版 superseded（保留可查）
- model 且 confidence >= 阈值(默认 0.8)      -> 同上
- model 低置信 / consolidation（巩固期蒸馏） -> 新版置 pending 不参与检索，记 memory_conflict 待裁决
- 无冲突或同值重复                           -> 正常写入/累计证据

返回 outcome dict 供 CLI 与测试断言。
"""
from __future__ import annotations

import json
import unicodedata
from contextlib import nullcontext

from memagent import settings
from memagent.core.domain import SET_RELATIONS, SemanticFact
from memagent.core.vectors import cosine
from memagent.encoding.entity_resolver import normalize_relation
from memagent.storage import SqliteStore


def _norm_text(value: str) -> str:
    """去空白/全半角/大小写（与 entity_resolver._normalize_text 同口径的本地副本）。

    只用于「是否同一个值/实体」的保守判定，不做语义映射。
    """
    if not value:
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).split()).strip().lower()


def _norm_vc(vc: str) -> str:
    """条件上下文的规范键：能解析成 JSON 就按 sort_keys 重排（字段顺序不同视为相同），
    解析失败按原串归一去空白——坏数据不静默当成「无条件的空串」。
    """
    if not vc:
        return ""
    try:
        obj = json.loads(vc)
    except (TypeError, ValueError):
        return _norm_text(vc)
    try:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return _norm_text(vc)


def _is_multi_value_relation(relation: str) -> bool:
    """关系是否允许多值共存（见 core.domain.SET_RELATIONS）。

    先按写入侧同一套归一（偏好/喜欢 -> prefers 等）再看集合：dedupe 发生在
    resolve_fact 归一之前，LLM 抽出的中文关系名也必须命中。
    """
    try:
        return normalize_relation(relation or "") in SET_RELATIONS
    except Exception:  # noqa: BLE001 - 归一失败按单值处理（保守：宁窄勿宽）
        return False


def dedupe_same_key(facts: list[SemanticFact]) -> tuple[list[SemanticFact], list[SemanticFact]]:
    """同一事件/同一簇抽出的多条同键事实做保守去重，返回 (保留, 跳过)。

    旧行为是「同 (entity, relation) 只留置信度最高的一条」，用于防止一次输入内部的
    自我取代链（A 取代旧版后，同事件的 B 又立刻取代 A）。但它把**多值**信息误删了：
    「我喜欢猫和狗」同事件抽出 (user, prefers, 猫) 与 (user, prefers, 狗) 只剩一条，
    狗从未入库；带不同 validity_context 的条件分支也被压成一条，条件上下文被
    「粗暴覆盖」成胜者的那一个。

    新规则（按关系单值/多值分级 + 条件分组）：
    - 归一后 (value, validity_context) 完全相同的才是重复，只留置信度最高的一条；
    - 多值关系（SET_RELATIONS）：不同取值/不同条件全部保留——它们本就可以共存，
      丢弃即数据丢失；同一事件的多条互补事实在情景原文之外也有语义行可检索；
    - 单值关系：不同条件各自成组、**组间不互相取代**（条件限定的事实是上下文
      分支，不是同一个格子里的两个互斥值）；同一条件组内不同取值只留最高置信。
    这样旧行为守护的「自我取代链」在单值无条件场景照旧被挡住，多值与条件场景不丢。
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for idx, f in enumerate(facts):
        groups.setdefault((f.entity, f.relation), []).append(idx)

    keep = [True] * len(facts)

    def _drop_dupes(indexes: list[int]) -> list[int]:
        """同一 (value, vc) 重复只留最高置信（并列取最先出现，保持旧行为稳定）。"""
        by_variant: dict[tuple[str, str], list[int]] = {}
        for i in indexes:
            variant = (_norm_text(facts[i].value), _norm_vc(facts[i].validity_context))
            by_variant.setdefault(variant, []).append(i)
        winners: list[int] = []
        for same in by_variant.values():
            winner = max(same, key=lambda i: facts[i].confidence)
            for i in same:
                if i != winner:
                    keep[i] = False
            winners.append(winner)
        return winners

    for (_entity, relation), indexes in groups.items():
        if len(indexes) <= 1:
            continue
        winners = _drop_dupes(indexes)
        if _is_multi_value_relation(relation):
            continue  # 多值关系：不同取值/条件天然共存，全部保留
        # 单值关系：按条件上下文分组，组间不互相取代
        by_context: dict[str, list[int]] = {}
        for i in winners:
            by_context.setdefault(_norm_vc(facts[i].validity_context), []).append(i)
        for same_context in by_context.values():
            best = max(same_context, key=lambda i: facts[i].confidence)
            for i in same_context:
                if i != best:
                    keep[i] = False

    kept = [f for i, f in enumerate(facts) if keep[i]]
    skipped = [f for i, f in enumerate(facts) if not keep[i]]
    return kept, skipped


def _atomic(store: SqliteStore):
    """事实写入的原子边界：优先用 store.transaction()，测试桩等无事务能力时退化。

    真实 store（SqliteStore）在事务内会延迟所有仓储的 commit（见
    storage.sqlite_repo._TransactionalConnection），因此 _store_fact 里的
    「新建行 → 旧版失效 → superseded_by 链接 → 冲突行 → 审计 → FTS 同步」要么
    全部生效、要么全部不生效——不会留下两个 active 的中间态。
    """
    txn = getattr(store, "transaction", None)
    if callable(txn):
        return txn()
    return nullcontext()


def store_fact_with_conflict_check(store: SqliteStore, fact: SemanticFact,
                                   source: str = "model") -> dict:
    """写入一条语义事实并处理冲突。source: explicit | model | consolidation。

    整条写入（含 cue overload 降权）在一个事务里完成：写入新版、旧版失效/取代、
    冲突登记、审计、FTS 同步必须同生共死（task-7 原子性要求）。
    """
    with _atomic(store):
        result = _store_fact(store, fact, source)
        if settings.CUE_OVERLOAD_ENABLED:
            store.semantic.apply_cue_overload(fact.entity)
    return result


def _same_entity(store: SqliteStore, incoming: str, keeper: str) -> bool:
    """两条事实是否属于同一实体：字符串相同，或 entity_alias 显式登记过同义。

    实体边界是事实的语义边界——「项目 A 用 MySQL」与「项目 B 用 MySQL」向量再像
    也是两条互不替代的事实。跨实体合并只有在**用户显式登记过别名**时才允许
    （alias -> canonical 任一方向，或两个别名指向同一 canonical）。
    """
    a, b = _norm_text(incoming), _norm_text(keeper)
    if a == b:
        return True
    try:
        aliases = store.aliases.as_map()
    except AttributeError:  # 非标准 store（测试桩）无别名表：按无别名处理
        return False
    norm = {_norm_text(k): _norm_text(v) for k, v in (aliases or {}).items()}
    ca, cb = norm.get(a), norm.get(b)
    if ca is not None and ca == b:
        return True
    if cb is not None and cb == a:
        return True
    if ca is not None and cb is not None and ca == cb:
        return True
    return False


def _context_blocks_absorb(incoming_vc: str, keeper_vc: str) -> bool:
    """条件上下文是否禁止吸收（防止把条件观测并进无条件/不同条件的 keeper）。

    语义：keeper 行代表一条「在什么前提下成立」的事实，吸收只是给它加证据——
    证据的适用条件必须不宽于 keeper 声明的条件，否则 keeper 的条件就不再成立：
    - 来值无条件、keeper 有条件：允许（无条件观测不缩小 keeper 的适用面，keeper
      的条件原样保留，不覆盖）；
    - 来值有条件、keeper 无条件：禁止（把「只在 X 下观测到」并进「无条件成立」
      等于偷偷加上伪证据，还会把条件上下文抹掉）；
    - 两边都有条件且不同：禁止（各自成立的条件分支是不同事实，合并会覆盖条件）。
    两边条件相同则允许。
    """
    incoming = _norm_vc(incoming_vc)
    keeper = _norm_vc(keeper_vc)
    if not incoming:
        return False
    return incoming != keeper


def _find_absorb_keeper(store: SqliteStore, fact: SemanticFact) -> SemanticFact | None:
    """B1 跨键查重：取与来值嵌入余弦最高且 ≥ DEDUP_ABSORB_SIM 的 active 既有事实。

    只吸收进 active——pending 是证据未足的试用期事实（或冲突待裁的 A 类），不配当
    keeper，也不该被写入侧悄悄壮大。cosine_search 候选池按 RETRIEVABLE_STATUSES
    取数（含 pending），故命中后回查 status 复核。结果按相似度降序；逐条复核
    **实体与条件**，不相符的候选跳过而不是直接返回——顶部候选是别的实体/别的
    条件分支时，继续往下找同实体同条件的 keeper，而不是误并。

    实体隔离（task-7）：默认只允许同 entity；跨 entity 必须是 entity_alias 里
    显式登记的同义实体（见 _same_entity）。仅凭向量相同就把不同项目的事实合并，
    会让一条事实的证据、置信度、历史都挂到另一个项目头上——比漏并危险得多。

    条件隔离：条件上下文不兼容的候选不吸收（见 _context_blocks_absorb）。嵌入
    为空/维度不齐时 cosine 返回 0.0，天然落在阈值之下（保守：漏并 > 误并）。
    """
    if not fact.embedding:
        return None
    for cand_id, sim in store.semantic.cosine_search(fact.embedding, limit=10):
        if sim < settings.DEDUP_ABSORB_SIM:
            break
        cand = store.semantic.get(cand_id)
        if cand is None or cand.status != "active":
            continue
        if not _same_entity(store, fact.entity, cand.entity):
            continue
        if _context_blocks_absorb(fact.validity_context, cand.validity_context):
            continue
        return cand
    return None


def _store_fact(store: SqliteStore, fact: SemanticFact, source: str = "model") -> dict:
    conflicts = store.semantic.find_conflicts(fact.entity, fact.relation, fact.value)

    if not conflicts:
        # B1 跨键近重复合并（写入侧防线）：仅当本次写入确定要"新建行"时才跨键查重——
        # 同键已有同值 active/pending 行（将走 upsert 续证）时完全不动；同键不同值的
        # 冲突分支在上面已处理。命中吸收则不建新行，证据并入 keeper；未命中走原
        # create 路径，行为零变化。
        # 来值必须以 active 身份入库才参与吸收：pending 写入（B 类试用期注入 /
        # 低置信蒸馏）的证据不足是**裁决过的状态**，吸收会把它偷换成正职证据抬高
        # keeper，且试用期事实必须保留独立行攒 hit_count（转正通道挂在自己身上）。
        if (fact.status == "active"
                and store.semantic.find_same_key(fact.entity, fact.relation, fact.value) is None):
            keeper = _find_absorb_keeper(store, fact)
            if keeper is not None:
                store.semantic.absorb_into(
                    keeper.id, fact.confidence,
                    detail=f"{fact.entity} {fact.relation} {fact.value} "
                           f"<- keeper#{keeper.id} {keeper.entity}/{keeper.relation}",
                    # 溯源随证据一起并入：此前吸收只加数字，来源事件链断在 keeper 之外
                    source_event_ids=fact.source_event_ids)
                return {"fact_id": keeper.id, "action": "dedupe_absorbed",
                        "superseded": [], "conflict_ids": []}
        fact_id, created = store.semantic.upsert(fact)
        return {"fact_id": fact_id, "action": "created" if created else "renewed",
                "superseded": [], "conflict_ids": []}

    can_supersede = (
        source == "explicit"
        or (source == "model" and fact.confidence >= settings.CONFLICT_AUTO_SUPERSEDE_CONFIDENCE)
    )

    if can_supersede:
        fact_id, created = store.semantic.upsert(fact)
        if not created:
            # 同值行已存在（active/pending）-> 这次写入只是续证，不是"新版"。
            # 不 expire 冲突方：双方关系已由既有状态定义——同值行 active 说明它是
            # both 裁决后的共存方（一次重复观测无权撤销用户裁决），同值行 pending
            # 则本就有待裁冲突在队列里（轮不到这次写入抢跑裁决）。
            return {"fact_id": fact_id, "action": "renewed",
                    "superseded": [], "conflict_ids": []}
        for old in conflicts:
            store.semantic.expire(old.id, note=f"superseded->{fact.value}",
                                  superseded_by=fact_id, status="superseded")
        return {"fact_id": fact_id, "action": "superseded",
                "superseded": [c.id for c in conflicts], "conflict_ids": []}

    # 相似度预去重（V1.6.2 根因 B）：近义不同措辞的蒸馏产物不再按字符串不等挂冲突。
    # 位置在 can_supersede 判定之后：explicit/高置信来源已在上面分支处理完毕——
    # 用户显式声明的原话必须按取代语义处理，不能被相似度吞掉。
    # 嵌入任一为空或维度不匹配时 cosine 返回 0.0，天然跳过该条（保守：漏并 > 误并）。
    best_old, best_sim = None, 0.0
    for old in conflicts:
        sim = cosine(fact.embedding, old.embedding)
        if sim >= settings.FACT_DEDUP_SIMILARITY and sim > best_sim:
            best_old, best_sim = old, sim
    if best_old is not None:
        store.semantic.renew_variant(best_old.id, fact, similarity=best_sim)
        return {"fact_id": best_old.id, "action": "renewed_variant",
                "superseded": [], "conflict_ids": []}

    # 低可信来源：不覆盖旧版，新版挂起待裁决
    fact.status = "pending"
    fact_id, created = store.semantic.upsert(fact)
    if not created:
        # 根因 A（V1.6.2）：upsert 命中已有同值行走了 renew 分支——续证不是新事实，
        # 绝不对冲突方再建 memory_conflict 行（否则用户 both 裁决后每轮巩固都会
        # 把同一对事实重新挂上冲突，队列反复增长）。真实库证据：冲突 #6 在 #5
        # 裁决 both 后 5 分钟由一次巩固的 renew 重复产生。
        return {"fact_id": fact_id, "action": "renewed",
                "superseded": [], "conflict_ids": []}
    conflict_ids = [
        store.conflicts.create(old.id, fact_id, "value_conflict",
                               f"{old.value!r} vs {fact.value!r}")
        for old in conflicts
    ]
    return {"fact_id": fact_id, "action": "pending",
            "superseded": [], "conflict_ids": conflict_ids}


def resolve_conflict(store: SqliteStore, conflict_id: int, resolution: str) -> dict | None:
    """裁决一条 pending 冲突。resolution: accept-new | keep-old | both。

    both = 判定为误报（互补偏好被粗粒度键误配）：双方共存——新事实转 active
    但不取代旧版（无 supersede 链接，版本链不动）。适用于"收藏什么"与"怎么
    存放"这类不同 aspect 的事实：两条同时 active、同时可检索才是正确状态；
    后续同键再写入时，两条 active 都会作为冲突方正常参与消解。

    keep-old / both 遇到旧版已被迁移或整理归档时，会把旧版恢复 active：
    用户点「保留旧事实」应真的继续使用旧事实，而不是只留下两条都不可检索。
    """
    # 裁决 = 新版转正/归档 + 旧版失效 + 冲突行 resolved + 审计：同生共死。
    # 中途异常必须整体回滚，否则会出现「冲突已判 resolved 但两条都 active」
    # 或「旧版已 superseded 但新版本没转正」的不一致状态。
    with _atomic(store):
        row = store.conflicts.get(conflict_id)
        if not row or row["status"] != "pending":
            return None
        if resolution == "accept-new":
            new_fact = store.semantic.get(row["new_id"])
            if new_fact:
                store.semantic.set_status(row["new_id"], "active")
            old = store.semantic.get(row["old_id"])
            # 旧版可能已在迁移/整理中归档；已归档的行不再改写成 superseded，
            # 否则会把「已下架」变成「被谁取代」的版本链假象。新版仍可转正。
            if old and old.status == "active":
                store.semantic.expire(old.id, note=f"superseded->{old.value}",
                                      superseded_by=row["new_id"], status="superseded")
        elif resolution == "keep-old":
            store.semantic.set_status(row["new_id"], "archived")
            # 旧版可能因迁移/整理已归档；用户明确选「保留旧事实」时把旧版
            # 恢复为 active，否则按钮文案说「继续使用旧事实」但实际两条都不可检索。
            old = store.semantic.get(row["old_id"])
            if old and old.status in ("archived", "pending"):
                store.semantic.set_status(old.id, "active")
        elif resolution == "both":
            new_fact = store.semantic.get(row["new_id"])
            if new_fact:
                store.semantic.set_status(row["new_id"], "active")
                old = store.semantic.get(row["old_id"])
                if old and old.status in ("archived", "pending"):
                    store.semantic.set_status(old.id, "active")
                store.log("semantic", row["new_id"], "coexist",
                          f"conflict #{conflict_id} 判定误报，与 #{row['old_id']} 共存")
        else:
            raise ValueError(f"未知裁决: {resolution}")

        store.conflicts.mark_resolved(conflict_id, resolution)
    return row
