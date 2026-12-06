"""检索器：混合检索（关键词 + 向量）→ 归一化排序 → 强度提升（再巩固）→ SM-2 隐式复习。

E3：工作记忆命中置顶；其再巩固「穿透」到文本相同的长期情景记忆——
working 条目替代了被去重的直接命中，提取练习的效果不应因替代而丢失。

E4：联想激活通道——真直接命中（关键词命中，或向量相似度超过噪声线）所挂
实体作种子，实体图上两跳扩散；被激活实体下未直接命中的事实作「联想命中」
追加在直接命中之后（独立返回，不占 top_k 名额、不做任何写回——联想是只读通道）。

E6：semantic 再巩固只更新置信度，续证留给真实观测。实验性提取诱发遗忘（RIF）
默认关闭，避免因一次检索没有命中而降低同实体其他事实的置信度。

E7：元认知 v1（读侧增强，不动写路径）。① 检索置信度表面化——top 直接命中
最高分 < 置信阈值时，直接命中与联想命中标 meta.uncertain
（feeling-of-knowing：与其静默返回噪声级结果，不如显式返回「不确定」）；
阈值按嵌入后端分档（confident_bar：hash→0.30 / local·cloud→0.70）；
② 写回模式下，检索完全落空记 retrieval_gap 审计，供健康报告提示待巩固方向。

E8：程序记忆激活——技能（trigger/policy 文本）与查询 bigram 匹配者追加在
联想命中之后（不占 top_k 名额、不进 RIF、豁免 uncertain——技能带出跟随
触发词而非相关度）；带出即 touch_usage（被想起记一次使用，不动成功率）。
经验层情景命中带 meta.green 通道标记（分层可见性）。

V1.7 P1：试用期转正通道——pending 语义事实进入检索（此前被 status 过滤挡在
门外，永远拿不到「被频繁使用」的证据，转正通道只进不出），分数打折进场
（meta.probation）；直接命中累计 hit_count，达标且非冲突型则转 active。
A 类冲突待裁型（memory_conflict 有以它为 new_id 的 pending 行）永不自动转正
——转正即取代互斥的 active 旧事实，只能由冲突消解决定。

B3：读侧 meta 补充「通道证据」——semantic/episodic 直接命中带 meta.vec（向量
相似度）与 meta.fts（是否 FTS 关键词命中），联想命中不带（它们只有激活值、
没有查询相关度）。这是注入门槛（agent.injector）的判定依据，也是「评的与用
的同口径」的一部分：只加 meta，排序/分数/阈值零变化——CLI retrieve 与评测
的直接检索路径行为完全不变。

P1-1：检索融合去 confidence 偏置，两段式——
① 分池保底名额：有直接证据的 episodic 可使用 EPISODIC_MIN_SLOTS 个非 working
名额，剩余名额按全局分数补齐。配额只决定入选成员，最终仍按融合分排序。
② 权重微调（评测护航后执行）：semantic 融合改三项式
VECTOR_WEIGHT×vec + SEMANTIC_CONF_WEIGHT×confidence
+ SEMANTIC_EVIDENCE_WEIGHT×evidence_component（evidence 项 log 饱和）——
confidence 降权、真实证据计数补位；十六项指标任一下降即整体回退（D6）。

P1-3：联想种子扩展——`if seeds:` 门槛不再只认 semantic 直接命中（此前零
semantic 直接命中联想完全熄火，真实事故：用户说「我打算换个云厂商」，雨云
相关记忆唤不醒）。三路种子：① semantic 真直接命中（原 E4）；② 别名直启
（查询含别名 → 规范实体作种子，ACTIVATION_SEED_DEFAULT=0.5，别名是查询词
与实体名的字面重叠）；③ episodic 实体锚（episodic 真命中的 summary 含已知
实体名 → 该实体作种子；检索时现算，零 schema 变更对存量立即生效）。联想
命中的零写回承诺原样（不进 top、不 _reinforce、不 RIF、不 touch_usage）。

P1-5：episodic 命中的 meta 透传写入来源 source（P0-4 落地的列）——注入侧
据此拦截 assistant 来源的经验层自动注入（防复发纵深，见 agent.injector）。

P1-4：结构重构（行为零变化）——把原 retrieve 的第 0 步（working 检索）、
第 1/2 步（双路候选收集）与第 3~8 步（联想/组装/写回/元认知/技能）抽成
公共函数：collect_candidates（单条线索的双路候选收集）、_episodic_hit /
_semantic_hit（融合公式与 meta，快搜与深搜同一套）、finalize_retrieval
（后处理）。快搜就是 cues=[query] 的特例；深搜（retrieval/deep.py）用同一
套口径做多线索召回。快搜行为逐位不变由 tests/unit/test_deep.py 的金样
（重构前采集的固定记忆集输出）逐位锁定，既有全量测试（基线 528 项）为
硬门槛。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from memagent import settings
from memagent.adapters import llm
from memagent.core.clock import iso_to_ts, now_iso
from memagent.core.domain import RetrievalHit, SemanticFact
from memagent.core.text import bigram
from memagent.learning.spaced_repetition import SpacedRepetition
from memagent.learning.strength import compute_strength
from memagent.retrieval.activation import build_entity_graph
from memagent.retrieval.ranker import content_bigram_overlap, recency_boost
from memagent.storage import SqliteStore


def _semantic_evidence_component(evidence_count: int) -> float:
    """P1-1 第二段：semantic 融合的证据项 = min(1, log1p(证据数)/log1p(5))。

    只认真实观测累积的 evidence_count（E6 契约：检索不续证）。log 饱和与
    strength 频率项（FREQ_ACCESS_CAP）、联想激活 base 的证据加成同一取舍：
    5 次真实观测即满格 1.0，之后不再加价——防「证据多→分高→更易被检索」
    的自增强回路。单测 tests/unit/test_p1_fusion.py 锁定纯数学行为。
    """
    return min(1.0, math.log1p(max(0, evidence_count)) / math.log1p(5))


def confident_bar(backend: str | None = None) -> float:
    """E7 置信阈值按嵌入后端分档（纯读侧，不动排序）：

    - hash（离线哈希兜底）：RETRIEVAL_CONFIDENT_BAR=0.30，按哈希嵌入噪声底标定；
    - local / cloud（真实稠密嵌入，如 bge-m3）：RETRIEVAL_CONFIDENT_BAR_DENSE=0.70，
      在线实测跨主题余弦高达 0.56~0.64，沿用 0.30 会让 uncertain 永不触发。
    backend 缺省时实时查询 llm.embed_backend()（零网络，只读探测缓存）——
    retrieve 内先 embed 过，缓存必已反映本次查询实际使用的后端。
    """
    if backend is None:
        backend = llm.embed_backend()
    if backend in ("local", "cloud"):
        return settings.RETRIEVAL_CONFIDENT_BAR_DENSE
    return settings.RETRIEVAL_CONFIDENT_BAR


def _match_skills(store: SqliteStore, query: str) -> list[RetrievalHit]:
    """E8 程序记忆激活：技能文本（name/trigger/policy）与查询的 bigram 匹配。

    匹配度 = 查询 bigram 被技能文本覆盖的比例（查询视角：这条技能解释了
    提问的多大一部分），score = 0.6·覆盖 + 0.4·成功率（用过且靠谱的技能优先）。
    零覆盖不出——带出必须有事前触发相关性，不做模糊联想。boost_access 时
    touch_usage（被想起记一次使用，成功率不动——想起≠执行成功）。
    空 trigger 技能不参与匹配（P0-2）：无事前触发相关性，带出即违反本函数契约。
    """
    q_grams = set(bigram(query).split())
    if not q_grams:
        return []
    scored = []
    for skill in store.procedural.fetch(status="active"):
        if not skill.trigger.strip():
            continue  # P0-2：空 trigger = 无事前触发语义，带出即违反本函数的匹配契约
        s_grams = set(bigram(f"{skill.name} {skill.trigger} {skill.policy}").split())
        if not s_grams:
            continue
        coverage = len(q_grams & s_grams) / len(q_grams)
        if coverage <= 0:
            continue
        score = round(0.6 * coverage + 0.4 * skill.success_rate, 4)
        scored.append((score, skill))
    scored.sort(key=lambda t: (-t[0], t[1].id))
    hits = []
    for score, skill in scored[:settings.EXPERIENCE_SKILL_TOP_N]:
        hits.append(RetrievalHit(
            kind="procedural", id=skill.id,
            text=f"{skill.name}｜{skill.policy}",
            score=score, strength=skill.success_rate,
            meta={"skill": True, "success_rate": skill.success_rate,
                  "usage": skill.usage_count, "trigger": skill.trigger}))
    return hits


# ---------- P1-4 公共检索原语（快搜与深搜共用的唯一口径） ----------

def _working_hits(store: SqliteStore, qvec: list[float]) -> list[RetrievalHit]:
    """E3 工作记忆命中（原 retrieve 第 0 步原样抽取）：未过期条目按
    salience×相似度取前几条，全部置顶。过期条目（>24h）视为已蒸发——
    time_travel 多天场景里它自然消失。深搜同样只以**原查询**跑一次
    working 检索（线索不进 working 检索——working 是当下上下文，只认用户原话）。
    """
    return [
        RetrievalHit(kind="working", id=entry.id, text=entry.text,
                     score=round(sim, 4),
                     meta={"working": True, "importance": entry.importance,
                           "arousal": entry.arousal})
        for sim, entry in store.working.search(qvec, limit=settings.WORKING_RETRIEVE_LIMIT)
    ]


@dataclass
class CueCandidates:
    """collect_candidates 的产物：单条线索的双路候选（库内行 + 召回证据）。

    只带证据不带融合分——融合在 _episodic_hit / _semantic_hit（快搜与深搜
    共用同一套公式），深搜需先合并各线索证据（vec 取 max、fts 取并）再构建
    命中。行是库内真行（红线：进结果的条目必须有库内 id，禁止凭线索造条目）：
    episodic 项 = (EpisodicMemory, 向量分, 是否FTS命中)；semantic 项同理。
    """

    episodic: list = field(default_factory=list)
    semantic: list = field(default_factory=list)


def collect_candidates(store: SqliteStore, cue: str, qvec: list[float] | None = None,
                       working_texts: frozenset | set = frozenset()) -> CueCandidates:
    """P1-4：单条线索的双路候选收集——快搜与深搜共用的唯一召回口径。

    自 retrieve 第 1/2 步原样抽取：episodic「FTS5 关键词 + 向量余弦」去重
    合并，semantic 同款双路（A 类冲突待裁过滤、working 同文去重、候选池放大
    系数全部原样）。qvec 缺省时现场 embed(cue)（主查询调用方复用已算好的
    向量，避免同一文本重复过嵌入通道）。候选保持原遍历序（FTS 命中在前、
    向量候选补后，(kind, id) 去重）。
    """
    if qvec is None:
        qvec = llm.embed(cue)
    pool = settings.FTS_CANDIDATE_FACTOR
    def collect(repo, slots, vectors):
        fts_ids = [row_id for row_id, _ in repo.search_fts(cue, limit=slots * pool)]
        ids = list(dict.fromkeys(fts_ids + [row_id for row_id, _ in vectors[:slots]]))
        rows = repo.recall_candidates(ids)
        scores, keywords = dict(vectors), set(fts_ids)
        return [(rows[row_id], scores.get(row_id, 0.0), row_id in keywords)
                for row_id in ids if row_id in rows]

    episodic = [
        candidate for candidate in collect(store.episodic, 20, store.episodic.cosine_search(qvec, limit=50))
        if candidate[0].summary not in working_texts
    ]
    semantic = []
    vectors = store.semantic.cosine_search(qvec, limit=50, exclude_disputed=True)
    for fact, score, matched in collect(store.semantic, 10, vectors):
        if f"[{fact.entity}] {fact.relation} {fact.value}" not in working_texts:
            semantic.append((fact, score, matched))
    return CueCandidates(episodic=episodic, semantic=semantic)


def _episodic_hit(mem, vec_score: float, fts_hit: bool) -> RetrievalHit:
    """episodic 候选 → 命中：P1-1 融合公式 + B3/P1-5 meta（快搜与深搜同一套）。"""
    recency = recency_boost(iso_to_ts(mem.created_at))
    fused = (settings.VECTOR_WEIGHT * vec_score
             + 0.15 * settings.FTS_WEIGHT * min(1.0, mem.importance)
             + 0.2 * mem.strength
             + 0.1 * recency)
    # B3：通道证据进 meta（vec=向量相似度、fts=关键词命中）——注入门槛的判定
    # 依据，纯读侧标记，不参与任何分数计算。
    # P1-5：meta.source = 写入来源（P0-4 落地的列，读侧透传）——注入侧据此
    # 拦截「assistant 来源的经验层」自动注入（防复发纵深，见 agent.injector），
    # 与 vec/fts 同性质：只加标记，排序/分数/阈值零变化
    meta = {"importance": mem.importance, "created_at": mem.created_at,
            "vec": vec_score,
            "source": mem.source,
            **({"fts": True} if fts_hit else {}),
            **({"green": True} if getattr(mem, "category", "") == "experience"
               else {})}
    # P0-3/9.2.1：原文里已被后续更新取代的值，注入侧要看得见（build_context 行尾提示）。
    # 只加只读标记，不参与分数、排序或门槛。
    shadowed = getattr(mem, "shadowed_values", None)
    if shadowed:
        meta["shadowed_values"] = list(shadowed)
    return RetrievalHit(kind="episodic", id=mem.id, text=mem.summary,
                        score=round(fused, 4), strength=mem.strength,
                        meta=meta)


def _semantic_hit(fact: SemanticFact, vec_score: float, fts_hit: bool) -> RetrievalHit:
    """semantic 候选 → 命中：P1-1 三项式融合 + 试用期打折 + B3 meta（共用）。"""
    # P1-1 第二段（权重微调）：confidence 是「写入时对抽取的自信」，不是
    # 「与查询的相关度」——旧口径 0.4×confidence 白送高置信噪声 0.32~0.4 分
    # （巩固蒸馏产物 conf 普遍 0.8~1.0，跨主题噪声融合 0.67~0.74，实测压过
    # vec 0.61 的真记忆），降权到 0.125 后相关度由向量项主导；被砍掉的份额由
    # 真实证据计数补位（log 饱和，见 _semantic_evidence_component）。权重
    # 取值见 settings.SEMANTIC_CONF_WEIGHT 注释；回退条款 D6（任一评测指标
    # 下降即整体回退本段）。
    fused = (settings.SEMANTIC_VECTOR_WEIGHT * vec_score
             + settings.SEMANTIC_CONF_WEIGHT * fact.confidence
             + settings.SEMANTIC_EVIDENCE_WEIGHT
             * _semantic_evidence_component(fact.evidence_count))
    # P1：试用期（pending）事实「打折进场」——必须可检索（否则永远拿不到被
    # 频繁使用的证据，试用期只进不出），但不与正式事实争位。折扣在融合分之
    # 后、排序之前施加，故试用与正式的相对次序确定（同分时正式在前）。
    probation = fact.status == "pending"
    if probation:
        fused *= settings.PENDING_SCORE_PENALTY
    # B3：同 episodic——通道证据进 meta，供注入门槛判定（纯读侧标记）
    return RetrievalHit(kind="semantic", id=fact.id,
                        text=f"[{fact.entity}] {fact.relation} {fact.value}",
                        score=round(fused, 4), strength=fact.confidence,
                        meta={"entity": fact.entity,
                              "vec": vec_score,
                              **({"fts": True} if fts_hit else {}),
                              **({"probation": True,
                                  "hit_count": fact.hit_count} if probation else {})})


def retrieve(store: SqliteStore, query: str, top_k: int = settings.RETRIEVE_TOP_K,
             boost_access: bool = True, *, audit_gap: bool | None = None,
             min_vec: float | None = None) -> list[RetrievalHit]:
    """检索流程：候选收集 → 分数融合排序 → 命中后强度提升（突触可塑性）。

    E3：会话内工作记忆命中置顶（当下上下文压过历史记忆，不依赖高分），
    与直接命中文本完全相同者去重——同一信息只出现一次，且以 working 面目出现。
    E4：直接命中截断完成后追加联想命中（激活扩散带出、未直接命中的事实）。
    快搜与深搜共用候选收集和后处理。本函数只用原查询作为线索。
    boost_access=False 默认不写回，也不记录空检索审计。
    """
    qvec = llm.embed(query)
    working_hits = _working_hits(store, qvec)
    working_texts = {h.text for h in working_hits}
    cands = collect_candidates(store, query, qvec=qvec, working_texts=working_texts)
    hits = [_episodic_hit(mem, vec, fts) for mem, vec, fts in cands.episodic]
    hits += [_semantic_hit(fact, vec, fts) for fact, vec, fts in cands.semantic]
    return finalize_retrieval(store, query, working_hits, hits,
                              top_k=top_k, boost_access=boost_access, audit_gap=audit_gap,
                              min_vec=min_vec)


def finalize_retrieval(store: SqliteStore, query: str, working_hits: list[RetrievalHit],
                       hits: list[RetrievalHit], top_k: int = settings.RETRIEVE_TOP_K,
                       boost_access: bool = True,
                       audit_gap: bool | None = None,
                       min_vec: float | None = None) -> list[RetrievalHit]:
    """检索后处理（原 retrieve 第 3~8 步原样抽取，快搜与深搜共用）：

    联想激活（种子来自传入直接命中的真直接命中）→ 分池保底组装 → 再巩固
    （boost_access 时）→ E7 元认知 → retrieval_gap 审计（audit_gap 时）→
    技能激活。入参 hits = episodic + semantic 直接命中候选（episodic 在前，
    同分稳定排序的次序来源）；working_hits 由调用方以查询向量跑
    _working_hits 得到（深搜只以原查询跑，线索不进 working 检索）。
    audit_gap 默认跟随 boost_access。诊断调用可单独选择是否记录空检索。
    """
    if audit_gap is None:
        audit_gap = boost_access
    working_texts = {h.text for h in working_hits}

    # 3) E4 联想激活：真直接命中的实体作种子，实体图上两跳扩散。
    #    真直接命中 = 命中 FTS 关键词，或向量相似度超过噪声线
    #    （小库时 cosine_search 按排名返回，纯碰撞噪声 ~0.1 的候选也会混进
    #    直接命中列表——它们不是被查询够到的，是被联想带出的，改走联想通道）。
    #
    #    P1-3 种子扩展（三路种子，全部离线确定性），流程重构为「先建图 → 收集
    #    种子 → if seeds: 扩散」。为什么先建图：别名种子需要别名表（graph.aliases
    #    就是它的快照）、情景锚需要图中已知实体名集合——都得有图在场才能收集；
    #    而建图只读零副作用（activation 模块注释明说每次检索现建、数据量小不做
    #    缓存），提前建图无额外语义、无额外成本量级。
    #
    #    P1-4：真直接命中判定改读每条命中自带的通道证据 meta（fts / vec）——
    #    与旧的「id ∈ s_fts_set 或 vec_scores ≥ 噪声线」逐位等价（meta 由
    #    collect_candidates 的同源证据构建）；深搜传入的命中其 meta 是多线索
    #    合并后的最强证据，种子语义随之自然成立（种子来自合并后的真直接命中）。
    genuine_ids = {h.id for h in hits if h.kind == "semantic"
                   and (h.meta.get("fts")
                        or h.meta.get("vec", 0.0) >= settings.ACTIVATION_VEC_DIRECT_BAR)}
    graph = build_entity_graph(store, include_embedding=False)
    seeds: dict[str, float] = {}
    alias_seeded: set[str] = set()       # 经别名种子激活的实体（归一后）：联想命中打 meta.alias_seed
    episodic_anchored: set[str] = set()  # 经情景锚激活的实体（归一后）：联想命中打 meta.episodic_anchor

    def _canon(entity: str) -> str:
        return graph.aliases.get(entity, entity)

    def _seed(entity: str, value: float) -> str:
        # 种子实体名入图前先经别名归一（既有行为：activate 内同款归一）；同实体
        # 多路种子取 max 不叠加（seeds 字典的既有惯例）。这里把归一提到收集侧做，
        # 使三路种子的 max 合并在归一后的规范实体上真正成立——否则「原始实体名」
        # 与「别名规范名」两个键会在 activate 的归一里互相顶掉（后者覆盖前者），
        # max 惯例名存实亡。
        canonical = _canon(entity)
        seeds[canonical] = max(seeds.get(canonical, 0.0), value)
        return canonical

    # 路一（原 E4）：semantic 真直接命中所挂实体，激活值 = 命中分
    for h in hits:
        if h.kind == "semantic" and h.id in genuine_ids and h.meta.get("entity"):
            _seed(h.meta["entity"], min(1.0, h.score))

    # 路二（P1-3 别名直启）：查询文本包含某别名 → 其规范实体作种子。真实事故：
    # 用户说「我打算换个云厂商」，库里雨云相关记忆唤不醒——查询措辞与实体名/
    # 事实值零词汇重叠时 semantic 双路全灭，联想随之熄火（种子只来自 semantic
    # 直接命中，`if seeds:` 门槛不过）。别名表是用户亲手维护的「查询词 ↔ 实体名」
    # 词典（CLI alias add），查询里出现别名本身就是字面词汇证据；激活值取
    # settings.ACTIVATION_SEED_DEFAULT（低于真直接命中、高于扩散衰减）。关键
    # 语义：别名种子计入 `if seeds:` 门槛——只有别名命中、零 semantic 直接命中
    # 时联想也要点火（这正是「换云厂商」场景的解法）。比对口径：alias 是短词，
    # 子串包含判定；ASCII 大小写归一后比对，中文原样（str.lower 对中文是恒等）。
    # 深搜注：只扫原查询（用户自己的话才是字面词汇证据；LLM 展开的线索不充当
    # 别名触发词），query 实参恒为用户原查询。
    q_lower = query.lower()
    for alias, target in graph.aliases.items():
        if alias and alias.lower() in q_lower:
            alias_seeded.add(_seed(target, settings.ACTIVATION_SEED_DEFAULT))

    # 路三（P1-3 episodic 实体锚）：episodic「真命中」（meta.fts 或 meta.vec ≥
    # ACTIVATION_VEC_DIRECT_BAR，与 semantic 真命中同一把噪声线）的 summary 文本
    # 含已知实体名（图节点 + 别名键）→ 该实体作种子，激活值 = min(1.0, 命中分)
    # （与 semantic 种子同惯例）。检索时现算而非编码时抽实体存新列——对原方案的
    # 显式偏离，理由：① 零 schema 变更、零回填问题，对存量记忆立即生效（编码时
    # 抽实体只惠及新记忆，真实库存量 active 情景全是历史数据）；② 子串匹配与
    # build_entity_graph 连边用同款口径（known 实体名 in 文本），不引入新的抽取
    # 不确定性；③ 成本可忽略（episodic 命中数 ≤ top_k 量级 × 实体名有限）。
    for h in hits:
        if h.kind != "episodic":
            continue
        if not (h.meta.get("fts") or h.meta.get("vec", 0.0) >= settings.ACTIVATION_VEC_DIRECT_BAR):
            continue  # 噪声级情景候选（无关键词证据且低于噪声线）不构成种子
        for entity in graph.entities_in(h.text):
            episodic_anchored.add(_seed(entity, min(1.0, h.score)))

    associated: list[RetrievalHit] = []
    if seeds:  # 三路种子全空才不联想——无中生有的噪声不如没有（别名/情景锚也算「有」）
        act = graph.activate(seeds)
        entity_of = lambda h: graph.aliases.get(h.meta.get("entity", ""), h.meta.get("entity", ""))

        # 3a) 认领噪声级候选：向量通道噪声混入的语义事实，其实体被激活时
        #     从直接命中中移出（不占直接命中名额与 top_k 截断），改由联想通道外送
        claimed: dict[int, tuple[float, SemanticFact]] = {}
        direct: list[RetrievalHit] = []
        for h in hits:
            a = act.get(entity_of(h), 0.0) if h.kind == "semantic" else 0.0
            if h.kind == "semantic" and h.id not in genuine_ids and a >= settings.ACTIVATION_MIN:
                fact = store.semantic.get(h.id)
                if fact:
                    claimed[fact.id] = (a, fact)
            else:
                direct.append(h)
        hits = direct

        # 3b) 直接命中排序 boost：所挂实体被激活者小幅加成（对同查询确定性一致，
        #     直接命中之间的相对顺序稳定；working 置顶不受影响）
        for h in hits:
            if h.kind == "semantic":
                a = act.get(entity_of(h), 0.0)
                if a > 0:
                    h.score = round(h.score + settings.ACTIVATION_BOOST * min(1.0, a), 4)

        # 3c) 联想命中候选：激活实体下未直接命中的 active 事实（含被认领者），
        #     按激活值竞争取前 ACTIVATION_TOP_N
        candidates: list[tuple[float, SemanticFact]] = list(claimed.values())
        for entity, a in act.items():
            if a < settings.ACTIVATION_MIN:
                continue
            for fact in graph.facts_of(entity):
                if fact.id in genuine_ids or fact.id in claimed:
                    continue
                if f"[{fact.entity}] {fact.relation} {fact.value}" in working_texts:
                    continue  # working 已置顶同文本：联想通道不重复外送
                candidates.append((a, fact))
        candidates.sort(key=lambda t: (-t[0], -t[1].confidence, t[1].id))
        for a, fact in candidates[:settings.ACTIVATION_TOP_N]:
            # P1-3 种子来源标记（审计/调试可见 + 注入侧连坐豁免的判定依据）：
            # alias_seed = 该实体的激活有别名种子参与——「查询词与实体名的字面
            # 重叠」，词汇证据等价 FTS 命中（连坐豁免只认这一路）；episodic_anchor =
            # 情景锚参与（纯审计，不参与豁免——情景文本是另一条记忆的措辞，不构成
            # 对本查询的词汇证据）。
            meta = {"associated": True, "entity": fact.entity}
            if _canon(fact.entity) in alias_seeded:
                meta["alias_seed"] = True
            if _canon(fact.entity) in episodic_anchored:
                meta["episodic_anchor"] = True
            associated.append(RetrievalHit(
                kind="semantic", id=fact.id,
                text=f"[{fact.entity}] {fact.relation} {fact.value}",
                score=round(min(1.0, a), 4), strength=fact.confidence,
                meta=meta))

    # 4) 工作记忆先占位。有直接证据的情景保留名额，空余名额按融合分补齐。
    #    FTS 是 OR 召回，停用词或年份重叠不足以占用名额。向量分偏低的情景仍可
    #    凭查询原文和情景文本共享的内容词取得保留名额。
    hits.sort(key=lambda h: h.score, reverse=True)
    budget = max(top_k - len(working_hits), 0)
    vector_floor = (float(min_vec) if min_vec is not None else
                    (settings.INJECT_MIN_VEC_DENSE if llm.embed_backend() in ("local", "cloud")
                     else settings.INJECT_MIN_VEC_HASH))
    reservation_limit = min(settings.EPISODIC_MIN_SLOTS, budget)
    eligible = [
        i for i, hit in enumerate(hits)
        if hit.kind == "episodic" and (
            hit.meta.get("vec", 0.0) >= vector_floor
            or (hit.meta.get("fts") and content_bigram_overlap(query, hit.text)
                >= settings.INJECT_FTS_MIN_CONTENT_BIGRAMS)
        )
    ]
    reserved = set(eligible[:reservation_limit])
    fill = [i for i in range(len(hits)) if i not in reserved][:budget - len(reserved)]
    chosen = [hits[i] for i in sorted(reserved.union(fill))]
    top = (working_hits + chosen)[:max(top_k, 0)]

    # 6) E7 元认知 v1：检索置信度表面化。top 直接命中最高分低于阈值 = 没有一条
    #    是被这个查询真正够到的（小库噪声候选照常返回，但系统自知不可信）——
    #    直接命中与联想命中标 meta.uncertain（联想跟随直接命中的判定）。
    #    working 命中除外：当下上下文是「看见的」不是「想起的」，无需自信心标注。
    #    只标 meta，不改分数、不改排序、不触发任何写回行为变化。
    #    阈值按嵌入后端分档（confident_bar）：哈希嵌入离线标定 0.30，真实稠密
    #    嵌入（bge-m3 等）跨主题噪声底高取 0.70——同一机制，两把尺子。
    bar = confident_bar()
    if not any(h.kind != "working" and h.score >= bar for h in top):
        for h in top + associated:
            if h.kind != "working":
                h.meta["uncertain"] = True

    # 7) E7「我知道我不知道」：检索完全落空记入审计（既有 meta 表，不加新表）。
    #    健康报告「检索空缺」区块读它提示高价值待巩固方向。v1 全量记录不做
    #    重要度启发式过滤（避免误报），取舍见 ROADMAP E7。
    #    只读召回默认跳过这条 meta 写入。
    skill_hits = _match_skills(store, query)
    gap = audit_gap and not top and not associated
    if (boost_access and (top or associated or skill_hits)) or gap:
        with store.transaction():
            if boost_access:
                for hit in top:
                    _reinforce(store, hit)
                if settings.RIF_ENABLED:
                    _suppress_competitors(store, top, associated)
                for hit in skill_hits:
                    store.procedural.touch_usage(hit.id)
            if gap:
                store.log("system", 0, "retrieval_gap", query)

    return top + associated + skill_hits


def _reinforce(store: SqliteStore, h: RetrievalHit) -> None:
    """检索后写回（再巩固）：episodic 按统一强度模型重算（频率项 log 饱和，防自我强化）；
    semantic 置信度小幅上调。

    E1 隐式复习：semantic 命中分 ≥ SM2_IMPLICIT_THRESHOLD 视为一次成功回忆，
    quality=score×5 映射喂给 SM-2（人脑的提取练习是内隐的，不依赖手动打卡）。
    只对 semantic 生效——repetition 表以语义事实为主键，episodic 的可塑性
    由强度模型的频率项承担，两类 id 混用会碰撞。

    E6 去自增强：semantic 写回走 touch_confidence 只调置信度，不再 upsert 续证
    （续证会 evidence_count+1，而 evidence 是联想激活 base 的输入——检索放大
    证据、证据抬高激活的自增强回路）。evidence 回归「只由真实观测累积」；
    被写入观测续证时按既有 renew 逻辑恢复/抬升 confidence，抑制可被新证据反转。
    """
    if h.kind in ("episodic", "working"):
        via_working = h.kind == "working"
        at = now_iso()
        for row in store.episodic.access_rows(h.text, None if via_working else h.id):
            res = compute_strength(row["importance"], row["importance"], row["access_count"] + 1,
                                   iso_to_ts(at), arousal=row["arousal"], category=row["category"])
            store.episodic.record_access(row["id"], at, res.score)
            store.log("episodic", row["id"], "retrieve", "via_working" if via_working else "")
    elif h.kind == "semantic":
        fact = store.semantic.recall_candidates([h.id]).get(h.id)
        if fact and h.text == f"[{fact.entity}] {fact.relation} {fact.value}":
            fact.confidence = min(1.0, fact.confidence + 0.02)
            store.semantic.touch_confidence(fact.id, fact.confidence)
            store.log("semantic", fact.id, "retrieve")
            if fact.status == "pending":
                # P1 转正通道：试用期事实被想起一次记一次，够数且非冲突型则转正。
                # 只在直接命中路径计数（联想命中不进 top、不调 _reinforce，E4/C3
                # 零写回承诺天然成立）；状态判定取本次命中前的 status。
                _count_probation_hit(store, fact)
            if h.score >= settings.SM2_IMPLICIT_THRESHOLD:
                quality = max(0, min(5, round(h.score * 5)))
                SpacedRepetition(store.conn).review(h.id, quality)
                store.log("semantic", fact.id, "implicit_review", f"q={quality} score={h.score}")


def _count_probation_hit(store: SqliteStore, fact: SemanticFact) -> None:
    """试用期事实被检索命中一次：计数 +1，达标则尝试转正。

    计数走 semantic.bump_hit_count（只动 hit_count，不碰 evidence_count）——
    E6 契约：检索是「被想起」不是「被观测」，两者混用会让检索放大证据、证据
    抬高联想激活 base，形成自增强回路。转正门槛取绝对次数（D3），自增强风险
    由该契约兜底而非靠命中率上限。
    """
    hits = store.semantic.bump_hit_count(fact.id)
    store.log("semantic", fact.id, "probation_hit",
              f"hits={hits}/{settings.PROMOTE_MIN_HITS}")
    if hits >= settings.PROMOTE_MIN_HITS:
        _try_promote(store, fact)


def _try_promote(store: SqliteStore, fact: SemanticFact) -> bool:
    """转正判定：达标 + 非冲突型 + 转正前复查无冲突，三条同时满足才转 active。

    D1 分类（pending 的两种语义必须分开处理）：
    - A 类·冲突待裁：memory_conflict 表有以本事实为 new_id 的 pending 行，新值
      与已有 active 事实互斥 → **绝不自动转正**（转正即取代旧事实，只能由冲突
      消解决定，见 conflict_resolver.resolve_conflict）；
    - B 类·低置信新事实：与谁都不冲突，只是证据不足 → 可以靠使用频率转正。

    转正前复查用 conflict_resolver 同一套原语（semantic.find_conflicts 是
    _store_fact 的冲突探测入口，conflicts.create 是它挂待裁的同一张表）——
    本事实入库时无冲突，但此后可能已有 active 事实占了同一个 (entity, relation)
    键（写入侧只拿 active 事实比对，pending 不入比对集，这个空档查不到）。
    复查发现冲突则挂待裁、维持 pending，把决定权交回既有裁决路径。
    不复用 store_fact_with_conflict_check 本身：那会走 upsert，检索路径踩进
    写入路径的 renew 分支正是 E6 明令禁止的自增强入口。
    """
    if store.conflicts.pending_for_new(fact.id):
        store.log("semantic", fact.id, "promote_blocked",
                  "A 类冲突待裁：转正即取代旧事实，须由裁决决定")
        return False

    conflicts = store.semantic.find_conflicts(fact.entity, fact.relation, fact.value)
    if conflicts:
        for old in conflicts:
            store.conflicts.create(old.id, fact.id, "value_conflict",
                                   f"promote-check: {old.value!r} vs {fact.value!r}")
        store.log("semantic", fact.id, "promote_blocked",
                  f"转正复查发现 {len(conflicts)} 条 active 冲突，挂待裁维持 pending")
        return False

    store.semantic.set_status(fact.id, "active")
    store.log("semantic", fact.id, "promote",
              f"{fact.entity} {fact.relation} {fact.value} 试用期转正（命中达标）")
    return True


def _suppress_competitors(store: SqliteStore, top: list[RetrievalHit],
                          associated: list[RetrievalHit]) -> None:
    """E6 提取诱发遗忘（RIF）：回忆过的实体，其本次未被够到的同类竞争者小幅降权。

    语义（认知心理学的 retrieval-induced forgetting）：成功提取 A 会抑制与 A
    共享检索线索（实体）的竞争项——「想起了 A，就想不起同类的 B」。

    作用面（宁窄勿宽，对照干净是底线）：
    - 只作用于检索写回路径（boost_access），不碰写入管线；working 命中无实体
      语义，不构成 RIF 种子；只处理 status=active 事实，pending/superseded 不波及；
    - 竞争者 = 同实体（经别名归一）、本次既不在直接命中 top、也不在联想带出
      associated 中的 active 事实——被联想带出者保持 E4 零写回承诺，不抑制；
    - 不同实体的事实绝不波及；同实体只有一条 active 事实时无竞争，不生效；
    - 只降 confidence（-RIF_PENALTY，下限 RIF_CONF_FLOOR 不许降穿）：不改
      status、不删行、不动版本链。抑制可被新证据反转——事实再次被写入观测
      （renew 续证）时按既有 upsert 逻辑恢复/抬升 confidence。
    """
    alias_map = store.aliases.as_map()

    def _entity_of(meta_entity: str) -> str:
        return alias_map.get(meta_entity, meta_entity)

    # 被够到的事实（直接命中或联想带出）与其挂靠实体——它们是被回忆/被联想的对象，不抑制
    semantic_hits = [h for h in top + associated if h.kind == "semantic"]
    current = store.semantic.recall_candidates(list({h.id for h in semantic_hits}))
    recalled = [fact for h in semantic_hits if (fact := current.get(h.id))
                and h.text == f"[{fact.entity}] {fact.relation} {fact.value}"]
    recalled_fact_ids = {fact.id for fact in recalled}
    recalled_entities = {_entity_of(fact.entity) for fact in recalled if fact.entity}
    if not recalled_entities:
        return

    names = {name for name in recalled_entities | alias_map.keys()
             if _entity_of(name) in recalled_entities}
    groups = {}
    for row in store.semantic.active_competitors(names):
        groups.setdefault(_entity_of(row["entity"]), []).append(row)
    for entity, group in groups.items():
        if len(group) < 2:
            continue
        for row in group:
            if row["id"] in recalled_fact_ids:
                continue
            target = store.semantic.demote_confidence(row["id"], -settings.RIF_PENALTY)
            if target is not None:
                store.log("semantic", row["id"], "rif_suppress",
                          f"competitor of [{entity}] {row['confidence']:.2f}->{target:.2f}")
