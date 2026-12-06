"""前额叶注入（V1.7 P2 读侧）：每轮 turn 开始时由**框架**自动取记忆并拼进提示词。

为什么是框架侧而不是模型侧：让模型「想起来要查记忆」必然不可靠——它不知道库里
有什么、什么时候值得查、查回来该留多少。注入时机、召回条数、字符预算、工作记忆
名额，全部在这里一次性定好，模型只管消费。

复用而非另起炉灶：注入的内容就是一次标准 `retrieve` 的结果（同排序、同分数、
同 E7 元认知标记、同 P1 试用期打折），经 `build_context` 渲染。换一套口径等于
「评的与用的不是同一个东西」，这是本项目一贯的红线。

框架侧只做四处裁剪：
  1. 工作记忆置顶名额 AGENT_WORKING_INJECT_LIMIT（B3 后与检索侧
     WORKING_RETRIEVE_LIMIT 对齐为兜底——长期记忆的名额挤压已被门槛 #3 取代）；
  2. 字符预算 AGENT_INJECT_MAX_CHARS（build_context 的既有裁剪点）；
  3. 注入相关性门槛（B3）：直接命中须 FTS 关键词命中或向量相似度达后端档位
     （INJECT_MIN_VEC_HASH / INJECT_MIN_VEC_DENSE 双档）才注入；零条直接命中
     过门槛时联想命中一并连坐——「自动注入前的筛选才是关键：只注入高相关/
     高唤醒/未过时的事实，否则挤占上下文窗口」（用户架构方向原话）。门槛只
     落在注入、不进检索：CLI retrieve 与评测直接检索路径行为完全不变；
  4. 来源过滤（P1-5）：assistant 来源的经验层情景命中不自动注入（防复发
     纵深——助手回答即使未来意外入库，也不自动回到模型眼前形成自引用；
     可被 retrieve / 工具显式查到）。

注入的内容一律打 `meta.injected` 标记：recorder 靠它（更准确说是靠本模块返回的
injected_texts）识别「模型在复述刚注入的内容」，从而拒绝沉淀——自增强回路的
第一道闸。被字符预算裁掉的命中不算「注入过」（它没进模型），标记会撤掉。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from memagent import settings
from memagent.adapters import llm
from memagent.core.domain import RetrievalHit
from memagent.core.text import bigram
from memagent.retrieval import build_context, retrieve
from memagent.retrieval.ranker import content_bigram_overlap as _content_bigram_overlap
from memagent.storage import SqliteStore

log = logging.getLogger("memagent.agent.injector")

# 「你记得我什么 / 关于我的资料 / 我是谁」类元记忆提问：这类问题与画像事实
# 没有词汇重叠，哈希向量也够不到门槛（实测 vec 0.00~0.12），普通检索会让
# Agent 面对一个装满用户事实的库回答「我不记得你」。命中即按 entity=user
# 直接取高置信事实；只认明确的询问式措辞，不把「我记得…」误判成提问。
_META_MEMORY = re.compile(
    r"(?:你|您)(?:还)?(?:记得|记住|知道|了解)(?:关于)?我"
    r"|(?:关于)?我的(?:信息|资料|画像|偏好|情况|档案|记忆"
    r"|学校|专业|年级|工作|职业|技术栈|编程语言|习惯|背景|身份|项目)"
    r"|我(?:叫|是)什么(?:名字)?"
    r"|我是谁"
)


# 「本机状态/版本/端口/占用」类提问：事实句与问句常无共享动词，哈希向量也够不到
# 门槛；这类答案恰恰是最需要「最新实测」的（探针事实、工具实测）。命中即按
# trust=probe_verified / tool_stdout 直接取 active 事实，按词汇锚点（版本名、
# 端口号、盘符）排序，绕过相关性门槛——状态类问题的正确性来自新鲜度，不是相似度。
_STATUS_QUERY = re.compile(
    r"(版本|version|端口|port|状态|status|现在|目前|当前|最新|还在|还能用|能用|可用"
    r"|装了什么|装了啥|什么版本|多少|显存|内存|磁盘|盘符|c盘|d盘|e盘|占用|剩余|空间|探针|体检)"
)
_STATUS_TRUST = ("probe_verified", "tool_stdout")


def _latin_terms(text: str) -> set[str]:
    """查询里的英文/数字锚点：node / python / 7890 / 1.8.0。"""
    return {t.lower() for t in
            re.findall(r"[A-Za-z][A-Za-z0-9_.\-]{1,}|[0-9]{2,5}", text or "")}


def _status_hits(store: SqliteStore, query: str, top_k: int) -> list[RetrievalHit]:
    """状态类提问的直取通道：最新 probe_verified / tool_stdout 事实。

    为什么必须单独一路：探针事实是「后台探针刚实测出来的真值」，但它的 embedding
    常为空（探针同步不走 embed），永远进不了向量通道；同时它们与问句共享的只有
    版本名/端口号这类短锚点，融合分比不过高置信度的陈旧事实（实测 node 22.x 压过
    24.17.0）。这条通道按锚点重合排序，让「最新实测」赢过「旧结论」。
    """
    q = query or ""
    if not _STATUS_QUERY.search(q):
        return []
    terms = _latin_terms(q) - {"v"}
    if not terms:
        # 无英文/数字锚点时只放行含盘符或中文状态词的问法，避免「现在进度如何」误取
        if not re.search(r"[cde]\s*:?\s*盘|显存|内存|磁盘|空间|占用|端口|版本|探针|体检|测了", q, re.I):
            return []
    try:
        rows = store.conn.execute(
            "SELECT id, entity, relation, value, confidence, trust, valid_from FROM semantic "
            "WHERE status='active' AND trust IN (%s)"
            % ",".join("?" * len(_STATUS_TRUST)), _STATUS_TRUST).fetchall()
    except Exception:  # noqa: BLE001
        return []
    scored = []
    for r in rows:
        text = "%s %s %s" % (r["entity"], r["relation"], r["value"])
        low = text.lower()
        hits = sum(1 for t in terms if t in low)
        cjk = sum(1 for b in set(bigram(q).split()) if b.strip() and b in text)
        if "探针" in q and "探针" in str(r["entity"] or ""):
            hits += 3  # 「探针最近测了什么」：直接给全部探针事实，无需词面锚点
        if hits == 0 and cjk < 2:
            continue
        scored.append((hits * 3 + min(cjk, 3), float(r["confidence"] or 0),
                       r["valid_from"] or "", r))
    if not scored:
        return []
    scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    out = []
    for _score, conf, _vf, r in scored[:max(1, min(top_k, 3))]:
        out.append(RetrievalHit(
            kind="semantic", id=r["id"],
            text="[%s] %s %s" % (r["entity"], r["relation"], r["value"]),
            score=max(0.5, conf),
            meta={"status": True, "vec": 1.0}))
    return out


@dataclass
class Injection:
    """一轮注入的产物：query 是注入依据，context 是拼进提示词的文本。

    injected_texts 是**真正出现在 context 里**的命中原文（被字符预算裁掉的不算），
    recorder 用它做复述识别——没进模型的文本不可能被复述。
    """

    query: str = ""
    hits: list[RetrievalHit] = field(default_factory=list)
    context: str = ""
    injected_texts: list[str] = field(default_factory=list)
    skill_hits: list[RetrievalHit] = field(default_factory=list)

    advisory: str = ""

    @property
    def empty(self) -> bool:
        return not self.injected_texts


def render_injection(store, query, hits, max_chars, *, include_advisory=True):
    """Render evidence once and charge all text, including advisory, to the same budget."""
    from memagent.agent.advisory import MAX_CHARS, build_advisory

    selected, diagnostics = [], {}
    context = build_context(hits, max_chars=max_chars, store=store,
                            collected=selected, diagnostics=diagnostics)
    separator = "\n\n" if context else ""
    room = min(MAX_CHARS, max_chars - len(context) - len(separator))
    advisory = ""
    if include_advisory and room > 0:
        try:
            advisory = build_advisory(store, query, selected, max_chars=room)
        except Exception as exc:
            log.debug("advisory skipped: %s", exc)
        if advisory:
            context += separator + advisory
    diagnostics["chars"] = len(context)
    return context, advisory, selected, diagnostics


def inject(store: SqliteStore, query: str, top_k: int | None = None,
           max_chars: int | None = None, retriever_fn=retrieve) -> Injection:
    """取记忆 → 来源过滤 → 相关性门槛 → 框架侧裁剪 → 渲染成可注入文本。

    P1-5：检索结果先过 _drop_assistant_echo（assistant 来源的经验层不自动注入，
    且先于门槛——被拦内容不得充当联想锚点），再过 _relevance_gate（不够相关的
    直接命中与无锚点的联想命中不进上下文），最后做工作记忆名额与字符预算裁剪。
    boost_access 保持默认 True：注入即「被想起」，P1 转正通道与 E3 再巩固都靠
    这次写回计数（只读预览请显式调 retrieve(..., boost_access=False)）。

    P1-4：retriever_fn 可注入检索器（默认 retrieve = 现状，逐位兼容）——
    AgentLoop 深搜开启时传 retrieval.deep.deep_retrieve（LLM 展开查询多路召回）。
    深搜是只读探索（deep_retrieve 内部恒 boost_access=False），其结果的
    meta.vec / meta.fts 是多线索合并后的最强证据，注入门槛照常适用；本函数
    其余逻辑零改动。
    """
    top_k = settings.AGENT_INJECT_TOP_K if top_k is None else top_k
    max_chars = settings.AGENT_INJECT_MAX_CHARS if max_chars is None else max_chars

    hits = retriever_fn(store, query, top_k=top_k)
    # 状态直取通道（探针/工具实测）与画像通道一样绕过相关性门槛，置顶并去重。
    priority = _status_hits(store, query, top_k) + _profile_hits(store, query, top_k)
    if priority:
        ids = {(h.kind, h.id) for h in priority}
        hits = priority + [h for h in hits if (h.kind, h.id) not in ids]
    kept = _trim_working(_relevance_gate(_drop_assistant_echo(hits), query=query))
    # P0-2：技能行是独立通道，最多 INJECT_SKILL_MAX 条；不占记忆语义槽，
    # 也不参与记忆注入的统计（Injection.skill_hits 单列）。
    skills = [h for h in kept if h.kind == "procedural"]
    if len(skills) > settings.INJECT_SKILL_MAX:
        allowed = {id(h) for h in skills[:settings.INJECT_SKILL_MAX]}
        kept = [h for h in kept if h.kind != "procedural" or id(h) in allowed]
        skills = [h for h in skills if id(h) in allowed]
    context, advisory, selected, _diagnostics = render_injection(store, query, kept, max_chars)
    injected = [h.meta.get("rendered_body") or h.meta.get("rule_value") or h.text for h in selected]
    # 注入审计：检索→门槛→预算三段各自的存活数，加上逐条明细与最终上下文全文。
    # 这是「注入了什么记忆」的唯一一处单行真相——线上排查与真实 API 评测都靠它。
    log.info("inject query=%r retrieved=%d priority=%d kept=%d injected=%d "
             "ctx_chars=%d vec_floor=%.2f backend=%s",
             query[:80], len(hits), len(priority), len(kept), len(injected),
             len(context), _inject_vec_floor(), llm.embed_backend())
    for h in hits:
        log.debug("inject cand kind=%s id=%s score=%.3f fts=%s vec=%s assoc=%s %s",
                  h.kind, h.id, h.score, bool(h.meta.get("fts")),
                  h.meta.get("vec"), bool(h.meta.get("associated")),
                  (h.text or "")[:60].replace("\n", " "))
    if context:
        log.debug("inject context:\n%s", context)
    return Injection(query=query, hits=kept, context=context, injected_texts=injected,
                     skill_hits=skills, advisory=advisory)


def _grams(text: str) -> set[str]:
    compact = "".join((text or "").split())
    return {compact[i:i + 2] for i in range(len(compact) - 1)} or ({compact} if compact else set())


def recall_gate(store: SqliteStore, hits: list[RetrievalHit], query: str, *,
                top_k: int = 20, min_vec: float | None = None,
                min_skill: float | None = None, asked: set[str] | None = None) -> list[RetrievalHit]:
    """稳定的自动召回门控接口，供桥接层和兼容后端复用。

    该函数集中处理状态/画像优先级、来源过滤、相关性门槛和工作记忆名额，
    调用方不需要依赖下划线私有实现。
    """
    priority = _status_hits(store, query, top_k) + _profile_hits(store, query, top_k)
    unique = {}
    for hit in priority + hits:
        unique.setdefault((hit.kind, hit.id), hit)
    asked = _grams(query) if asked is None else asked
    return _trim_working([
        hit for hit in _drop_assistant_echo(list(unique.values()))
        if _eligible_gate(hit, query, asked, min_vec, min_skill)
        and not _mentions_unanswered_field(store, hit, query)
    ])


_FIELD_QUESTION = re.compile(r"\s*的\s*([\u4e00-\u9fff]{2,16}?)(?:是什么|是哪个|是多少)[？?。]?")
_DEFERRED_FIELD = re.compile(r"\s*(?:[:：]\s*)?(?:仍待确认|尚待确认|待确认|另行确认|暂未确认|尚未确认)[。.!！]?\s*$")


def _mentions_unanswered_field(store: SqliteStore, hit: RetrievalHit, query: str) -> bool:
    """Reject a neighboring attribute whose text explicitly defers the requested field."""
    entity = hit.meta.get("entity")
    if not (hit.kind == "semantic" and entity and query):
        return False
    query = query.strip()
    if not query.startswith(entity) or not (match := _FIELD_QUESTION.fullmatch(query[len(entity):])):
        return False
    field = match.group(1)
    _, found, after = hit.text.removeprefix(f"[{entity}] ").partition(field)
    if not found or not _DEFERRED_FIELD.fullmatch(after):
        return False
    # Read the structured relation only for a possible veto. Retrieval's public
    # hit metadata stays independent of automatic injection policy.
    fact = store.semantic.get(hit.id)
    return bool(fact and fact.entity == entity and field not in fact.relation)


def _eligible_gate(hit, query, asked, min_vec, min_skill):
    if _env_state_noise(hit, query):
        return False
    if hit.kind == "working":
        return True
    if hit.kind == "procedural":
        if min_skill is None:
            return True
        name = hit.text.split("｜", 1)[0]
        overlap = asked & _grams((hit.meta.get("trigger") or "") + " " + name)
        return len(overlap) >= 2 and len(overlap) >= min_skill * len(asked)
    if hit.meta.get("associated"):
        return False
    if min_vec is None:
        return True
    vec = hit.meta.get("vec")
    if vec is not None:
        return float(vec) >= min_vec
    if hit.meta.get("profile") or hit.meta.get("alias_seed"):
        return True
    return bool(asked) and len(asked & _grams(hit.text)) >= (min_skill or 0.3) * len(asked)


def _profile_hits(store: SqliteStore, query: str, top_k: int) -> list[RetrievalHit]:
    """元记忆提问的画像注入：直接取 entity=user 的高置信 active 事实。

    为什么需要：身份/偏好被拆成多条事实（学校/专业/年级/技术栈…），而「你
    记得我什么」与这些事实没有词汇重叠；哈希后端下向量相似度 0.00~0.12，
    远低于注入门槛 0.30，结果就是库里有资料、Agent 却回答「我不记得你」。
    这类提问的答案本来就是「全部画像」，不需要相似度排序，按置信度取前 N 条。
    """
    if not _META_MEMORY.search(query or ""):
        return []
    facts = (store.semantic.active_facts_of("user")
             + store.semantic.active_facts_of("我"))
    facts = [f for f in facts if f.confidence >= settings.WRITE_THRESHOLD]
    facts.sort(key=lambda f: (f.confidence, f.valid_from or ""), reverse=True)
    limit = min(top_k, settings.AGENT_PROFILE_INJECT_LIMIT)
    return [RetrievalHit(kind="semantic", id=f.id,
                         text=f"[{f.entity}] {f.relation} {f.value}",
                         score=f.confidence,
                         meta={"profile": True, "vec": 1.0})
            for f in facts[:limit]]


def _inject_vec_floor() -> float:
    """B3 注入向量门槛按嵌入后端分档（仿 retriever.confident_bar 的双档模式）：

    - hash（离线哈希兜底）：INJECT_MIN_VEC_HASH=0.30，与 RETRIEVAL_CONFIDENT_BAR
      同源标定——哈希 2-gram 同题 ~0.35+、噪声底 0.2~0.3；
    - local / cloud（真实稠密嵌入，如 bge-m3）：INJECT_MIN_VEC_DENSE=0.65，
      跨主题噪声底实测 0.56~0.64，门槛压在噪声底之上。
    实时查询 llm.embed_backend()（零网络，只读探测缓存）——inject 内先 embed 过，
    缓存必已反映本次查询实际使用的后端。
    """
    backend = llm.embed_backend()
    if backend in ("local", "cloud"):
        return settings.INJECT_MIN_VEC_DENSE
    return settings.INJECT_MIN_VEC_HASH


def _drop_assistant_echo(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """P1-5 来源过滤（防复发纵深）：assistant 来源的经验层情景命中不自动注入。

    为什么拦：P0 五层防线保证了「助手未点名内容零长期入库」（assistant 侧成败
    词表已移除，整段汇报只进工作记忆）——但这是写入侧纪律，注入侧不能再假设它
    永远成立。若未来任何翻车形态让助手回答意外沉淀为 experience 情景（绿色通道
    宽进、无门闸可拦），自动注入会让它回到模型眼前形成自引用：助手引用自己上次
    的发言当「用户记忆」，越引越像事实。命中带 meta.source（P0-4 落地的列）+
    meta.green（category=experience，E8 分层标记），两个条件同时成立才拦：
    - 只拦 experience：普通情景（用户叙述的事件）即使 source 误标也不拦——
      宁可窄不可宽，本过滤只针对「助手自引用」这一种翻车形态；
    - 只拦自动注入：内容照常在检索结果里（retrieve / 工具显式查询可达），
      「不自动塞给模型」不是「看不见」。

    放行口径（防修过头堵正路）：
    - memory_remember 工具写入的 experience 走 source="tool"（agent.tools 注释
      明说），不受影响——那是模型点名写入的合法通路；
    - 存量行 source='unknown'（P0-4 之前的库）不受影响；
    - user / system / feedback 来源不受影响。

    挂点在 _relevance_gate 之前：被拦内容不得充当联想锚点（否则拦了本体、
    放了影子——它照样通过 anchored 拉起一批联想命中进上下文）。
    """
    return [h for h in hits
            if not (h.kind == "episodic"
                    and h.meta.get("source") == "assistant"
                    and h.meta.get("green"))]


def _fts_ok(hit: RetrievalHit, query: str) -> bool:
    """FTS 腿放行条件：至少一个内容 bigram（停用词不算）。

    曾试过一律 >=2，但「识图大图要怎么处理」对「识图前先把图片压到 1MB」
    这类合法经验命中只有「识图」一个内容 bigram，会被误杀；下限取 1，
    空词（是谁/什么/我的）由 settings.INJECT_STOP_BIGRAMS 挡掉。
    """
    if not hit.meta.get("fts"):
        return False
    if not settings.INJECT_FTS_CONTENT_FLOOR or not query:
        return True
    return _content_bigram_overlap(query, hit.text) >= settings.INJECT_FTS_MIN_CONTENT_BIGRAMS


def _env_state_noise(hit: RetrievalHit, query: str) -> bool:
    """env_state 是「某实体当前状态的快照」，不是概念；没有词面命中就是噪声。

    实测 2026-11-24：一句「本机 node 版本」会把 3 条 python env_state（置信度 1.00）
    一起注入，因为融合分里置信度是常量底盘、向量又够门槛；这类事实与提问毫无词面
    交集，却挤占了本应给探针实测的槽位。只对 env_state 收紧（FTS 关键词命中才
    放行），lesson/practice 等带推理内容的事实不受影响。
    """
    text = hit.text or ""
    # 命令/工具输出转存同样只按词面命中放行：「命令 python --version 退出码 0」这类
    # 记录只有被问到对应关键词时才有价值，向量相似会把它们搭到任何「本机…」提问上。
    telemetry = ("退出码 " in text) or text.startswith("命令 ")
    return ("env_state" in text or telemetry) and not _fts_ok(hit, query)


def _relevance_gate(hits: list[RetrievalHit], query: str = "") -> list[RetrievalHit]:
    """B3 注入相关性门槛：不够相关的直接命中不进上下文，寒暄轮自动只剩 working。

    动机（用户架构方向原话）：「自动注入前的筛选才是关键：只注入高相关/高唤醒/
    未过时的事实，否则挤占上下文窗口」。实测翻车形态：一句「你好！」被注入 8 条
    长期记忆，大半不相关——根因有二：①融合分 0.6×向量+0.4×置信度里置信度是
    常量底盘，高置信事实无论相关与否都能进 top_k；②联想通道的分数是激活值
    （hub 实体趋近 1.0）不是相关度，hub 成员两跳扩散后全员搭车。

    检索返回的噪声候选照常存在（retriever 口径零变化，E7 用 uncertain 表达「自知
    不可信」），但把它们拼进提示词是循环场景特有的代价——注入是唯一每轮自动发生
    的读路径，筛选只能落在这里。保留条件：

    - working 绕过：当下上下文永远是相关的；
    - procedural 绕过：技能带出跟随触发词而非相关度（bigram 覆盖 >0 才出，本身
      就是显式词汇证据，同 FTS 的豁免理由；E8 亦据此豁免其 uncertain）；
    - episodic/semantic 直接命中：meta.fts（FTS 关键词命中=显式词汇证据，措辞
      不同但同题的损失由关键词通道兜底）**或** meta.vec ≥ 当前后端档位值
      （_inject_vec_floor）；
    - 联想命中（meta.associated）：有直接命中过门槛才保留（E4 语义不变），零锚点
      则全部不注入——没有相关锚点就没有联想的意义。寒暄降级由此自动成立：零条
      直接命中过门槛 → 联想连坐丢弃，注入只剩 working，无需专门的寒暄检测器。
      P1-5 连坐豁免：带 meta.alias_seed 的联想命中单独放行——别名是「查询词与
      实体名的字面重叠」（P1-3 检索侧只给这路实体打标），证据强度等价 FTS 命中
      （显式词汇证据，同上 FTS 的豁免理由），不需要再借直接命中作锚。其余联想
      命中（含 meta.episodic_anchor——情景文本是另一条记忆的措辞，不构成对本
      查询的词汇证据）连坐语义原样。

    保持入参顺序不变（两遍扫描：先裁决锚点，再按原序筛选）。
    """
    floor = _inject_vec_floor()
    anchored = any(
        h.kind in ("episodic", "semantic") and not h.meta.get("associated")
        and not _env_state_noise(h, query)
        and (_fts_ok(h, query) or h.meta.get("profile") or h.meta.get("status")
             or h.meta.get("vec", 0.0) >= floor)
        for h in hits)
    kept: list[RetrievalHit] = []
    for h in hits:
        if h.meta.get("associated"):
            # P1-5 连坐豁免：alias_seed 命中自带词汇证据，不看 anchored（有锚点时
            # 它们本就保留，两种条件取并集语义一致）
            if anchored or h.meta.get("alias_seed"):
                kept.append(h)
        elif (h.kind in ("working", "procedural") or h.meta.get("profile")
              or h.meta.get("status")
              or _fts_ok(h, query) or h.meta.get("vec", 0.0) >= floor):
            if not _env_state_noise(h, query):
                kept.append(h)
        # 其余（无 FTS、向量不达标的直接命中）：不够相关，不注入
    return kept


def _trim_working(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """压掉超名额的工作记忆命中（其余通道原样保留，顺序不变）。"""
    kept: list[RetrievalHit] = []
    working = 0
    for h in hits:
        if h.kind == "working":
            working += 1
            if working > settings.AGENT_WORKING_INJECT_LIMIT:
                continue
        kept.append(h)
    return kept
