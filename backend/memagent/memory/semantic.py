"""语义记忆仓储：事实三元组的存取、去重、冲突检测与失效。"""
from __future__ import annotations

import json

from memagent import settings
from memagent.core.clock import now_iso
from memagent.core.domain import SemanticFact
from memagent.storage import full_text
from memagent.storage.base import BaseRepo
from memagent.storage.vector_search import VectorSearch, decode_embedding, encode_embedding

_DEFAULT_FETCH_LIMIT = 2000


def _event_id_set(raw) -> set[int]:
    """把 source_event_ids 的宽松表示（JSON 串 / list / 空）收敛成 int 集合。

    坏数据一律按「无来源信息」处理（空集）：宁可让证据按旧口径 +1，也不能因解析
    异常让一次真实观测被静默吞掉（写侧少记证据是本任务要修的错，不是要造的错）。
    """
    if not raw:
        return set()
    try:
        values = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return set()
    ids: set[int] = set()
    try:
        for value in values:
            try:
                ids.add(int(value))
            except (TypeError, ValueError):
                continue
    except TypeError:
        return set()
    return ids


def _incoming_event_ids(fact: SemanticFact) -> set[int]:
    return _event_id_set(fact.source_event_ids)


class SemanticMemoryRepo(BaseRepo):
    def __init__(self, conn, audit):
        super().__init__(conn, audit)
        self._vectors = VectorSearch(conn, "semantic")

    def upsert(self, fact: SemanticFact) -> tuple[int, bool]:
        """存在相同 (entity, relation, value) 且未失效的记录则累计证据，否则插入。
        返回 (id, 是否新建)。已存在分支不覆盖 embedding（回填走 update_embedding）。

        数据库触发器按状态维护全文索引，待裁决的冲突在候选截断前过滤。

        证据幂等（本任务）：evidence_count 只统计**独立观测**。同一条 source_event_id
        重放（重试、崩溃恢复、同一 episode 再抽一次）不增加证据；只有出现新的
        source_event_id 才算一次独立观测。没有来源信息（空 source_event_ids，存量/
        蒸馏路径）无法区分重放与真实观测，沿用旧口径 +1——这是刻意的兼容边界，
        真实写入入口（pipeline）恒带 [episodic_id]，不在此列。

        last_verified_at 只在「新增独立证据」时刷新；valid_from 是版本链起点，续证
        绝不改它（生效时间 ≠ 最后验证时间，见 SemanticFact docstring）。
        """
        row = self.conn.execute(
            "SELECT id, status, evidence_count, source_event_ids, validity_context, "
            "last_verified_at FROM semantic "
            "WHERE entity=? AND relation=? AND value=? AND status IN ('active','pending')",
            (fact.entity, fact.relation, fact.value)).fetchone()
        if row:
            existing_ids = _event_id_set(row["source_event_ids"])
            incoming_ids = _incoming_event_ids(fact)
            new_ids = incoming_ids - existing_ids
            merged_ids = sorted(existing_ids | incoming_ids)
            # 独立证据判定：带来源的写入只有「有新增事件」才是新观测；空来源走旧口径。
            # 这样同源重放不会把 1 条证据放大成 N 条（联想激活 base 的输入，错一次会被
            # 反复放大），而无法证明是新观测的存量路径行为逐位不变。
            new_evidence = bool(new_ids) or not incoming_ids
            evidence = row["evidence_count"] + (1 if new_evidence else 0)
            last_verified = (now_iso() if new_evidence
                             else row["last_verified_at"] or "")
            # P2-2：条件上下文只在来值非空时才覆盖（防御式，同 P0-4 source 的写法）——
            # 离线/显式等不产 vc 的路径续证时不得抹掉既有条件限定；来值非空 = 同一
            # 事实最新一次观测携带的条件（「雨云不可靠，除非配了 S3 备份」的更新版）
            vc = fact.validity_context or row["validity_context"] or ""
            self.conn.execute(
                "UPDATE semantic SET confidence=?, valid_to='', evidence_count=?, "
                "source_event_ids=?, validity_context=?, last_verified_at=? WHERE id=?",
                (max(fact.confidence, self._read_confidence(row["id"])),
                 evidence, json.dumps(merged_ids), vc, last_verified, row["id"]))
            self.conn.commit()
            self.audit("semantic", row["id"],
                       "renew" if new_evidence else "renew_replay",
                       f"{fact.entity} {fact.relation} {fact.value} "
                       f"evidence+{1 if new_evidence else 0}"
                       + ("" if new_evidence else "（同源重放，不计独立证据）"))
            return row["id"], False
        cur = self.conn.execute(
            "INSERT INTO semantic (entity, relation, value, confidence, valid_from, valid_to, "
            "conflict_note, embedding, embedding_blob, status, raw_entity, raw_value, superseded_by, "
            "evidence_count, source_event_ids, hit_count, validity_context, last_verified_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (fact.entity, fact.relation, fact.value, fact.confidence, fact.valid_from or now_iso(),
             fact.valid_to, fact.conflict_note, json.dumps(fact.embedding), encode_embedding(fact.embedding), fact.status,
             fact.raw_entity or fact.entity, fact.raw_value or fact.value, fact.superseded_by,
             fact.evidence_count, json.dumps(fact.source_event_ids), fact.hit_count,
             fact.validity_context,
             # 新建行 = 刚刚观测到，验证时间就是现在；显式给值（导入历史）则尊重来值。
             # 绝不把 valid_from 抄进来冒充验证时间。
             fact.last_verified_at or now_iso()))
        self.conn.commit()
        self.audit("semantic", cur.lastrowid, "create", f"{fact.entity} {fact.relation} {fact.value}")
        return cur.lastrowid, True

    def _read_confidence(self, fact_id: int) -> float:
        row = self.conn.execute("SELECT confidence FROM semantic WHERE id=?", (fact_id,)).fetchone()
        return row["confidence"] if row else 0.0

    def renew_variant(self, fact_id: int, fact: SemanticFact, similarity: float = 0.0) -> None:
        """近义措辞变体续证（V1.6.2 相似度预去重）：新观测与既有事实几乎同义但 value
        字符串不同——不建新行、不挂冲突，只累计证据。与 upsert 的 renew 分支互补
        （renew 按 (entity,relation,value) 精确匹配，这里按嵌入相似度匹配后由调用方触发）：
        confidence 取 max、source_event_ids 并集合并（保留溯源）、last_verified_at 刷新；
        不覆盖 value/embedding/FTS——旧表达继续代表该事实。审计 action=renew_variant，
        detail 含触发相似度，可溯源。

        证据幂等同 upsert：同源事件重放不 +1（这是同一条观测的另一次措辞抽取，不是
        第二次独立观测），只有新增 source_event_id 或来源未知（空）才 +1。
        """
        row = self.conn.execute(
            "SELECT evidence_count, source_event_ids, last_verified_at FROM semantic WHERE id=?",
            (fact_id,)).fetchone()
        if not row:
            return
        existing_ids = _event_id_set(row["source_event_ids"])
        incoming_ids = _incoming_event_ids(fact)
        new_ids = incoming_ids - existing_ids
        merged_ids = sorted(existing_ids | incoming_ids)
        new_evidence = bool(new_ids) or not incoming_ids
        self.conn.execute(
            "UPDATE semantic SET confidence=?, evidence_count=?, source_event_ids=?, "
            "last_verified_at=? WHERE id=?",
            (max(fact.confidence, self._read_confidence(fact_id)),
             row["evidence_count"] + (1 if new_evidence else 0), json.dumps(merged_ids),
             now_iso() if new_evidence else (row["last_verified_at"] or ""), fact_id))
        self.conn.commit()
        self.audit("semantic", fact_id, "renew_variant",
                   f"{fact.entity} {fact.relation} {fact.value} sim={similarity:.3f} "
                   f"evidence+{1 if new_evidence else 0}"
                   + ("" if new_evidence else "（同源重放，不计独立证据）"))

    def find_same_key(self, entity: str, relation: str, value: str) -> SemanticFact | None:
        """同键（(entity, relation, value) 三元组全同）且未失效（active/pending）的既有行。

        B1 跨键吸收的前置探测：命中说明本次写入将走 upsert 的 renew 续证分支，
        不得被跨键吸收劫持（同键路径语义原样，见 conflict_resolver._store_fact）。
        查询口径与 upsert 的已存在分支完全一致。
        """
        row = self.conn.execute(
            "SELECT * FROM semantic WHERE entity=? AND relation=? AND value=? "
            "AND status IN ('active','pending') LIMIT 1",
            (entity, relation, value)).fetchone()
        return self._from_row(row) if row else None

    def absorb_into(self, keeper_id: int, incoming_confidence: float, detail: str = "",
                    source_event_ids: list[int] | None = None) -> None:
        """跨键近重复合并（B1 写入侧吸收）：新观测与既有 active 事实几乎同义但落在
        不同的 (entity, relation) 键下——不建新行，证据并入 keeper。与 renew_variant
        （同键近义措辞续证）互补：那按同键相似度匹配，这里跨键、由调用方触发。
        confidence 取 max；value/embedding/FTS 全部不动——keeper 的既有表达继续代表
        该事实，value 未变则 FTS 索引无需同步。

        溯源与验证时间随证据一起并入：source_event_ids 取并集（此前吸收会丢掉来值的
        来源，版本链上「这条证据从哪来」断裂）、last_verified_at 在有新增独立证据时
        刷新。证据幂等同 upsert：同源事件重放不 +1。审计 action=dedupe_absorb，
        detail 摘要来值的 entity/relation/value，可溯源「这条证据从哪个键并进来」。
        """
        row = self.conn.execute(
            "SELECT evidence_count, confidence, source_event_ids, last_verified_at "
            "FROM semantic WHERE id=?", (keeper_id,)).fetchone()
        if not row:
            return
        existing_ids = _event_id_set(row["source_event_ids"])
        incoming_ids = _event_id_set(source_event_ids)
        new_ids = incoming_ids - existing_ids
        merged_ids = sorted(existing_ids | incoming_ids)
        new_evidence = bool(new_ids) or not incoming_ids
        self.conn.execute(
            "UPDATE semantic SET confidence=?, evidence_count=?, source_event_ids=?, "
            "last_verified_at=? WHERE id=?",
            (max(incoming_confidence, row["confidence"]),
             row["evidence_count"] + (1 if new_evidence else 0),
             json.dumps(merged_ids),
             now_iso() if new_evidence else (row["last_verified_at"] or ""), keeper_id))
        self.conn.commit()
        self.audit("semantic", keeper_id, "dedupe_absorb",
                   detail + ("" if new_evidence else "（同源重放，不计独立证据）"))

    def bump_evidence(self, fact_id: int, delta: int) -> None:
        """证据并入（B1 存量治理）：把被吸收记录的 evidence_count 整体加到 keeper。
        每份记录都是一次独立真实观测，求和合理；evidence 进联想激活 base 有 log 封顶
        （FREQ_ACCESS_CAP），合并不会让激活失控。只动 evidence_count——confidence
        与 status 由 keeper 选择规则与 expire/set_status 各自负责，互不代偿。
        """
        self.conn.execute(
            "UPDATE semantic SET evidence_count=evidence_count+? WHERE id=?", (delta, fact_id))
        self.conn.commit()

    def touch_confidence(self, fact_id: int, confidence: float) -> None:
        """只更新置信度（E6 检索再巩固专用）：不动 evidence_count/embedding/FTS/审计。

        检索不是新证据——evidence_count 只由真实写入观测累积。此前 _reinforce 走
        upsert 续证路径，每次检索除 confidence+0.02 外还 evidence+1，而 evidence 又是
        联想激活 base 的输入，构成「检索放大证据、证据抬高激活」的自增强回路。
        对既有调用方零影响：upsert 语义不变，本方法是纯新增通道。
        """
        self.conn.execute("UPDATE semantic SET confidence=? WHERE id=?", (confidence, fact_id))
        self.conn.commit()

    def bump_hit_count(self, fact_id: int) -> int:
        """试用期命中计数 +1，返回累计值（V1.7 P1 转正通道的度量，D3 取绝对次数）。

        与 evidence_count 严格分开、互不代偿：evidence 是「真实观测到几次」
        （写入侧 renew 累积，进联想激活 base），hit_count 是「被想起几次」
        （检索侧累积，只喂转正判定）。混用会重蹈 E6 的自增强回路——检索放大
        证据、证据抬高激活。故本方法只动 hit_count：不改 confidence（由
        _reinforce 的 touch_confidence 负责）、不动 FTS、不写审计（审计由调用
        方按语义记 probation_hit / promote，便于分口径统计转正漏斗）。
        """
        self.conn.execute("UPDATE semantic SET hit_count=hit_count+1 WHERE id=?", (fact_id,))
        self.conn.commit()
        row = self.conn.execute("SELECT hit_count FROM semantic WHERE id=?", (fact_id,)).fetchone()
        return row["hit_count"] if row else 0

    def demote_confidence(self, fact_id: int, delta: float,
                          floor: float | None = None) -> float | None:
        """置信度按增量下调（带下限保护）：E6 干扰降权（RIF / 线索过载）的共用写通道。

        只动 confidence——不改 status、不删行、不动版本链（valid_from/valid_to）；
        已在下限处不动作（返回 None），抑制可被写入观测（renew 续证）反转。
        """
        if floor is None:
            floor = settings.RIF_CONF_FLOOR
        current = self._read_confidence(fact_id)
        target = max(floor, round(current + delta, 4))
        if target >= current:  # 已在下限：不再动作，保持幂等可审计
            return None
        self.conn.execute("UPDATE semantic SET confidence=? WHERE id=?", (target, fact_id))
        self.conn.commit()
        return target

    def active_competitors(self, entities: set[str]):
        """Only IDs and confidence are needed for retrieval-induced forgetting."""
        names = sorted(entities)
        for start in range(0, len(names), 400):
            batch = names[start:start + 400]
            marks = ",".join("?" for _ in batch)
            yield from self.conn.execute(
                f"SELECT id, entity, confidence FROM semantic WHERE status='active' AND entity IN ({marks}) "
                "ORDER BY id DESC", batch)

    def active_facts_of(self, entity: str) -> list[SemanticFact]:
        """某实体（精确匹配，别名归一由调用方负责）的全部 active 事实。"""
        rows = self.conn.execute(
            "SELECT * FROM semantic WHERE entity=? AND status='active' ORDER BY valid_from, id",
            (entity,)).fetchall()
        return [self._from_row(r) for r in rows]

    def apply_cue_overload(self, entity: str) -> list[int]:
        """线索过载降权（E6 写入侧预防）：该实体 active 事实数超过 CUE_OVERLOAD_N 时，
        最旧（valid_from 最早）的 active 事实降 CUE_OVERLOAD_PENALTY，每超一条降一条。

        同一实体挂靠事实过多 = 检索线索区分度下降（cue overload，经典干扰论遗忘），
        先降权最旧者而非删除——confidence 跌到遗忘阈值以下自然走归档管线。
        审计记 cue_overload，可溯源。返回被降权的事实 id 列表（未过载返回空）。
        """
        facts = self.active_facts_of(entity)
        excess = len(facts) - settings.CUE_OVERLOAD_N
        demoted: list[int] = []
        for fact in facts[:max(0, excess)]:
            target = self.demote_confidence(fact.id, -settings.CUE_OVERLOAD_PENALTY)
            if target is not None:
                demoted.append(fact.id)
                self.audit("semantic", fact.id, "cue_overload",
                           f"{entity} active={len(facts)}>{settings.CUE_OVERLOAD_N} "
                           f"{fact.confidence:.2f}->{target:.2f}")
        return demoted


    def find_conflicts(self, entity: str, relation: str, value: str) -> list[SemanticFact]:
        """同一实体同一关系下，value 不同的活跃事实（即潜在冲突）。"""
        rows = self.conn.execute(
            "SELECT * FROM semantic WHERE entity=? AND relation=? AND value<>? AND status='active'",
            (entity, relation, value)).fetchall()
        return [self._from_row(r) for r in rows]

    def expire(self, fact_id: int, note: str = "", superseded_by: int = 0,
               status: str = "archived") -> None:
        """事实失效：记录失效时间与原因；被取代时 status='superseded' 并指向新版本。

        P0-3/9.2.1：被取代时回写来源情景——若该 episode 派生的所有语义事实都已失效，
        整条 episode 置 superseded；否则只把本条旧值写进 shadowed_values，原文保留。
        这样「原文可检索」与「旧值不复辟」不再互相矛盾：原文还在，但注入侧会标注
        哪一部分已被后续更新取代。
        """
        row = self.conn.execute(
            "SELECT entity, relation, value, source_event_ids FROM semantic WHERE id=?",
            (fact_id,)).fetchone()
        self.conn.execute(
            "UPDATE semantic SET valid_to=?, conflict_note=?, status=?, superseded_by=? WHERE id=?",
            (now_iso(), note, status, superseded_by, fact_id))
        if status == "superseded" and row is not None and settings.P0_3_SHADOW_ON_SUPERSEDE:
            self._shadow_source_episodes(row)
        self.conn.commit()
        self.audit("semantic", fact_id, status, note)

    def _shadow_source_episodes(self, fact_row) -> None:
        """P0-3/9.2.1：把旧值写回来源 episode 的 shadowed_values；全失效则置 superseded。"""
        try:
            source_ids = json.loads(fact_row["source_event_ids"] or "[]")
        except (TypeError, ValueError):
            return
        if not source_ids:
            return
        label = f"{fact_row['entity']} {fact_row['relation']}={fact_row['value']}"
        # 该 episode 是否还有别的有效事实（active/pending）——一次扫描，避免逐 episode 全表查
        valid_sources: set[int] = set()
        for (raw,) in self.conn.execute(
                "SELECT source_event_ids FROM semantic WHERE status IN ('active','pending')"):
            try:
                for ep_id in json.loads(raw or "[]"):
                    valid_sources.add(int(ep_id))
            except (TypeError, ValueError):
                continue
        for ep_id in source_ids:
            try:
                ep_id = int(ep_id)
            except (TypeError, ValueError):
                continue
            ep = self.conn.execute(
                "SELECT status, shadowed_values FROM episodic WHERE id=?", (ep_id,)).fetchone()
            if ep is None or ep["status"] in ("superseded", "deleted"):
                continue
            # 只有 folded（P0-3 回迁的历史原文）在「派生事实全失效」时才整体撤销；
            # active 是正在发生的事件流，不能因为一条偏好被更新就抹掉整段历史——
            # 对 active 只打 shadowed_values，注入时原文仍在、旧值有显式提示。
            if ep_id not in valid_sources and ep["status"] == "folded":
                self.conn.execute("UPDATE episodic SET status='superseded' WHERE id=?", (ep_id,))
                self.audit("episodic", ep_id, "shadowed->superseded", label)
                continue
            try:
                labels = json.loads(ep["shadowed_values"] or "[]")
            except (TypeError, ValueError):
                labels = []
            if label not in labels:
                labels.append(label)
                self.conn.execute(
                    "UPDATE episodic SET shadowed_values=? WHERE id=?",
                    (json.dumps(labels[-8:], ensure_ascii=False), ep_id))
                self.audit("episodic", ep_id, "shadowed_values+", label)

    def set_status(self, fact_id: int, status: str) -> None:
        self.conn.execute("UPDATE semantic SET status=? WHERE id=?", (status, fact_id))
        self.conn.commit()
        self.audit("semantic", fact_id, f"status->{status}")

    def fetch_history(self, entity: str, relation: str | None = None) -> list[SemanticFact]:
        """某实体（可选关系）的全部版本，按生效时间排序（含 superseded/archived/pending）。"""
        if relation:
            rows = self.conn.execute(
                "SELECT * FROM semantic WHERE entity=? AND relation=? ORDER BY valid_from, id",
                (entity, relation)).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM semantic WHERE entity=? ORDER BY relation, valid_from, id",
                (entity,)).fetchall()
        return [self._from_row(r) for r in rows]

    def get(self, fact_id: int) -> SemanticFact | None:
        row = self.conn.execute("SELECT * FROM semantic WHERE id=?", (fact_id,)).fetchone()
        return self._from_row(row) if row else None

    def count(self, status: str | None = "active") -> int:
        """某状态的语义事实条数；status 传 None/空串即全量计数（SQL COUNT，不拉行）。"""
        if status:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM semantic WHERE status=?", (status,)).fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) FROM semantic").fetchone()
        return int(row[0]) if row else 0

    def fetch(self, status: str = "active", limit: int = _DEFAULT_FETCH_LIMIT) -> list[SemanticFact]:
        rows = self.conn.execute(
            "SELECT * FROM semantic WHERE status=? ORDER BY id DESC LIMIT ?", (status, limit)).fetchall()
        return [self._from_row(r) for r in rows]

    def fetch_activation_facts(self) -> list[SemanticFact]:
        """Only the active fact fields used by the recall graph and associated hits."""
        rows = self.conn.execute(
            "SELECT id, entity, relation, value, confidence, evidence_count FROM semantic "
            "WHERE status='active' ORDER BY id DESC LIMIT ?", (_DEFAULT_FETCH_LIMIT,))
        return [SemanticFact(**dict(row)) for row in rows]

    def update_embedding(self, fact_id: int, embedding: list[float]) -> None:
        """仅更新嵌入（回填/换嵌入模型用）；upsert 的已存在分支不覆盖 embedding。"""
        self.conn.execute("UPDATE semantic SET embedding=?, embedding_blob=? WHERE id=?",
                          (json.dumps(embedding), encode_embedding(embedding), fact_id))
        self.conn.commit()

    def update_entity(self, fact_id: int, entity: str, relation: str, raw_entity: str) -> None:
        """实体归一迁移专用：只改实体标识，不动 value/valid 期（FTS 索引 value 无需更新）。"""
        self.conn.execute(
            "UPDATE semantic SET entity=?, relation=?, raw_entity=? WHERE id=?",
            (entity, relation, raw_entity, fact_id))
        self.conn.commit()
        self.audit("semantic", fact_id, "entity-resolved", f"->{entity}")

    def search_fts(self, query: str, limit: int = 20) -> list[tuple[int, float]]:
        return full_text.search(self.conn, "semantic", query, limit)

    def recall_provenance(self, ids: set[int]) -> dict[int, SemanticFact]:
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            "SELECT id, relation, CASE WHEN relation='rule' THEN value END AS value, "
            "CASE WHEN relation='rule' THEN source_event_ids END AS source_event_ids, "
            f"evidence_count, validity_context, last_verified_at FROM semantic WHERE id IN ({marks})",
            tuple(ids))
        result = {}
        for row in rows:
            fields = dict(row)
            fields["source_event_ids"] = json.loads(fields["source_event_ids"] or "[]")
            result[row["id"]] = SemanticFact(**fields)
        return result

    def recall_candidates(self, ids: list[int]) -> dict[int, SemanticFact]:
        """Read only the ranking fields for this bounded set of candidates."""
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        where, statuses = full_text.eligible("semantic")
        rows = self.conn.execute(
            "SELECT id, entity, relation, value, status, confidence, evidence_count, hit_count "
            f"FROM semantic memory WHERE id IN ({marks}) AND {where}", (*ids, *statuses))
        return {row["id"]: SemanticFact(**dict(row)) for row in rows}

    def cosine_search(self, vec: list[float], limit: int = 20, *,
                      exclude_disputed: bool = False) -> list[tuple[int, float]]:
        return self._vectors.search(vec, limit, exclude_disputed=exclude_disputed)

    @staticmethod
    def _from_row(row) -> SemanticFact:
        keys = row.keys()
        return SemanticFact(
            id=row["id"], entity=row["entity"], relation=row["relation"], value=row["value"],
            confidence=row["confidence"], valid_from=row["valid_from"], valid_to=row["valid_to"],
            conflict_note=row["conflict_note"], embedding=decode_embedding(row["embedding_blob"] or row["embedding"]),
            status=row["status"],
            raw_entity=row["raw_entity"] if "raw_entity" in keys else "",
            raw_value=row["raw_value"] if "raw_value" in keys else "",
            superseded_by=row["superseded_by"] if "superseded_by" in keys else 0,
            evidence_count=row["evidence_count"] if "evidence_count" in keys else 1,
            source_event_ids=json.loads(row["source_event_ids"]) if "source_event_ids" in keys and row["source_event_ids"] else [],
            hit_count=row["hit_count"] if "hit_count" in keys else 0,
            # 验证时间防御式读取：列不存在（旧结构行）按空串 = 未知，绝不回填 valid_from
            last_verified_at=(row["last_verified_at"]
                              if "last_verified_at" in keys else ""),
            # P2-2 防御式读取（同 P0-4）：列不存在（旧结构行）按空串 = 无条件限定
            validity_context=row["validity_context"] if "validity_context" in keys else "")
