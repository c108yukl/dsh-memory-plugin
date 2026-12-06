"""情景记忆仓储：具体事件的存取、检索与状态流转。"""
from __future__ import annotations

import json

from memagent import settings
from memagent.core.clock import now_iso
from memagent.core.domain import EpisodicMemory
from memagent.storage import full_text
from memagent.storage.base import BaseRepo
from memagent.storage.vector_search import VectorSearch, decode_embedding, encode_embedding


class EpisodicMemoryRepo(BaseRepo):
    def __init__(self, conn, audit):
        super().__init__(conn, audit)
        self._vectors = VectorSearch(conn, "episodic")

    def add(self, mem: EpisodicMemory) -> int:
        cur = self.conn.execute(
            """INSERT INTO episodic (summary, context, action, outcome, goal, cause, fix, lesson,
               importance, created_at, access_count, last_access_at, strength, status,
               embedding, embedding_blob, source_ids, summarized_by, is_summary, arousal,
               category, source, digest, shadowed_values)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (mem.summary, mem.context, mem.action, mem.outcome, mem.goal, mem.cause,
             mem.fix, mem.lesson, mem.importance, mem.created_at or now_iso(),
             mem.access_count, mem.last_access_at, mem.strength, mem.status,
             json.dumps(mem.embedding), encode_embedding(mem.embedding),
             json.dumps(mem.source_ids), mem.summarized_by, int(mem.is_summary),
             mem.arousal, mem.category, mem.source, mem.digest,
             json.dumps(mem.shadowed_values, ensure_ascii=False)),
        )
        mem.id = cur.lastrowid
        self.conn.commit()
        self.audit("episodic", mem.id, "create", mem.summary[:60])
        return mem.id

    def get(self, mem_id: int) -> EpisodicMemory | None:
        row = self.conn.execute("SELECT * FROM episodic WHERE id=?", (mem_id,)).fetchone()
        return self._from_row(row) if row else None

    def count(self, status: str = "active") -> int:
        """某状态的情景记忆条数（SQL COUNT，不拉行）。

        浏览页与头部统计只要个数：fetch(limit=10**9) + len() 会把整表构造出来再丢掉，
        调用频率却是「每次刷新」。
        """
        row = self.conn.execute(
            "SELECT COUNT(*) FROM episodic WHERE status=?", (status,)).fetchone()
        return int(row[0]) if row else 0

    def fetch(self, status: str = "active", limit: int = 1000) -> list[EpisodicMemory]:
        rows = self.conn.execute(
            "SELECT * FROM episodic WHERE status=? ORDER BY id DESC LIMIT ?", (status, limit)).fetchall()
        return [self._from_row(r) for r in rows]

    def access_rows(self, summary: str, memory_id: int | None = None):
        """Current strength inputs for a direct hit or its working-memory equivalent."""
        if memory_id is None:
            predicate, params = "status='active' AND summary=?", (summary,)
        else:
            where, statuses = full_text.eligible("episodic")
            predicate, params = f"id=? AND summary=? AND {where}", (memory_id, summary, *statuses)
        return self.conn.execute(
            "SELECT id, importance, arousal, category, access_count FROM episodic memory "
            f"WHERE {predicate} ORDER BY id DESC", params).fetchall()

    def record_access(self, memory_id: int, at: str, strength: float) -> None:
        self.conn.execute(
            "UPDATE episodic SET access_count=access_count+1, last_access_at=?, strength=? WHERE id=?",
            (at, strength, memory_id))
        self.conn.commit()

    def update(self, mem: EpisodicMemory) -> None:
        self.conn.execute(
            """UPDATE episodic SET summary=?, context=?, action=?, outcome=?, goal=?, cause=?, fix=?,
               lesson=?, importance=?, access_count=?, last_access_at=?, strength=?, status=?,
               embedding=?, embedding_blob=?, source_ids=?, summarized_by=?, is_summary=?,
               arousal=?, category=?, source=?, digest=?, shadowed_values=?
               WHERE id=?""",
            (mem.summary, mem.context, mem.action, mem.outcome, mem.goal, mem.cause,
             mem.fix, mem.lesson, mem.importance, mem.access_count, mem.last_access_at,
             mem.strength, mem.status, json.dumps(mem.embedding),
             encode_embedding(mem.embedding), json.dumps(mem.source_ids),
             mem.summarized_by, int(mem.is_summary), mem.arousal, mem.category,
             mem.source, mem.digest,
             json.dumps(mem.shadowed_values, ensure_ascii=False), mem.id),
        )
        self.conn.commit()

    def set_status(self, mem_id: int, status: str, *, summarized_by: int | None = None) -> None:
        self.conn.execute(
            "UPDATE episodic SET status=?, summarized_by=COALESCE(?, summarized_by) WHERE id=?",
            (status, summarized_by, mem_id))
        self.conn.commit()
        self.audit("episodic", mem_id, f"status->{status}")

    def search_fts(self, query: str, limit: int = 20) -> list[tuple[int, float]]:
        return full_text.search(self.conn, "episodic", query, limit)

    def recall_provenance(self, ids: set[int]) -> dict[int, str]:
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        return dict(self.conn.execute(f"SELECT id, created_at FROM episodic WHERE id IN ({marks})", tuple(ids)))

    def recall_candidates(self, ids: list[int]) -> dict[int, EpisodicMemory]:
        """Read only the ranking fields for this bounded set of candidates."""
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        where, statuses = full_text.eligible("episodic")
        rows = self.conn.execute(
            "SELECT id, summary, importance, strength, created_at, source, category, shadowed_values "
            f"FROM episodic memory WHERE id IN ({marks}) AND {where}", (*ids, *statuses))
        result = {}
        for row in rows:
            fields = dict(row)
            fields["shadowed_values"] = json.loads(fields["shadowed_values"] or "[]")
            result[row["id"]] = EpisodicMemory(**fields)
        return result

    def cosine_search(self, vec: list[float], limit: int = 20) -> list[tuple[int, float]]:
        return self._vectors.search(vec, limit)

    @staticmethod
    def _from_row(row) -> EpisodicMemory:
        keys = row.keys()
        return EpisodicMemory(
            id=row["id"], summary=row["summary"], context=row["context"],
            action=row["action"], outcome=row["outcome"],
            goal=row["goal"] if "goal" in keys and row["goal"] else "",
            cause=row["cause"] if "cause" in keys and row["cause"] else "",
            fix=row["fix"] if "fix" in keys and row["fix"] else "",
            lesson=row["lesson"] if "lesson" in keys and row["lesson"] else "",
            importance=row["importance"],
            created_at=row["created_at"], access_count=row["access_count"],
            last_access_at=row["last_access_at"], strength=row["strength"],
            status=row["status"], embedding=decode_embedding(row["embedding_blob"] or row["embedding"]),
            source_ids=json.loads(row["source_ids"]) if "source_ids" in keys and row["source_ids"] else [],
            summarized_by=row["summarized_by"] if "summarized_by" in keys else 0,
            is_summary=bool(row["is_summary"]) if "is_summary" in keys else False,
            arousal=row["arousal"] if "arousal" in keys else 0.0,
            category=row["category"] if "category" in keys and row["category"] else "",
            source=row["source"] if "source" in keys and row["source"] else "",
            digest=row["digest"] if "digest" in keys and row["digest"] else "",
            shadowed_values=(json.loads(row["shadowed_values"])
                             if "shadowed_values" in keys and row["shadowed_values"] else []))
