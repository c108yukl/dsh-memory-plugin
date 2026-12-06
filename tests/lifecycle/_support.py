"""生命周期测试共用夹具：临时事实写入、备份清单校验、备份「恢复」到空目录。

边界（task-12）：
- 全部操作只发生在调用方给的 tempfile 目录；本模块不读不写 settings.DATA_DIR。
- 「恢复」严格模拟文档里的手工步骤：只把备份产物复制回一个空目录，没有在线
  一键恢复接口——恢复是破坏性操作，故意保持手工、需要人确认。
- 事实嵌入走测试包全局打桩的确定性哈希嵌入（tests/_stubs.py），不联网。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

from memagent import settings
from memagent.consolidation.conflict_resolver import store_fact_with_conflict_check
from memagent.core.clock import now_iso
from memagent.core.domain import EpisodicMemory, SemanticFact
from memagent.core.vectors import hash_embed
from memagent.retrieval import retrieve


def embed_text(text: str) -> list[float]:
    return hash_embed(text, settings.EMBED_FALLBACK_DIM)


def write_episode(store, summary: str, *, source: str = "user",
                  importance: float = 0.6, strength: float = 0.5) -> int:
    """写一条情景记忆并返回 id（可作事实的 source_event_ids 溯源）。"""
    return store.episodic.add(EpisodicMemory(
        summary=summary, importance=importance, created_at=now_iso(),
        strength=strength, source=source, embedding=embed_text(summary)))


def write_fact(store, entity: str, relation: str, value: str, *, confidence: float = 0.9,
               source: str = "explicit", episode_text: str | None = None,
               embedding_text: str | None = None) -> dict:
    """像 pipeline 一样写一条事实：先落来源情景，再带 source_event_ids 写事实。

    显式源（source="explicit"）同键新值会自动取代旧版，旧版 status=superseded、
    superseded_by 指向新版，并把来源情景的旧值写进 shadowed_values——这正是
    生命周期测试要验证的「撤回但可回查」语义。
    """
    episode_id = write_episode(store, episode_text) if episode_text else 0
    fact = SemanticFact(
        entity=entity, relation=relation, value=value, confidence=confidence,
        valid_from=now_iso(),
        embedding=embed_text(embedding_text or episode_text or f"{entity} {relation} {value}"),
        source_event_ids=[episode_id] if episode_id else [])
    outcome = store_fact_with_conflict_check(store, fact, source=source)
    return {"fact_id": outcome["fact_id"], "episode_id": episode_id,
            "action": outcome["action"], "superseded": outcome.get("superseded", [])}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(case, manifest: dict) -> None:
    """断言备份清单自洽：文件存在、大小/sha256 对得上、integrity=ok、计数是整数。"""
    case.assertTrue(os.path.isfile(manifest["manifest_path"]), "清单文件必须落盘")
    case.assertTrue(manifest["files"], "至少有一个备份产物")
    with open(manifest["manifest_path"], encoding="utf-8") as fh:
        on_disk = json.load(fh)
    case.assertEqual(on_disk["tag"], manifest["tag"])
    case.assertEqual(len(on_disk["files"]), len(manifest["files"]))
    for file_info, disk_info in zip(manifest["files"], on_disk["files"]):
        path = file_info["path"]
        case.assertTrue(os.path.isfile(path), f"备份文件不存在: {path}")
        case.assertEqual(os.path.getsize(path), file_info["bytes"], "文件大小与清单不符")
        case.assertEqual(sha256_file(path), file_info["sha256"], "sha256 与清单不符")
        case.assertEqual(file_info["sha256"], disk_info["sha256"], "落盘清单与返回值不一致")
        case.assertEqual(file_info["integrity"], "ok", "SQLite integrity_check 必须为 ok")
        case.assertIsInstance(file_info["counts"], dict)
        case.assertTrue(file_info["counts"], "核心表计数不能为空")


def restore_backup(manifest: dict, dest_dir: str) -> dict:
    """把备份产物复制到一个空目录（模拟停服后手工覆盖 memory.db）。

    返回 {"memory": 路径, "sessions": 路径或 None}。备份产物已切到 DELETE
    journal，是单文件可独立打开的归档件；复制后即可直接交给 SqliteStore。
    """
    os.makedirs(dest_dir, exist_ok=True)
    out = {"memory": os.path.join(dest_dir, "memory.db"), "sessions": None}
    for file_info in manifest["files"]:
        if file_info["name"] == "memory":
            shutil.copy2(file_info["path"], out["memory"])
        elif file_info["name"] == "sessions":
            out["sessions"] = os.path.join(dest_dir, "sessions.db")
            shutil.copy2(file_info["path"], out["sessions"])
    if not os.path.isfile(out["memory"]):
        raise AssertionError("备份清单里没有 memory 产物，无法恢复")
    return out


def retrievable_hits(store, query: str, top_k: int = 10) -> list[tuple[str, int]]:
    """只读检索（boost_access=False），返回 (kind, id) 列表——不写回、不改库。"""
    return [(hit.kind, hit.id) for hit in
            retrieve(store, query, top_k=top_k, boost_access=False)]


def active_values(store, entity: str | None = None) -> list[str]:
    facts = (store.semantic.active_facts_of(entity) if entity
             else store.semantic.fetch(status="active", limit=10 ** 9))
    return [fact.value for fact in facts]


def fact_audit_rows(store, fact_id: int) -> list[tuple[str, str]]:
    rows = store.conn.execute(
        "SELECT action, detail FROM meta WHERE memory_type='semantic' AND memory_id=?"
        " ORDER BY id", (fact_id,)).fetchall()
    return [(row["action"], row["detail"] or "") for row in rows]


def vcs_payload_values(store, table: str = "semantic") -> list[str]:
    """VCS 历史里出现过的所有 value（before/after 两侧），用于证明历史是另一份副本。"""
    values: list[str] = []
    for row in store.conn.execute(
            "SELECT before_json, after_json FROM vcs_version WHERE table_name=?", (table,)):
        for raw in (row["before_json"], row["after_json"]):
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("value"):
                values.append(str(payload["value"]))
    return values
