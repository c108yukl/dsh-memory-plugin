"""负知识 / 踩坑指纹：把「已经被坑过一次」的事实做成可精确命中的索引。

分两层：
- extract：纯函数，从文本抽确定性指纹（不依赖向量，离线可用）；
- store：trap_index（独立 FTS5 表）的构建与命中查询。

典型用法（写入侧在整理任务里跑一次 build，读取侧在注入前跑 match）：

    from memagent.traps import build, match
    build(store.conn)                     # 用当前规则全量重建
    hits = match(store.conn, user_input)  # [{"fact_id","fingerprint","summary"}]

设计取舍见 extract.py / store.py 顶部 docstring：指纹不依赖向量（精确、可解释、
离线可用），索引全量重建（规则演进时一致性优先）。
"""
from .extract import extract_fingerprints
from .store import (LESSON_RELATIONS, MAX_PER_FACT, SUMMARY_MAX, TRAP_DDL,
                    build, ensure, match)

__all__ = ["extract_fingerprints", "build", "match", "ensure", "TRAP_DDL",
           "LESSON_RELATIONS", "MAX_PER_FACT", "SUMMARY_MAX"]
