# -*- coding: utf-8 -*-
"""记忆整理（cleanup）：批量把存量数据收敛干净的应用编排层。

用法::

    from memagent import cleanup
    cleanup.engine.normalize_entities(conn, apply=False)   # dry-run 只统计
    with vcs.transaction("整理", author="cleanup"):
        cleanup.engine.run_all(conn, apply=True)

五个批次的规则与安全边界见 engine.py 模块 docstring。本包是编排层（L4），
只写基表、不管事务；事务 / FTS 重建 / 备份由调用方（scripts/cleanup_memory.py）
负责。
"""
from . import engine
from .engine import (
    SET_RELATIONS,
    atomicize,
    classify_trust,
    dedupe,
    normalize_entities,
    normalize_entity_key,
    resolve_conflicts,
    run_all,
)

__all__ = [
    "engine",
    "SET_RELATIONS",
    "normalize_entities",
    "normalize_entity_key",
    "atomicize",
    "dedupe",
    "resolve_conflicts",
    "classify_trust",
    "run_all",
]
