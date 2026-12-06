"""测试期全局打桩 + 写盘保护（**两个导入模式都要生效**，见下）。

**为什么单独成模块（2026-09-16 查清的一个真问题）**：
文档里的全量命令是 `python -m unittest discover tests`。unittest 会按 `start_dir`
推导顶级目录：它把 `tests/` 当顶级目录、模块名变成 `unit.test_xxx` —— **`tests/__init__.py`
根本不会被执行**，于是「包级强制离线」这套打桩全部失效。后果不是报错，而是：
用例读宿主机 `.env` 的真 key 去探测/调用云端网关（本机 LM Studio 就开着），
表现为耗时随机膨胀、断言偶发失真，且「与代码无关」。

所以打桩代码搬到这里，由三个入口共同挂载：
  · `tests/__init__.py`            —— `-m unittest tests.unit.test_xxx`（顶级目录 = 仓库根）
  · `tests/unit/__init__.py`       —— `discover tests`（顶级目录 = tests/）
  · `tests/integration/__init__.py`
重复挂载用 `_APPLIED` 幂等，不会叠成两层 mock。
"""
from __future__ import annotations

import contextlib
import pathlib
from unittest import mock

from memagent import settings
from memagent.adapters import llm
from memagent.adapters.llm import models
from memagent.core.vectors import hash_embed

_APPLIED = False


def _guard_writes() -> None:
    """写盘保护：测试期间绝不允许把配置写进**真实仓库**的 .env / config/。

    血泪教训（2026-09-16）：根 .env 的路径来源从 settings.BASE_DIR 改成
    profiles.BASE_DIR（路径单点，便于隔离），而用例里 patch 的是 `settings.BASE_DIR`
    ——「我以为已经隔离到临时目录」的保存用例，实际把整份测试值写进了仓库的真实 .env，
    把用户配置改成了 `MEMAGENT_CLOUD_MODEL=new-model`。这类事故没有任何报错。

    所以这里加一道结构性防线：凡「目标路径落在真实仓库根之内」的写盘，测试期间一律直接
    报错，逼调用方去 patch profiles.BASE_DIR。目标被 patch 到临时目录时自然不在仓内。
    """
    from memagent import config_ops, profiles

    real_root = pathlib.Path(profiles.BASE_DIR).resolve()

    def _check(what: str, target: str) -> None:
        if not target:
            return
        try:
            resolved = pathlib.Path(target).resolve()
        except OSError:
            return
        if resolved == real_root or real_root in resolved.parents:
            raise AssertionError(
                f"测试试图把{what}写进真实仓库：{resolved}\n"
                "把 profiles.BASE_DIR patch 到临时目录再调用（见 test_profile.py）")

    def _target_of(name: str, args) -> str:
        if name == "save_env":
            return config_ops.target_path()
        try:                       # 名字非法时不越权判定：让被调函数自己去拒绝
            return config_ops.profile_path(args[0] if args else "")
        except ValueError:
            return ""

    for name in ("save_env", "create_profile", "delete_profile", "fill_profile"):
        original = getattr(config_ops, name)

        def wrapper(*args, __o=original, __n=name, **kwargs):
            _check("配置", _target_of(__n, args))
            return __o(*args, **kwargs)

        setattr(config_ops, name, wrapper)


@contextlib.contextmanager
def offline_mode():
    """兼容旧评测模块的离线上下文：包级打桩已挂，这里只保证幂等挂载。"""
    apply_offline_stubs()
    yield


def apply_offline_stubs() -> None:
    """强制离线确定性：LLM 三通道不可用 + 嵌入退哈希 + 模型发现不打网络。幂等。"""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    mock.patch.object(llm, "llm_available", return_value=False).start()
    mock.patch.object(llm, "maintenance_available", return_value=False).start()
    mock.patch.object(llm, "chat", return_value=None).start()
    mock.patch.object(llm, "maintenance_chat", return_value=None).start()
    mock.patch.object(llm, "local_chat", return_value=None).start()
    mock.patch.object(
        llm, "embed",
        side_effect=lambda t: hash_embed(t, settings.EMBED_FALLBACK_DIM)).start()
    mock.patch.object(
        llm, "embed_many",
        side_effect=lambda texts: [hash_embed(t, settings.EMBED_FALLBACK_DIM)
                                   for t in texts]).start()
    # embed_backend 一并钉死 "hash"：E7 置信阈值分档在测试里恒取 0.30 兜底档，
    # 不受宿主机 .env 是否配置真实嵌入端点影响。
    mock.patch.object(llm, "embed_backend", return_value="hash").start()
    # 模型发现（adapters.llm.models）是适配层里唯一「不属于三通道」的 HTTP 入口
    # （/models 列表 + 单模型探活）。打的是**网络缝**（_get_json + 本地客户端）而不是
    # 公开函数：打公开函数会把「模型名为空」这类**发请求之前**就返回的纯校验分支一起
    # 盖掉，断言只能看到一句桩的提示（踩过）。
    mock.patch.object(models, "_get_json",
                      return_value=(None, "测试离线打桩：不发网络请求")).start()
    mock.patch.object(models, "LocalStudioClient",
                      return_value=mock.Mock(chat=lambda *a, **k: None)).start()
    _guard_writes()
