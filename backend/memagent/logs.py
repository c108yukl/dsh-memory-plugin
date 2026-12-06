"""运行日志：唯一接线点是入口层，业务模块直接用标准库 logging。

设计约束（与 profiles 同款的纯叶子）：
- 只用标准库，零 memagent 依赖——否则每个想打日志的模块都要先 import 本模块，
  平白给依赖图添几百条边。业务模块写 `logging.getLogger("memagent.xxx")`
  即可，logging 是标准库、任何层都合法。
- setup() 只被入口（main.py / api.__main__ / TUI）调用一次；没被调用时
  （测试、嵌入式使用）一切照旧——标准 logging 的 lastResort 只放行 WARNING+，
  INFO/DEBUG 静默，测试输出零噪声。
- 落盘位置 <数据目录>/logs/memagent.log（RotatingFileHandler 1MB×5），
  与记忆库同根：日志属于运行数据，跟库走、跟档走。目录建不出来（只读盘、
  权限）就退化为仅控制台——日志永远不许让主功能挂掉。

级别分置：root 恒 DEBUG（否则 DEBUG 记录在 logger 层就被丢，handler 分不到）；
文件 handler 恒 DEBUG（注入上下文全文等排查素材永远落盘）；控制台 handler 取
MEMAGENT_LOG_LEVEL（默认 WARNING——TUI/uvicorn 的界面不被 INFO 刷屏，出错才
需要当场看见；想跟屏看全程就设 MEMAGENT_LOG_LEVEL=DEBUG）。
"""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys

_ROOT = "memagent"
_CONFIGURED = False


def _console_level_from_env() -> int:
    raw = os.environ.get("MEMAGENT_LOG_LEVEL", "WARNING").strip().upper()
    return getattr(logging, raw, logging.WARNING) if raw else logging.WARNING


def setup(level: int | None = None, log_dir: str | None = None,
          console: bool = True) -> bool:
    """装配根 logger（幂等；重复调用零副作用）。返回是否启用了文件落盘。

    level 显式传入优先；缺省读 MEMAGENT_LOG_LEVEL（默认 WARNING，只作用于控制台
    ——文件始终收 DEBUG，见模块 docstring 的级别分置）。
    log_dir 显式传入优先；缺省 <MEMAGENT_DATA_DIR 或项目根>/logs。
    """
    global _CONFIGURED
    root = logging.getLogger(_ROOT)
    if _CONFIGURED:
        return any(isinstance(h, logging.handlers.RotatingFileHandler) for h in root.handlers)
    _CONFIGURED = True

    console_lv = level if level is not None else _console_level_from_env()
    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s %(message)s", "%Y-%m-%d %H:%M:%S")

    if log_dir is None:
        base = os.environ.get("MEMAGENT_DATA_DIR") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
        log_dir = os.path.join(base, "logs")
    file_ok = False
    try:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            os.path.join(log_dir, "memagent.log"),
            maxBytes=1024 * 1024, backupCount=5, encoding="utf-8")
        fh.setFormatter(fmt)
        fh.setLevel(logging.DEBUG)
        root.addHandler(fh)
        file_ok = True
    except OSError:
        pass   # 落不了盘不拦主功能，仅控制台

    if console:
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(fmt)
        ch.setLevel(console_lv)
        root.addHandler(ch)
    return file_ok


def get(name: str) -> logging.Logger:
    """按约定取名（"injector" -> "memagent.injector"），供不想手拼前缀的调用方。"""
    return logging.getLogger(_ROOT + "." + name.lstrip("."))
