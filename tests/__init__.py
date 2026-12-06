"""测试包初始化：把全局离线打桩与写盘保护挂上。

**打桩代码本体在 `tests/_stubs.py`**，原因见那份模块的 docstring：文档里的全量命令
`python -m unittest discover tests` 会把 `tests/` 当顶级目录导入（模块名是 `unit.test_xxx`），
**本文件根本不会被执行**，于是「包级强制离线」静默失效、用例会去真打网络。
所以 `tests/unit/__init__.py` 与 `tests/integration/__init__.py` 会再挂一次（幂等）。
"""
from tests._stubs import apply_offline_stubs

apply_offline_stubs()
