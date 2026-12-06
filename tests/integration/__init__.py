"""integration 测试包：同 tests/unit/__init__.py，两种导入模式下都要挂上离线打桩。"""
try:                      # discover tests：顶级目录 = tests/
    from _stubs import apply_offline_stubs
except ImportError:       # -m unittest tests.integration.xxx：顶级目录 = 仓库根
    from tests._stubs import apply_offline_stubs

apply_offline_stubs()
