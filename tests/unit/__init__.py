"""unit 测试包：在任何导入模式下都挂上全局离线打桩（理由见 tests/_stubs.py）。"""
try:                      # discover tests：顶级目录 = tests/
    from _stubs import apply_offline_stubs
except ImportError:       # -m unittest tests.unit.xxx：顶级目录 = 仓库根
    from tests._stubs import apply_offline_stubs

apply_offline_stubs()
