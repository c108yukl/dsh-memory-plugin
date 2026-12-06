"""lifecycle 测试包：同 tests/unit/__init__.py，两种导入模式下都要挂上离线打桩。

这些用例只碰 tempfile 临时目录里的库与备份，绝不读写 settings.DATA_DIR 下的线上库；
备份目录一律 mock.patch.object(settings, "BACKUP_DIR", 临时目录)。
"""
try:                      # discover tests：顶级目录 = tests/
    from _stubs import apply_offline_stubs
except ImportError:       # -m unittest tests.lifecycle.xxx：顶级目录 = 仓库根
    from tests._stubs import apply_offline_stubs

apply_offline_stubs()
