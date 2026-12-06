# Python 后端测试

从 `C:\Projects\005-memory-agent\tests` 复制而来，随插件源码一起维护。
运行：

```powershell
npm run test:backend
# 等价于：python -m pytest
```

`pyproject.toml` 把 `backend` 放进 pytest 的 `pythonpath`，所以测试直接
`import memagent` / `import main`，无需安装包。

当前基线：**588 passed**（当前测试文件集合）。

## 未复制/未保留的测试

以下测试针对已从本插件移除的入口或评测框架，不随本仓库维护：

| 文件 | 原因 |
|---|---|
| `test_tui.py` | TUI 已移除 |
| `test_api.py`、`test_api_session_scope.py` | 独立 FastAPI 服务已移除 |
| `test_export_vault.py` | Obsidian 导出已移除 |
| `test_architecture.py` | 分层断言写死了 TUI/API/eval 目录 |
| `test_e2_emotion.py`、`test_e3_working.py`、`test_e4_activation.py`、`test_e8_consolidation.py`、`test_e7_metacognition.py`、`test_e8_experience.py`、`test_eval_c.py` | 依赖已移除的 `memagent.eval` 评测 harness |
| `test_agent_loop.py`、`test_agent_tools.py` | 依赖已移除的 TUI 流式输出 `StreamPrinter`；核心 agent 模块仍保留 |

其余机制测试保留；原先依赖 `memagent.eval.mini.offline_mode` 的 21 个文件已改为
从 `tests._stubs.offline_mode` 导入，测试期离线打桩行为不变。

## 评测数据

`evals/` 从上游一并复制，供 `test_calibrate_bar.py` 等测试使用；不属于插件运行时依赖，
也不会打进 npm 包。
