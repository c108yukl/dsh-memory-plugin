"""环境探针（Memory as CI/CD）：把「本机环境是否还符合记忆里的假设」变成可重复执行的检查。

除了 seed_builtin_probes 的五条手写项，还可以用 autogen.analyze/apply 从语义记忆
自动挖掘可验证断言（版本号、主机名、CPU/GPU、磁盘、明确路径、环境变量、缺失命令），
生成带 source（来源 fact id）的探针候选。

为什么需要它：记忆里的 env_state 事实（「python 3.12 可用」「7890 代理常开」）会
随环境漂移而悄悄过期，等用户发现往往已经按旧记忆做错了事。探针把这些假设变成
可执行的 check：坏了就通过 sync_state 写成一条 probe_verified 的 env_state 事实，
让记忆自己带病报警，而不是永远正确。

用法
----
    from memagent.probes import seed_builtin_probes, run_all, sync_state
    seed_builtin_probes(store.conn)          # 幂等登记 5 条本机探针
    run_all(store.conn)                      # 只跑到期的
    sync_state(store.conn)                   # 把坏掉/关键的环境状态写进语义记忆

设计取舍
--------
- **探针失败绝不许抛**：run_one 捕获一切异常记 fail；一条坏探针不能拖垮巡检。
- **单条探针 <=2s**：所有可超时操作都显式带 timeout，巡检不占线程。
- **只观察不修改**：内置 kind 不写盘、不改服务、不联网（端口检查只做 TCP 连接）。
- **探针是信任源不是记忆**：写 semantic 时 trust=probe_verified / confidence=0.95，
  与 LLM 推断（llm_inferred）区分开，冲突时能被信任排序识别。
"""
from .autogen import (AUTOGEN_ORIGIN, AUTOGEN_PREFIX,
                      analyze as analyze_candidates, apply as apply_candidates)
from .core import (
    CONFIDENCE,
    DEFAULT_TTL,
    ENTITY,
    KEY_KINDS,
    RELATION,
    TRUST,
    archive_probe,
    list_probes,
    register,
    restore_probe,
    run_all,
    run_one,
    seed_builtin_probes,
    sync_state,
    touch_analyzed,
)
from .kinds import KIND_NEEDS_TARGET, KINDS, TIMEOUT_SECONDS
from .schema import (PROBE_DDL, ensure_tables, latest_run, list_runs)

# 分片分析会 import LLM 适配层（较重），做成函数内延迟导入：
# 普通探针巡检/注册不应该因为装没装云端客户端而变慢，也不让 probes 包在
# import 期就把整个 llm 门面拉起来。调用方仍然从 memagent.probes 拿到同一个入口。
def analyze_sharded(*args, **kwargs):
    """延迟导入 analysis.analyze_sharded（见该函数文档）。"""
    from .analysis import analyze_sharded as _run
    return _run(*args, **kwargs)


def maintain(*args, **kwargs):
    """延迟导入 analysis.maintain（定期维护入口）。"""
    from .analysis import maintain as _run
    return _run(*args, **kwargs)


def latest_analysis(conn):
    """延迟导入 analysis.latest_analysis；返回最近一次分片分析（含时间戳）。"""
    from .analysis import latest_analysis as _run
    return _run(conn)


def analysis_runs(conn, *, limit: int = 20):
    """延迟导入 analysis.analysis_runs；返回最近 N 次分析运行。"""
    from .analysis import analysis_runs as _run
    return _run(conn, limit=limit)

__all__ = [
    "register", "list_probes", "run_one", "run_all", "sync_state", "seed_builtin_probes",
    "archive_probe", "restore_probe", "touch_analyzed",
    "analyze_candidates", "apply_candidates", "analyze_sharded", "maintain",
    "latest_analysis", "analysis_runs",
    "AUTOGEN_PREFIX", "AUTOGEN_ORIGIN",
    "KINDS", "KIND_NEEDS_TARGET", "TIMEOUT_SECONDS", "PROBE_DDL", "ensure_tables",
    "latest_run", "list_runs",
    "ENTITY", "RELATION", "TRUST", "CONFIDENCE", "KEY_KINDS", "DEFAULT_TTL",
]
