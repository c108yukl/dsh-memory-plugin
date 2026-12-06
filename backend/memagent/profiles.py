"""多配置文件（profile）的发现与加载：config/<name>.env。

**语义（2026-09-16 重修：一份档 = 一份完整、独立的配置）**

每份 `config/<name>.env` 是一份**完整配置**，切档 = 换一整套值，**不再叠加根 `.env`**。
根 `.env` 只是「默认档」的文件（档名为空时读它）。于是解析优先级是：

    真实进程环境变量  >  生效档的那一份文件  >  settings 内置默认值

**为什么从「覆盖层」改成「完整快照」**：旧语义下档文件是盖在根 `.env` 之上的覆盖层，
有两个必然的后果——

① **档不独立**：档里没写的键会安静地继承根 `.env` 的当前值。同一份档文件，今天切过去
   和下周切过去行为可以不同（根 `.env` 一改，所有档的含义跟着变），且「这个键到底从哪
   来的」在界面上无从判断——配置问题因此变成幽灵问题。
② **交叉污染**：保存动作会把**当前生效值**写回根 `.env`，若此刻正处在某个档上，就等于
   把那个档的值烧进根 `.env`，默认档被无声改掉。本仓真实发生过：根 `.env` 里留下了本
   该只属于「本地模型实验」的 `MEMAGENT_CLOUD_URL=http://127.0.0.1:1234/v1` 与
   `prism-ml/bonsai-27b`。

现在两件事都不会发生：档文件缺键时回落**内置默认**（可见、可预期、与别的档无关），
保存只写「当前这一份文件」。缺键清单由 `missing_keys()` 给出，UI 据此提示「本档不完整」
并提供一键补全（`config_ops.fill_profile`）。

**为什么单独成模块**：settings 在 import 时就要把配置灌进 os.environ，而配置来源从
「根 .env 唯一」变成「根 .env = 默认档 + 若干具名档」。本模块只做四件事——找文件、
读键值、按优先级写 os.environ、记录每个键的来源。

铁律：**绝不许 import memagent.settings**（settings 在 import 时调用本模块，
反向依赖即成环），只用标准库。

三种指定档的方式（后者优先级更高）：

    1) 根 `.env` 里写 MEMAGENT_PROFILE=<name>（设默认档）
    2) 用户 export MEMAGENT_PROFILE=<name>
    3) 命令行 --profile <name>（scan_argv_for_profile，最直接的显式选择）
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROFILE_ENV = "MEMAGENT_PROFILE"
_ENV_SUFFIX = ".env"

# 一份「完整档」应当覆盖的键。判据是**会不会改变运行行为**——只影响阈值的调参键
# 不在此列（那类键属于「跟着代码走」，不该让每个档都抄一遍）。
# 注意「出现在文件里（哪怕是空值）」就算覆盖：显式清空是有意为之
# （config/local-only.env 就是靠把三处 key 写成空来关闭全部云端通道）。
CHANNEL_KEYS: tuple[str, ...] = (
    # 本地通道（LM Studio，OpenAI 兼容端点）
    "MEMAGENT_LLM_URL",
    "MEMAGENT_LLM_API_KEY",
    "MEMAGENT_LLM_MODEL",
    # 三个本地开关
    "MEMAGENT_LOCAL_LLM",
    "MEMAGENT_LOCAL_EMBED",
    "MEMAGENT_LOCAL_EMBED_DENSE",
    # 云端生成通道
    "MEMAGENT_CLOUD_URL",
    "MEMAGENT_CLOUD_API_KEY",
    "MEMAGENT_CLOUD_MODEL",
    "MEMAGENT_CLOUD_FALLBACK_MODELS",
    "MEMAGENT_CLOUD_PROTOCOL",
    # 维护通道（巩固 / 蒸馏 / 摘要）
    "MEMAGENT_MAINT_URL",
    "MEMAGENT_MAINT_API_KEY",
    "MEMAGENT_MAINT_MODEL",
    # 嵌入通道
    "MEMAGENT_CLOUD_EMBED_URL",
    "MEMAGENT_CLOUD_EMBED_API_KEY",
    "MEMAGENT_CLOUD_EMBED_MODEL",
    # 数据目录：换嵌入模型必须换库（向量维度不兼容），所以它算通道级配置
    "MEMAGENT_DATA_DIR",
)

# 每个 env 键的来源标注：真实环境变量 / 具名档 / 根 .env（默认档）/ 内置默认 /
# 运行期手动应用（尚未落盘）。由 load_env_files 在 import 期建立、由 config_ops
# 热切换与「应用」时更新；UI 靠它回答「这个值到底是谁给的」——这正是旧版最缺的一句话。
SRC_ENV, SRC_PROFILE, SRC_ROOT, SRC_DEFAULT = "env", "profile", "root", "default"
SRC_RUNTIME = "runtime"
_SOURCES: dict[str, str] = {}


def config_dir() -> Path:
    """profile 目录（<项目根>/config）。路径每次现算——单测只需 patch BASE_DIR。"""
    return BASE_DIR / "config"


def profile_path(name: str) -> Path:
    """档文件路径。只做拼接——档名的合法性校验在 config_ops（那里是唯一入口）。"""
    return config_dir() / f"{(name or '').strip()}{_ENV_SUFFIX}"


def profile_exists(name: str) -> bool:
    """该档文件是否存在（--profile 拼错时用来当场报错，而不是安静地用别的配置）。"""
    text = (name or "").strip()
    return bool(text) and profile_path(text).is_file()


def read_env_file(path) -> dict[str, str]:
    """极简 .env 解析 -> {key: value}（纯标准库，与旧 _load_dotenv 同语义）。

    跳过空行与 `#` 注释行；无 `=` 的行忽略；key/value 各自 strip。
    文件不存在/不可读 -> 空 dict（调用方无需先判断存在性）。
    """
    out: dict[str, str] = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    out[key.strip()] = value.strip()
    except (OSError, UnicodeDecodeError):
        return {}
    return out


def available_profiles() -> list[str]:
    """可用 profile 名（config/*.env 去掉扩展名），按名排序。

    `*.env.example` 是入库模板不是可用档，一律排除。
    """
    cfg = config_dir()
    if not cfg.is_dir():
        return []
    names = set()
    for entry in cfg.glob(f"*{_ENV_SUFFIX}"):
        if entry.name.endswith(f"{_ENV_SUFFIX}.example"):
            continue
        name = entry.name[: -len(_ENV_SUFFIX)]
        if name:  # config/.env 这种无名文件不算档
            names.add(name)
    return sorted(names)


def missing_keys(name: str) -> list[str]:
    """档文件里**完全没提到**的通道键（出现在文件里但值为空 = 显式清空，不算缺）。

    缺键不会报错，只会安静地用内置默认值——所以要点名说出来，由 UI 提示「本档不完整」。
    """
    text = (name or "").strip()
    if not text:
        return []
    present = set(read_env_file(profile_path(text)))
    return sorted(k for k in CHANNEL_KEYS if k not in present)


def _selected_profile(root_env: dict[str, str]) -> str | None:
    """生效的 profile 名：真实环境变量优先，其次根 .env 里的默认档；无则 None。"""
    name = (os.environ.get(PROFILE_ENV) or root_env.get(PROFILE_ENV) or "").strip()
    return name or None


def resolve_with_source(profile: str | None = None) -> tuple[dict[str, str], str]:
    """解析某个档的最终配置，并给出**这份配置的来源标识**（纯函数，不碰 os.environ）。

    具名档：**只读该档文件**（不叠加根 `.env`——档是完整快照，见模块 docstring）；
    档名空或文件不存在：读根 `.env`（默认档）。

    返回的 source ∈ {SRC_PROFILE, SRC_ROOT}，供 UI 标注「这个值来自哪一份文件」。
    与 load_env_files 的取值语义**逐字一致**（这是刻意的：运行期切档的调用方
    ——TUI 设置屏的 P 键、Web 设置页的档位按钮——必须与冷启动得到同一份配置，
    否则「切档后行为不同」这种幽灵问题会极难排查）。
    """
    name = (profile or "").strip()
    if name and profile_exists(name):
        return read_env_file(profile_path(name)), SRC_PROFILE
    return read_env_file(BASE_DIR / ".env"), SRC_ROOT


def resolve(profile: str | None = None) -> dict[str, str]:
    """`resolve_with_source` 的值部分（保留旧签名，调用方不必关心来源）。"""
    return resolve_with_source(profile)[0]


def load_env_files() -> str | None:
    """灌配置进 os.environ，返回生效的 profile 名（未指定时 None）。

    必须在任何 os.environ.get(...) 之前调用（settings 在 import 时调用）。
    顺带记录每个键的来源：**已在 os.environ 里的算真实环境变量**（本函数用
    setdefault 写，所以「写进去了」与「本来就有」可以区分——前者才是文件给的）。
    """
    name = _selected_profile(read_env_file(BASE_DIR / ".env"))
    values, file_source = resolve_with_source(name)
    for key, value in values.items():
        was_present = key in os.environ
        os.environ.setdefault(key, value)
        _SOURCES[key] = SRC_ENV if was_present else file_source
    return name


def sources() -> dict[str, str]:
    """{env 键: 来源标识} 快照（副本，防调用方改坏内部状态）。"""
    return dict(_SOURCES)


def source_of(env_key: str) -> str:
    """单个键的来源；未知一律按内置默认（没被任何文件提到过就是默认）。"""
    return _SOURCES.get(env_key, SRC_DEFAULT)


def set_source(env_key: str, source: str) -> None:
    """更新来源标注（供 config_ops 热切换 / 应用后刷新，唯一写入点）。"""
    _SOURCES[env_key] = source


def scan_argv_for_profile(argv) -> str | None:
    """从命令行参数里认 `--profile NAME` / `--profile=NAME`，命中即写入环境并返回。

    只认这两个精确形态：`--profile` 必须是完整的一个参数（其余位置参数里
    出现 profile 字样一概不认——`add "用 --profile 切换档"` 是内容不是旗标）。
    这里是 CLI 显式选择，直接赋值（不 setdefault）——命令行该赢过 export。
    """
    for i, arg in enumerate(argv):
        if arg == "--profile":
            name = argv[i + 1].strip() if i + 1 < len(argv) else ""
        elif arg.startswith("--profile="):
            name = arg[len("--profile="):].strip()
        else:
            continue
        if name:
            os.environ[PROFILE_ENV] = name
            return name
        return None
    return None
