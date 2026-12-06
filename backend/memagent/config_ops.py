"""运行时配置操作：快照 / 应用 / 保存 / 切档 / 档级增删 / 模型发现 / 探测与诊断。

**为什么独立成模块（V1.8.0）**：TUI 设置屏与 Web 控制台需要的是**同一套配置语义**。
两处各写一份必然漂移——一边改了 Key 掩码规则另一边没改、一边把空输入当「保留原值」
另一边当「清空」。配置写入是**有副作用**的动作（写错要重启才能回滚），语义必须单点定义，
两个入口只负责渲染与按键。

**2026-09-16 重修（三件事）**：

1. **档 = 完整独立配置**（语义在 `profiles.py`，本模块只消费）：具名档不再叠加根 `.env`，
   于是「切档」是确定的、可预期的，「这个值从哪来」也有了答案——每个字段都带 `source`
   （环境变量 / 档文件 / 根 .env / 内置默认 / 运行期已应用）。
2. **保存写到「当前这一份文件」**：处在某个档上就写 `config/<档>.env`，不再一律写根
   `.env`（旧行为会把档里的值烧进根 `.env`，把默认档无声改掉——本仓真实踩过）。
   返回值与 UI 都如实给出目标路径，按钮上直接写明。
3. **档的完整性可查可补**：`profiles.missing_keys()` 列出档里没提到的通道键，
   `fill_profile()` 一键补齐（保留原有注释与行序，只在末尾追加缺失的键）。

**层级**：基础设施（依赖 settings / profiles / adapters.llm），不含任何记忆机制。
被入口层（tui / api）调用；这里绝不 import 入口层。
"""
from __future__ import annotations

import os
import re
import shutil

from memagent import profiles, settings
from memagent.adapters import llm
from memagent.adapters.llm import models

# 可编辑配置项：(标签, settings 属性名, 是否文本编辑, 是否机密)。
# 与 TUI 设置屏同源：协议行不进文本编辑（调用方在 openai/anthropic 间切换），
# 机密行任何形态都不明文回显。
# 维护通道三字段（V1.8.x 补）：此前只在 FIELDS 外的 EXTRA_KEYS 里——切档/保存
# 都会写它，唯独设置页编辑不到，「换维护模型」只能手改文件。现补进可编辑列表。
FIELDS: list[tuple[str, str, bool, bool]] = [
    ("本地 URL", "LM_STUDIO_URL", True, False),
    ("云端协议", "CLOUD_PROTOCOL", False, False),
    ("云端 URL", "CLOUD_URL", True, False),
    ("云端 Key", "CLOUD_API_KEY", True, True),
    ("云端模型", "CLOUD_MODEL", True, False),
    ("备用模型", "CLOUD_FALLBACK_MODELS", True, False),
    ("嵌入 URL", "CLOUD_EMBED_URL", True, False),
    ("嵌入模型", "CLOUD_EMBED_MODEL", True, False),
    ("工具轮上限", "AGENT_TOOL_MAX_ROUNDS", True, False),
    ("维护 URL", "CLOUD_MAINT_URL", True, False),
    ("维护模型", "CLOUD_MAINT_MODEL", True, False),
    ("维护 Key", "CLOUD_MAINT_API_KEY", True, True),
    # 两个本地开关**追加在末尾**是刻意的：设置屏的上下键按**行号**导航，中间插一项会
    # 让所有既有「按 N 次下键到某字段」的操作与测试整体错位。顺序在这里是接口。
    ("本地生成", "LOCAL_LLM", False, False),
    ("本地嵌入", "LOCAL_EMBED", False, False),
    # 本地模型名与本地 Key 同样追加在末尾。此前设置页只能设「本地 URL」却设不了这两项：
    # 想换本机模型、或 LM Studio 开了「Require API Key」，都只能手工改 .env——而这两项
    # 恰恰是最常改、也最容易忘的（忘了就是 401 或「模型没换成功」）。
    ("本地模型", "LLM_MODEL", True, False),
    ("本地 Key", "LM_STUDIO_API_KEY", True, True),
]
_FIELD_ATTRS = frozenset(f[1] for f in FIELDS)
_SECRET_ATTRS = frozenset(f[1] for f in FIELDS if f[3])

# 保存到 .env 用的环境变量名（与 settings.py 的 os.environ.get 键一一对应）
ENV_KEYS: dict[str, str] = {
    "LM_STUDIO_URL": "MEMAGENT_LLM_URL",
    "LLM_MODEL": "MEMAGENT_LLM_MODEL",
    "LM_STUDIO_API_KEY": "MEMAGENT_LLM_API_KEY",
    "LOCAL_LLM": "MEMAGENT_LOCAL_LLM",
    "LOCAL_EMBED": "MEMAGENT_LOCAL_EMBED",
    "CLOUD_PROTOCOL": "MEMAGENT_CLOUD_PROTOCOL",
    "CLOUD_URL": "MEMAGENT_CLOUD_URL",
    "CLOUD_API_KEY": "MEMAGENT_CLOUD_API_KEY",
    "CLOUD_MODEL": "MEMAGENT_CLOUD_MODEL",
    "CLOUD_FALLBACK_MODELS": "MEMAGENT_CLOUD_FALLBACK_MODELS",
    "CLOUD_EMBED_URL": "MEMAGENT_CLOUD_EMBED_URL",
    "CLOUD_EMBED_MODEL": "MEMAGENT_CLOUD_EMBED_MODEL",
    "AGENT_TOOL_MAX_ROUNDS": "MEMAGENT_TOOL_MAX_ROUNDS",
    "CLOUD_MAINT_URL": "MEMAGENT_MAINT_URL",
    "CLOUD_MAINT_API_KEY": "MEMAGENT_MAINT_API_KEY",
    "CLOUD_MAINT_MODEL": "MEMAGENT_MAINT_MODEL",
}

# 枚举字段（只收白名单值）与数值字段（含钳位区间）
ENUMS: dict[str, tuple[str, ...]] = {"CLOUD_PROTOCOL": ("openai", "anthropic")}
NUMERIC: dict[str, tuple[int, int]] = {"AGENT_TOOL_MAX_ROUNDS": (0, 20)}

# 字段分组：**只影响界面呈现**，不改变 FIELDS 的顺序（顺序是 TUI 的接口）。
# 为什么值得分组：11 个字段平铺在一个网格里，本地/云端/嵌入三类混在一起，
# 「我要改的是哪一路」全靠读标签猜——设置页"杂乱"的主因就是这个。
GROUPS: list[dict] = [
    {"key": "local", "label": "本地通道 · 端点",
     "hint": "本机 OpenAI 兼容端点；本地候选排在云端之前，跑着就会抢占 chat / 维护槽"},
    {"key": "cloud", "label": "云端生成通道",
     "hint": "主聊天 + 记忆梳理；本地不可用或已关闭时走这里"},
    {"key": "maint", "label": "维护通道（巩固 / 蒸馏 / 摘要）",
     "hint": "低配模型即可；默认跟随主通道（跟随时不显式落盘）"},
    {"key": "embed", "label": "嵌入通道",
     "hint": "向量检索用；换嵌入模型会改变向量维度，必须配独立数据目录"},
    {"key": "agent", "label": "Agent 行为",
     "hint": "与模型无关的框架行为"},
    # 开关与本地模型名是**后追加**的配置项：TUI 设置屏按行号导航，新字段只能加在末尾
    # （中间插入会让所有「按 N 次下键到某字段」的操作与测试整体错位），所以它们在
    # 字段列表里与「本地通道」不相邻。这里给它们一个诚实的组名，别硬塞进别的组。
    {"key": "local-switch", "label": "本地通道 · 开关 / 模型 / Key",
     "hint": "决定这一档到底跑不跑本机模型；模型留空 = 由 LM Studio 决定默认模型"},
]
GROUP_OF: dict[str, str] = {
    "LM_STUDIO_URL": "local",
    "CLOUD_PROTOCOL": "cloud", "CLOUD_URL": "cloud", "CLOUD_API_KEY": "cloud",
    "CLOUD_MODEL": "cloud", "CLOUD_FALLBACK_MODELS": "cloud",
    "CLOUD_MAINT_URL": "maint", "CLOUD_MAINT_API_KEY": "maint",
    "CLOUD_MAINT_MODEL": "maint",
    "CLOUD_EMBED_URL": "embed", "CLOUD_EMBED_MODEL": "embed",
    "AGENT_TOOL_MAX_ROUNDS": "agent",
    "LOCAL_LLM": "local-switch", "LOCAL_EMBED": "local-switch",
    "LLM_MODEL": "local-switch", "LM_STUDIO_API_KEY": "local-switch",
}
GROUP_LABELS: dict[str, str] = {g["key"]: g["label"] for g in GROUPS}

# 模型名类字段 -> 「获取候选」时该查哪个通道（models.list_models 的 scope）。
# 只有列在这里的字段，界面上才会出现「获取模型」按钮。
MODEL_SCOPE: dict[str, str] = {
    "LLM_MODEL": "local",
    "CLOUD_MODEL": "cloud",
    "CLOUD_FALLBACK_MODELS": "cloud",
    "CLOUD_MAINT_MODEL": "maint",
    "CLOUD_EMBED_MODEL": "embed",
}

# 字段补充说明（供 UI 直接展示）。只写「不看文档猜不到」的：可选值含义、留空行为、
# 被谁覆盖。写进这里就能同时出现在 TUI 与 Web 设置屏，不必两头抄一遍。
HINTS: dict[str, str] = {
    "LM_STUDIO_URL": "本机 LM Studio 的 OpenAI 兼容端点",
    "LM_STUDIO_API_KEY": "LM Studio 开了「Require API Key」就必须配，否则请求一律 401；留空 = 不修改",
    "LLM_MODEL": "留空 = 由 LM Studio 决定默认模型；可点「获取」列出本机已装模型",
    "CLOUD_PROTOCOL": "openai = 兼容网关；anthropic = 官方 Messages API",
    "CLOUD_API_KEY": "留空 = 不修改（不会把已保存的 Key 清空）",
    "CLOUD_FALLBACK_MODELS": "逗号分隔；主模型输出校验失败时依次尝试",
    "CLOUD_MAINT_URL": "巩固/蒸馏/摘要的独立端点；留空 = 跟随主通道",
    "CLOUD_MAINT_MODEL": "记忆梳理用的低配模型即可；可点「获取」列该通道模型",
    "CLOUD_MAINT_API_KEY": "留空 = 不修改（跟随主通道 Key 时显示为空）",
    "LOCAL_LLM": "0 = 完全不碰本机 LM Studio（GPU 空闲，全走云端）",
    "LOCAL_EMBED": "0 = 本地不参与嵌入（LM Studio 通常没有 embedding 模型）",
    "AGENT_TOOL_MAX_ROUNDS": "单轮对话最多几轮工具调用",
}

# 布尔字段：settings 侧是 bool，配置侧统一用 "1"/"0" 表示（与 .env 的写法一致）。
# 为什么不并进 ENUMS：ENUMS 的值会被**原样** setattr 进 settings，而 settings 对这两个
# 开关读的是 `os.environ.get(..., "1") != "0"` 得到的 bool——把字符串 "0" 塞进去是
# **真值**（非空字符串为真），开关会反着生效，而且从界面上完全看不出来。
# 故布尔字段单独一张表，应用时显式转换，UI 侧经 options_for()/display_value() 读写。
BOOLS: tuple[str, ...] = ("LOCAL_LLM", "LOCAL_EMBED")
_BOOL_ON, _BOOL_OFF = "1", "0"


def options_for(attr: str) -> tuple[str, ...]:
    """该字段的可选值列表（供 UI 做「循环切换 / 下拉选择」）。

    协议字段来自 ENUMS；布尔字段固定 ("1","0")（开在前，符合直觉）；其余返回空元组
    = 只能文本编辑。UI 不必自己判断字段类别——这正是「配置语义单点定义」的意义。
    """
    if attr in ENUMS:
        return ENUMS[attr]
    if attr in BOOLS:
        return (_BOOL_ON, _BOOL_OFF)
    return ()


def display_value(attr: str) -> str:
    """字段当前值的**配置表示**（布尔转 "1"/"0"），供 UI 展示与比较。

    没有它 UI 拿到的是 "True"/"False"，而选项是 "1"/"0"，切换判断永远不命中。
    判据用「attr 在 BOOLS 里**或**当前值是 bool」：后者兜住不属设置页字段、但同样
    是布尔型的开关（如 LOCAL_EMBED_DENSE）——否则 str(False) 会落成 "False" 写进
    .env，而 settings 读的是 `!= "0"`，非空字符串为真 = **关掉却开着**。
    """
    raw = getattr(settings, attr, "")
    if attr in BOOLS or isinstance(raw, bool):
        return _BOOL_ON if raw else _BOOL_OFF
    return str(raw)


# 完整快照还要写出的键：它们不在设置页的 FIELDS 里（属进阶项，不必天天改），
# 但**属于通道配置**——缺了这些键，档就不独立（嵌入 Key 落回根 .env…）。
# 写档与补档时按当前生效值一并带上。（维护通道三键已在 FIELDS/ENV_KEYS 里。）
EXTRA_KEYS: tuple[tuple[str, str], ...] = (
    ("MEMAGENT_LOCAL_EMBED_DENSE", "LOCAL_EMBED_DENSE"),
    ("MEMAGENT_CLOUD_EMBED_API_KEY", "CLOUD_EMBED_API_KEY"),
)
_ATTR_OF_KEY: dict[str, str] = {v: k for k, v in ENV_KEYS.items()}
_ATTR_OF_KEY.update({key: attr for key, attr in EXTRA_KEYS})
# 数据目录不在 FIELDS 里（它随档显式写，不让设置页随手改），但补全时要能补上
_ATTR_OF_KEY["MEMAGENT_DATA_DIR"] = "DATA_DIR"


def field_source(attr: str) -> str:
    """字段当前值的来源标识（见 profiles.SRC_*），供 UI 打徽章。"""
    key = ENV_KEYS.get(attr)
    return profiles.source_of(key) if key else profiles.SRC_DEFAULT


# ---- 配置档热切换：档文件的 env 键 -> (settings 属性, 值转换器) ----
# 只列**可热生效**的键。数据目录/库路径刻意不在列：store 已绑定旧 sqlite 连接，
# 改路径既不换库、又会让「配置声明的库」与「实际在用的库」分叉。
#
# 转换器与 settings.py 的读取表达式**逐字一致**（LOCAL_EMBED 是 `!= "0"`，
# LOCAL_EMBED_DENSE 是 `== "1"`，工具轮是 int+钳位）：否则热切换与冷启动在同一档上
# 会得出不同值。
def _as_int_0_20(v: str) -> int:
    try:
        return max(0, min(20, int(str(v).strip() or 3)))
    except (TypeError, ValueError):
        return 3


PROFILE_HOT_KEYS: dict[str, tuple[str, object]] = {
    "MEMAGENT_LLM_URL": ("LM_STUDIO_URL", str),
    "MEMAGENT_LLM_API_KEY": ("LM_STUDIO_API_KEY", str),
    "MEMAGENT_LLM_MODEL": ("LLM_MODEL", str),
    "MEMAGENT_LOCAL_LLM": ("LOCAL_LLM", lambda v: v != "0"),
    "MEMAGENT_LOCAL_EMBED": ("LOCAL_EMBED", lambda v: v != "0"),
    "MEMAGENT_LOCAL_EMBED_DENSE": ("LOCAL_EMBED_DENSE", lambda v: v == "1"),
    "MEMAGENT_CLOUD_URL": ("CLOUD_URL", str),
    "MEMAGENT_CLOUD_API_KEY": ("CLOUD_API_KEY", str),
    "MEMAGENT_CLOUD_MODEL": ("CLOUD_MODEL", str),
    "MEMAGENT_CLOUD_PROTOCOL": ("CLOUD_PROTOCOL", str),
    # 备用模型与工具轮上限此前**不在**热键表里：切档后它们停留在上一档的值，
    # 于是「切了档但行为不同」——正是本模块要消灭的那类幽灵差异。
    "MEMAGENT_CLOUD_FALLBACK_MODELS": ("CLOUD_FALLBACK_MODELS", str),
    "MEMAGENT_TOOL_MAX_ROUNDS": ("AGENT_TOOL_MAX_ROUNDS", _as_int_0_20),
    "MEMAGENT_MAINT_URL": ("CLOUD_MAINT_URL", str),
    "MEMAGENT_MAINT_API_KEY": ("CLOUD_MAINT_API_KEY", str),
    "MEMAGENT_MAINT_MODEL": ("CLOUD_MAINT_MODEL", str),
    "MEMAGENT_CLOUD_EMBED_URL": ("CLOUD_EMBED_URL", str),
    "MEMAGENT_CLOUD_EMBED_API_KEY": ("CLOUD_EMBED_API_KEY", str),
    "MEMAGENT_CLOUD_EMBED_MODEL": ("CLOUD_EMBED_MODEL", str),
}
# 档里没写这个键时用的**内置默认**（= settings.py 的默认值，不是根 .env 的值）。
# 为什么必须有：具名档缺键就回落 settings 默认，切档结果才与「刚启动进程」一致，
# 也与别的档无关。值为 None = 跟随主通道（见 _PROFILE_FOLLOW）。
PROFILE_FALLBACK: dict[str, str | None] = {
    "MEMAGENT_LLM_URL": "http://localhost:1234/v1",
    "MEMAGENT_LLM_API_KEY": "",
    "MEMAGENT_LLM_MODEL": "",
    # 两个布尔开关的兜底写 ""：它们的 settings 默认表达式是 `!= "0"`，空串同样得 True
    # = 内置默认（开）。这不是笔误，别改成 "1" 或 "True"。
    "MEMAGENT_LOCAL_LLM": "",
    "MEMAGENT_LOCAL_EMBED": "",
    "MEMAGENT_LOCAL_EMBED_DENSE": "",
    "MEMAGENT_CLOUD_URL": "https://api.siliconflow.cn/v1",
    "MEMAGENT_CLOUD_API_KEY": "",
    "MEMAGENT_CLOUD_MODEL": "tencent/Hunyuan-MT-7B",
    "MEMAGENT_CLOUD_PROTOCOL": "openai",
    "MEMAGENT_CLOUD_FALLBACK_MODELS": "",
    "MEMAGENT_TOOL_MAX_ROUNDS": "3",
    "MEMAGENT_MAINT_URL": None,
    "MEMAGENT_MAINT_API_KEY": None,
    "MEMAGENT_MAINT_MODEL": None,
    "MEMAGENT_CLOUD_EMBED_URL": None,
    "MEMAGENT_CLOUD_EMBED_API_KEY": None,
    "MEMAGENT_CLOUD_EMBED_MODEL": "BAAI/bge-m3",
}
# 跟随关系：env 键 -> 它跟随的 settings 属性名（对应 settings.py 的默认值表达式）
PROFILE_FOLLOW: dict[str, str] = {
    "MEMAGENT_MAINT_URL": "CLOUD_URL",
    "MEMAGENT_MAINT_API_KEY": "CLOUD_API_KEY",
    "MEMAGENT_MAINT_MODEL": "CLOUD_MODEL",
    "MEMAGENT_CLOUD_EMBED_URL": "CLOUD_URL",
    "MEMAGENT_CLOUD_EMBED_API_KEY": "CLOUD_API_KEY",
}

def mask_secret(value: str) -> str:
    """机密值掩码：头 3 尾 4；过短或为空不泄露任何内容。

    未掩码的 Key 一旦进了浏览器缓存/历史记录/截图就等于泄露，所以 Web 端
    默认永远只拿掩码值（`snapshot()` 的 include_secrets=False 是默认档）。
    """
    if not value:
        return "(未配置)"
    if len(value) <= 8:
        return "***"
    return value[:3] + "***" + value[-4:]


def _looks_masked(text: str) -> bool:
    """像掩码就当「没改」：`mask_secret` 一定产出 `***`，`(未配置)` 是空值的显示形态。

    掩码字符串绝不能被当成真值写进 settings 或 `.env`——写进去就是静默毁 Key
    （请求全 401，而配置文件看起来「有值」）。TUI 与 Web 都可能把显示值回传，
    所以在这一层统一挡。
    """
    return "***" in text or text == "(未配置)"


def root_env_path() -> str:
    """根 `.env` 的绝对路径（= 「默认档」的文件）。

    走 `profiles.BASE_DIR` 而不是 `settings.BASE_DIR`：两者在生产中是同一个值，
    但测试只 patch `profiles.BASE_DIR` 就能把整棵临时项目树换掉——路径来源单点，
    测试才能干净地隔离写盘。
    """
    return os.path.join(str(profiles.BASE_DIR), ".env")


def target_path() -> str:
    """「保存」会写到的文件：**处在哪个档就写哪个档**，无档才写根 `.env`。

    这是本次重修最关键的一处行为变更。旧实现一律写根 `.env`，而写入的值是
    **当前生效值**——正处于某个档上时，等于把那个档的值烧进根 `.env`：默认档被
    无声改掉，且没有任何提示（本仓真实发生过，见 profiles.py 的模块 docstring）。
    """
    name = (settings.ACTIVE_PROFILE or "").strip()
    if not name:
        return root_env_path()
    return str(profiles.profile_path(name))


def _save_target() -> tuple[str, str, str]:
    """(路径, 类型, 错误原因码)：类型 ∈ profile / root；有错时路径为空。

    生效档文件不存在时**拒绝保存**而不是退回根 `.env`——「我想存进 A 结果写进了 B」
    比「存不下」难查得多，直接说不写更安全。
    """
    name = (settings.ACTIVE_PROFILE or "").strip()
    if not name:
        return root_env_path(), "root", ""
    if not profiles.profile_exists(name):
        return "", "profile", "profile_missing"
    return str(profiles.profile_path(name)), "profile", ""


def snapshot() -> dict:
    """当前配置快照：字段定义 + 生效值（机密掩码）+ 来源 + 档位与路径信息。

    `source` 是本次重修新增的一列：环境变量 / 档文件 / 根 .env / 内置默认 /
    运行期已应用。UI 把「这个值是谁给的」画在每个字段边上——配置问题从此不必靠猜。
    """
    # 先定保存目标：下面的 `file_value` 要读这个文件。
    path, kind, err = _save_target()
    on_disk: dict[str, str] = {}
    if path:
        on_disk = profiles.read_env_file(path)
    fields = []
    for label, attr, editable, secret in FIELDS:
        raw = display_value(attr)
        env_key = ENV_KEYS.get(attr, "")
        disk = on_disk.get(env_key, "")
        fields.append({
            "label": label, "attr": attr, "editable": editable, "secret": secret,
            "value": mask_secret(raw) if secret else raw,
            # **文件里的值**：与 `value`（运行中的值）刻意分开。保存是写文件、应用是改
            # 运行期，两者可以不一致——UI 若只拿 `value` 刷新，刚保存的模型名会被运行中的
            # 旧值弹回去，看上去就像「写不进 .env」（真实踩过）。不一致时由前端明说。
            "file_value": (mask_secret(disk) if secret else disk),
            "file_has": bool(env_key) and env_key in on_disk,
            "env_key": env_key,
            "hint": HINTS.get(attr, ""),
            "group": GROUP_OF.get(attr, "other"),
            "source": field_source(attr),
            "model_scope": MODEL_SCOPE.get(attr, ""),
        })
    # 布尔字段也并进 enums 一并下发：UI 只需要「这个字段有哪些可选值」一个概念，
    # 让它自己去分辨「枚举 vs 布尔」只会把配置知识漏到两个入口里。
    enums = {k: list(v) for k, v in ENUMS.items()}
    for attr in BOOLS:
        enums[attr] = list(options_for(attr))
    active = (settings.ACTIVE_PROFILE or "").strip()
    available = profiles.available_profiles()
    return {
        "fields": fields,
        "groups": [dict(g, attrs=[f[1] for f in FIELDS if GROUP_OF.get(f[1]) == g["key"]])
                   for g in GROUPS],
        "profile": active,
        "profiles": available,
        "profile_exists": profiles.profile_exists(active) if active else True,
        "enums": enums,
        "numeric": {k: list(v) for k, v in NUMERIC.items()},
        "env_path": root_env_path(),
        "save_target": path,
        "save_target_kind": kind,
        "save_target_error": err,
        # 每个档缺哪些通道键（缺键只会安静地用内置默认，所以要摆到台面上）
        "missing_keys": {n: profiles.missing_keys(n) for n in available},
        "data_dir": settings.DATA_DIR,
        "db_path": settings.DB_PATH,
    }


def apply_fields(values: dict) -> dict:
    """把 `{attr: value}` 应用到 settings 属性（运行时即时生效）+ 清探测缓存。

    **两遍处理：先全部校验、再统一落定**。这样「整批拒绝」才名副其实——边校验边写
    会出现「前面几个字段已生效、后面一个坏值声称整批回滚」的假象（旧 TUI 实现
    就是这样：提示语说「整批未应用」，实际已经写进去一半）。

    校验规则与 TUI 逐条对齐：未知键拒绝；数值坏输入整批拒绝（宁拒绝不静默回默认
    ——静默会让「改了没生效」无处排查）；枚举只收白名单；机密字段空串 = 保持原值。
    """
    staged: dict = {}
    rejected: list[dict] = []
    for attr, value in (values or {}).items():
        if attr not in _FIELD_ATTRS:
            rejected.append({"attr": attr, "reason": "未知配置项"})
            continue
        text = "" if value is None else str(value).strip()
        if attr in _SECRET_ATTRS:
            if not text:
                continue                                  # 空 = 保留原值
            if _looks_masked(text):
                # 掩码串 = 界面上的**显示值**，不是真值。收下就等于把 Key 毁成
                # `sk-***abcd`，之后每个请求 401，而界面上看不出任何异常。
                # save 路径早有这条保护（见 save_env 保护 2），apply 路径原先漏了——
                # 前端目前提交的是空串（真值不发给浏览器）所以没炸，但入口不能靠前端自觉。
                continue
            staged[attr] = text
            continue
        if attr in NUMERIC:
            lo, hi = NUMERIC[attr]
            try:
                staged[attr] = max(lo, min(hi, int(text)))
            except (TypeError, ValueError):
                return {"applied": [], "rejected": rejected + [
                    {"attr": attr, "reason": f"不是 {lo}~{hi} 的整数"}], "aborted": True}
            continue
        if attr in BOOLS:
            # 转成 bool 再落定：settings 侧读的是 bool，塞字符串 "0" 会是真值（反着生效）
            if text not in (_BOOL_ON, _BOOL_OFF, ""):
                return {"applied": [], "rejected": rejected + [
                    {"attr": attr, "reason": "只接受 1(开) / 0(关)"}], "aborted": True}
            staged[attr] = text != _BOOL_OFF
            continue
        if attr in ENUMS and text not in ENUMS[attr]:
            return {"applied": [], "rejected": rejected + [
                {"attr": attr, "reason": "只接受 " + " / ".join(ENUMS[attr])}], "aborted": True}
        staged[attr] = text
    for attr, val in staged.items():
        setattr(settings, attr, val)
        key = ENV_KEYS.get(attr)
        if key:
            # 来源改成「运行期已应用」：界面必须能区分「改了但还没落盘」与「已存进文件」，
            # 否则重启后行为变化就是无解释的。
            profiles.set_source(key, profiles.SRC_RUNTIME)
    if staged:
        llm.reset_probes()          # 只在真有变更时清缓存（无变更时清了会白慢一次探测）
        _sync_global_switches()
    return {"applied": sorted(staged), "rejected": rejected, "aborted": False}


def _sync_global_switches() -> None:
    """把布尔开关同步到 os.environ。

    为什么需要：`llm._chat_candidates()` 等读的是 `settings.LOCAL_LLM`，不读 environ，
    所以运行时生效不依赖这一步；但**子进程**（如 TUI 里 fork 出去的批处理、或用户随后
    手动跑 `python main.py`）只会看环境变量。不同步的话，「界面上关了本地」这件事只活在
    当前进程里，重启后又回到 .env 的旧值——两边说法不一致，属最难查的那类问题。
    只设不删（空值也照写），语义与 profiles.load_env_files 的 setdefault 一致。
    """
    for attr in BOOLS:
        key = ENV_KEYS.get(attr)
        if key:
            os.environ[key] = _BOOL_ON if getattr(settings, attr, False) else _BOOL_OFF


def save_env(values: dict | None = None) -> dict:
    """把配置合并写入**当前这一份文件**（生效档的文件，或根 `.env`），写前备份 `.bak`。

    只替换本模块管理的 `MEMAGENT_*` 键，注释/空行/其它变量原样保留。
    写出的文件只在下次进程启动时生效（真实环境变量优先）；本进程即时生效走 `apply_fields`。

    三条保护，都是**真实事故换来的**：

    1. **写入目标是当前档，不是根 `.env`**（见 `target_path`）——这是本次重修的核心修复。
    2. **机密字段一律不采信调用方传来的值**——Web 前端手上的是掩码串，把
       `sk-ab***cdef` 写进 .env 会直接毁掉 Key。真值只从 settings 读。
    3. **空值不覆盖盘上非空值**：进程内该字段为空（启动时没读到 / 被清空）而磁盘上有值时，
       以磁盘为准。否则一次「保存」就会把 .env 里的真 Key 抹成空——
       备份机制（.env.bak）能救回来，但那是运气不是设计。
    """
    path, kind, err = _save_target()
    if err:
        return {"ok": False, "reason": err, "path": "", "kind": kind,
                "error": f"配置档 {settings.ACTIVE_PROFILE} 不存在，先新建或切回默认档再保存"}
    old: list[str] = []
    existing: dict[str, str] = {}
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                old = f.read().splitlines()
            for line in old:
                stripped = line.strip()
                if "=" in stripped and not stripped.startswith("#"):
                    key, _, val = stripped.partition("=")
                    existing[key.strip()] = val.strip()
    except OSError:
        old, existing = [], {}

    # 一律用 display_value 取值：布尔字段转成 "1"/"0"。直接 str(False) 会写出
    # `MEMAGENT_LOCAL_LLM=False`，而 settings 读的是 `... != "0"` → **False 被当成开**
    # （非空字符串为真）。这种「关掉却开着」的错，从 .env 内容上一眼看不出问题。
    vals: dict = {attr: display_value(attr) for _, attr, _, _ in FIELDS}
    for attr in _SECRET_ATTRS:
        current = str(getattr(settings, attr, "")).strip()
        on_disk = existing.get(ENV_KEYS.get(attr, ""), "").strip()
        vals[attr] = current if current else on_disk      # 保护 3
    for attr, value in (values or {}).items():
        if attr in _FIELD_ATTRS and attr not in _SECRET_ATTRS:
            vals[attr] = value
    keyed = {ENV_KEYS[a]: str(v).strip() for a, v in vals.items() if a in ENV_KEYS}

    backup = ""
    try:
        if old:
            backup = path + ".bak"
            shutil.copyfile(path, backup)
        seen: set[str] = set()
        out: list[str] = []
        for line in old:
            stripped = line.strip()
            name = stripped.split("=", 1)[0].strip() if "=" in stripped else ""
            if name in keyed and not stripped.startswith("#"):
                out.append(f"{name}={keyed[name]}")
                seen.add(name)
            else:
                out.append(line)
        out += [f"{k}={v}" for k, v in keyed.items() if k not in seen]
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(out) + ("\n" if out else ""))
    except OSError as e:
        return {"ok": False, "reason": "io", "kind": kind,
                "error": f"{type(e).__name__}: {e}", "path": path}
    # 落盘后来源回到「文件」——界面上的「已应用（未落盘）」标记随之消失
    for attr in vals:
        key = ENV_KEYS.get(attr)
        if key:
            profiles.set_source(key, profiles.SRC_PROFILE if kind == "profile"
                                else profiles.SRC_ROOT)
    return {"ok": True, "path": path, "kind": kind, "backup": backup,
            "written": sorted(keyed)}


def apply_profile(name: str) -> dict:
    """热切换配置档（空串 = 回默认档，即只用根 `.env`）：重解析档文件 → 写回 settings。

    具名档**只读自己那一份文件**（不叠加根 `.env`），缺键回落 settings 内置默认——
    于是「切到 A 档的结果」不依赖任何别的文件当前长什么样，切换是确定的。

    与 CLI `--profile` 的分工：CLI 是**启动前定档**，这里是**运行期重载**。
    数据目录**不热切**（store 已绑定旧连接，换路径不会换库），返回值里带
    `data_dir_changed` 供调用方提示「LLM 配置即时生效 / 换库需重启」，
    而不是让人以为切了档却还在往旧库里写。
    """
    text = (name or "").strip()
    if text and not profiles.profile_exists(text):
        return {"ok": False, "reason": "missing", "profile": text,
                "error": f"配置档 {text} 不存在",
                "profiles": profiles.available_profiles()}
    cfg, file_source = profiles.resolve_with_source(text)
    applied: list[str] = []
    for env_key, (attr, conv) in PROFILE_HOT_KEYS.items():
        if env_key in PROFILE_FOLLOW:
            continue                                  # 跟随键留到第二遍
        raw = cfg.get(env_key)
        if raw is None:
            fb = PROFILE_FALLBACK.get(env_key, "")
            if fb is None:
                continue
            setattr(settings, attr, conv(fb))
            profiles.set_source(env_key, profiles.SRC_DEFAULT)
        else:
            setattr(settings, attr, conv(raw))
            profiles.set_source(env_key, file_source)
        applied.append(attr)
    for env_key, src_attr in PROFILE_FOLLOW.items():
        attr, conv = PROFILE_HOT_KEYS[env_key]
        raw = cfg.get(env_key)
        if raw is None:
            # 跟随主通道：值取自刚算好的主键，来源也跟随它（不是「默认」）
            setattr(settings, attr, getattr(settings, src_attr))
            profiles.set_source(env_key, file_source)
        else:
            setattr(settings, attr, conv(raw))
            profiles.set_source(env_key, file_source)
        applied.append(attr)
    settings.ACTIVE_PROFILE = text
    os.environ[profiles.PROFILE_ENV] = text
    _sync_global_switches()       # 布尔开关同步进 environ（与 apply_fields 同一口径）
    llm.reset_probes()
    want = (cfg.get("MEMAGENT_DATA_DIR") or "").strip()
    norm = lambda p: os.path.normcase(os.path.normpath(p))   # noqa: E731
    return {
        "ok": True,
        "profile": text,
        "applied": sorted(applied),
        "missing_keys": profiles.missing_keys(text) if text else [],
        "data_dir_changed": bool(want) and norm(want) != norm(settings.DATA_DIR),
        "wanted_data_dir": want,
        "current_data_dir": settings.DATA_DIR,
    }


# ---- 配置档的新建 / 删除 / 补全（把「加一个档」从「手写一个 env 文件」变成一次操作）----
#
# 名字规则：字母/数字/下划线/连字符/中日韩汉字，1~24 字符。**用白名单而不是黑名单**：
# 这个名字会直接拼进文件名，`../`、`a/b`、`CON` 之类必须一开始就挡掉，白名单是唯一
# 能保证这点的写法。
_PROFILE_NAME_RE = re.compile(r"^[0-9A-Za-z_\-\u4e00-\u9fff]{1,24}$")
# Windows 保留设备名（不区分大小写；带扩展名同样被系统拒绝）
_RESERVED_NAMES = frozenset({"con", "prn", "aux", "nul"}
                            | {f"com{i}" for i in range(1, 10)}
                            | {f"lpt{i}" for i in range(1, 10)})


def validate_profile_name(name: str) -> tuple[bool, str]:
    """校验档名，返回 (是否合法, 原因)。"""
    text = (name or "").strip()
    if not text:
        return False, "档名不能为空"
    if not _PROFILE_NAME_RE.match(text):
        return False, "只允许字母/数字/下划线/连字符/汉字，长度 1~24"
    if text.lower() in _RESERVED_NAMES:
        return False, f"{text} 是 Windows 保留设备名，换一个"
    return True, ""


def profile_path(name: str) -> str:
    """档文件绝对路径（config/<name>.env）。名字先过校验，杜绝路径穿越。"""
    ok, why = validate_profile_name(name)
    if not ok:
        raise ValueError(why)
    return str(profiles.profile_path(name))


# 通道 -> 它的「总闸」键：总闸在本档里被**显式清空**时，同通道的其它键按内置默认补齐，
# 而不是照抄当前生效值。否则一个「纯本地」档会被补上 `MEMAGENT_CLOUD_MODEL=prism-ml/bonsai-27b`
# 这种从别的档抄来的值——虽然不生效（key 是空的），但读文件的人会被彻底带偏。
_CHANNEL_GATE: dict[str, str] = {
    "MEMAGENT_CLOUD_API_KEY": "cloud",
    "MEMAGENT_MAINT_API_KEY": "maint",
    "MEMAGENT_CLOUD_EMBED_API_KEY": "embed",
}
_CHANNEL_KEYS_OF: dict[str, tuple[str, ...]] = {
    "cloud": ("MEMAGENT_CLOUD_URL", "MEMAGENT_CLOUD_MODEL",
              "MEMAGENT_CLOUD_FALLBACK_MODELS", "MEMAGENT_CLOUD_PROTOCOL"),
    "maint": ("MEMAGENT_MAINT_URL", "MEMAGENT_MAINT_MODEL"),
    "embed": ("MEMAGENT_CLOUD_EMBED_URL", "MEMAGENT_CLOUD_EMBED_MODEL"),
}
def _closed_channels(present: dict) -> set[str]:
    """该档里被显式关掉的通道（总闸键出现且为空）。"""
    return {chan for key, chan in _CHANNEL_GATE.items()
            if key in present and not (present[key] or "").strip()}


def _profile_body() -> str:
    """新档文件正文：头部注释 + **全部配置项当前值**（含机密真值）。

    为什么含机密：本档从此是**独立**的一份配置（不叠加根 `.env`），Key 不写进来
    就等于这一档没有 Key——「独立」会变成「缺一块」。写进去的 Key 与根 `.env` 里
    本来就在的那把是同一份明文，文件同目录同权限、config/*.env 已在 .gitignore
    忽略，暴露面没有扩大；要换独立 Key，改这一行即可。
    """
    lines = [
        "# ---- 本配置档由 memagent 设置页创建（完整快照，不叠加根 .env）----",
        "# 切档：python main.py --profile <档名> ...  |  export MEMAGENT_PROFILE=<档名>",
        "# 也可以不改命令行：TUI 设置屏与 Web 控制台里点配置档按钮即可切过来。",
        "#",
        "# 优先级（高 -> 低）：真实进程环境变量 > 本文件 > 程序内置默认值。",
        "# 本文件是**完整的一份配置**：切到本档时根 .env 完全不参与。",
        "# 想让某个键回到内置默认，把它删掉或留空即可（留空 = 显式空值）。",
        "#",
        "# 若本档会换**嵌入模型**（向量维度随之改变），请另设数据目录，避免不同维度的向量",
        "# 混进同一个库：把下面 MEMAGENT_DATA_DIR 改成 data/<档名> 即可。",
        "",
    ]
    for _, attr, _, _secret in FIELDS:
        key = ENV_KEYS.get(attr)
        if key:
            lines.append(f"{key}={display_value(attr)}")
    for key, attr in EXTRA_KEYS:
        lines.append(f"{key}={display_value(attr)}")
    # 数据目录也在「通道键」之列（换嵌入模型必须换库），所以完整快照里要显式写出来，
    # 否则 `profiles.missing_keys()` 会把它算成缺键、界面上一片「本档不完整」。
    lines.append("# 数据目录：随档走（换嵌入模型 = 换向量维度 = 必须换库）")
    lines.append(f"MEMAGENT_DATA_DIR={settings.DATA_DIR}")
    return "\n".join(lines) + "\n"


def create_profile(name: str, base: str = "") -> dict:
    """新建配置档文件 `config/<name>.env`。

    `base` 为空 = 以**当前生效值**为模板（写出完整快照，含机密）；否则以某个现有档的
    文件内容**原样复制**为模板（复制来的档可能不完整，返回值里给出缺键清单）。

    为什么值得做成操作、而不是让人手写：档文件里少写一个键**不会报错**，只会安静地
    用内置默认值——而手写时最容易漏的那几项（`LOCAL_LLM`、`LOCAL_EMBED`）恰恰决定
    「这一档到底跑不跑本地」，症状要很久以后才显现。生成的文件把这些键显式写出来。
    """
    text = (name or "").strip()
    ok, why = validate_profile_name(text)
    if not ok:
        return {"ok": False, "reason": "invalid_name", "error": why, "name": text}
    existing = profiles.available_profiles()
    if text in existing:
        return {"ok": False, "reason": "exists", "name": text,
                "error": f"配置档 {text} 已存在", "profiles": existing}
    src = (base or "").strip()
    if src and src not in existing:
        return {"ok": False, "reason": "base_missing", "name": text,
                "error": f"模板档 {src} 不存在", "profiles": existing}
    try:
        os.makedirs(str(profiles.config_dir()), exist_ok=True)
        if src:
            # 按**字节**复制：文本模式会把 CRLF 规范化成 LF（实测 config/cloud.env 通篇
            # CRLF，1831 -> 1797 字节），而这里的承诺是「原样复制」。行尾混用对 .env 解析
            # 没有影响，但「说了原样却不是原样」本身是坏味道，也没必要留这个差异。
            with open(profiles.config_dir() / f"{src}.env", "rb") as f:
                raw = f.read()
            with open(profile_path(text), "wb") as f:
                f.write(raw)
        else:
            # 生成的正文统一 LF：新建档没有历史包袱；行尾不影响 .env 解析。
            with open(profile_path(text), "w", encoding="utf-8", newline="\n") as f:
                f.write(_profile_body())
    except OSError as e:
        return {"ok": False, "reason": "io", "name": text,
                "error": f"{type(e).__name__}: {e}"}
    return {"ok": True, "name": text, "path": profile_path(text), "base": src,
            "missing_keys": profiles.missing_keys(text),
            "profiles": profiles.available_profiles()}


def fill_profile(name: str) -> dict:
    """补全一个**不完整**的档：把缺的通道键按当前生效值追加到文件末尾。

    只在末尾追加（`# ---- 由「补全」追加 ----` 段），原有内容与注释一字不动——
    那些手写注释（为什么这个键必须是这个值）是本仓最贵的资产之一，重写整份文件
    会把它们全丢掉。

    值取自**当前进程的生效值**（就是界面上正显示的那一份）。所以要提醒一句：当前
    生效的若不是这个档，补进去的值来自别的档/根 .env，补完请复核一次。
    """
    text = (name or "").strip()
    ok, why = validate_profile_name(text)
    if not ok:
        return {"ok": False, "reason": "invalid_name", "error": why, "name": text}
    if not profiles.profile_exists(text):
        return {"ok": False, "reason": "missing", "name": text,
                "error": f"配置档 {text} 不存在",
                "profiles": profiles.available_profiles()}
    missing = profiles.missing_keys(text)
    if not missing:
        return {"ok": True, "name": text, "added": [],
                "missing_keys": [], "path": profile_path(text)}
    # env 键 -> settings 属性（反向查表，含设置页之外的进阶键）：只补本模块认识的键。
    # 已被显式关闭的通道，其配套键按**内置默认**补，不照抄当前生效值（见 _CHANNEL_GATE）。
    present = profiles.read_env_file(profiles.profile_path(text))
    closed = _closed_channels(present)
    lines: list[str] = []
    for key in missing:
        attr = _ATTR_OF_KEY.get(key)
        if attr is None:
            continue                       # 通道键表里有、但本模块不管的
        value = display_value(attr)
        for chan, keys in _CHANNEL_KEYS_OF.items():
            if chan in closed and key in keys:
                value = str(PROFILE_FALLBACK.get(key, "") or "")
                break
        lines.append(f"{key}={value}")
    if not lines:
        return {"ok": True, "name": text, "added": [], "missing_keys": missing,
                "path": profile_path(text)}
    path = profile_path(text)
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            body = f.read()
        eol = "\r\n" if "\r\n" in body else "\n"
        tail = "" if body.endswith(("\n", "\r")) else eol
        block = (eol + "# ---- 以下键由「补全」自动追加（值取自当时生效的配置）----" + eol
                 + eol.join(lines) + eol)
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(body + tail + block)
    except OSError as e:
        return {"ok": False, "reason": "io", "name": text,
                "error": f"{type(e).__name__}: {e}"}
    return {"ok": True, "name": text, "added": lines,
            "missing_keys": profiles.missing_keys(text), "path": path}


def delete_profile(name: str) -> dict:
    """删除一个配置档文件。

    正在生效的档**拒绝删除**（先切到别的档）：删掉它并不会把运行中的配置回滚，只会让
    「配置声明的档」与「实际生效的档」分叉——那正是本项目反复踩过的那类幽灵问题。
    """
    text = (name or "").strip()
    ok, why = validate_profile_name(text)
    if not ok:
        return {"ok": False, "reason": "invalid_name", "error": why, "name": text}
    existing = profiles.available_profiles()
    if text not in existing:
        return {"ok": False, "reason": "missing", "name": text,
                "error": f"配置档 {text} 不存在", "profiles": existing}
    if text == (settings.ACTIVE_PROFILE or ""):
        return {"ok": False, "reason": "active", "name": text,
                "error": f"{text} 正在生效，先切到别的档再删", "profiles": existing}
    path = profile_path(text)
    try:
        os.remove(path)
    except OSError as e:
        return {"ok": False, "reason": "io", "name": text,
                "error": f"{type(e).__name__}: {e}"}
    return {"ok": True, "name": text, "path": path,
            "profiles": profiles.available_profiles()}


# ---- 模型发现与实测（设置页「获取模型 / 实测」按钮的后端）----

def list_models(scope: str = "local") -> dict:
    """列出某通道可用的模型（本地走 LM Studio 原生端点，云端走 OpenAI 兼容 /models）。"""
    return models.list_models(scope)


def test_model(model: str, scope: str = "local") -> dict:
    """用指定模型打一次真实请求（**不改动任何全局配置**，见 models.test_model）。"""
    return models.test_model(model, scope)


def probe_status() -> dict:
    """清探测缓存后**重新探测**三通道（会发网络请求，首次可达数秒）。"""
    llm.reset_probes()
    return {
        "available": llm.llm_available(),
        "maintenance_available": llm.maintenance_available(),
        "provider": llm.active_provider(),
        "embed_backend": llm.embed_backend(),
    }


def run_diagnostics() -> list[dict]:
    """五项连通性诊断——与 CLI `main.py test`、TUI 设置屏 `t` 同一实现（`llm.diag`）。"""
    from memagent.adapters.llm.diag import run_diag
    return run_diag()
