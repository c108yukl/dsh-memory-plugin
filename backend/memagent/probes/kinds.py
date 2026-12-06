"""内置探针 kind 的实现：只观察、不修改、每个都有超时。

十二种 kind：path_exists / file_hash / port_listening / cmd_version / git_branch /
env_var / hostname / os_version / cpu_count / gpu_info / disk_usage / command_exists。


统一约定
--------
每个 checker 签名都是 (target, expect, timeout) -> (status, value)：

- status：只返回 "ok" / "fail"；"skip" 由上层 runner 判定（未知 kind、必需
  target 为空）——「检查做不了」和「检查结果是坏」语义不同，但两者都只能来自
  runner 的上下文判断，不该让 checker 重复实现。
- value：给人看的一句话。**env_var 只报「是否设置」不落明文**——环境变量里
  常有 key/token，写进 last_value 再被 sync_state 转成记忆事实就是泄漏。
- checker 内部遇到「检查本身做不了」（命令不存在、路径是目录、端口号非法）
  直接抛异常，由 runner 统一记 fail 并把异常文本写进 last_value：
  错误文案只维护一处，新增 kind 不用抄一遍 try/except。

超时
----
子进程、socket 分别带 timeout；文件哈希按 1MiB 分块并在每块前检查 deadline。
这样「单条探针 <=2s」不依赖具体文件大小和网络行为。
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import time

#: 单条探针的时间预算（含所有子操作）。巡检是「顺手做」的动作，不是长任务。
TIMEOUT_SECONDS = 2.0

# 期望值词表：写成英文/中文/0-1 都认，避免调用方为了一个布尔期望记 API。
_ABSENT_WORDS = frozenset({"missing", "absent", "not_exists", "not-exists", "不存在", "0", "false", "no"})
_SET_WORDS = frozenset({"", "set", "present", "exists", "已设置", "1", "true", "yes"})
_UNSET_WORDS = frozenset({"unset", "absent", "missing", "未设置", "0", "false", "no"})
_CLOSED_WORDS = frozenset({"closed", "down", "absent", "未监听", "0", "false", "no"})


def _expand(target: str) -> str:
    return os.path.expandvars(os.path.expanduser((target or "").strip()))


def _resolve_command(name: str):
    """在 PATH 之外补几个常见用户级安装目录（Windows）。

    为什么需要：uv / dsh 这类工具常装在 %USERPROFILE%\\.local\\bin 或
    %APPDATA%\\npm，但 DSH 子进程的 PATH 未必包含它们。探针若只信 PATH，
    会把「工具其实装了」误判成「记忆过期」，反过来污染记忆。
    """
    name = (name or "").strip()
    if not name:
        return None
    found = shutil.which(name)
    if found:
        return found
    if os.name != "nt" or os.path.isabs(name) or "\\" in name or "/" in name:
        return None
    home = os.path.expanduser("~")
    dirs = (os.path.join(home, ".local", "bin"),
            os.path.join(home, "AppData", "Roaming", "npm"),
            os.path.join(home, ".cargo", "bin"),
            os.path.join(home, "AppData", "Local", "Microsoft", "WinGet", "Links"))
    for folder in dirs:
        for ext in (".exe", ".cmd", ".bat"):
            candidate = os.path.join(folder, name + ext)
            if os.path.isfile(candidate):
                return candidate
    return None


def _command_argv(args: list) -> list:
    """解析出可执行路径；Windows 的 .cmd/.bat 需要通过 cmd.exe /c 才能起。"""
    exe = _resolve_command(args[0]) or args[0]
    if os.name == "nt" and str(exe).lower().endswith((".cmd", ".bat")):
        return [os.environ.get("COMSPEC", "cmd.exe"), "/c", exe] + list(args[1:])
    return [exe] + list(args[1:])


def check_path_exists(target: str, expect: str, timeout: float):
    """target 路径是否存在；expect 为空/存在类词=要求存在，缺失类词=要求不存在。"""
    path = _expand(target)
    if not path:
        raise ValueError("path_exists 需要 target（路径）")
    exists = os.path.exists(path)
    want_absent = (expect or "").strip().lower() in _ABSENT_WORDS
    ok = (not exists) if want_absent else exists
    return ("ok" if ok else "fail"), ("exists" if exists else "missing")


def check_file_hash(target: str, expect: str, timeout: float):
    """计算文件 sha256；expect 为空只要求可读，非空则要求摘要以其为前缀（忽略大小写）。

    前缀而非全等：可手写前 12 位做「文件没被换过」检查，同时不确定值仍可全量比对。
    支持 sha256: 前缀写法（与 sha256sum 输出粘过来一致）。
    """
    path = _expand(target)
    if not path:
        raise ValueError("file_hash 需要 target（文件路径）")
    deadline = time.perf_counter() + timeout
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if time.perf_counter() > deadline:
                raise TimeoutError(f"哈希超时(>{timeout:.1f}s)")
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    hexdigest = digest.hexdigest()
    want = (expect or "").strip().lower()
    if want.startswith("sha256:"):
        want = want[len("sha256:"):]
    ok = (not want) or hexdigest.startswith(want)
    return ("ok" if ok else "fail"), hexdigest


def _parse_host_port(target: str):
    text = (target or "").strip()
    if not text:
        raise ValueError("port_listening 需要 target（端口或 host:port）")
    host = "127.0.0.1"
    if ":" in text:
        host, _, port_text = text.rpartition(":")
        host = host.strip().strip("[]") or "127.0.0.1"
    else:
        port_text = text
    port = int(port_text)
    if not 0 < port < 65536:
        raise ValueError(f"端口越界: {port}")
    return host, port


def check_port_listening(target: str, expect: str, timeout: float):
    """尝试 TCP 连接；expect 为空/监听类词=要求能连上，关闭类词=要求连不上。"""
    host, port = _parse_host_port(target)
    listening = False
    try:
        with socket.create_connection((host, port), timeout=min(timeout, 1.0)):
            listening = True
    except OSError:
        listening = False          # 连接被拒/超时/不可达都是「没在监听」
    want_closed = (expect or "").strip().lower() in _CLOSED_WORDS
    ok = (not listening) if want_closed else listening
    return ("ok" if ok else "fail"), ("listening" if listening else "closed")


def check_cmd_version(target: str, expect: str, timeout: float):
    """执行命令并取版本号首行；expect 非空时要求输出包含该子串（忽略大小写）。

    target 只含一个 token 时自动补 --version（python/node 都支持）；带参数
    （如 "git --version"）则按原样执行。带空格的路径请自行加引号。
    """
    args = [a.strip('"') for a in shlex.split(target or "", posix=False)]
    if not args:
        raise ValueError("cmd_version 需要 target（命令）")
    if len(args) == 1:
        args = args + ["--version"]
    try:
        proc = subprocess.run(_command_argv(args), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError as exc:
        raise RuntimeError(f"命令不存在: {args[0]}") from exc
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    first = next((line.strip() for line in out.splitlines() if line.strip()), "")
    first = first[:200]
    want = (expect or "").strip().lower()
    ok = proc.returncode == 0 and (not want or want in out.lower())
    return ("ok" if ok else "fail"), (first or f"exit={proc.returncode}")


def check_git_branch(target: str, expect: str, timeout: float):
    """读仓库当前分支名（git -C <path> rev-parse --abbrev-ref HEAD）。

    target 为空时检查当前工作目录——巡检本仓库自身状态是最常见用法。
    detached HEAD 返回 HEAD；expect 为空只要求 git 能读到分支。
    """
    repo = _expand(target) or os.getcwd()
    proc = subprocess.run(["git", "-C", repo, "rev-parse", "--abbrev-ref", "HEAD"],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "git 执行失败").strip()[:200]
        raise RuntimeError(detail)
    branch = next((line.strip() for line in (proc.stdout or "").splitlines() if line.strip()), "")
    want = (expect or "").strip()
    ok = bool(branch) and (not want or branch == want)
    return ("ok" if ok else "fail"), (branch or "unknown")


def check_env_var(target: str, expect: str, timeout: float):
    """检查环境变量。

    expect 为空/已设置类词 = 要求存在；未设置类词 = 要求不存在；其它值 =
    要求真实值全等（但 value 只回「已设置(len=N)」，绝不落明文）。
    """
    name = (target or "").strip()
    if not name:
        raise ValueError("env_var 需要 target（变量名）")
    raw = os.environ.get(name)
    want = (expect or "").strip()
    low = want.lower()
    if low in _UNSET_WORDS:
        ok = raw is None
    elif low in _SET_WORDS:
        ok = raw is not None
    else:
        ok = raw == want
    value = "未设置" if raw is None else f"已设置(len={len(raw)})"
    return ("ok" if ok else "fail"), value


def check_hostname(target: str, expect: str, timeout: float):
    """核对本机主机名（忽略大小写、允许子串，fqdn 才能包含短名）。

    target 留空即可；expect 为空只记录当前主机名（不判好坏）。
    """
    actual = socket.gethostname().strip()
    want = (expect or "").strip().lower()
    ok = bool(actual) and (not want or want in actual.lower())
    return ("ok" if ok else "fail"), actual


def check_os_version(target: str, expect: str, timeout: float):
    """核对操作系统画像（platform.platform() 的子串）。

    target 可留空；expect 通常写 build 号（如 10.0.26300）——只写 "11" 太弱，
    因为 "Windows-11" 本来就会出现在 platform 串里。
    """
    actual = platform.platform()
    want = (expect or "").strip().lower()
    ok = bool(actual) and (not want or want in actual.lower())
    return ("ok" if ok else "fail"), actual[:200]


def check_cpu_count(target: str, expect: str, timeout: float):
    """核对逻辑 CPU 数；expect 支持精确值或 >=N / <=N 比较。"""
    actual = os.cpu_count() or 0
    want = (expect or "").strip()
    if not want:
        ok = actual > 0
    else:
        match = re.fullmatch(r"(>=|<=|>|<|==)?\s*(\d+)", want)
        if match is None:
            raise ValueError(f"cpu_count 的 expect 应是数字或比较式: {want!r}")
        op, number = match.group(1) or "==", int(match.group(2))
        ok = {"==": actual == number, ">=": actual >= number,
              "<=": actual <= number, ">": actual > number,
              "<": actual < number}[op]
    return ("ok" if ok else "fail"), f"{actual} 个逻辑 CPU"


#: 磁盘占用是易变项：记忆里的百分比只做「漂移检测」，不要求精确相等。
DISK_TOLERANCE_PP = 5.0


def check_disk_usage(target: str, expect: str, timeout: float):
    """核对盘符已用百分比；expect 是百分比，允许 ±5 个百分点漂移。

    target 形如 "C:" / "D:\\" / "/"；value 同时报可用空间，便于人判断是否真的危险。
    """
    path = _expand(target)
    if not path:
        raise ValueError("disk_usage 需要 target（盘符或路径）")
    usage = shutil.disk_usage(path)
    used_pct = (usage.used / usage.total * 100.0) if usage.total else 0.0
    free_gb = usage.free / (1024.0 ** 3)
    detail = f"{used_pct:.1f}% 已用（{free_gb:.1f}GB 可用）"
    want = (expect or "").strip()
    if not want:
        return "ok", detail
    match = re.search(r"-?\d+(?:\.\d+)?", want)
    if match is None:
        raise ValueError(f"disk_usage 的 expect 应是百分比: {want!r}")
    expected = float(match.group())
    ok = abs(used_pct - expected) <= DISK_TOLERANCE_PP
    detail += f"；期望 {expected:g}±{DISK_TOLERANCE_PP:g}pp"
    return ("ok" if ok else "fail"), detail


#: nvidia-smi 报的显存总量按 MiB 比较；8GB 标称卡常见 8151 MiB，留 128MiB 容差。
GPU_MEMORY_TOLERANCE_MIB = 128


def _gpu_rows(timeout: float):
    query = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    try:
        proc = subprocess.run(query, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
    except FileNotFoundError as exc:
        raise RuntimeError("命令不存在: nvidia-smi") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "nvidia-smi 执行失败").strip()[:200]
        raise RuntimeError(detail)
    rows = []
    for line in (proc.stdout or "").splitlines():
        line = line.strip()
        if not line:
            continue
        name, _, memory = line.rpartition(",")
        rows.append((name.strip(), memory.strip()))
    if not rows:
        raise RuntimeError("nvidia-smi 没有返回 GPU")
    return rows


def check_gpu_info(target: str, expect: str, timeout: float):
    """核对 NVIDIA GPU 型号或显存（只读 nvidia-smi，不加载驱动/模型）。

    target: "name"（默认）= 显卡名称子串；"memory.total" = 显存总量，允许
    128MiB 容差（标称 8GB 的卡实际常见 8151MiB）。
    """
    rows = _gpu_rows(timeout)
    kind = (target or "name").strip().lower()
    want = (expect or "").strip().lower()
    if kind in ("name", "gpu", "model", "型号"):
        actual = "; ".join(name for name, _ in rows)
        ok = bool(actual) and (not want or want in actual.lower())
        return ("ok" if ok else "fail"), actual[:200]
    if kind in ("memory.total", "memory", "vram", "显存"):
        values = []
        for _, memory in rows:
            match = re.search(r"\d+(?:\.\d+)?", memory)
            if match:
                values.append(float(match.group()))
        actual = "; ".join(memory for _, memory in rows)
        if not values:
            return "fail", actual or "nvidia-smi 未报显存"
        if not want:
            return "ok", actual
        match = re.match(r"([\d.]+)\s*(mib|mb|gib|gb)?", want)
        if match is None:
            raise ValueError(f"gpu_info 的 expect 应是显存值: {want!r}")
        number = float(match.group(1))
        unit = (match.group(2) or "mib").lower()
        target_mib = number * 1024.0 if unit in ("gb", "gib") else number
        ok = any(abs(value - target_mib) <= GPU_MEMORY_TOLERANCE_MIB for value in values)
        return ("ok" if ok else "fail"), actual[:200]
    raise ValueError(f"gpu_info 的 target 只支持 name / memory.total: {target!r}")


def check_command_exists(target: str, expect: str, timeout: float):
    """核对命令是否存在（不执行）；expect 为空/存在类词=要求存在，缺失类词=要求不存在。"""
    name = (target or "").strip()
    if not name:
        raise ValueError("command_exists 需要 target（命令名）")
    found = _resolve_command(name)
    want_absent = (expect or "").strip().lower() in _ABSENT_WORDS
    ok = (found is None) if want_absent else (found is not None)
    return ("ok" if ok else "fail"), (found or f"{name} 不存在")


#: kind -> checker。新增 kind 只需在这里登记 + 在 KIND_NEEDS_TARGET 里决定是否强制 target。
KINDS = {
    "path_exists": check_path_exists,
    "file_hash": check_file_hash,
    "port_listening": check_port_listening,
    "cmd_version": check_cmd_version,
    "git_branch": check_git_branch,
    "env_var": check_env_var,
    "hostname": check_hostname,
    "os_version": check_os_version,
    "cpu_count": check_cpu_count,
    "gpu_info": check_gpu_info,
    "disk_usage": check_disk_usage,
    "command_exists": check_command_exists,
}

#: 没有 target 就无法检查的 kind（git_branch 例外：空 = 当前目录；
#: hostname/os_version/cpu_count/gpu_info 有合理默认值）。
KIND_NEEDS_TARGET = frozenset({
    "path_exists", "file_hash", "port_listening", "cmd_version", "env_var",
    "disk_usage", "command_exists",
})

#: runner 统一给异常文本加的前缀（测试与报表按它区分「检查结果是坏」和「检查做不了」）。
_ERROR_PREFIX = "error: "
