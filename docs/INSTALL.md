# 安装 DSH Memory

## 应用内安装

在 DSH 的「插件 → 添加插件」粘贴对应版本的公开 `.tgz` 地址，接受安装并启用组合包。发布页同时提供适合 Windows Desktop 的安装 ZIP 和 SHA-256 校验文件。

[下载发布包](https://github.com/c108yukl/dsh-memory-plugin/releases/latest)

## 命令行

```sh
dsh plugin --profile web add https://github.com/c108yukl/dsh-memory-plugin/releases/download/v0.10.1/dsh-supermemory-plugin-0.10.1.tgz
```

管理 Windows Desktop 时，先退出应用，再使用它自带的 `resources/runtime/cli/bin/dsh.cmd`，将 profile 改为 `desktop`。普通 npm 安装的 `dsh` 用于 Web 等非 Desktop profile。

## 升级旧链接

先安装并运行一次 DSH Desktop。确认 `python --version` 为 3.10 或更新版本。解压 Windows ZIP，完全退出 Desktop，双击 `install-desktop.cmd`，完成后重新打开应用。

安装器处理旧版 `link:` 安装，并保留原有设置补丁和数据目录。旧的实验包 `dsh-memory-agent` 和当前的 `dsh-supermemory-plugin` 使用同一组接口。迁移之前先在插件列表停用实验包。

如果 Windows 安装目录没有被自动发现，可在解压后的目录运行：

```powershell
.\install-desktop.ps1 -DshCli "C:/path/to/DeepSeek Harness/resources/runtime/cli/bin/dsh.cmd"
```

## 首次使用与排查

进入「设置 → 记忆库」，检查 Python 解释器及维护、嵌入通道。云端维护模型会接收自动记忆的输入文本。需要离线使用时，可关闭自动记忆并手动保存事实。

启用后可在任一会话找到「记忆库」。如果页签缺失，先确认安装到了当前 profile、组合包已启用，再重启应用。若后端启动失败，优先检查 Python 路径。已有库请在升级前通过原版本的备份操作备份。

记忆默认位于 `<DSH_HOME>/supermemory`。卸载组合包或滚回 GitHub 旧版时保留该目录。
