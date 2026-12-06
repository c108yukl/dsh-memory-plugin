# DSH Memory · 记忆库

DeepSeek Harness 的长期记忆插件。它能按工作区保留项目约定，在新会话召回相关内容，并让用户核对记忆的来源和生效时间。

## 安装

需要 DeepSeek Harness 及 Python 3.10 或更新版本。Python 须可通过 `python` 命令启动，也可在插件设置里填写解释器路径。

**图形入口**：在 DSH 的「插件 → 添加插件」填入公开发布包地址，安装后启用。

```text
https://github.com/c108yukl/dsh-memory-plugin/releases/download/v0.10.1/dsh-supermemory-plugin-0.10.1.tgz
```

**Web 命令行**：`dsh plugin --profile web add https://github.com/c108yukl/dsh-memory-plugin/releases/download/v0.10.1/dsh-supermemory-plugin-0.10.1.tgz`。

**Windows Desktop**：如需从旧版开发链接升级，下载 [Windows 安装包](https://github.com/c108yukl/dsh-memory-plugin/releases/latest)，解压，退出 Desktop 后双击 `install-desktop.cmd`。安装器调用 Desktop 自带的 DSH CLI，并保留已有设置和数据库。

**DSH 自定义发现页**：启用「自定义插件索引」，添加 [DSH Memory 索引](https://raw.githubusercontent.com/c108yukl/dsh-memory-plugin/main/market/index.json) 后，可从发现页打开插件卡片并安装。

安装详情与故障排查见 [安装文档](docs/INSTALL.md)。

## 第一次使用

1. 打开新会话，说「请记住，这个项目的构建命令是 pnpm build」。
2. 从会话顶部打开「记忆库 → 工作区与历史」，确认收到保存回执。展开事实可查原话。
3. 在「召回预览」输入「这个项目怎么构建」检查召回结果。换到另一个工作区，可检查项目内容是否隔离。

- **工作区与历史**支持个人层、项目层和历史有效值查询。
- **自动记忆**默认开启。它在一次用户轮次完成后，将需提炼的文本发给配置的维护模型，调用计入「用量」。可在「设置 → 记忆库」关闭。
- **冲突**支持手动裁决，也支持 Agent 依据本机证据核验信息类冲突。
- **项目卡片**默认关闭。启用后可查看项目说明标题和近期事实。
- 内置 Python 后端使用本地 SQLite。默认数据目录为 `<DSH_HOME>/supermemory`。

## 开发

```sh
pnpm install --frozen-lockfile
npm test
python -m pytest
npm run test:workspace
npm run test:package
```

Windows 安装包由 `npm run release:windows` 生成。存储、备份和生命周期说明见 [记忆生命周期](docs/MEMORY-LIFECYCLE.md)。

[MIT License](LICENSE)
