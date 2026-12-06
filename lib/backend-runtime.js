/**
 * lib/backend-runtime.js —— 解析「这次到底跑哪个 memory-agent 后端」
 *
 * 插件有两种运行模式：
 *
 *  1. managed（默认，projectPath 留空）
 *     直接跑插件包内自带的 backend/（main.py + memagent/），零安装、零 venv。
 *     用户数据写到 DSH 用户目录（默认 <DSH_HOME>/supermemory），绝不动插件包
 *     自身；升级插件不会碰记忆库。
 *
 *  2. external（projectPath 非空）
 *     老行为：跑用户指定的 memory-agent 源码目录，数据仍然在它自己的 data/ 下。
 *     这样已有部署、已有库可以原样接进来，不被强制迁移。
 *
 * 这里只做纯路径/环境解析，不 spawn、不读数据库；runner 与常驻桥共用同一份
 * 结果，避免出现「工具走内置后端、记忆浏览页走外部路径」这种撕裂。
 */

import { existsSync, mkdirSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, isAbsolute, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

/** 插件包根目录（本文件在 <plugin>/lib/ 下） */
export const PLUGIN_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..')

/** 随 npm 包分发的后端快照 */
export const BUNDLED_BACKEND = join(PLUGIN_ROOT, 'backend')

/** 内置后端的默认数据目录：放在 DSH 家目录下，跟随用户而不是跟随包 */
export const DEFAULT_DATA_ROOT = join(
  process.env.DSH_HOME || join(homedir(), '.dsh'),
  'supermemory',
)

/** 允许用环境变量把内置模式的数据目录挪走（测试 / 多实例） */
const DATA_DIR_ENV = 'SUPERMEMORY_DATA_DIR'

/** 目录创建只做一次，避免每次工具调用都 mkdir */
const ensured = new Set()

function ensureDir(dir) {
  if (!dir || ensured.has(dir)) return
  try {
    mkdirSync(dir, { recursive: true })
    ensured.add(dir)
  } catch {
    // 建不出来不在这里抛：真正 spawn 时会给出更具体的错误；只读接口也不该崩
  }
}

/** 一个目录是不是完整的 memory-agent 后端 */
export function looksLikeBackend(dir) {
  const root = String(dir || '').trim()
  if (!root) return false
  return existsSync(join(root, 'main.py')) && existsSync(join(root, 'memagent'))
}

/**
 * 极简 .env 解析。与 memagent/profiles.py 的 read_env_file 同语义：
 * 跳过空行与 # 注释，按第一个 = 切分，key/value 各自 strip。
 * 读不到 / 解析失败 -> 空对象（调用方不需要先判断存在性）。
 */
export function readEnvFile(file) {
  try {
    const raw = readFileSync(file, 'utf8')
    const out = {}
    for (const line of raw.split(/\r?\n/)) {
      const text = line.trim()
      if (!text || text.startsWith('#') || !text.includes('=')) continue
      const idx = text.indexOf('=')
      const key = text.slice(0, idx).trim()
      if (!key) continue
      out[key] = text.slice(idx + 1).trim().replace(/^["']|["']$/g, '')
    }
    return out
  } catch {
    return {}
  }
}

/**
 * 解析本次运行的后端。
 *
 * @param {{ projectPath?: string }} cfg 插件配置快照（原始值，不是解析后的）
 * @returns {{
 *   mode: 'managed'|'external',
 *   projectPath: string,
 *   dataDir: string,
 *   backupDir: string,
 *   envFile: string,
 *   env: Record<string,string>,
 *   bundledAvailable: boolean,
 *   warning: string,
 * }}
 */
export function resolveBackend(cfg = {}) {
  const explicitRaw = String(cfg.projectPath || '').trim()
  const bundledAvailable = looksLikeBackend(BUNDLED_BACKEND)

  // ── 外部后端：保留老行为，不注入 MEMAGENT_DATA_DIR，不碰它的 data/ ──
  if (explicitRaw) {
    const projectPath = isAbsolute(explicitRaw) ? explicitRaw : resolve(explicitRaw)
    return {
      mode: 'external',
      projectPath,
      dataDir: join(projectPath, 'data'),
      backupDir: join(projectPath, 'data', 'backups'),
      envFile: join(projectPath, '.env'),
      env: {},
      bundledAvailable,
      warning: looksLikeBackend(projectPath)
        ? ''
        : `外部后端目录不可用：${projectPath} 里找不到 main.py 或 memagent/。`
          + '清空「项目路径」即可改用插件内置后端。',
    }
  }

  // ── 内置后端：代码在包里，数据在用户目录 ──
  const dataDir = resolve(
    String(process.env[DATA_DIR_ENV] || '').trim() || DEFAULT_DATA_ROOT,
  )
  ensureDir(dataDir)
  ensureDir(join(dataDir, 'logs'))

  return {
    mode: 'managed',
    projectPath: BUNDLED_BACKEND,
    dataDir,
    backupDir: join(dataDir, 'backups'),
    envFile: join(dataDir, '.env'),
    // PYTHONDONTWRITEBYTECODE：不往 node_modules 里写 __pycache__。
    // 包目录可能只读、升级时整目录替换，留下 .pyc 只会制造「旧代码还在跑」的错觉。
    env: {
      MEMAGENT_DATA_DIR: dataDir,
      PYTHONDONTWRITEBYTECODE: '1',
    },
    bundledAvailable,
    warning: bundledAvailable
      ? ''
      : `插件包缺少内置后端：${BUNDLED_BACKEND}。请重新安装完整插件包。`,
  }
}

/**
 * 把内置后端的可选 .env 合并进子进程环境。
 *
 * 只对 managed 模式做：外部模式的 .env 由 Python 自己加载（老行为），
 * 这里再读一遍反而可能改变既有优先级。优先级固定为：
 *   内置 .env < 真实进程环境 < 插件设置页模型通道 < 后端强制环境
 */
export function backendEnv(cfg, base = process.env) {
  const backend = resolveBackend(cfg)
  const fileEnv = backend.mode === 'managed' ? readEnvFile(backend.envFile) : {}
  return {
    ...fileEnv,
    ...base,
    ...(backend.env || {}),
  }
}

/**
 * 让调用方决定「是不是该报错」时用的统一文案。
 * runner / bridge 在真正 spawn 前都调一次，保证错误信息指向可执行的下一步。
 */
export function backendProblem(backend) {
  if (!backend || !backend.projectPath) return '没有可用的 memory-agent 后端路径'
  if (!existsSync(join(backend.projectPath, 'main.py'))) {
    return `找不到 ${join(backend.projectPath, 'main.py')}`
  }
  if (!existsSync(join(backend.projectPath, 'memagent'))) {
    return `找不到 ${join(backend.projectPath, 'memagent')}`
  }
  return ''
}
