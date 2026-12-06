/**
 * 供应商预设与 DSH 凭证读取 —— 宿主侧与执行层共用的小模块。
 *
 * 为什么必须共用：
 *  1) OpenCode Go 网关要求客户端自报 User-Agent，并给每条会话带稳定的
 *     x-opencode-session。设置页的「测」按钮走 Node fetch，真正干活的是
 *     Python 的 CloudClient（memagent/adapters/llm/cloud_client.py）。两个入口都要
 *     发送这两类请求头，以满足网关要求。
 *  2) OpenCode Go 是订阅制：key 就在 ~/.dsh/.credentials.yaml 的 refs 里
 *     （DSH 自己的 opencode-go provider 也用它）。插件只读这一处，不把 key
 *     复制进 cordis.patch.yml，用户轮换 key 后无需回来改插件配置。
 *
 * 本模块只做纯函数 + 只读文件，不依赖 cordis 上下文，可被 index.js 与 runner.js 同时引用。
 */

import { readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

const { name, version } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))

/** Go 订阅的统一入口（OpenAI 兼容） */
export const OPENCODE_GO_BASE = 'https://opencode.ai/inference/go/openai/v1'
/** Go 上的目标模型；推理型，需给足 max_tokens，否则 content 会被推理吃空 */
export const OPENCODE_GO_MODEL = 'deepseek-v4.1-flash'
/** 自报身份：Go 文档要求可识别的客户端 UA */
export const OPENCODE_UA = `${name}/${version} (+https://github.com/c108yukl/dsh-supermemory-plugin)`
/** 凭证库里的键名（与 DSH 内置 opencode-go provider 的 apiKeyEnv 一致） */
export const OPENCODE_CREDENTIAL = 'OPENCODE_GO_API_KEY'

/**
 * 一键预设。只描述「写入哪些通道字段」，实际写回由宿主 settings 服务完成。
 * 注意：预设刻意不写 apiKey —— key 在运行时解析，避免明文落进配置文件。
 */
export const PROVIDER_PRESETS = {
  'opencode-go': {
    label: 'OpenCode Go 订阅',
    baseUrl: OPENCODE_GO_BASE,
    model: OPENCODE_GO_MODEL,
    credential: OPENCODE_CREDENTIAL,
    /** 只有主对话 + 维护两组能走 Go；嵌入与决策通道保持原样 */
    channels: ['chat', 'maintenance'],
    note: '主对话与维护走 OpenCode Go（deepseek-v4.1-flash）；Go 不提供 embeddings，'
      + '嵌入仍用原通道；决策通道需要 SystemOne，Go 不支持，保持不变。',
  },
}

/** 这个 baseUrl 是不是 OpenCode 的推理网关（Go 订阅或 Console 按量付费都算） */
export function isOpenCodeUrl(baseUrl) {
  try {
    const parsed = new URL(String(baseUrl || ''))
    const host = parsed.hostname.toLowerCase()
    return (host === 'opencode.ai' || host.endsWith('.opencode.ai'))
      && parsed.pathname.includes('/inference/')
  } catch {
    return false
  }
}

/**
 * OpenCode 网关专用请求头。
 * 会话 id 用 profile/userId 拼：同一个 DSH 配置档 + 用户每次都是同一个值，
 * 但不同配置档互不混淆（Go 用它归并同一条会话的用量）。
 */
export function openCodeHeaders(baseUrl, profile = '', userId = '') {
  if (!isOpenCodeUrl(baseUrl)) return {}
  const session = ['dsh-supermemory-plugin', profile, userId]
    .map((s) => String(s || '').trim())
    .filter(Boolean)
    .join(':')
  return {
    'user-agent': OPENCODE_UA,
    'x-opencode-session': session,
  }
}

/** DSH 桌面版凭证库的位置（纯函数便于测试覆盖） */
export function dshCredentialPath(home = homedir()) {
  return join(home, '.dsh', '.credentials.yaml')
}

/**
 * 读一个 DSH 凭证。优先级：进程环境变量 > ~/.dsh/.credentials.yaml 的 refs 段。
 *
 * 只解析 refs 段：records 段里是同名的登录态记录，不能当 key 用。
 * 读不到就返回空（不抛错）——调用方负责提示用户手填。
 *
 * @returns {{ key: string, source: 'env'|'credentials'|'' }}
 */
export function readDshCredential(name, { env = process.env, file = dshCredentialPath() } = {}) {
  const fromEnv = String(env?.[name] || '').trim()
  if (fromEnv) return { key: fromEnv, source: 'env' }

  let raw = ''
  try {
    raw = readFileSync(file, 'utf8')
  } catch {
    return { key: '', source: '' }
  }

  let inRefs = false
  for (const line of raw.split(/\r?\n/)) {
    // 顶层键（version/refs/records）决定后续缩进行的归属
    if (/^\S/.test(line)) {
      inRefs = /^refs\s*:/.test(line)
      continue
    }
    if (!inRefs) continue
    const m = line.match(/^\s+([A-Za-z0-9_]+)\s*:\s*(.*?)\s*$/)
    if (!m || m[1] !== name) continue
    const value = m[2].replace(/^["']|["']$/g, '').trim()
    if (value) return { key: value, source: 'credentials' }
  }
  return { key: '', source: '' }
}

/** 通道 → 它用到的三个环境变量名 */
export const CHANNEL_ENV = {
  chat: { url: 'MEMAGENT_CLOUD_URL', model: 'MEMAGENT_CLOUD_MODEL', key: 'MEMAGENT_CLOUD_API_KEY' },
  maintenance: { url: 'MEMAGENT_MAINT_URL', model: 'MEMAGENT_MAINT_MODEL', key: 'MEMAGENT_MAINT_API_KEY' },
  embed: { url: 'MEMAGENT_CLOUD_EMBED_URL', model: 'MEMAGENT_CLOUD_EMBED_MODEL', key: 'MEMAGENT_CLOUD_EMBED_API_KEY' },
  decision: { url: 'MEMAGENT_DECISION_URL', model: 'MEMAGENT_DECISION_MODEL', key: 'MEMAGENT_DECISION_API_KEY' },
}

/** Apply the same channel settings when launching the CLI, the bridge and a connection test. */
export function buildModelEnv(cfg = {}) {
  const env = {}
  for (const [channel, fields] of Object.entries(CHANNEL_ENV)) {
    for (const [field, suffix] of [['url', 'BaseUrl'], ['model', 'Model'], ['key', 'ApiKey']]) {
      const value = cfg[channel + suffix]
      if (typeof value === 'string' && value.trim()) env[fields[field]] = value.trim()
    }
  }
  for (const channel of ['chat', 'maintenance']) {
    const { url, key } = CHANNEL_ENV[channel]
    if (isOpenCodeUrl(env[url]) && !env[key]) {
      const credential = readDshCredential(OPENCODE_CREDENTIAL)
      if (credential.key) env[key] = credential.key
    }
  }
  env.MEMAGENT_OPENCODE_SESSION = [name, cfg.profile, cfg.userId]
    .map((part) => String(part || '').trim()).filter(Boolean).join(':')
  return env
}
