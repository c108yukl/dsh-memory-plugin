/**
 * lib/runner.js —— 调用 memory-agent 的 Python CLI
 *
 * 设计要点：
 *  1. 一律 spawn + 数组参数，不经 shell —— 记忆内容里出现引号/管道/中文都不会出问题。
 *  2. 全局参数 `--profile` / `--user` 必须写在**子命令之前**（memory-agent 的 argparse 约定）。
 *  3. 强制 UTF-8：Windows 下管道默认编码会让中文变乱码。
 *  4. 超时用 AbortSignal + 进程树兜底 kill（Python 会拉起子进程，裸 kill 可能留孤儿）。
 *  5. 错误信息带上 stderr 尾部，否则排查时只能看到 "exit 1"。
 */

import { spawn } from 'node:child_process'
import { appendFileSync, renameSync, statSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { buildModelEnv } from './providers.js'
import { backendEnv, backendProblem, resolveBackend } from './backend-runtime.js'

const IS_WIN = process.platform === 'win32'

/** 打开 debugTiming 后，每次 CLI 调用的耗时追加到这里，用于定位慢在哪 */
export const TIMING_LOG = join(tmpdir(), 'dsh-supermemory-plugin-timing.jsonl')

/**
 * 日志轮转上限。debugTiming 一旦常开（排查期往往会开很久），这份 jsonl 只增不减：
 * 实测一天下来已经是几十行、持续增长，长期开着会悄悄吃掉磁盘，也让「看最近几条」
 * 变得费劲。超过上限就滚成 `.1`（只保留一代，够定位问题即可）。
 */
const TIMING_LOG_MAX_BYTES = 1024 * 1024

function rotateIfNeeded() {
  try {
    const st = statSync(TIMING_LOG)
    if (st.size < TIMING_LOG_MAX_BYTES) return
    // 只留一代：rename 会覆盖旧的 .1，不累积
    renameSync(TIMING_LOG, `${TIMING_LOG}.1`)
  } catch { /* 文件还不存在 / 正被别的进程轮转：跳过即可 */ }
}

/**
 * 追加一行诊断记录。index.js 的 traceLog 也走这里，保证两份日志格式一致、
 * 共享同一套轮转规则。
 */
export function appendTiming(entry) {
  try {
    rotateIfNeeded()
    appendFileSync(TIMING_LOG, `${JSON.stringify(entry)}\n`, 'utf8')
  } catch { /* 记录失败不影响主流程 */ }
}

function recordTiming(getConfig, args, ms, code, timedOut) {
  try {
    if (!getConfig().debugTiming) return
    appendTiming({
      at: new Date().toISOString(),
      cmd: args[0] || '(none)',
      // 参数里的长文本（比如检索词）截断显示，但要保留全部开关，否则会把 --deep 之类漏掉
      args: args.slice(1).map((a) => (typeof a === 'string' && a.length > 60 ? `${a.slice(0, 60)}…(${a.length}字)` : a)),
      ms: Math.round(ms),
      code,
      timedOut: !!timedOut,
    })
  } catch { /* 记录失败不影响主流程 */ }
}

/** 单次调用最多保留多少 stderr 字符，防止把整个 traceback 灌进模型上下文 */
const STDERR_TAIL = 2000

/**
 * stdout 硬上限。`inspect` 这类命令在库很大时能吐几十 MB，
 * 不设上限会直接吃满进程内存，也会让模型上下文爆掉。
 */
const MAX_STDOUT = 2_000_000
/** stderr 另设上限。traceback 通常几千字符，留 256KB 足够排查 */
const MAX_STDERR = 256_000

export class MemoryAgentError extends Error {
  constructor(message, { code, stderr, stdout } = {}) {
    super(message)
    this.name = 'MemoryAgentError'
    this.code = code
    this.stderr = stderr
    this.stdout = stdout
  }
}

/**
 * 造一个执行器。cfg 从外部闭包取，这样设置页改完立刻生效（不需要重建执行器）。
 * @param {() => { projectPath: string, pythonPath: string, profile?: string, userId?: string, timeoutMs?: number }} getConfig
 */
export function createRunner(getConfig) {
  /**
   * @param {string[]} args 子命令及其参数
   * @param {{ signal?: AbortSignal, timeoutMs?: number, raw?: boolean, stdin?: string, env?: Record<string,string>, userId?: string }} [opts]
   *        raw   —— 直接透传参数给 python（不拼 main.py），用于 `python -c` 内联脚本
   *        stdin —— 写进子进程标准输入的内容（用 stdin 传参避开命令行长度与转义问题）
   *        env   —— 额外环境变量，优先级最高
   * @returns {Promise<{ stdout: string, stderr: string, code: number }>}
   */
  return async function run(args, opts = {}) {
    let cfg = getConfig()
    // 会话级路由：只覆盖本次 spawn 的 --user，不改变全局配置。
    if (opts.userId) cfg = { ...cfg, userId: String(opts.userId) }
    // projectPath 留空 = 跑插件内置 backend；非空 = 跑外部源码目录（老行为）。
    // 两条路径都必须先解析再 spawn，否则「工具可用、记忆浏览页不可用」会各走各的。
    const backend = resolveBackend(cfg)
    const problem = backendProblem(backend)
    if (problem) {
      throw new MemoryAgentError(
        problem + (backend.warning ? `（${backend.warning}）` : ''),
        { code: 'NO_PROJECT' },
      )
    }

    const project = backend.projectPath
    const mainPy = join(project, 'main.py')
    const python = String(cfg.pythonPath || 'python').trim() || 'python'

    // 全局参数在前，子命令在后
    // opts.raw：直接透传参数给 python，不拼 main.py。
    // 用于 `python -c "..."` 这类内联脚本（比如调 SqliteRepo.backup 做热备份）。
    const argv = opts.raw ? [...args] : [mainPy]
    if (!opts.raw) {
      if (cfg.profile) argv.push('--profile', String(cfg.profile))
      if (cfg.userId) argv.push('--user', String(cfg.userId))
      argv.push(...args)
    }

    const timeoutMs = opts.timeoutMs ?? cfg.timeoutMs ?? 120_000
    const startedAt = Date.now()

    return await new Promise((resolve, reject) => {
      const child = spawn(python, argv, {
        cwd: project,
        windowsHide: true,
        env: {
          ...backendEnv(cfg),
          PYTHONIOENCODING: 'utf-8',
          PYTHONUTF8: '1',
          PYTHONUNBUFFERED: '1',
          // 设置页里填了模型地址/模型名就用它覆盖 .env；留空则完全走 .env
          ...buildModelEnv(cfg),
          ...(opts.env || {}),
        },
        // Windows 上必须走 shell 吗？不。.exe 直接执行即可，shell 反而带来转义问题。
      })

      let out = ''
      let err = ''
      let settled = false
      let timer
      /** @type {null | (() => void)} */
      let onAbort = null

      const finish = (fn, value) => {
        if (settled) return
        settled = true
        if (timer) clearTimeout(timer)
        // 不摘监听器的话，长生命周期的 signal（agent 的）会累积回调
        if (opts.signal && onAbort) opts.signal.removeEventListener('abort', onAbort)
        fn(value)
      }

      const killTree = () => {
        try {
          if (IS_WIN && child.pid) {
            // Python 可能已经拉起子进程；taskkill /T 一起收掉
            spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true })
          } else {
            child.kill('SIGKILL')
          }
        } catch { /* 进程可能已退出 */ }
      }

      child.stdout?.setEncoding('utf8')
      child.stderr?.setEncoding('utf8')
      child.stdout?.on('data', (chunk) => {
        if (out.length < MAX_STDOUT) out += chunk
      })
      child.stderr?.on('data', (chunk) => {
        if (err.length < MAX_STDERR) err += chunk
      })

      // opts.stdin：把参数走标准输入传进去，避开 Windows 命令行长度上限与转义问题
      if (opts.stdin !== undefined) {
        child.stdin?.on('error', () => { /* 子进程提前退出时写 stdin 会 EPIPE，忽略 */ })
        child.stdin?.end(String(opts.stdin), 'utf8')
      } else {
        child.stdin?.end()
      }

      timer = setTimeout(() => {
        killTree()
        recordTiming(getConfig, args, Date.now() - startedAt, -1, true)
        finish(reject, new MemoryAgentError(
          `memory-agent 调用超时（${Math.round(timeoutMs / 1000)}s）：${args.join(' ')}`,
          { code: 'TIMEOUT', stderr: err.slice(-STDERR_TAIL), stdout: out },
        ))
      }, timeoutMs)

      const abortHandler = () => {
        killTree()
        finish(reject, new MemoryAgentError(
          '调用已被取消', { code: 'ABORTED', stderr: err.slice(-STDERR_TAIL), stdout: out },
        ))
      }
      onAbort = abortHandler
      if (opts.signal) {
        if (opts.signal.aborted) { abortHandler(); return }
        opts.signal.addEventListener('abort', abortHandler, { once: true })
      }

      child.on('error', (e) => {
        finish(reject, new MemoryAgentError(
          `无法启动 ${python}：${e.message}`, { code: 'SPAWN', stderr: err },
        ))
      })

      child.on('close', (code) => {
        recordTiming(getConfig, args, Date.now() - startedAt, code, false)
        if (code === 0) {
          finish(resolve, { stdout: out, stderr: err, code })
        } else {
          const tail = err.trim().slice(-STDERR_TAIL)
          finish(reject, new MemoryAgentError(
            tail || `memory-agent 退出码 ${code}`,
            { code: 'EXIT', stderr: err, stdout: out },
          ))
        }
      })
    })
  }
}

/**
 * 把 CLI 的文本输出整理成给模型看的结果：去掉装饰性空行，保留结构。
 * @param {string} text
 */
export function tidy(text) {
  return String(text || '')
    .replace(/\r\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim()
}
