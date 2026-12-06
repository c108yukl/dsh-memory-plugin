/**
 * lib/memory-bridge.js —— 记忆浏览器 / 测试台的常驻 Python 桥（Node 半侧）
 *
 * 协议见 py/memory_bridge.py 顶部注释：stdin 一行请求、stdout 一行响应、JSONL。
 * 本文件负责五件事，任何一件写错都会表现为「页面转圈 / 桥越用越慢 / 留下一堆
 * python 进程 / 一次 10 分钟的分析把自动召回饿死」：
 *
 *  1. 双通道：前台（浏览 / 召回 / inject / 写操作）与维护（探针分析等重任务）
 *     各有一个常驻 python 子进程、各自一条队列。python 侧单线程串行执行，
 *     600s 的 probes.analyze 如果和 inject 共用一条队列，前台召回就会排在它
 *     后面直到超时 —— 这正是 2026-11 修掉的「点开分片分析后聊天召回全超时」。
 *     分道后：后台任务只在维护通道排队，前台召回的超时里不含后台等待。
 *  2. 单例子进程（每通道一个）：第一次请求才启动（懒启动），插件卸载 dispose()
 *     时 kill 掉两棵进程树（Windows 上 taskkill /T /F）。维护通道空闲一段
 *     时间后自动回收（没人天天空跑 LLM 分析，不该长期占一份 python 内存）。
 *  3. 请求队列：每个通道显式排队 + 一次只写一行，保证 id -> 响应一一对应。
 *  4. 每 op 超时：浏览类 8s、inject 30s、probes.run 60s。超时视为该通道卡死
 *     （Python 单线程，前面的请求不结束后面的都别想跑），直接杀该通道进程、
 *     下一次调用重启；另一通道完全不受影响。
 *  5. 自动重启：子进程意外退出时 reject 在途/排队请求，下一次调用重新拉起；但
 *     1 分钟最多启动 3 次（两通道共享额度和窗口）—— 配置错（项目路径没了）时
 *     不能变成无限重启风暴。
 *
 * 配置与 env 必须与 lib/runner.js 的 modelEnv 一致：桥 import 的是同一个
 * memagent.settings，模型四通道覆盖也必须是同一份，否则「设置页填的地址」
 * 在浏览/测试台里生效、在工具调用里又不生效，用户只会看到两个系统。
 */

import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { dirname, isAbsolute, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { buildModelEnv } from './providers.js'
import { backendEnv, backendProblem, resolveBackend } from './backend-runtime.js'

const IS_WIN = process.platform === 'win32'

/** 桥脚本位置：本文件在 <plugin>/lib/ 下 */
export const MEMORY_BRIDGE_SCRIPT = join(
  dirname(fileURLToPath(import.meta.url)), '..', 'py', 'memory_bridge.py',
)

/** 固定 op 集合：与 py/memory_bridge.py 的 OPS 一一对应，多余的名字直接拒绝 */
export const BRIDGE_OPS = Object.freeze(new Set([
  'overview', 'facts', 'fact', 'episodes', 'procedures', 'conflicts',
  'vcs', 'battery', 'inject', 'recall', 'probes.run', 'probes.autogen',
  'probes.analyze', 'probes.reconcile', 'probes.status', 'tokens.summary',
  'fact.archive', 'conflict.resolve', 'conflict.resolve-all', 'workspace.status', 'workspace.save', 'workspace.turn',
  'workspace.lesson', 'workspace.card', 'workspace.card.refresh', 'facts.at', 'users.list',
]))

/**
 * 维护通道的 op：会跑 LLM、会写探针表、或者本身就是「维护」语义的慢操作。
 *
 * 为什么 probes.run（60s）也放维护道：它要起子进程逐个跑探针，期间前台
 * 浏览/召回完全没必要陪它排队；同道的 analyze/reconcile 仍按 FIFO 串行，
 * 避免两个维护任务同时写 SQLite。
 */
export const MAINTENANCE_OPS = Object.freeze(new Set([
  'probes.run', 'probes.autogen', 'probes.analyze', 'probes.reconcile',
  'conflict.resolve-all', 'workspace.turn', 'workspace.save', 'workspace.lesson',
]))

/** 通道名单（顺序稳定，诊断面板按这个顺序展示） */
export const BRIDGE_LANES = Object.freeze(['foreground', 'maintenance'])

/** op -> 通道名。显式传 lane 的请求（测试/特殊场景）优先于这个映射。 */
export function laneFor(op) {
  return MAINTENANCE_OPS.has(op) ? 'maintenance' : 'foreground'
}

/**
 * 每 op 超时（毫秒）。标定依据：
 *  - 浏览类（overview/facts/fact/...）：本地 SQLite，实测 1~20ms；8s 只是防死锁。
 *  - inject：真实检索 + 注入，含一次 embedding 网络调用，实测 0.6~1.5s；30s 给
 *    网关抖动留余量（上游 CLOUD_TIMEOUT=60s，但测试台等 30s 就该给结论了）。
 *  - probes.run：要起子进程跑 python/node/端口检查，实测 2~4s；60s 兜住慢机器。
 *  - 写操作（archive/resolve）：只写 SQLite + 版本触发器，15s 足够。
 */
export const OP_TIMEOUTS = Object.freeze({
  overview: 8000,
  facts: 8000,
  fact: 8000,
  episodes: 8000,
  procedures: 8000,
  conflicts: 8000,
  vcs: 8000,
  battery: 8000,
  inject: 30000,
  recall: 25000,
  'probes.run': 60000,
  // 分析记忆并登记探针：只读 SQLite + 写 probe 表，实测 <300ms；20s 给大库留余量。
  'probes.autogen': 20000,
  // 分片 LLM 分析：每片一次维护通道调用，18k 事实约 36 片；10 分钟覆盖慢网关，
  // 超时按桥卡死处理（下次请求重启进程），不会无限等。
  'probes.analyze': 600000,
  'probes.reconcile': 30000,
  'probes.status': 8000,
  // Token 面板：本地 SQLite 聚合 + 一次内存队列落盘，实测 <20ms；8s 防死锁。
  'tokens.summary': 8000,
  'fact.archive': 15000,
  'conflict.resolve': 15000,
  // 批量 Agent 核验可能逐条跑本机探针（单条最多 5s）；300s 覆盖几十条冲突。
  'conflict.resolve-all': 300000,
  'workspace.turn': 180000,
  'workspace.save': 75000,
  'workspace.lesson': 75000,
})

/** 没在表里的 op 用这个（新增 op 忘了配超时也不会无限等） */
const DEFAULT_TIMEOUT_MS = 15000

/** 1 分钟最多启动几次（防配置错导致的重启风暴；两通道共享） */
const MAX_STARTS_PER_MINUTE = 3

/** 维护通道空闲多久回收子进程（毫秒）。0 = 不回收（测试/诊断用） */
const DEFAULT_MAINTENANCE_IDLE_MS = 2 * 60 * 1000

/** stderr 只留尾部：报错信息要有，但不能让几百行 traceback 把内存和错误信息撑爆 */
const STDERR_TAIL_MAX = 8000

/** 单行 JSON 的上限：正常响应几十 KB，这里防脏输出把内存吃光 */
const MAX_LINE_BYTES = 8 * 1024 * 1024

export function timeoutFor(op) {
  return Object.prototype.hasOwnProperty.call(OP_TIMEOUTS, op) ? OP_TIMEOUTS[op] : DEFAULT_TIMEOUT_MS
}

/** 桥调用失败：code 会被 index.js 映射成 HTTP 状态码（BAD_ARGS->400 等） */
export class MemoryBridgeError extends Error {
  constructor(message, { code = 'BRIDGE', stderr = '' } = {}) {
    super(message)
    this.name = 'MemoryBridgeError'
    this.code = code
    this.stderr = stderr
  }
}

/**
 * python 解释器解析。
 * 配置里写的是绝对/相对路径但文件不存在时退回 PATH 上的 python ——
 * 配置残渣（换机器、删 venv）不该让整个记忆浏览页打不开，runner 那边也是
 * 「找不到 main.py 才报错」，解释器本身有兜底。
 */
export function resolvePython(pythonPath) {
  const raw = String(pythonPath || '').trim()
  if (!raw) return 'python'
  const looksLikePath = isAbsolute(raw) || raw.includes('/') || raw.includes('\\')
  if (looksLikePath && !existsSync(raw)) return 'python'
  return raw
}

/** 启动参数：-u 必须带（stdin/stdout 不能有缓冲，否则请求会「发出去没响应」） */
export function buildBridgeArgs(cfg = {}, script = MEMORY_BRIDGE_SCRIPT) {
  const argv = ['-u', script]
  const profile = String(cfg.profile || '').trim()
  const userId = String(cfg.userId || '').trim()
  if (profile) argv.push('--profile', profile)
  if (userId) argv.push('--user', userId)
  return { command: resolvePython(cfg.pythonPath), argv }
}

export { buildModelEnv } from './providers.js'

/**
 * 完整子进程环境：内置 .env / 宿主环境 / UTF-8 三件套 / 模型通道覆盖。
 * backendEnv 会注入 MEMAGENT_DATA_DIR（仅内置模式），这是「插件装完就有库」的关键。
 */
export function buildBridgeEnv(cfg = {}) {
  return {
    ...backendEnv(cfg),
    PYTHONIOENCODING: 'utf-8',
    PYTHONUTF8: '1',
    PYTHONUNBUFFERED: '1',
    ...buildModelEnv(cfg),
  }
}

/**
 * 配置签名：解析后的后端路径 + 数据目录 + python/profile/user 任一变化就重启。
 * 不能只比原始 projectPath：内置模式的路径是算出来的，升级插件/换数据目录同样要重启。
 */
function configSignature(cfg) {
  const backend = resolveBackend(cfg)
  return JSON.stringify([
    backend.mode,
    backend.projectPath,
    backend.dataDir,
    String(cfg.pythonPath || '').trim(),
    String(cfg.profile || '').trim(),
    String(cfg.userId || '').trim(),
    cfg.chatBaseUrl, cfg.chatModel, cfg.chatApiKey,
    cfg.maintenanceBaseUrl, cfg.maintenanceModel, cfg.maintenanceApiKey,
    cfg.embedBaseUrl, cfg.embedModel, cfg.embedApiKey,
    cfg.decisionBaseUrl, cfg.decisionModel, cfg.decisionApiKey,
  ])
}

function killTree(proc) {
  if (!proc || proc.exitCode !== null || proc.signalCode) return
  try { proc.stdin?.end() } catch { /* 进程可能已经关了 stdin */ }
  try {
    if (IS_WIN && proc.pid) {
      // python 桥会起子进程（探针跑 python/node）：必须 /T 一起收掉，否则留孤儿
      spawn('taskkill', ['/pid', String(proc.pid), '/T', '/F'], {
        windowsHide: true, stdio: 'ignore',
      })
    } else {
      proc.kill('SIGKILL')
    }
  } catch { /* 进程可能已退出 */ }
}

/**
 * 造一个桥实例（一个插件进程一个实例；内部最多两个 python 子进程：
 * 前台通道一个、维护通道一个，后者空闲会自动回收）。
 *
 * @param {() => object} getConfig 每次启动时现取配置快照（volatile 不能缓存）
 * @param {{ spawn?: Function, kill?: Function, maintenanceIdleMs?: number,
 *           maxStartsPerMinute?: number }} [options] 测试注入点（默认走真实 spawn/kill）
 */
export function createMemoryBridge(getConfig = () => ({}), options = {}) {
  const spawnImpl = typeof options.spawn === 'function' ? options.spawn : spawn
  const killImpl = typeof options.kill === 'function' ? options.kill : killTree
  const maintenanceIdleMs = Number.isFinite(options.maintenanceIdleMs)
    ? Math.max(0, Number(options.maintenanceIdleMs))
    : DEFAULT_MAINTENANCE_IDLE_MS
  const maxStartsPerMinute = Number.isFinite(options.maxStartsPerMinute)
    ? Math.max(1, Number(options.maxStartsPerMinute))
    : MAX_STARTS_PER_MINUTE

  let disposed = false
  /** 最后一次桥错误的摘要：健康检查 / 诊断面板用，避免只剩一句「桥关了」 */
  let lastError = null
  /** @type {number[]} 最近启动时间戳（1 分钟窗口的限流依据，两通道共享） */
  let starts = []

  const channelList = BRIDGE_LANES.map((lane) => ({
    lane,
    /** @type {import('node:child_process').ChildProcess | null} */
    child: null,
    signature: '',
    stdoutBuf: '',
    stderrTail: '',
    /** 是否正在「等子进程就绪」——同一 tick 的第二个请求不能越过去抢 active */
    pumping: false,
    /** @type {{id:number, op:string, resolve:Function, reject:Function, timer:any} | null} */
    active: null,
    /** @type {Array<{op:string, args:object, resolve:Function, reject:Function}>} */
    queue: [],
    seq: 0,
    idleTimer: null,
  }))
  const channels = Object.fromEntries(channelList.map((ch) => [ch.lane, ch]))

  function stderrOf(channel, text) {
    channel.stderrTail = (channel.stderrTail + text).slice(-STDERR_TAIL_MAX)
  }

  function noteError(err, channel = null) {
    if (!err) return
    lastError = {
      code: err.code || 'UNKNOWN',
      message: err.message,
      lane: channel?.lane ?? null,
      at: new Date().toISOString(),
    }
  }

  function combinedStderr() {
    const parts = []
    for (const channel of channelList) {
      if (!channel.stderrTail) continue
      parts.push('[' + channel.lane + ']\n' + channel.stderrTail)
    }
    return parts.join('\n').slice(-2000)
  }

  function rejectQueued(channel, err) {
    noteError(err, channel)
    const pending = channel.queue.splice(0, channel.queue.length)
    for (const job of pending) {
      clearTimeout(job.waitTimer)
      try { job.reject(err) } catch { /* 调用方不关心 */ }
    }
  }

  /** 结束当前在途请求（成功或失败），并立刻推进该通道的队列 */
  function finishActive(channel, err, value) {
    const job = channel.active
    channel.active = null
    noteError(err, channel)
    if (job) {
      clearTimeout(job.timer)
      try {
        if (err) job.reject(err)
        else job.resolve(value)
      } catch { /* 调用方的 then/catch 里再抛不该影响桥 */ }
    }
    if (!err) scheduleIdleShutdown(channel)
    pump(channel)
  }

  function onLine(channel, rawLine) {
    const line = rawLine.trim()
    if (!line) return
    let msg
    try {
      msg = JSON.parse(line)
    } catch {
      // stdout 只该有协议行：出现别的内容（第三方库 print / traceback）记进 stderr 尾部
      stderrOf(channel, '\n[stdout非协议行] ' + line.slice(0, 400))
      return
    }
    if (!msg || typeof msg !== 'object' || msg.id == null) return
    if (!channel.active || msg.id !== channel.active.id) return   // 超时后迟到的响应：丢弃
    if (msg.ok) finishActive(channel, null, msg.result)
    else {
      finishActive(channel, new MemoryBridgeError(
        String(msg.error || '记忆桥返回未知错误'),
        { code: msg.code || 'BRIDGE', stderr: channel.stderrTail },
      ))
    }
  }

  function attach(channel, proc) {
    proc.stdout?.setEncoding('utf8')
    proc.stderr?.setEncoding('utf8')
    proc.stdout?.on('data', (chunk) => {
      if (channel.child !== proc) return
      channel.stdoutBuf += chunk
      if (channel.stdoutBuf.length > MAX_LINE_BYTES) {
        stderrOf(channel, '\n[stdout超长，丢弃缓冲]')
        channel.stdoutBuf = ''
        return
      }
      let idx
      while ((idx = channel.stdoutBuf.indexOf('\n')) >= 0) {
        const line = channel.stdoutBuf.slice(0, idx)
        channel.stdoutBuf = channel.stdoutBuf.slice(idx + 1)
        onLine(channel, line)
      }
    })
    proc.stderr?.on('data', (chunk) => {
      if (channel.child === proc) stderrOf(channel, String(chunk))
    })
    proc.stdin?.on('error', () => { /* 子进程提前退出时写 stdin 会 EPIPE，由 close 统一处理 */ })

    const fail = (err) => {
      if (channel.child !== proc) return
      channel.child = null
      channel.signature = ''
      channel.stdoutBuf = ''
      clearIdleTimer(channel)
      rejectQueued(channel, err)
      if (channel.active) finishActive(channel, err)
    }

    proc.on('error', (err) => {
      fail(new MemoryBridgeError(
        '无法启动记忆桥 python（' + err.message + '）：请检查设置页的「Python 路径」与「项目路径」',
        { code: 'SPAWN', stderr: channel.stderrTail },
      ))
    })

    proc.on('close', (code, signal) => {
      if (channel.child !== proc) return   // 我们主动 kill 的：错误已经发过了
      const tail = channel.stderrTail.trim().split('\n').slice(-3).join(' | ')
      fail(new MemoryBridgeError(
        '记忆桥进程已退出（code=' + code + (signal ? ', signal=' + signal : '')
          + (tail ? '）：' + tail : '）'),
        { code: 'EXIT', stderr: channel.stderrTail },
      ))
    })
  }

  function clearIdleTimer(channel) {
    if (channel.idleTimer) {
      clearTimeout(channel.idleTimer)
      channel.idleTimer = null
    }
  }

  /**
   * 维护通道空闲回收：分析完 2 分钟没人再请求就杀掉子进程，省一份常驻内存。
   * 前台通道不回收 —— 它承载每次对话的自动召回，重新 spawn 的 0.3~0.5s 会
   * 直接加在用户每一轮对话的延迟上。
   */
  function scheduleIdleShutdown(channel) {
    if (channel.lane !== 'maintenance' || !maintenanceIdleMs) return
    clearIdleTimer(channel)
    if (!channel.child || channel.active || channel.queue.length) return
    channel.idleTimer = setTimeout(() => {
      channel.idleTimer = null
      if (disposed || channel.active || channel.queue.length || !channel.child) return
      const proc = channel.child
      channel.child = null
      channel.signature = ''
      killImpl(proc)
    }, maintenanceIdleMs)
    if (typeof channel.idleTimer.unref === 'function') channel.idleTimer.unref()
  }

  /** 拉起子进程（同步 spawn + 等 spawn 事件，抓到 ENOENT 这类启动失败） */
  function spawnChild(channel, cfg) {
    // projectPath 留空 = 插件内置 backend；非空 = 外部源码目录。
    const backend = resolveBackend(cfg)
    const project = backend.projectPath
    const problem = backendProblem(backend)
    if (problem) {
      throw new MemoryBridgeError(
        problem + (backend.warning ? '（' + backend.warning + '）' : ''),
        { code: 'NO_PROJECT' },
      )
    }
    if (!existsSync(MEMORY_BRIDGE_SCRIPT)) {
      throw new MemoryBridgeError('找不到桥脚本：' + MEMORY_BRIDGE_SCRIPT, { code: 'NO_SCRIPT' })
    }

    const now = Date.now()
    starts = starts.filter((at) => now - at < 60000)
    if (starts.length >= maxStartsPerMinute) {
      throw new MemoryBridgeError(
        '记忆桥 1 分钟内已启动 ' + starts.length + ' 次，仍失败；请检查项目路径 / Python 路径',
        { code: 'BRIDGE_RESTART_LIMIT' },
      )
    }
    starts.push(now)

    const { command, argv } = buildBridgeArgs(cfg)
    const proc = spawnImpl(command, argv, {
      cwd: project,
      windowsHide: true,
      env: buildBridgeEnv(cfg),
      stdio: ['pipe', 'pipe', 'pipe'],
    })
    // 新进程从零开始：旧进程的 stderr 不再代表这次的状态
    channel.stderrTail = ''
    channel.stdoutBuf = ''
    attach(channel, proc)
    return proc
  }

  /** 保证该通道有一个可写子进程；配置变了就换一个（kill 旧的，下一个请求重拉） */
  function ensureChild(channel) {
    const cfg = getConfig() || {}
    const signature = configSignature(cfg)
    if (channel.child && !channel.child.killed && channel.signature === signature) {
      return Promise.resolve(channel.child)
    }
    if (channel.child) {
      const old = channel.child
      channel.child = null
      channel.signature = ''
      killImpl(old)
    }
    return new Promise((resolve, reject) => {
      let proc
      try {
        proc = spawnChild(channel, cfg)
      } catch (err) {
        reject(err)
        return
      }
      const onSpawn = () => {
        proc.removeListener('error', onError)
        if (channel.child !== proc) {
          // 等 spawn 期间被 dispose/替换：别把已废弃的进程当当前进程
          reject(new MemoryBridgeError('记忆桥启动被取消', { code: 'DISPOSED' }))
          return
        }
        resolve(proc)
      }
      const onError = (err) => {
        proc.removeListener('spawn', onSpawn)
        if (channel.child === proc) {
          channel.child = null
          channel.signature = ''
        }
        reject(new MemoryBridgeError(
          '无法启动 ' + command + '：' + err.message,
          { code: 'SPAWN', stderr: channel.stderrTail },
        ))
      }
      proc.once('spawn', onSpawn)
      proc.once('error', onError)
      channel.child = proc
      channel.signature = signature
    })
  }

  async function pump(channel) {
    // 关键竞态（2026-11-27 修）：ensureChild() 有 await。旧实现只挡 active，
    // 同一 tick 的两个请求都会通过检查、各自 shift 一个 job；后一个在 await 结束后
    // 覆盖 active，前一个就永远没人 settle（表现为页面一直转圈，8s 超时也不 reject）。
    // pumping 在 await 之前就占住「唯一启动者」，后续请求留在 queue 里等下一轮。
    if (disposed || channel.active || channel.pumping || !channel.queue.length) return
    clearIdleTimer(channel)
    channel.pumping = true
    const job = channel.queue.shift()
    let proc
    try {
      proc = await ensureChild(channel)
    } catch (err) {
      clearTimeout(job.waitTimer)
      channel.pumping = false
      noteError(err, channel)
      try { job.reject(err) } catch { /* 忽略 */ }
      pump(channel)
      return
    }
    clearTimeout(job.waitTimer)
    if (job.expired) {
      channel.pumping = false
      pump(channel)
      return
    }
    if (disposed) {
      channel.pumping = false
      try { job.reject(new MemoryBridgeError('记忆桥已关闭', { code: 'DISPOSED' })) } catch { /* 忽略 */ }
      pump(channel)
      return
    }
    if (channel.active) {
      // 理论上不可达（pumping + active 双闸）；真撞上就放回队首，别丢请求。
      channel.pumping = false
      channel.queue.unshift(job)
      return
    }

    const id = ++channel.seq
    const timeoutMs = job.deadline ? Math.max(1, job.deadline - Date.now()) : timeoutFor(job.op)
    const timer = setTimeout(() => {
      const err = new MemoryBridgeError(
        '记忆桥请求超时：' + job.op,
        { code: 'TIMEOUT', stderr: channel.stderrTail },
      )
      // 超时 = 该通道卡死：留着这个进程只会让同通道后面所有请求一起排队等死，
      // 杀掉重启；另一个通道的进程与队列不受影响。
      const dead = channel.child
      channel.child = null
      channel.signature = ''
      finishActive(channel, err)
      killImpl(dead)
    }, timeoutMs)
    if (typeof timer.unref === 'function') timer.unref()
    channel.active = { id, op: job.op, resolve: job.resolve, reject: job.reject, timer }
    // 先落 active 再放开 pumping：中间没有 await，别的 pump 插不进来。
    channel.pumping = false

    try {
      proc.stdin.write(JSON.stringify({ id, op: job.op, args: job.args || {} }) + '\n')
    } catch (err) {
      const dead = channel.child
      channel.child = null
      channel.signature = ''
      finishActive(channel, new MemoryBridgeError(
        '写入记忆桥失败：' + (err?.message || err), { code: 'WRITE', stderr: channel.stderrTail },
      ))
      killImpl(dead)
    }
  }

  /**
   * @param {string} op
   * @param {object} [args]
   * @param {{timeoutMs?: number, lane?: string}} [options]
   */
  function request(op, args = {}, options = {}) {
    if (!BRIDGE_OPS.has(op)) {
      return Promise.reject(new MemoryBridgeError('未知桥 op：' + op, { code: 'BAD_OP' }))
    }
    if (disposed) {
      return Promise.reject(new MemoryBridgeError('记忆桥已关闭', { code: 'DISPOSED' }))
    }
    const lane = options && BRIDGE_LANES.includes(options.lane) ? options.lane : laneFor(op)
    const channel = channels[lane]
    const { timeoutMs } = options || {}
    return new Promise((resolve, reject) => {
      const job = { op, args: args || {}, resolve, reject }
      if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
        job.deadline = Date.now() + timeoutMs
        job.waitTimer = setTimeout(() => {
          job.expired = true
          const index = channel.queue.indexOf(job)
          if (index >= 0) channel.queue.splice(index, 1)
          reject(new MemoryBridgeError('记忆桥等待超时：' + op, { code: 'TIMEOUT' }))
        }, timeoutMs)
        if (typeof job.waitTimer.unref === 'function') job.waitTimer.unref()
      }
      channel.queue.push(job)
      pump(channel)
    })
  }

  function disposeChannel(channel) {
    const err = new MemoryBridgeError('记忆桥已关闭', { code: 'DISPOSED' })
    clearIdleTimer(channel)
    rejectQueued(channel, err)
    if (channel.active) {
      const job = channel.active
      channel.active = null
      clearTimeout(job.timer)
      try { job.reject(err) } catch { /* 忽略 */ }
    }
    const proc = channel.child
    channel.child = null
    channel.signature = ''
    killImpl(proc)
  }

  function dispose() {
    if (disposed) return
    disposed = true
    for (const channel of channelList) disposeChannel(channel)
  }

  /**
   * 从 dispose() 状态里复活（自动救命用）。
   *
   * 为什么允许复活：插件热重载时，旧 fiber 会 dispose 掉自己的桥；如果旧 HTTP
   * 路由因为卸载顺序问题还活着一小会儿，它指向的就是这个已关闭的桥。与其让页面
   * 看到 DISPOSED、必须重启 Desktop，不如让桥自己重新拉起来——下一次 request
   * 会走 ensureChild 正常 spawn。只有「插件真的被卸载」时才会没有人再请求它，
   * 所以复活不会留下长期孤儿进程（宿主退出时进程树也会被带走）。
   *
   * @returns {boolean} 是否从已关闭状态恢复
   */
  function recover() {
    if (!disposed) return false
    disposed = false
    return true
  }

  /**
   * 兼容旧契约的汇总状态。字段不能增不能减：/memory/health 与既有测试都按
   * 这个形状读。需要通道细节用 statusDetail()。
   */
  function status() {
    const now = Date.now()
    starts = starts.filter((at) => now - at < 60000)
    const foreground = channels.foreground
    const maintenance = channels.maintenance
    const child = foreground.child || maintenance.child
    return {
      running: !!(foreground.child || maintenance.child),
      pid: child?.pid ?? null,
      active: foreground.active?.op ?? maintenance.active?.op ?? null,
      queued: foreground.queue.length + maintenance.queue.length,
      startsLastMinute: starts.length,
      disposed,
      lastError,
      stderrTail: combinedStderr(),
    }
  }

  /** 分通道诊断：/memory/health 用，前台排障时能直接看出是哪条道卡住 */
  function statusDetail() {
    const now = Date.now()
    starts = starts.filter((at) => now - at < 60000)
    const lanes = {}
    for (const channel of channelList) {
      const lastErr = lastError && lastError.lane === channel.lane ? lastError : null
      lanes[channel.lane] = {
        running: !!channel.child,
        pid: channel.child?.pid ?? null,
        active: channel.active?.op ?? null,
        queued: channel.queue.length,
        stderrTail: channel.stderrTail.slice(-1000),
        lastError: lastErr,
      }
    }
    const detail = { ...status(), startsLastMinute: starts.length, lanes }
    detail.lanes = lanes
    detail.maintenanceIdleMs = maintenanceIdleMs
    return detail
  }

  return { request, dispose, recover, status, statusDetail }
}

/** 测试/冒烟用：把最后一次相关配置转成完整启动描述（不 spawn） */
export function describeBridge(cfg = {}) {
  const { command, argv } = buildBridgeArgs(cfg)
  const backend = resolveBackend(cfg)
  return {
    command,
    argv,
    cwd: backend.projectPath,
    env: buildBridgeEnv(cfg),
    script: MEMORY_BRIDGE_SCRIPT,
    backend: {
      mode: backend.mode,
      projectPath: backend.projectPath,
      dataDir: backend.dataDir,
      envFile: backend.envFile,
      warning: backend.warning,
    },
  }
}
