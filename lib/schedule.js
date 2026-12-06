/**
 * 调度与维护状态：下次运行时间 / 内容修订 / 统一维护锁 / schedule-state.json。
 *
 * 为什么这些逻辑放在 lib/ 而不是 index.js：
 *  - 自动探针（每 N 小时）、自动睡眠（每天固定时刻）、手动分析、手动 consolidate
 *    必须共享同一个互斥锁。锁、状态持久化、跳过判定分散在宿主闭包里，测试几乎
 *    只能靠真跑一次重任务来验证 —— 那既慢又依赖本机记忆库。这里全部做成可注入
 *    now()/stateFile() 的纯函数 + 小控制器，单测用临时目录即可覆盖。
 *  - schedule-state.json 是「上次尝试 / 上次成功 / 上次失败 / 下次计划 / 当前是否
 *    在跑」的唯一真源。设置页与 /config、/memory/overview 都从同一份快照读，
 *    不允许各处再各自解析文件（否则又会漂成两个结论）。
 *
 * 文件布局（向后兼容）：
 *   {
 *     "version": 1,
 *     "updatedAt": "...",
 *     "running": false,                       // 当前是否有维护任务
 *     "lock": { "running": false, ... },      // 锁的持有者（kind/trigger/startedAt）
 *     "jobs": {
 *       "probeAnalyze": { lastAttempt, lastSuccess, lastFailure, lastPreview,
 *                         lastSkip, nextRun, running, lastDurationMs,
 *                         lastError, lastRevision, ... },
 *       "sleep": { ... },
 *       "maintenance": { ... }
 *     },
 *     "sleepLastRun": "..."                   // v0.9.0 及更早版本的字段，继续写
 *   }
 *
 * 崩溃残留：进程被 kill 时 finally 不会跑，文件里会留下 running=true。控制器
 * 每次加载发现「running 但没有活着的持有者」就当上次中断处理：清锁、记
 * lastInterrupted，并把 jobs[*].running 归零。否则一个崩溃会永久挡住维护任务。
 */

import { mkdirSync, readFileSync, renameSync, unlinkSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

const DAY_MS = 24 * 60 * 60 * 1000

/** 状态文件版本：结构变化时 +1，读取时只做宽松归一，不做破坏性迁移 */
export const SCHEDULE_STATE_VERSION = 1

/** 状态文件名（放在后端 dataDir 下，与 schedule-state.json 约定一致） */
export const SCHEDULE_STATE_FILE = 'schedule-state.json'

/** 参与统一维护锁的任务（也是 jobs 的固定 key） */
export const MAINTENANCE_JOBS = Object.freeze(['probeAnalyze', 'sleep', 'maintenance'])

/** 给用户看的任务名 */
export const MAINTENANCE_JOB_LABELS = Object.freeze({
  probeAnalyze: '探针分析',
  sleep: '睡眠巩固',
  maintenance: '维护命令',
})

/** 已经是维护锁持有者时，后到请求统一返回的错误码（HTTP 层映射 409） */
export const MAINTENANCE_BUSY_CODE = 'MAINTENANCE_BUSY'

// ---------------------------------------------------------------------------
// 每日固定时刻
// ---------------------------------------------------------------------------

/**
 * @param {number} nowMs 当前时间戳
 * @param {number} hour 本地小时 0-23
 * @param {number} lastRunMs 上次成功运行的时间戳；NaN/0 表示未知
 * @returns {number} 下一次应该运行的时间戳
 */
export function nextDailyRunAt(nowMs, hour, lastRunMs = NaN) {
  const h = Math.max(0, Math.min(23, Number(hour) || 0))
  const now = new Date(Number(nowMs) || Date.now())
  const today = new Date(now)
  today.setHours(h, 0, 0, 0)
  const todayMs = today.getTime()
  const last = Number(lastRunMs)

  // 有运行记录且今天这个点已经跑过 → 明天
  if (Number.isFinite(last) && last >= todayMs) return todayMs + DAY_MS
  // 今天还没到点 → 今天
  if (now.getTime() < todayMs) return todayMs
  // 今天已过点：有更早记录说明错过了今天，补跑；从未跑过则从明天开始
  if (Number.isFinite(last)) return now.getTime() + 60 * 1000
  return todayMs + DAY_MS
}

// ---------------------------------------------------------------------------
// 内容修订：无变化跳过重任务的判据
// ---------------------------------------------------------------------------

function intOrNull(value) {
  const n = Number(value)
  return Number.isFinite(n) ? Math.trunc(n) : null
}

/**
 * 把 overview 压成「记忆内容修订」字符串。
 *
 * 为什么不能只看 token_usage / 总条数：
 *  - token 用量每次维护自己都会变，跑完立刻又「有变化」，等于永远不跳过；
 *  - 只看 total 会漏掉「替换/归档/裁决」这类条数不变的内容变化。
 *
 * 这里选的字段都直接反映库内容或 VCS 版本：
 *  - vcs.head / commits / versions：写入版本链的硬修订号（内容改了就变）；
 *  - semantic / episodic / procedural 各状态计数、conflicts、entities：
 *    覆盖「新增/归档/取代/折叠/裁决」这类不改变 total 的修订。
 *
 * 故意忽略（这些变化不代表记忆内容变了，纳入会导致跑完维护后立刻又判「有变化」）：
 *  - db.sizeBytes/path、rssBytes、vectorCache：文件与缓存指标；
 *  - semantic.trust：信任级别回填是元数据；
 *  - probes / latestAnalysis：探针跑一次会变，属于「维护产物」而不是记忆内容；
 *  - updatedAt / token 用量：时间与计量噪声。
 *
 * 返回 null 表示拿不到可靠 overview：调用方必须保守地「不跳过」。
 */
export function computeContentRevision(overview) {
  const o = overview && typeof overview === 'object' ? overview : null
  if (!o) return null
  const sem = o.semantic && typeof o.semantic === 'object' ? o.semantic : {}
  const epi = o.episodic && typeof o.episodic === 'object' ? o.episodic : {}
  const proc = o.procedural && typeof o.procedural === 'object' ? o.procedural : {}
  const conf = o.conflicts && typeof o.conflicts === 'object' ? o.conflicts : {}
  const vcs = o.vcs && typeof o.vcs === 'object' ? o.vcs : {}

  const revision = {
    vcs: {
      head: intOrNull(vcs.head),
      commits: intOrNull(vcs.commits),
      versions: intOrNull(vcs.versions),
    },
    semantic: {
      total: intOrNull(sem.total),
      active: intOrNull(sem.active),
      archived: intOrNull(sem.archived),
      superseded: intOrNull(sem.superseded),
      pending: intOrNull(sem.pending),
      dirty: intOrNull(sem.dirty),
    },
    episodic: {
      total: intOrNull(epi.total),
      active: intOrNull(epi.active),
      archived: intOrNull(epi.archived),
      folded: intOrNull(epi.folded),
      summarized: intOrNull(epi.summarized),
      summaries: intOrNull(epi.summaries),
    },
    procedural: {
      total: intOrNull(proc.total),
      active: intOrNull(proc.active),
      archived: intOrNull(proc.archived),
    },
    conflicts: {
      open: intOrNull(conf.open),
      resolved: intOrNull(conf.resolved),
    },
    entities: intOrNull(o.entities),
  }
  // 全空（既没有 vcs 也没有任何计数）说明 overview 形状不对：不要拿它当基线。
  const hasSignal = revision.vcs.head != null || revision.semantic.total != null
    || revision.episodic.total != null || revision.procedural.total != null
    || revision.entities != null
  if (!hasSignal) return null
  return JSON.stringify(revision)
}

/**
 * 是否因为「内容自上次成功以来没有变化」而跳过。
 *
 * @param {{job?: object, revision?: string|null, trigger?: string, force?: boolean}} args
 * @returns {{skip: boolean, reason: string}}
 */
export function shouldSkipUnchanged({ job = null, revision = null, trigger = 'auto', force = false } = {}) {
  // 手动触发永远执行：用户点「整理记忆 / 分片分析」就是要真跑一次，哪怕内容没变。
  if (force || trigger === 'manual') return { skip: false, reason: 'manual' }
  if (revision == null) return { skip: false, reason: 'revision-unavailable' }
  const last = job && typeof job === 'object' ? job.lastRevision : null
  if (!last) return { skip: false, reason: 'no-baseline' }
  if (last === revision) return { skip: true, reason: 'unchanged-content' }
  return { skip: false, reason: 'content-changed' }
}

// ---------------------------------------------------------------------------
// 状态文件：读 / 归一 / 原子写
// ---------------------------------------------------------------------------

function isoOrNull(value) {
  if (value == null || value === '') return null
  const at = Date.parse(String(value))
  return Number.isFinite(at) ? new Date(at).toISOString() : null
}

function normalizeSkip(raw) {
  if (!raw || typeof raw !== 'object') return null
  const reason = raw.reason == null ? '' : String(raw.reason)
  if (!reason) return null
  return {
    at: isoOrNull(raw.at),
    reason,
    revision: raw.revision == null ? null : String(raw.revision),
    trigger: raw.trigger == null ? null : String(raw.trigger),
    busyKind: raw.busyKind == null ? null : String(raw.busyKind),
    busyLabel: raw.busyLabel == null ? null : String(raw.busyLabel),
    error: raw.error == null ? null : String(raw.error),
  }
}

/** 单个 job 的归一：旧文件缺字段 -> null/false，不抛错 */
export function normalizeScheduleJob(raw) {
  const src = raw && typeof raw === 'object' ? raw : {}
  const duration = Number(src.lastDurationMs)
  return {
    lastAttempt: isoOrNull(src.lastAttempt),
    lastSuccess: isoOrNull(src.lastSuccess),
    lastFailure: isoOrNull(src.lastFailure),
    lastPreview: isoOrNull(src.lastPreview),
    lastSkip: normalizeSkip(src.lastSkip),
    nextRun: isoOrNull(src.nextRun),
    running: src.running === true,
    lastDurationMs: Number.isFinite(duration) ? Math.max(0, Math.trunc(duration)) : null,
    lastError: src.lastError == null ? null : String(src.lastError),
    lastRevision: src.lastRevision == null ? null : String(src.lastRevision),
    lastTrigger: src.lastTrigger == null ? null : String(src.lastTrigger),
    lastSuccessTrigger: src.lastSuccessTrigger == null ? null : String(src.lastSuccessTrigger),
    lastFailureTrigger: src.lastFailureTrigger == null ? null : String(src.lastFailureTrigger),
  }
}

function normalizeLock(raw) {
  const src = raw && typeof raw === 'object' ? raw : {}
  if (src.running !== true) {
    const interrupted = src.lastInterrupted && typeof src.lastInterrupted === 'object'
      ? {
        at: isoOrNull(src.lastInterrupted.at),
        job: src.lastInterrupted.job == null ? null : String(src.lastInterrupted.job),
        startedAt: isoOrNull(src.lastInterrupted.startedAt),
      }
      : null
    return { running: false, lastInterrupted: interrupted }
  }
  const pid = src.pid == null ? null : Number(src.pid)
  return {
    running: true,
    kind: src.kind == null ? null : String(src.kind),
    trigger: src.trigger == null ? null : String(src.trigger),
    startedAt: isoOrNull(src.startedAt),
    // 跨进程/热重载判定用：旧版本没有这个字段时为 null（只能靠 TTL 判残留）
    pid: Number.isFinite(pid) && pid > 0 ? Math.trunc(pid) : null,
  }
}

/**
 * 把磁盘上的 JSON 归一成当前结构。保留未知顶层字段（向前兼容：新版本写的
 * 字段被旧版本读到再写回时不丢），jobs 一定补齐三个 key。
 */
export function normalizeScheduleState(raw) {
  const src = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}
  const jobsRaw = src.jobs && typeof src.jobs === 'object' ? src.jobs : {}
  const jobs = {}
  for (const kind of MAINTENANCE_JOBS) jobs[kind] = normalizeScheduleJob(jobsRaw[kind])
  // v0.9.0 及更早：只有 sleepLastRun 一个字段，升级后要能接着排下一次。
  if (!jobs.sleep.lastSuccess) {
    const legacy = isoOrNull(src.sleepLastRun)
    if (legacy) jobs.sleep.lastSuccess = legacy
  }
  return {
    ...src,
    version: SCHEDULE_STATE_VERSION,
    updatedAt: isoOrNull(src.updatedAt),
    sleepLastRun: jobs.sleep.lastSuccess || isoOrNull(src.sleepLastRun),
    running: src.running === true,
    lock: normalizeLock(src.lock),
    jobs,
  }
}

/** 读状态文件；文件不存在 / JSON 损坏一律返回空状态（不能因此挡住维护） */
export function readScheduleState(file) {
  let raw = {}
  if (file) {
    try {
      raw = JSON.parse(readFileSync(file, 'utf8'))
    } catch {
      raw = {}
    }
  }
  return normalizeScheduleState(raw)
}

/**
 * 原子写：先写同目录临时文件再 rename。
 * 直接 writeFileSync 覆盖时，进程恰好被杀会留下半截 JSON，下一次加载被当成
 * 「空状态」，上次成功时间就丢了（轻则多跑一次重任务，重则当天补跑）。
 * Windows 上 rename 到已存在文件是替换语义（libuv 用 MOVEFILE_REPLACE_EXISTING）。
 */
export function writeScheduleState(file, state) {
  if (!file) return false
  const data = { ...state }
  data.version = SCHEDULE_STATE_VERSION
  data.updatedAt = data.updatedAt || new Date().toISOString()
  // 旧版本只认 sleepLastRun：每次写都同步一份，降级后不会重复跑睡眠巩固。
  data.sleepLastRun = data.jobs?.sleep?.lastSuccess || data.sleepLastRun || null
  const dir = dirname(file)
  try {
    mkdirSync(dir, { recursive: true })
  } catch { /* 目录建不出来让 writeFileSync 抛，由调用方记录 */ }
  const tmp = file + '.tmp-' + process.pid + '-' + Date.now()
  try {
    writeFileSync(tmp, JSON.stringify(data, null, 2) + '\n', 'utf8')
    renameSync(tmp, file)
    return true
  } catch (err) {
    try { unlinkSync(tmp) } catch { /* 临时文件可能没建出来 */ }
    throw err
  }
}

// ---------------------------------------------------------------------------
// 统一维护锁 + 状态控制器
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 统一维护锁 + 状态控制器
// ---------------------------------------------------------------------------

/** 文件里的 running 超过这个时长仍未释放 -> 视为崩溃残留（必须大于最长任务 900s） */
export const LOCK_STALE_MS = 30 * 60 * 1000

/**
 * pid 是否还活着。热重载/双开时靠它区分「旧实例还在跑」和「崩溃残留」：
 * Windows 上 process.kill(pid, 0) 对存在的进程可能抛 EPERM（没权限），也算活着。
 */
function pidAlive(pid) {
  const n = Number(pid)
  if (!Number.isInteger(n) || n <= 0) return false
  if (n === process.pid) return true
  try {
    process.kill(n, 0)
    return true
  } catch (err) {
    return err?.code === 'EPERM'
  }
}

/**
 * 维护锁/调度状态控制器。一个插件实例一个，跨 mountFeatures 重挂保留
 * （和 memoryBridge 一样放在 apply 作用域）。
 *
 * 热重载会创建新控制器，但旧实例正在跑的任务不会跟着消失，所以新实例必须把
 * 文件里「还活着的」锁当成外部持有者（旧实例 / 另一个 DSH 进程）而不是崩溃残留：
 *  - 同 pid 或 pid 仍存活、且 startedAt 在 LOCK_STALE_MS 内 -> external，尊重它；
 *  - pid 已死 / 超过 LOCK_STALE_MS / 没有时间戳 -> 崩溃残留，清锁并记 lastInterrupted。
 * 外部持有者释放后会写 running=false，下一次 ensureLoaded/tryAcquire 重新读盘即可
 * 看到「锁已释放」—— 所以热重载窗口不会出现两个维护任务并行。
 *
 * @param {{
 *   stateFile?: () => string,
 *   now?: () => number,
 *   logger?: { warn?: Function, info?: Function },
 * }} options
 */
export function createScheduleController({ stateFile = () => '', now = () => Date.now(), logger = null } = {}) {
  let state = null
  let loadedPath = null
  /** 本控制器持有的锁 */
  /** @type {{id:number, kind:string, trigger:string, startedAtMs:number} | null} */
  let lock = null
  /** 文件里活着、但不属于本控制器的锁（热重载旧实例 / 另一进程） */
  /** @type {{kind:string|null, trigger:string|null, startedAt:string|null, pid:number|null} | null} */
  let external = null
  let seq = 0

  function currentPath() {
    try {
      return String(stateFile?.() || '')
    } catch {
      return ''
    }
  }

  function persist() {
    const path = currentPath()
    if (!path) return false
    state.updatedAt = new Date(now()).toISOString()
    try {
      writeScheduleState(path, state)
      return true
    } catch (err) {
      logger?.warn?.('[memory-agent] 调度状态写入失败：' + (err?.message ?? err))
      return false
    }
  }

  function metaOf(kind) {
    return MAINTENANCE_JOB_LABELS[kind] || String(kind || '维护任务')
  }

  /** 文件里的锁是否代表「还活着的外部持有者」 */
  function liveExternal(rawLock) {
    if (!rawLock || rawLock.running !== true) return null
    const startedAt = rawLock.startedAt || null
    const at = Date.parse(String(startedAt || ''))
    if (!Number.isFinite(at)) return null                 // 没时间戳 = 不可信残留
    if (now() - at > LOCK_STALE_MS) return null           // 太旧：崩溃残留
    const pid = rawLock.pid == null ? null : Number(rawLock.pid)
    if (pid != null && Number.isFinite(pid) && !pidAlive(pid)) return null  // 进程已死
    return {
      kind: rawLock.kind == null ? null : String(rawLock.kind),
      trigger: rawLock.trigger == null ? null : String(rawLock.trigger),
      startedAt,
      pid: Number.isFinite(pid) ? pid : null,
    }
  }

  /** 把 running 状态清成「上次被中断」，jobs 的 running 一并归零 */
  function clearRunning(loaded) {
    const interruptedJob = MAINTENANCE_JOBS.find((kind) => loaded.jobs[kind].running)
    const at = new Date(now()).toISOString()
    loaded.lastInterrupted = {
      at,
      job: loaded.lock?.kind || interruptedJob || null,
      startedAt: loaded.lock?.startedAt || null,
    }
    loaded.lock = { running: false, lastInterrupted: loaded.lastInterrupted }
    loaded.running = false
    for (const kind of MAINTENANCE_JOBS) loaded.jobs[kind].running = false
  }

  /**
   * 重新读盘。只在「锁不在自己手里」时调用：
   *  - 外部持有者跑完后写 running=false，这里能立刻看到并恢复可抢；
   *  - 抢锁前（force=true）也读一次，防止另一进程刚拿到锁而我们还在用缓存。
   */
  function refresh(force = false) {
    if (lock) return state          // 自己的锁是权威的，别被文件盖掉
    const path = currentPath()
    if (!path) return state
    if (path !== loadedPath) {
      loadedPath = path
      state = null
      return null
    }
    if (!force && !external && !(state && state.lock?.running)) return state
    const loaded = path ? readScheduleState(path) : normalizeScheduleState({})
    const live = liveExternal(loaded.lock)
    if (live) {
      external = live
      state = loaded
      return state
    }
    external = null
    const hadRunning = loaded.lock?.running === true || loaded.running === true
      || MAINTENANCE_JOBS.some((kind) => loaded.jobs[kind].running)
    state = loaded
    if (hadRunning) {
      clearRunning(loaded)
      persist()
    }
    return state
  }

  /**
   * 惰性加载。dataDir 会随 projectPath 热切换，所以路径变化时必须重新加载，
   * 否则会把旧库的 lastSuccess 套到新库上（表现为「换了库反而一直跳过」）。
   * 文件里 running 的锁分两种：活着的（热重载旧实例 / 另一进程）-> external，
   * 尊重它；已死/超时的 -> 崩溃残留，清锁并留下 lastInterrupted。
   */
  function ensureLoaded() {
    const path = currentPath()
    if (state && path === loadedPath) {
      if (external) refresh()
      return state
    }
    loadedPath = path
    const loaded = path ? readScheduleState(path) : normalizeScheduleState({})
    const live = liveExternal(loaded.lock)
    if (live) {
      external = live
      state = loaded
      return state
    }
    external = null
    const stale = loaded.lock?.running === true || loaded.running === true
      || MAINTENANCE_JOBS.some((kind) => loaded.jobs[kind].running)
    state = loaded
    if (stale) {
      clearRunning(loaded)
      persist()
    }
    return state
  }

  function holderBody(holder) {
    const startedMs = Number.isFinite(holder.startedAtMs)
      ? holder.startedAtMs
      : Date.parse(String(holder.startedAt || ''))
    return {
      ok: false,
      code: MAINTENANCE_BUSY_CODE,
      message: '另一个维护任务正在运行（' + metaOf(holder.kind) + '），本次未启动',
      busy: {
        kind: holder.kind || null,
        label: metaOf(holder.kind),
        trigger: holder.trigger || null,
        startedAt: Number.isFinite(startedMs) ? new Date(startedMs).toISOString() : (holder.startedAt || null),
        runningMs: Number.isFinite(startedMs) ? Math.max(0, now() - startedMs) : null,
        external: holder.external === true,
      },
    }
  }

  /** 当前快照：对外（/config、/memory/overview、设置页）只读这一份 */
  function snapshot() {
    ensureLoaded()
    if (external) refresh()
    const st = state
    const clone = JSON.parse(JSON.stringify(st))
    const holder = lock
      ? {
        kind: lock.kind,
        trigger: lock.trigger,
        startedAt: new Date(lock.startedAtMs).toISOString(),
        startedAtMs: lock.startedAtMs,
        external: false,
      }
      : external
        ? {
          kind: external.kind,
          trigger: external.trigger,
          startedAt: external.startedAt,
          startedAtMs: Date.parse(String(external.startedAt || '')),
          external: true,
        }
        : null
    const lockView = holder
      ? {
        running: true,
        kind: holder.kind,
        label: metaOf(holder.kind),
        trigger: holder.trigger,
        startedAt: holder.startedAt,
        runningMs: Number.isFinite(holder.startedAtMs) ? Math.max(0, now() - holder.startedAtMs) : null,
        external: holder.external,
      }
      : {
        running: false,
        lastInterrupted: clone.lock?.lastInterrupted || null,
      }
    return {
      version: clone.version,
      updatedAt: clone.updatedAt,
      stateFile: currentPath() || null,
      running: !!holder,
      lock: lockView,
      jobs: clone.jobs,
      labels: { ...MAINTENANCE_JOB_LABELS },
      nextSleepAt: clone.jobs.sleep?.nextRun || null,
      nextProbeAnalyzeAt: clone.jobs.probeAnalyze?.nextRun || null,
      lastInterrupted: clone.lastInterrupted || clone.lock?.lastInterrupted || null,
    }
  }

  /** 只读某个 job 的状态（skip 判定要用 lastRevision） */
  function job(kind) {
    return { ...ensureLoaded().jobs[kind] }
  }

  /**
   * 抢维护锁。拿不到时返回明确 busy（带当前持有者信息和提示），
   * 而不是让调用方等 —— 重任务排队 10 分钟再跑没有意义。
   */
  function tryAcquire(kind, { trigger = 'auto' } = {}) {
    ensureLoaded()
    refresh(true)     // 抢之前先看盘：外部实例可能刚释放，也可能刚拿到
    const st = ensureLoaded()
    if (lock) return holderBody({ kind: lock.kind, trigger: lock.trigger, startedAtMs: lock.startedAtMs })
    if (external) {
      return holderBody({
        kind: external.kind,
        trigger: external.trigger,
        startedAt: external.startedAt,
        external: true,
      })
    }
    const token = { id: ++seq, kind, trigger, startedAtMs: now() }
    lock = token
    st.lock = {
      running: true,
      kind,
      trigger,
      startedAt: new Date(token.startedAtMs).toISOString(),
      // pid 让重启后的新控制器能区分「旧实例还在跑」与「崩溃残留」
      pid: process.pid,
    }
    st.running = true
    st.jobs[kind].running = true
    persist()
    return { ok: true, token }
  }

  /** 释放锁：只允许当前持有者释放（旧 token / 迟到的 finally 不能把别人的锁放掉） */
  function release(token) {
    if (!token || !lock || lock.id !== token.id) return false
    const st = ensureLoaded()
    lock = null
    st.running = false
    st.lock = {
      running: false,
      lastInterrupted: st.lock?.lastInterrupted || null,
      lastKind: token.kind,
      lastReleasedAt: new Date(now()).toISOString(),
    }
    st.jobs[token.kind].running = false
    persist()
    return true
  }

  function recordFailure(kind, err, startedAtMs, trigger) {
    const st = ensureLoaded()
    const stJob = st.jobs[kind]
    stJob.running = false
    stJob.lastFailure = new Date(now()).toISOString()
    stJob.lastFailureTrigger = trigger
    stJob.lastError = String(err?.message ?? err)
    stJob.lastDurationMs = Math.max(0, now() - startedAtMs)
    persist()
  }

  /**
   * 抢锁执行。所有维护入口（自动/手动、预览/应用）都走这一个包装：
   *  - 拿不到锁 -> { status:'busy' }（不排队、不覆盖 lastAttempt）；
   *  - precheck 判定无变化 -> { status:'skipped', reason }，记录 lastSkip；
   *  - 成功 -> 记录 lastSuccess + lastRevision（postRevision 由调用方给）；
   *  - 预览（preview=true）-> 只记 lastPreview，不动 lastSuccess/lastRevision，
   *    这样「点预览」不会把自动任务的下次成功时间往后推；
   *  - 失败 -> 记录 lastFailure，锁一定在 finally 里释放。
   *
   * @param {string} kind
   * @param {{trigger?: string, force?: boolean, preview?: boolean,
   *          precheck?: Function, revisionOf?: Function}} options
   * @param {(ctx: object) => any} work
   */
  async function runExclusive(kind, options, work) {
    const { trigger = 'auto', force = false, preview = false, precheck = null, revisionOf = null } = options || {}
    ensureLoaded()
    const acquired = tryAcquire(kind, { trigger })
    if (!acquired.ok) {
      return { status: 'busy', reason: 'busy', ...acquired }
    }
    const token = acquired.token
    const startedAtMs = token.startedAtMs
    const st = ensureLoaded()
    const stJob = st.jobs[kind]
    stJob.lastAttempt = new Date(startedAtMs).toISOString()
    stJob.lastTrigger = trigger
    // 上一次失败的信息保留到下一次有结果；新一轮清除旧 error 便于区分
    stJob.lastError = null
    persist()

    let preRevision = null
    try {
      if (!force && typeof precheck === 'function') {
        let decision = null
        try {
          decision = await precheck()
        } catch (err) {
          decision = { skip: false, reason: 'revision-error', error: String(err?.message ?? err) }
        }
        preRevision = decision && decision.revision != null ? String(decision.revision) : null
        if (decision && decision.skip) {
          stJob.running = false
          stJob.lastSkip = {
            at: new Date(now()).toISOString(),
            reason: decision.reason || 'unchanged-content',
            revision: preRevision,
            trigger,
            error: decision.error ?? null,
          }
          stJob.lastDurationMs = Math.max(0, now() - startedAtMs)
          release(token)
          return { status: 'skipped', reason: stJob.lastSkip.reason, revision: preRevision, durationMs: stJob.lastDurationMs }
        }
      }

      let value
      try {
        value = await work({ token, job: { ...stJob }, startedAtMs })
      } catch (err) {
        recordFailure(kind, err, startedAtMs, trigger)
        release(token)
        return { status: 'failed', reason: 'error', error: err }
      }

      let revision = preRevision
      if (!preview && typeof revisionOf === 'function') {
        try {
          revision = await revisionOf()
        } catch { /* 拿不到 post 修订就沿用 pre 修订；宁可下次不跳过 */ }
        if (revision != null) revision = String(revision)
      }
      const at = new Date(now()).toISOString()
      const durationMs = Math.max(0, now() - startedAtMs)
      stJob.running = false
      stJob.lastDurationMs = durationMs
      if (preview) {
        stJob.lastPreview = at
      } else {
        stJob.lastSuccess = at
        stJob.lastSuccessTrigger = trigger
        stJob.lastRevision = revision == null ? null : String(revision)
      }
      release(token)
      return { status: 'ok', value, revision, preview: !!preview, durationMs }
    } catch (err) {
      // 兜底：precheck/revisionOf 之外的意外异常也必须释放锁并记失败
      try { recordFailure(kind, err, startedAtMs, trigger) } catch { /* 状态写不进去也不能把锁卡死 */ }
      try { release(token) } catch { /* 同上 */ }
      return { status: 'failed', reason: 'error', error: err }
    } finally {
      // 双保险：任何提前 return 都不能把锁留在内存里（会永久 busy）
      if (lock && lock.id === token.id) {
        try { release(token) } catch { /* 忽略 */ }
      }
    }
  }

  /** 自动调度因锁被占而跳过时，把原因也记下来（不是 lastAttempt，是 lastSkip） */
  function noteSkip(kind, reason, extra = {}) {
    const st = ensureLoaded()
    const stJob = st.jobs[kind]
    if (!stJob) return false
    stJob.lastSkip = {
      at: new Date(now()).toISOString(),
      reason: String(reason || 'skipped'),
      revision: null,
      trigger: extra.trigger || 'auto',
      busyKind: extra.busy?.kind ?? null,
      busyLabel: extra.busy?.label ?? null,
      error: extra.error == null ? null : String(extra.error),
    }
    persist()
    return true
  }

  /** 记录下次计划运行时间（自动调度每次排 timer 时调用，面板据此显示「下次」） */
  function setNextRun(kind, atMs) {
    const st = ensureLoaded()
    const stJob = st.jobs[kind]
    if (!stJob) return null
    const at = Number(atMs)
    stJob.nextRun = Number.isFinite(at) ? new Date(at).toISOString() : null
    persist()
    return stJob.nextRun
  }

  /** 停止调度（插件卸载/开关关闭）时清掉「下次运行」，避免面板显示一个不会发生的计划 */
  function clearNextRun(kind) {
    return setNextRun(kind, NaN)
  }

  return {
    snapshot,
    job,
    tryAcquire,
    release,
    runExclusive,
    noteSkip,
    setNextRun,
    clearNextRun,
    ensureLoaded,
    /** 测试/诊断用：当前内存里的状态路径 */
    statePath: currentPath,
  }
}
