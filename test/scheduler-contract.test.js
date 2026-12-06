/**
 * test/scheduler-contract.test.js —— 调度与前台隔离的契约测试
 *
 * 覆盖四件事（对应 task-10 的验收）：
 *
 *  1. 统一维护锁：自动探针 / 自动睡眠 / 手动分片分析 / 手动 consolidate /
 *     迁移类维护命令共用一把锁；后到者拿到明确 busy；抛错也一定释放。
 *  2. 无变化跳过：判据是「内容修订」（overview 的 vcs.head + 各状态计数），
 *     不是 token_usage 或总条数；跳过要记录 reason；手动触发永远执行；
 *     预览（dry-run）不更新 lastSuccess、不推后自动任务。
 *  3. 持久化与可见性：lastAttempt/lastSuccess/lastFailure/nextRun/running 落
 *     schedule-state.json，崩溃残留 running 启动时清理；/config、/memory/overview、
 *     /memory/tokens 暴露同一份快照；client 设置页与 Token 面板读取它。
 *  4. 前后台隔离：memory-bridge 双通道（foreground / maintenance），后台 600s
 *     的 probes.analyze 不占前台队列，前台召回的超时里不含后台等待。
 *
 * 桥测试用注入的假 spawn（FakeChild），不 spawn 真 python：单测不能依赖本机
 * 记忆库，也不能让「超时/排队」这类断言被解释器启动抖动污染。真链路仍由
 * test/smoke-memory-bridge.mjs 覆盖。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { handleHttp } from '../index.js'
import {
  MAINTENANCE_BUSY_CODE, MAINTENANCE_JOBS, SCHEDULE_STATE_FILE, SCHEDULE_STATE_VERSION,
  computeContentRevision, createScheduleController, normalizeScheduleState, readScheduleState,
  shouldSkipUnchanged, writeScheduleState,
} from '../lib/schedule.js'
import {
  BRIDGE_LANES, MAINTENANCE_OPS, MemoryBridgeError, createMemoryBridge, laneFor,
} from '../lib/memory-bridge.js'

const DIR = dirname(fileURLToPath(import.meta.url))
const CLIENT = readFileSync(join(DIR, '..', 'client.js'), 'utf8')
const INDEX = readFileSync(join(DIR, '..', 'index.js'), 'utf8')
/** 仓库自带后端：只用来让 resolveBackend 通过，假 spawn 不会真跑 */
const BACKEND = join(DIR, '..', 'backend')

/* ────────────────────────── 工具 ────────────────────────── */

function tempDir(t) {
  const dir = mkdtempSync(join(tmpdir(), 'dsh-schedule-'))
  t.after(() => {
    try { rmSync(dir, { recursive: true, force: true }) } catch { /* Windows 文件可能还被占用 */ }
  })
  return dir
}

const BASE_OVERVIEW = {
  db: { sizeBytes: 37580800, path: 'x/memory.db' },
  semantic: {
    total: 616, active: 395, archived: 147, superseded: 74, pending: 0, dirty: 0,
    trust: { user_direct: 10, probe_verified: 3 },
  },
  episodic: { total: 184, active: 5, archived: 56, folded: 0, summarized: 3, summaries: 3 },
  procedural: { total: 72, active: 65, archived: 7 },
  conflicts: { open: 0, resolved: 76 },
  probes: [{ id: 1, name: 'python 版本', lastStatus: 'ok', lastRun: '2026-11-29T00:00:00Z' }],
  latestAnalysis: { runId: 9, finishedAt: '2026-11-29T06:00:00Z' },
  vcs: { head: 1862, commits: 1860, versions: 3194, integrity: true },
  entities: 160,
  vectorCache: { size: 100 },
  rssBytes: 123456,
}

/** 深拷贝 + 一层对象合并，用来造「只有某个字段不同」的 overview */
function overviewWith(patch = {}) {
  const o = JSON.parse(JSON.stringify(BASE_OVERVIEW))
  for (const [key, value] of Object.entries(patch)) {
    if (value && typeof value === 'object' && !Array.isArray(value)
      && o[key] && typeof o[key] === 'object' && !Array.isArray(o[key])) {
      o[key] = { ...o[key], ...value }
    } else {
      o[key] = value
    }
  }
  return o
}

async function waitFor(fn, timeoutMs = 3000, label = '条件') {
  const started = Date.now()
  let last = null
  while (Date.now() - started < timeoutMs) {
    last = fn()
    if (last) return last
    await new Promise((resolve) => setTimeout(resolve, 5))
  }
  throw new Error('waitFor 超时：' + label)
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0))

/* ────────────────── 1. 内容修订与跳过判定 ────────────────── */

test('内容修订：忽略 token / DB 大小 / 探针 / 缓存等非内容字段', () => {
  const base = computeContentRevision(BASE_OVERVIEW)
  assert.equal(typeof base, 'string')
  const noisy = overviewWith({
    db: { sizeBytes: 1, path: 'y/memory.db' },
    probes: [],
    latestAnalysis: null,
    semantic: { trust: { user_direct: 999 } },
    vectorCache: { size: 0 },
    rssBytes: 1,
  })
  assert.equal(
    computeContentRevision(noisy),
    base,
    '只有 token 用量 / 文件大小 / 探针状态 / 缓存变化时不能算「内容有变化」',
  )
})

test('内容修订：vcs.head 与各状态计数变化都会改变修订', () => {
  const base = computeContentRevision(BASE_OVERVIEW)
  const patches = [
    { vcs: { head: 1863 } },
    { vcs: { commits: 1861 } },
    { semantic: { active: 394 } },
    { semantic: { archived: 148 } },
    { semantic: { superseded: 73 } },
    { episodic: { summarized: 4 } },
    { episodic: { folded: 1 } },
    { procedural: { archived: 8 } },
    { conflicts: { resolved: 77 } },
    { entities: 161 },
  ]
  for (const patch of patches) {
    assert.notEqual(
      computeContentRevision(overviewWith(patch)),
      base,
      '这些变化必须被识别为内容修订：' + JSON.stringify(patch),
    )
  }
})

test('内容修订：拿不到 overview 时返回 null（调用方必须保守地照跑）', () => {
  assert.equal(computeContentRevision(null), null)
  assert.equal(computeContentRevision(undefined), null)
  assert.equal(computeContentRevision({}), null, '形状不对的空对象不能当基线')
  assert.equal(computeContentRevision({ foo: 1 }), null)
})

test('跳过判定：手动永远执行，无基线 / 读不到修订不跳过，修订相同才跳过', () => {
  assert.deepEqual(
    shouldSkipUnchanged({ job: { lastRevision: 'a' }, revision: 'a', trigger: 'manual' }),
    { skip: false, reason: 'manual' },
  )
  assert.deepEqual(
    shouldSkipUnchanged({ job: { lastRevision: 'a' }, revision: 'a', force: true }),
    { skip: false, reason: 'manual' },
    'force（手动入口）即便内容没变也要执行',
  )
  assert.equal(shouldSkipUnchanged({ job: {}, revision: 'a' }).reason, 'no-baseline')
  assert.equal(shouldSkipUnchanged({ job: { lastRevision: 'a' }, revision: null }).reason, 'revision-unavailable')
  assert.deepEqual(
    shouldSkipUnchanged({ job: { lastRevision: 'a' }, revision: 'a' }),
    { skip: true, reason: 'unchanged-content' },
  )
  assert.deepEqual(
    shouldSkipUnchanged({ job: { lastRevision: 'a' }, revision: 'b' }),
    { skip: false, reason: 'content-changed' },
  )
})

/* ────────────── 2. 维护锁 / 状态文件 / 崩溃恢复 ────────────── */

test('维护锁：同一时刻只允许一个任务，后到返回明确 busy（不排队）', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const ctl = createScheduleController({ stateFile: () => file })
  let release
  const gate = new Promise((resolve) => { release = resolve })
  const first = ctl.runExclusive('sleep', { trigger: 'auto' }, async () => {
    await gate
    return 'done'
  })
  // runExclusive 在第一个 await 前已同步抢到锁
  let secondRan = false
  const busy = await ctl.runExclusive('probeAnalyze', { trigger: 'auto' }, async () => {
    secondRan = true
    return 'never'
  })
  assert.equal(secondRan, false, 'busy 时绝不能执行第二个任务')
  assert.equal(busy.status, 'busy')
  assert.equal(busy.code, MAINTENANCE_BUSY_CODE)
  assert.equal(busy.busy.kind, 'sleep')
  assert.equal(busy.busy.label, '睡眠巩固')
  assert.equal(busy.busy.trigger, 'auto')
  assert.ok(Date.parse(busy.busy.startedAt), 'busy 必须带当前任务开始时间')
  assert.match(busy.message, /睡眠巩固/)

  release()
  assert.equal((await first).status, 'ok')
  // 释放后立刻可以再抢
  const again = await ctl.runExclusive('probeAnalyze', { trigger: 'auto' }, async () => 'ok2')
  assert.equal(again.status, 'ok')
  assert.equal(again.value, 'ok2')
})

test('维护锁：work 抛错也一定释放，并记录 lastFailure', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  let clock = Date.parse('2026-11-29T20:00:00.000Z')
  const ctl = createScheduleController({ stateFile: () => file, now: () => clock })
  const failed = await ctl.runExclusive('sleep', { trigger: 'auto' }, async () => {
    clock += 2500
    throw new Error('consolidate 失败')
  })
  assert.equal(failed.status, 'failed')
  assert.match(String(failed.error.message), /consolidate 失败/)
  const disk = JSON.parse(readFileSync(file, 'utf8'))
  assert.equal(disk.running, false, '失败后不能留下 running=true')
  assert.equal(disk.lock.running, false, '失败后锁必须释放')
  assert.equal(disk.jobs.sleep.running, false)
  assert.equal(disk.jobs.sleep.lastFailure, '2026-11-29T20:00:02.500Z')
  assert.equal(disk.jobs.sleep.lastDurationMs, 2500)
  assert.equal(disk.jobs.sleep.lastSuccess, null, '失败不能伪造成功时间')
  // 释放可靠：失败后还能再抢
  const again = await ctl.runExclusive('sleep', { trigger: 'auto' }, async () => 'ok')
  assert.equal(again.status, 'ok')
})

test('状态持久化：lastAttempt/lastSuccess/nextRun/running 落盘，重启后能恢复', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  let clock = Date.parse('2026-11-29T20:00:00.000Z')
  const ctl = createScheduleController({ stateFile: () => file, now: () => clock })
  let inFlight = null

  const ok = await ctl.runExclusive('probeAnalyze', {
    trigger: 'auto',
    revisionOf: () => 'rev-1',
  }, async () => {
    const disk = JSON.parse(readFileSync(file, 'utf8'))
    inFlight = {
      snapshotRunning: ctl.snapshot().running,
      snapshotKind: ctl.snapshot().lock.kind,
      diskRunning: disk.running,
      diskJobRunning: disk.jobs.probeAnalyze.running,
      diskLastAttempt: disk.jobs.probeAnalyze.lastAttempt,
    }
    clock += 1500
    return { applied: 3 }
  })
  assert.equal(ok.status, 'ok')
  assert.deepEqual(inFlight, {
    snapshotRunning: true,
    snapshotKind: 'probeAnalyze',
    diskRunning: true,
    diskJobRunning: true,
    diskLastAttempt: '2026-11-29T20:00:00.000Z',
  }, '运行中必须能从状态文件与快照同时看到 running=true')

  const disk = JSON.parse(readFileSync(file, 'utf8'))
  assert.equal(disk.version, SCHEDULE_STATE_VERSION)
  assert.equal(disk.jobs.probeAnalyze.lastSuccess, '2026-11-29T20:00:01.500Z')
  assert.equal(disk.jobs.probeAnalyze.lastRevision, 'rev-1')
  assert.equal(disk.jobs.probeAnalyze.lastDurationMs, 1500)
  assert.equal(disk.jobs.probeAnalyze.running, false)
  assert.equal(disk.running, false)

  // 模拟「进程重启」：新控制器从同一个文件恢复历史
  const restarted = createScheduleController({ stateFile: () => file, now: () => clock })
  assert.equal(restarted.job('probeAnalyze').lastSuccess, '2026-11-29T20:00:01.500Z')
  assert.equal(restarted.job('probeAnalyze').lastRevision, 'rev-1')
  clock += 1000
  const next = restarted.setNextRun('probeAnalyze', clock + 3600000)
  assert.equal(next, '2026-11-29T21:00:02.500Z')
  assert.equal(readScheduleState(file).jobs.probeAnalyze.nextRun, next)
  assert.equal(restarted.snapshot().nextProbeAnalyzeAt, next)
})

test('崩溃残留：文件里 running=true 时启动即清理，并留下 lastInterrupted', (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  writeFileSync(file, JSON.stringify({
    version: SCHEDULE_STATE_VERSION,
    updatedAt: '2026-11-29T19:59:00.000Z',
    running: true,
    lock: {
      running: true, kind: 'sleep', trigger: 'auto', startedAt: '2026-11-29T19:00:00.000Z',
    },
    jobs: {
      sleep: { running: true, lastAttempt: '2026-11-29T19:00:00.000Z', lastSuccess: '2026-11-28T20:00:00.000Z' },
    },
  }, null, 2), 'utf8')
  const ctl = createScheduleController({
    stateFile: () => file,
    now: () => Date.parse('2026-11-29T21:00:00.000Z'),
  })
  const snap = ctl.snapshot()
  assert.equal(snap.running, false, '重启后不能继续显示「正在运行」')
  assert.equal(snap.lock.running, false)
  assert.equal(snap.jobs.sleep.running, false)
  assert.equal(snap.lastInterrupted.job, 'sleep')
  assert.equal(snap.lastInterrupted.startedAt, '2026-11-29T19:00:00.000Z')
  const disk = JSON.parse(readFileSync(file, 'utf8'))
  assert.equal(disk.running, false)
  assert.equal(disk.lock.running, false)
  assert.equal(disk.jobs.sleep.running, false)
  // 清理后能正常抢锁
  assert.equal(ctl.tryAcquire('probeAnalyze').ok, true)
})

test('热重载：旧实例还在跑时新控制器尊重外部锁，旧实例释放后立刻可抢', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const first = createScheduleController({ stateFile: () => file })
  let release
  const gate = new Promise((resolve) => { release = resolve })
  const running = first.runExclusive('sleep', { trigger: 'auto' }, async () => {
    await gate
    return 'done'
  })
  const disk = JSON.parse(readFileSync(file, 'utf8'))
  assert.equal(disk.lock.pid, process.pid, '锁必须带 pid，重启后的新控制器才能判断持有者是否还活着')

  // 模拟插件热重载：旧 fiber dispose，新实例读同一份文件
  const second = createScheduleController({ stateFile: () => file })
  const snap = second.snapshot()
  assert.equal(snap.running, true, '旧实例还在跑，新控制器不能把锁当崩溃残留清掉')
  assert.equal(snap.lock.kind, 'sleep')
  assert.equal(snap.lock.external, true)
  const busy = await second.runExclusive('probeAnalyze', { trigger: 'auto' }, async () => 'never')
  assert.equal(busy.status, 'busy')
  assert.equal(busy.busy.kind, 'sleep')

  release()
  assert.equal((await running).status, 'ok')
  // 旧实例释放后写盘，新控制器下次抢锁前重新读盘 -> 立刻可抢
  const ok = await second.runExclusive('probeAnalyze', { trigger: 'auto' }, async () => 'ok')
  assert.equal(ok.status, 'ok')
  assert.equal(second.snapshot().running, false, '跑完后锁已释放')
  assert.equal(second.snapshot().lock.external, undefined)
})

test('崩溃残留：pid 已死（或启动时间超过 TTL）的锁按中断清理', (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const recent = new Date(Date.now() - 60 * 1000).toISOString()
  writeFileSync(file, JSON.stringify({
    version: SCHEDULE_STATE_VERSION,
    running: true,
    lock: {
      running: true, kind: 'probeAnalyze', trigger: 'auto',
      startedAt: recent, pid: 2147483000,   // 基本不可能存在
    },
    jobs: { probeAnalyze: { running: true, lastAttempt: recent } },
  }, null, 2), 'utf8')
  const ctl = createScheduleController({ stateFile: () => file })
  const snap = ctl.snapshot()
  assert.equal(snap.running, false, '死进程留下的锁不能永远挡住维护任务')
  assert.equal(snap.lastInterrupted.job, 'probeAnalyze')
  assert.equal(ctl.tryAcquire('sleep').ok, true)
})

test('旧版 sleepLastRun 兼容：升级后能接着排，写回仍保留该字段', (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  writeFileSync(file, JSON.stringify({
    sleepLastRun: '2026-11-29T20:00:00.000Z',
  }), 'utf8')
  const ctl = createScheduleController({ stateFile: () => file })
  assert.equal(ctl.job('sleep').lastSuccess, '2026-11-29T20:00:00.000Z')
  ctl.setNextRun('sleep', Date.parse('2026-11-30T04:00:00.000Z'))
  const disk = JSON.parse(readFileSync(file, 'utf8'))
  assert.equal(disk.sleepLastRun, '2026-11-29T20:00:00.000Z', '降级回旧版本时仍能读到上次成功')
  assert.equal(disk.jobs.sleep.nextRun, '2026-11-30T04:00:00.000Z')
})

test('状态文件损坏不阻塞维护：读成空状态而不是抛错', (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  writeFileSync(file, '{ 半截 JSON', 'utf8')
  const state = readScheduleState(file)
  assert.deepEqual(state.jobs, {
    probeAnalyze: normalizeScheduleState({}).jobs.probeAnalyze,
    sleep: normalizeScheduleState({}).jobs.sleep,
    maintenance: normalizeScheduleState({}).jobs.maintenance,
  })
  assert.equal(state.running, false)
  // 原子写：写完文件是合法 JSON
  assert.equal(writeScheduleState(file, state), true)
  assert.equal(JSON.parse(readFileSync(file, 'utf8')).version, SCHEDULE_STATE_VERSION)
})

test('自动跳过：修订没变 -> skipped(unchanged-content)，不执行 work，reason 落盘', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  let clock = Date.parse('2026-11-29T20:00:00.000Z')
  const ctl = createScheduleController({ stateFile: () => file, now: () => clock })
  // 先建立基线
  const first = await ctl.runExclusive('sleep', {
    trigger: 'auto',
    precheck: async () => ({ ...shouldSkipUnchanged({ job: ctl.job('sleep'), revision: 'rev-A' }), revision: 'rev-A' }),
    revisionOf: () => 'rev-A',
  }, async () => 'ran')
  assert.equal(first.status, 'ok')
  assert.equal(ctl.job('sleep').lastRevision, 'rev-A')

  let ran = 0
  clock += 60000
  const skipped = await ctl.runExclusive('sleep', {
    trigger: 'auto',
    precheck: async () => ({ ...shouldSkipUnchanged({ job: ctl.job('sleep'), revision: 'rev-A' }), revision: 'rev-A' }),
    revisionOf: () => 'rev-A',
  }, async () => { ran++ })
  assert.equal(skipped.status, 'skipped')
  assert.equal(skipped.reason, 'unchanged-content')
  assert.equal(ran, 0, '无变化时不能跑重任务')
  const disk = JSON.parse(readFileSync(file, 'utf8'))
  assert.equal(disk.jobs.sleep.lastSkip.reason, 'unchanged-content')
  assert.equal(disk.jobs.sleep.lastSkip.revision, 'rev-A')
  assert.equal(disk.jobs.sleep.lastSkip.at, '2026-11-29T20:01:00.000Z')
  assert.equal(disk.jobs.sleep.lastSuccess, '2026-11-29T20:00:00.000Z', '跳过不能动 lastSuccess')

  // 内容变了 -> 执行，并用「执行后」的修订做新基线
  clock += 60000
  const changed = await ctl.runExclusive('sleep', {
    trigger: 'auto',
    precheck: async () => ({ ...shouldSkipUnchanged({ job: ctl.job('sleep'), revision: 'rev-B' }), revision: 'rev-B' }),
    revisionOf: () => 'rev-C',
  }, async () => 'ran2')
  assert.equal(changed.status, 'ok')
  assert.equal(ctl.job('sleep').lastRevision, 'rev-C', '基线必须是 post 修订，否则自己写库会立刻被判成有变化')
})

test('预览不延后成功时间：dry-run 只写 lastPreview，不写 lastSuccess/lastRevision', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const ctl = createScheduleController({ stateFile: () => file })
  const preview = await ctl.runExclusive('probeAnalyze', {
    trigger: 'manual', force: true, preview: true,
    revisionOf: () => 'rev-preview',
  }, async () => ({ applied: [] }))
  assert.equal(preview.status, 'ok')
  assert.equal(preview.preview, true)
  assert.ok(ctl.job('probeAnalyze').lastPreview)
  assert.equal(ctl.job('probeAnalyze').lastSuccess, null, '预览不能算一次成功')
  assert.equal(ctl.job('probeAnalyze').lastRevision, null, '预览不能覆盖自动跳过的基线')

  const applied = await ctl.runExclusive('probeAnalyze', {
    trigger: 'manual', force: true,
    revisionOf: () => 'rev-applied',
  }, async () => ({ applied: [1] }))
  assert.equal(applied.status, 'ok')
  assert.ok(ctl.job('probeAnalyze').lastSuccess)
  assert.equal(ctl.job('probeAnalyze').lastRevision, 'rev-applied')
})

test('自动任务因锁被占跳过时记录 lastSkip(busy)，且不覆盖 lastSuccess', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const ctl = createScheduleController({ stateFile: () => file })
  await ctl.runExclusive('probeAnalyze', { trigger: 'auto', revisionOf: () => 'r1' }, async () => 'ok')
  const before = ctl.job('probeAnalyze').lastSuccess
  ctl.noteSkip('probeAnalyze', 'busy', { busy: { kind: 'sleep', label: '睡眠巩固' } })
  const job = ctl.job('probeAnalyze')
  assert.equal(job.lastSkip.reason, 'busy')
  assert.equal(job.lastSkip.busyKind, 'sleep')
  assert.equal(job.lastSkip.busyLabel, '睡眠巩固')
  assert.equal(job.lastSuccess, before, 'busy 跳过不能影响 lastSuccess')
})

/* ────────────── 3. HTTP 契约：手动入口共享锁 / 状态可见 ────────────── */

function makeReq({ method = 'GET', path = '/memory/overview', body } = {}) {
  const req = new EventEmitter()
  req.method = method
  req.url = '/api/memory-agent' + path
  req.headers = {}
  process.nextTick(() => {
    if (body !== undefined) req.emit('data', Buffer.from(JSON.stringify(body)))
    req.emit('end')
  })
  return req
}

function makeRes() {
  return {
    status: 0,
    body: '',
    writeHead(status) { this.status = status },
    end(chunk) { this.body = String(chunk ?? '') },
    json() {
      try { return JSON.parse(this.body || '{}') } catch { return { raw: this.body } }
    },
  }
}

function makeFakeBridge(handler = () => ({})) {
  const calls = []
  return {
    calls,
    bridge: {
      request: async (op, args) => {
        calls.push({ op, args })
        return await handler(op, args)
      },
    },
  }
}

async function callRoute(path, {
  method = 'GET', body, bridge, maintenance, run, read, connection,
} = {}) {
  const res = makeRes()
  const auth = connection === undefined ? { requestRejection: () => 0 } : connection
  await handleHttp(makeReq({ method, path, body }), res, {
    ctx: { get: (name, fallback) => (name === 'connection' ? auth : fallback) },
    read: read || (() => ({ enabled: true, projectPath: 'E:/tmp/no-such-project' })),
    run: run || (async () => ({ stdout: '' })),
    getSettings: () => null,
    caches: { probe: { clear() {} }, stats: { get: (k, fn) => fn(), clear() {} } },
    recall: () => ({ query: '', at: null, text: '' }),
    memoryBridge: bridge,
    maintenance,
  })
  return { res, body: res.json() }
}

test('手动分片分析：维护锁被占 -> 409 MAINTENANCE_BUSY 且不触达桥', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const maintenance = createScheduleController({ stateFile: () => file })
  let release
  const gate = new Promise((resolve) => { release = resolve })
  const running = maintenance.runExclusive('sleep', { trigger: 'manual' }, async () => {
    await gate
    return 'ok'
  })
  const made = makeFakeBridge(() => ({ analysis: {} }))
  const r = await callRoute('/memory/probes/analyze', {
    method: 'POST', body: { apply: true }, bridge: made.bridge, maintenance,
  })
  assert.equal(r.res.status, 409)
  assert.equal(r.body.ok, false)
  assert.equal(r.body.code, MAINTENANCE_BUSY_CODE)
  assert.equal(r.body.retryable, true)
  assert.equal(r.body.busy.kind, 'sleep')
  assert.equal(r.body.busy.label, '睡眠巩固')
  assert.match(r.body.hint, /维护任务/)
  assert.equal(made.calls.length, 0, 'busy 时必须直接返回，不能把请求塞进桥里排队')

  release()
  await running
  // 锁释放后同一入口恢复可用
  const ok = await callRoute('/memory/probes/analyze', {
    method: 'POST', body: { apply: true }, bridge: made.bridge, maintenance,
  })
  assert.equal(ok.res.status, 200)
  assert.deepEqual(made.calls.map((c) => c.op), ['probes.analyze', 'overview'])
})

test('手动分片分析：dry-run 只记 lastPreview，apply 才记 lastSuccess + 内容修订', async (t) => {
  const dir = tempDir(t)
  const file = join(dir, SCHEDULE_STATE_FILE)
  const maintenance = createScheduleController({ stateFile: () => file })
  const made = makeFakeBridge((op) => (
    op === 'overview' ? { overview: BASE_OVERVIEW } : { analyzed: { facts: 10 }, applied: [] }
  ))
  const preview = await callRoute('/memory/probes/analyze', {
    method: 'POST', body: { apply: false }, bridge: made.bridge, maintenance,
  })
  assert.equal(preview.res.status, 200)
  assert.deepEqual(made.calls.map((c) => c.op), ['probes.analyze'])
  assert.equal(maintenance.job('probeAnalyze').lastSuccess, null)
  assert.ok(maintenance.job('probeAnalyze').lastPreview)

  const applied = await callRoute('/memory/probes/analyze', {
    method: 'POST', body: { apply: true }, bridge: made.bridge, maintenance,
  })
  assert.equal(applied.res.status, 200)
  assert.deepEqual(made.calls.map((c) => c.op), ['probes.analyze', 'probes.analyze', 'overview'])
  assert.ok(maintenance.job('probeAnalyze').lastSuccess)
  assert.equal(
    maintenance.job('probeAnalyze').lastRevision,
    computeContentRevision(BASE_OVERVIEW),
  )
  const disk = JSON.parse(readFileSync(file, 'utf8'))
  assert.equal(disk.jobs.probeAnalyze.lastSuccess, maintenance.job('probeAnalyze').lastSuccess)
})

test('手动 consolidate：与自动睡眠/手动分析共用一把锁；成功写 sleep.lastSuccess', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const maintenance = createScheduleController({ stateFile: () => file })
  const made = makeFakeBridge((op) => (op === 'overview' ? { overview: BASE_OVERVIEW } : {}))
  let runs = 0
  const run = async (argv) => {
    runs++
    assert.deepEqual(argv, ['consolidate'])
    return { stdout: '睡眠巩固完成\n第二行' }
  }

  // 先让探针分析占着锁（不同 job 也不能并发）
  let release
  const gate = new Promise((resolve) => { release = resolve })
  const holder = maintenance.runExclusive('probeAnalyze', { trigger: 'auto' }, async () => {
    await gate
    return 'ok'
  })
  const busy = await callRoute('/consolidate', {
    method: 'POST', bridge: made.bridge, maintenance, run,
  })
  assert.equal(busy.res.status, 409)
  assert.equal(busy.body.code, MAINTENANCE_BUSY_CODE)
  assert.equal(busy.body.busy.kind, 'probeAnalyze')
  assert.equal(runs, 0, 'busy 时不能真的跑 consolidate')
  release()
  await holder

  // 锁空闲时成功执行并记录（手动 = force，永远执行）
  const ok = await callRoute('/consolidate', {
    method: 'POST', bridge: made.bridge, maintenance, run,
  })
  assert.equal(ok.res.status, 200)
  assert.equal(ok.body.ok, true)
  assert.equal(ok.body.output, '睡眠巩固完成\n第二行', '输出保持原样（只 trim 首尾空白），不截成第一行')
  assert.equal(runs, 1)
  const job = maintenance.job('sleep')
  assert.ok(job.lastSuccess)
  assert.equal(job.lastFailure, null)
  assert.equal(job.lastRevision, computeContentRevision(BASE_OVERVIEW))
  assert.deepEqual(made.calls.map((c) => c.op), ['overview'], '成功后要用 post-run overview 更新基线')
})

test('手动维护命令：与维护锁互斥，dry-run 是 preview 不算成功', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const maintenance = createScheduleController({ stateFile: () => file })
  const made = makeFakeBridge((op) => (op === 'overview' ? { overview: BASE_OVERVIEW } : {}))
  const seen = []
  const run = async (argv) => { seen.push(argv.slice()); return { stdout: '预览结果' } }

  const dry = await callRoute('/maintenance', {
    method: 'POST', body: { command: 'reembed' }, bridge: made.bridge, maintenance, run,
  })
  assert.equal(dry.res.status, 200)
  assert.equal(dry.body.applied, false)
  assert.deepEqual(seen[0], ['reembed'])
  assert.equal(maintenance.job('maintenance').lastSuccess, null, 'dry-run 不能延后自动任务的成功时间')
  assert.ok(maintenance.job('maintenance').lastPreview)

  const applied = await callRoute('/maintenance', {
    method: 'POST', body: { command: 'reembed', apply: true, confirm: 'APPLY' },
    bridge: made.bridge, maintenance, run,
  })
  assert.equal(applied.res.status, 200)
  assert.deepEqual(seen[1], ['reembed', '--apply'])
  assert.ok(maintenance.job('maintenance').lastSuccess)
})

test('/config、/memory/overview、/memory/tokens 暴露同一份调度状态；/memory/health 带分道诊断', async (t) => {
  const file = join(tempDir(t), SCHEDULE_STATE_FILE)
  const maintenance = createScheduleController({ stateFile: () => file })
  maintenance.setNextRun('sleep', Date.parse('2026-11-30T04:00:00.000Z'))
  maintenance.setNextRun('probeAnalyze', Date.parse('2026-11-30T02:00:00.000Z'))
  const made = makeFakeBridge((op) => {
    if (op === 'overview') return { overview: BASE_OVERVIEW }
    if (op === 'tokens.summary') return { totals: { total: 1 }, schedule: null }
    return {}
  })
  const fakeBridge = Object.assign(made.bridge, {
    status: () => ({
      running: false, pid: null, active: null, queued: 0,
      startsLastMinute: 0, disposed: false, lastError: null, stderrTail: '',
    }),
    statusDetail: () => ({
      lanes: {
        foreground: { running: false, active: null, queued: 0 },
        maintenance: { running: false, active: null, queued: 0 },
      },
    }),
  })
  const read = () => ({ enabled: true, projectPath: 'E:/tmp/no-such-project' })

  const config = await callRoute('/config', { bridge: fakeBridge, maintenance, read })
  assert.equal(config.res.status, 200)
  assert.ok(config.body.schedule, '/config 必须带 schedule')
  assert.equal(config.body.schedule.jobs.sleep.nextRun, '2026-11-30T04:00:00.000Z')
  assert.equal(config.body.schedule.nextSleepAt, '2026-11-30T04:00:00.000Z')
  assert.equal(config.body.schedule.running, false)
  assert.ok(config.body.schedule.lock, '锁状态要回传，面板据此显示「正在运行」')

  const overview = await callRoute('/memory/overview', { bridge: fakeBridge, maintenance, read })
  assert.equal(overview.res.status, 200)
  assert.deepEqual(overview.body.schedule.jobs.sleep.nextRun, '2026-11-30T04:00:00.000Z')

  const tokens = await callRoute('/memory/tokens', { bridge: fakeBridge, maintenance, read })
  assert.equal(tokens.res.status, 200)
  assert.deepEqual(tokens.body.schedule.jobs.sleep.nextRun, '2026-11-30T04:00:00.000Z',
    'Token 面板靠 /memory/tokens 的 schedule 显示下次睡眠')

  const health = await callRoute('/memory/health', { bridge: fakeBridge, maintenance, read })
  assert.equal(health.res.status, 200)
  assert.ok(health.body.maintenance, '健康检查要带维护状态（轻量、不 spawn 桥）')
  assert.equal(health.body.maintenance.nextSleepAt, '2026-11-30T04:00:00.000Z')
  assert.equal(health.body.bridgeLanes.foreground.queued, 0)
  assert.equal(health.body.bridgeLanes.maintenance.active, null)
})

/* ────────────── 4. memory-bridge 双通道 / 队列 / 超时 ────────────── */

class FakeChild extends EventEmitter {
  constructor(command, argv, opts) {
    super()
    this.command = command
    this.argv = argv
    this.opts = opts
    this.pid = FakeChild.pidSeq++
    this.exitCode = null
    this.signalCode = null
    this.killed = false
    this.writes = []
    this.stdin = new EventEmitter()
    this.stdin.end = () => {}
    this.stdin.write = (line) => { this.writes.push(String(line)); return true }
    this.stdout = new EventEmitter()
    this.stdout.setEncoding = () => {}
    this.stderr = new EventEmitter()
    this.stderr.setEncoding = () => {}
    process.nextTick(() => {
      if (!this.exitCode) this.emit('spawn')
    })
  }

  respond(msg) {
    this.stdout.emit('data', JSON.stringify(msg) + '\n')
  }

  respondToLast(result) {
    const line = JSON.parse(this.writes[this.writes.length - 1])
    this.respond({ id: line.id, ok: true, result })
  }

  lastRequest() {
    return JSON.parse(this.writes[this.writes.length - 1])
  }
}
FakeChild.pidSeq = 9000

/** 假桥：真 createMemoryBridge + 假 spawn/kill，不启动 python */
function makeFakeBridgeOptions({ maintenanceIdleMs = 0, maxStartsPerMinute = 50 } = {}) {
  const spawns = []
  const kills = []
  const bridge = createMemoryBridge(
    () => ({ projectPath: BACKEND, pythonPath: 'python', profile: '', userId: '' }),
    {
      spawn: (...args) => {
        const child = new FakeChild(...args)
        spawns.push(child)
        return child
      },
      kill: (proc) => { if (proc) kills.push(proc) },
      maintenanceIdleMs,
      maxStartsPerMinute,
    },
  )
  return { bridge, spawns, kills }
}

test('通道分级：重维护任务走维护道，浏览/召回/写事实走前台道', () => {
  assert.deepEqual([...BRIDGE_LANES], ['foreground', 'maintenance'])
  assert.deepEqual([...MAINTENANCE_OPS].sort(), [
    'conflict.resolve-all', 'probes.analyze', 'probes.autogen', 'probes.reconcile',
    'probes.run', 'workspace.lesson', 'workspace.save', 'workspace.turn',
  ])
  for (const op of MAINTENANCE_OPS) {
    assert.equal(laneFor(op), 'maintenance', op + ' 必须走维护道，否则会饿死前台召回')
  }
  for (const op of ['inject', 'recall', 'overview', 'facts', 'episodes', 'tokens.summary',
    'fact.archive', 'conflict.resolve', 'probes.status']) {
    assert.equal(laneFor(op), 'foreground', op + ' 必须走前台道')
  }
})

test('后台 600s 不占前台队列：维护请求卡住时前台召回照样立刻执行', async (t) => {
  const { bridge, spawns } = makeFakeBridgeOptions()
  t.after(() => bridge.dispose())

  const maint = bridge.request('probes.analyze', {}, { timeoutMs: 600000 })
  await waitFor(() => spawns.length === 1 && spawns[0].writes.length === 1, 3000, '维护道开始执行')
  assert.equal(bridge.statusDetail().lanes.maintenance.active, 'probes.analyze')
  assert.equal(bridge.statusDetail().lanes.foreground.active, null)

  const started = Date.now()
  const recall = bridge.request('recall', { query: '我喜欢喝咖啡' }, { timeoutMs: 1000 })
  await waitFor(() => spawns.length === 2, 3000, '前台道独立 spawn')
  const foreground = spawns[1]
  await waitFor(() => foreground.writes.length === 1, 3000, '前台请求写入独立子进程')
  foreground.respondToLast({ context: '- (preference:0.9) 喜欢咖啡' })
  const result = await recall
  assert.equal(result.context, '- (preference:0.9) 喜欢咖啡')
  assert.ok(Date.now() - started < 500, '前台召回不应等后台 600s 任务')

  // 后台仍在途，但前台队列已空
  assert.equal(bridge.statusDetail().lanes.maintenance.active, 'probes.analyze')
  assert.equal(bridge.statusDetail().lanes.foreground.queued, 0)
  spawns[0].respondToLast({ applied: [] })
  assert.deepEqual(await maint, { applied: [] })
})

test('前台超时只算自己的等待：后台卡住时前台按自己的 deadline 超时，且只杀前台进程', async (t) => {
  const { bridge, spawns, kills } = makeFakeBridgeOptions()
  t.after(() => bridge.dispose())

  const maint = bridge.request('probes.analyze', {}, { timeoutMs: 600000 }).catch(() => null)
  await waitFor(() => spawns.length === 1 && spawns[0].writes.length === 1, 3000, '维护道开始执行')

  const started = Date.now()
  await assert.rejects(
    () => bridge.request('recall', { query: 'x' }, { timeoutMs: 60 }),
    (err) => err instanceof MemoryBridgeError && err.code === 'TIMEOUT',
  )
  const elapsed = Date.now() - started
  assert.ok(elapsed >= 40, '超时不能早于自己的 deadline：' + elapsed + 'ms')
  assert.ok(elapsed < 400, '前台超时包含了后台等待：' + elapsed + 'ms')
  assert.equal(bridge.statusDetail().lanes.maintenance.active, 'probes.analyze', '后台任务不能被前台超时连坐')
  assert.equal(kills.length, 1, '只应杀掉前台通道的进程')
  assert.equal(kills[0].pid, spawns[1].pid)
  spawns[0].respondToLast({ applied: [] })
  await maint
})

test('同一通道仍按 FIFO：前面的请求没结束时后面的排队，排队时间算进自己的超时', async (t) => {
  const { bridge, spawns } = makeFakeBridgeOptions()
  t.after(() => bridge.dispose())

  const first = bridge.request('facts', { limit: 1 }, { timeoutMs: 2000 })
  await waitFor(() => spawns.length === 1 && spawns[0].writes.length === 1, 3000, '首个前台请求')
  const second = bridge.request('overview', {}, { timeoutMs: 60 })
  await waitFor(() => bridge.statusDetail().lanes.foreground.queued === 1, 3000, '第二个请求排队')
  await assert.rejects(
    () => second,
    (err) => err instanceof MemoryBridgeError && err.code === 'TIMEOUT',
  )
  // 第一个还在途；正常响应后能继续推进
  spawns[0].respondToLast({ kind: 'semantic', items: [] })
  assert.deepEqual(await first, { kind: 'semantic', items: [] })
})

test('维护通道空闲自动回收（前台通道不回收），再来请求时重新 spawn', async (t) => {
  const { bridge, spawns, kills } = makeFakeBridgeOptions({ maintenanceIdleMs: 30 })
  t.after(() => bridge.dispose())

  const first = bridge.request('probes.reconcile', {}, { timeoutMs: 1000 })
  await waitFor(() => spawns.length === 1 && spawns[0].writes.length === 1, 3000, '维护请求')
  const maintenancePid = spawns[0].pid
  spawns[0].respondToLast({ mergedGroups: 0 })
  await first
  await waitFor(() => kills.length === 1, 3000, '空闲回收')
  assert.equal(kills[0].pid, maintenancePid)
  assert.equal(bridge.statusDetail().lanes.maintenance.running, false)

  // 前台通道不受维护道回收影响；再来维护请求会重新拉一个
  const foreground = bridge.request('overview', {}, { timeoutMs: 1000 })
  await waitFor(() => spawns.length === 2 && spawns[1].writes.length === 1, 3000, '前台 spawn')
  spawns[1].respondToLast({ overview: {} })
  await foreground
  const again = bridge.request('probes.run', {}, { timeoutMs: 1000 })
  await waitFor(() => spawns.length === 3 && spawns[2].writes.length === 1, 3000, '维护道重新 spawn')
  spawns[2].respondToLast({ probes: [] })
  assert.deepEqual(await again, { probes: [] })
})

test('dispose 同时清掉两条通道：在途/排队请求都收到 DISPOSED', async (t) => {
  const { bridge, spawns } = makeFakeBridgeOptions({ maintenanceIdleMs: 0 })
  const foreground = bridge.request('overview', {}, { timeoutMs: 5000 })
  await waitFor(() => spawns.length === 1 && spawns[0].writes.length === 1, 3000, '前台请求')
  const maintenance = bridge.request('probes.analyze', {}, { timeoutMs: 5000 })
  await waitFor(() => spawns.length === 2 && spawns[1].writes.length === 1, 3000, '维护请求')
  bridge.dispose()
  await assert.rejects(() => foreground, (err) => err.code === 'DISPOSED')
  await assert.rejects(() => maintenance, (err) => err.code === 'DISPOSED')
  assert.equal(bridge.status().disposed, true)
})

/* ────────────── 5. 静态契约：前端展示入口不能悄悄消失 ────────────── */

test('client 设置页显示调度状态，Token 面板显示下次睡眠', () => {
  assert.match(CLIENT, /'调度状态'/, '设置页需要有「调度状态」分组')
  assert.match(CLIENT, /scheduleLine\('probeAnalyze'/, '设置页要显示探针分析的上次/下次')
  assert.match(CLIENT, /scheduleLine\('sleep'/, '设置页要显示睡眠巩固的上次/下次')
  assert.match(CLIENT, /skipReasonText/, '跳过原因要翻译成人话展示')
  assert.match(CLIENT, /lastInterrupted/, '崩溃中断要能显示并说明锁已清理')
  assert.match(CLIENT, /schedule\.jobs\.sleep/, 'Token 面板要从 /memory/tokens 的 schedule 读睡眠计划')
  assert.match(CLIENT, /'下次睡眠 '/, 'Token 面板要显示下次睡眠时间')
  assert.match(CLIENT, /data\.schedule/, '设置页从 /config 的 schedule 读状态，不自己解析文件')
})

test('index.js：四类维护入口全部走统一锁，状态随 /config 与 overview 暴露', () => {
  assert.match(INDEX, /runExclusive\('probeAnalyze'/, '自动探针分析必须走统一维护锁')
  assert.match(INDEX, /runExclusive\('sleep'/, '自动睡眠 / 手动 consolidate 必须走统一维护锁')
  assert.match(INDEX, /runExclusive\('maintenance'/, '迁移类维护命令必须走统一维护锁')
  assert.match(INDEX, /preview: body\?\.apply !== true/, '手动分片分析的 dry-run 必须是 preview')
  assert.match(INDEX, /preview: !apply/, '维护命令的 dry-run 必须是 preview')
  assert.match(INDEX, /shouldSkipUnchanged\(\{ job: maintenance\.job\('probeAnalyze'\)/, '自动探针要按内容修订跳过')
  assert.match(INDEX, /shouldSkipUnchanged\(\{ job: maintenance\.job\('sleep'\)/, '自动睡眠要按内容修订跳过')
  assert.match(INDEX, /computeContentRevision/, '跳过判据必须来自内容修订')
  assert.match(INDEX, /schedule: maintenance\?\.snapshot/, '/config 必须暴露调度快照')
  assert.match(INDEX, /bridgeLanes: lanes/, '/memory/health 必须暴露分通道诊断')
  assert.match(INDEX, /noteSkip\('probeAnalyze', 'busy'/, '自动任务忙时要把 busy 原因记进 lastSkip')
})

test('包内文件齐全：schedule-state 常量与测试自身可被 node --test 发现', () => {
  assert.equal(SCHEDULE_STATE_FILE, 'schedule-state.json')
  assert.deepEqual([...MAINTENANCE_JOBS], ['probeAnalyze', 'sleep', 'maintenance'])
})
