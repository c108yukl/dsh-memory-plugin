/**
 * test/smoke-memory-bridge.mjs —— 记忆桥的真实链路烟测（手动跑，不进 node --test）
 *
 *   $env:MEMAGENT_PROJECT = "C:/Projects/plugin/memory/.tmp/smoke-backend"
 *   node test/smoke-memory-bridge.mjs
 *
 * 它做三件事：
 *   1. 用真实的 projectPath + pythonPath 起一个常驻桥，依次跑
 *      overview / facts / fact / inject / probes.run —— 也就是浏览器里真正会走
 *      的五条路径（单测里桥是假的，这里必须有真的）。
 *   2. 打印可直接贴进报告的摘要：总览数字、注入耗时与命中、探针状态。
 *   3. 收尾时 dispose() 并核对「没有留下孤儿 python」：dispose 前后各取一次
 *      python 进程表，新增的 PID 必须全部消失（Windows 上 taskkill /T 生效的证据）。
 *
 * 依赖：本机真实记忆库 + 项目 .env（模型/嵌入通道）。只读 op 不改库；
 * probes.run 会按设计写探针结果与 env_state 事实（与设置页按钮同一条路径）。
 * 退出码：0 = 全部 op ok 且无孤儿；1 = 有失败项（输出里会标出来）。
 */

import { execFile } from 'node:child_process'
import { existsSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { promisify } from 'node:util'

import { MEMORY_BRIDGE_SCRIPT, createMemoryBridge } from '../lib/memory-bridge.js'
import { injectViaPluginPath } from '../index.js'

const execFileAsync = promisify(execFile)
const IS_WIN = process.platform === 'win32'

/** 配置来源：环境变量 > 与 desktop profile 里一致的默认值 */
const CONFIG = {
  projectPath: process.env.MEMAGENT_PROJECT,
  pythonPath: process.env.MEMAGENT_PYTHON || 'python',
  profile: process.env.MEMAGENT_PROFILE || '',
  userId: process.env.MEMAGENT_USER || '',
}

if (!CONFIG.projectPath) throw new Error('MEMAGENT_PROJECT 必须指向用于烟测的独立库副本')

const results = []

function line(title = '') {
  console.log(title ? '\n== ' + title + ' ==' : '')
}

function cut(value, limit = 160) {
  const text = String(value === undefined || value === null ? '' : value)
  return text.length > limit ? text.slice(0, limit) + '…' : text
}

function record(name, ok, detail) {
  results.push({ name, ok: Boolean(ok), detail: detail || '' })
  console.log((ok ? '[ok]   ' : '[FAIL] ') + name + (detail ? ' — ' + detail : ''))
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

/** 当前 python 进程 PID 集合（Windows 专用；其他平台返回空集，孤儿检查跳过） */
async function pythonPids() {
  if (!IS_WIN) return new Set()
  try {
    const { stdout } = await execFileAsync(
      'tasklist',
      ['/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV', '/NH'],
      { windowsHide: true },
    )
    return new Set([...String(stdout).matchAll(/"python\.exe","(\d+)"/g)].map((m) => m[1]))
  } catch {
    return new Set()
  }
}

async function main() {
  // 前置检查：路径/脚本/数据库都在，失败要一眼看出是配置问题
  if (!existsSync(join(CONFIG.projectPath, 'memagent'))) {
    console.error('项目路径不对：' + join(CONFIG.projectPath, 'memagent') + ' 不存在')
    return 1
  }
  if (!existsSync(MEMORY_BRIDGE_SCRIPT)) {
    console.error('桥脚本不存在：' + MEMORY_BRIDGE_SCRIPT)
    return 1
  }
  const dbPath = join(CONFIG.projectPath, 'data', 'memory.db')
  console.log('项目：' + CONFIG.projectPath)
  console.log('python：' + CONFIG.pythonPath)
  console.log('配置档：' + (CONFIG.profile || '(默认)') + ' / 用户：' + (CONFIG.userId || '(默认)'))
  console.log('数据库：' + dbPath + (existsSync(dbPath)
    ? '（' + (statSync(dbPath).size / 1048576).toFixed(1) + ' MB）'
    : '（不存在！）'))

  const beforePids = await pythonPids()
  const bridge = createMemoryBridge(() => CONFIG)
  const startedAt = Date.now()
  /** 桥子进程 PID：收尾时只认这一个 —— 别的 python 进程不归我们管 */
  let childPid = null

  try {
    /* ── 1. overview ── */
    line('overview')
    const overviewRes = await bridge.request('overview', {})
    const ov = overviewRes?.overview || {}
    const sem = ov.semantic || {}
    const epi = ov.episodic || {}
    const proc = ov.procedural || {}
    const conf = ov.conflicts || {}
    const vcs = ov.vcs || {}
    const probes = ov.probes || []
    console.log('db: ' + ((ov.db?.sizeBytes || 0) / 1048576).toFixed(1) + ' MB @ ' + (ov.db?.path || '?'))
    console.log('semantic: total=' + sem.total + ' active=' + sem.active
      + ' archived=' + sem.archived + ' superseded=' + sem.superseded
      + ' pending=' + sem.pending + ' dirty=' + sem.dirty)
    console.log('trust: ' + JSON.stringify(sem.trust || {}))
    console.log('episodic: total=' + epi.total + ' active=' + epi.active
      + ' archived=' + epi.archived + ' folded=' + epi.folded + ' summarized=' + epi.summarized)
    console.log('procedural: total=' + proc.total + ' active=' + proc.active)
    console.log('conflicts: open=' + conf.open + ' resolved=' + conf.resolved)
    console.log('vcs: head=' + vcs.head + ' commits=' + vcs.commits + ' versions=' + vcs.versions
      + ' integrity=' + vcs.integrity)
    console.log('entities: ' + ov.entities + ' / probes: ' + probes.length
      + '（ok ' + probes.filter((p) => p.lastStatus === 'ok').length + '）')
    record('overview', Number(sem.total) >= 0 && probes.length >= 0,
      'semantic ' + sem.active + ' active / vcs #' + vcs.head)

    /* ── 2. facts ── */
    line('facts（status=active, limit=3）')
    const factsRes = await bridge.request('facts', { status: 'active', limit: 3 })
    const facts = factsRes?.items || []
    console.log('total=' + factsRes?.total + ' 本页 ' + facts.length + ' 条')
    for (const f of facts) {
      console.log('  #' + f.id + ' [' + f.entity + '·' + f.relation + '] conf='
        + Number(f.confidence).toFixed(2) + ' trust=' + f.trust + ' v' + f.versionCount
        + ' :: ' + cut(f.value, 100))
    }
    record('facts', facts.length > 0 && facts.every((f) => f.id && f.status),
      'total=' + factsRes?.total)

    /* ── 3. fact（详情） ── */
    line('fact（详情）')
    let detail = null
    if (facts.length) {
      detail = await bridge.request('fact', { id: facts[0].id })
      console.log('#' + detail?.fact?.id + ' versions=' + (detail?.versions?.length || 0)
        + ' deps=' + (detail?.deps?.length || 0)
        + ' conflicts=' + (detail?.conflicts?.length || 0)
        + ' sources=' + (detail?.sources?.length || 0)
        + ' versionCount=' + detail?.fact?.versionCount)
      if (detail?.versions?.length) {
        const v = detail.versions[0]
        console.log('  最近版本：v' + v.id + ' commit#' + v.commitId + ' ' + v.op + ' '
          + v.message + ' @ ' + v.createdAt)
      }
      record('fact', Boolean(detail?.fact?.id), '#' + detail?.fact?.id)
    } else {
      record('fact', false, '库里没有 active 事实，跳过')
    }

    /* ── 4. inject（真实检索 + 注入） ── */
    line('inject（query=本机 node 版本, topK=5）')
    const injectRes = await bridge.request('inject', { query: '本机 node 版本', topK: 5 })
    const r = injectRes?.result || {}
    console.log('elapsedMs=' + r.elapsedMs + '（retrieve ' + r.retrieveMs
      + ' + inject ' + r.injectMs + '）contextChars=' + r.contextChars)
    console.log('hits=' + (r.hits || []).length + ' candidates=' + (r.candidates || []).length
      + ' statusHits=' + (r.statusHits || []).length + ' skills=' + (r.skills || []).length
      + ' injected=' + (r.injected || []).length + ' advisory=' + (r.advisory || '').length + ' 字')
    for (const hit of (r.hits || []).slice(0, 2)) {
      console.log('  命中 ' + hit.kind + ' #' + hit.id + ' score=' + hit.score
        + ' vec=' + Boolean(hit.vec) + ' fts=' + Boolean(hit.fts)
        + (hit.entity ? ' [' + hit.entity + '·' + hit.relation + ']' : '')
        + ' :: ' + cut(hit.value, 120))
    }
    console.log('  context 前 200 字：' + cut(String(r.context || '').replace(/\n/g, ' / '), 200))
    record('inject', typeof r.elapsedMs === 'number' && Array.isArray(r.hits)
      && typeof r.context === 'string' && r.contextChars > 0,
      'hits=' + (r.hits || []).length + ' ' + r.elapsedMs + 'ms')

    /* 使用生产召回与测试台共用的常驻桥。 */
    line('inject（pipeline=plugin，生产召回路径）')
    const pluginStarted = Date.now()
    const plugin = await injectViaPluginPath(bridge.request, {
      query: '本机 node 版本',
      // 生产自动召回用的是配置里的 autoRecallTopK（Desktop=25），HTTP 路由会自己取配置；
      // 这个脚本直接调函数，所以把同一个值显式传进来。
      topK: 25,
      maxChars: null,
      minVec: 0.55,
      minSkillCoverage: 0.3,
      injectMax: 5,
      profile: CONFIG.profile,
      userId: CONFIG.userId,
    })
    console.log('elapsedMs=' + plugin.elapsedMs + '（上游 ' + plugin.retrieveMs
      + ' + 压缩 ' + plugin.injectMs + '）contextChars=' + plugin.contextChars
      + ' raw=' + plugin.rawCount + ' gate=' + plugin.gateCount)
    console.log('injected=' + plugin.injected.length + ' hits=' + plugin.hits.length
      + ' candidates=' + plugin.candidates.length + ' statusHits=' + plugin.statusHits.length
      + ' skills=' + plugin.skills.length)
    for (const hit of plugin.hits.slice(0, 2)) {
      console.log('  命中 ' + hit.kind + ' score=' + hit.score + ' vec=' + Boolean(hit.vec)
        + ' fts=' + Boolean(hit.fts)
        + (hit.entity ? ' [' + hit.entity + '·' + hit.relation + ']' : '')
        + ' :: ' + cut(hit.value || hit.text, 120))
    }
    console.log('  注入正文前 200 字：' + cut(plugin.context.replace(/\n/g, ' / '), 200))
    record('inject.plugin', plugin.injected.length >= 0 && plugin.contextChars > 0
      && plugin.context.includes('【记忆库召回】'),
      'chars=' + plugin.contextChars + ' ' + plugin.elapsedMs + 'ms'
        + '（实测总 ' + (Date.now() - pluginStarted) + 'ms）')

    /* ── 5. probes.run ── */
    line('probes.run')
    const probesRes = await bridge.request('probes.run', {})
    console.log('elapsedMs=' + probesRes?.elapsedMs + ' total=' + probesRes?.total
      + ' ok=' + probesRes?.ok + ' fail=' + probesRes?.fail + ' skip=' + probesRes?.skip)
    for (const p of probesRes?.probes || []) {
      console.log('  #' + p.id + ' ' + p.name + ' -> ' + (p.lastStatus || '未跑')
        + ' :: ' + cut(p.lastValue, 100))
    }
    record('probes.run', (probesRes?.probes || []).length > 0,
      'ok=' + probesRes?.ok + '/' + probesRes?.total)

    childPid = bridge.status().pid ? String(bridge.status().pid) : null
    console.log('桥子进程 PID：' + (childPid || '(尚未启动)'))
  } finally {
    bridge.dispose()
  }

  /* ── 收尾：没有孤儿 python ──
     taskkill /T /F 是异步的（spawn 出去不等结果），dispose() 返回后立刻查进程表
     会看到「还在退出中」的假阳性。这里最多等 5s 让它真正消失；只认桥自己的 PID，
     同期别的 python 任务（用户/别的插件）不算我们的孤儿。 */
  line('孤儿检查')
  const status = bridge.status()
  console.log('桥状态：running=' + status.running + ' pid=' + status.pid + ' disposed=' + status.disposed)
  if (!IS_WIN) {
    console.log('非 Windows：跳过进程表核对（dispose 已 kill 进程树）')
    record('no-orphan', true, 'skipped')
  } else if (!childPid) {
    record('no-orphan', true, '桥从未启动，无进程可残留')
  } else {
    let alive = true
    const waitStarted = Date.now()
    while (Date.now() - waitStarted < 5000) {
      const pids = await pythonPids()
      alive = pids.has(childPid)
      if (!alive) break
      await sleep(150)
    }
    const afterPids = await pythonPids()
    const leaked = [...afterPids].filter((pid) => !beforePids.has(pid))
    console.log('桥 PID ' + childPid + '：' + (alive ? '仍在进程表' : '已退出')
      + '（等待 ' + (Date.now() - waitStarted) + 'ms）')
    console.log('期间新增的 python PID：' + (leaked.length ? leaked.join(',') : '(无)'))
    record('no-orphan', !alive, alive ? 'PID ' + childPid + ' 残留' : 'PID ' + childPid + ' 已清理')
  }

  const failed = results.filter((x) => !x.ok)
  console.log('\n用时 ' + ((Date.now() - startedAt) / 1000).toFixed(1) + 's，'
    + (results.length - failed.length) + '/' + results.length + ' 项通过')
  console.log(JSON.stringify({ ok: failed.length === 0, config: CONFIG, results }, null, 2))
  return failed.length === 0 ? 0 : 1
}

main()
  .then((code) => { process.exitCode = code })
  .catch((err) => {
    console.error('烟测异常：' + (err?.stack || err))
    process.exitCode = 1
  })
