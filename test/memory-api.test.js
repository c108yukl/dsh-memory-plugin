/**
 * test/memory-api.test.js —— /memory/* 路由与记忆桥 Node 半侧的回归
 *
 * 为什么必须路由级测：这些端点的参数校验、字段名（驼峰契约）和错误码是浏览器
 * 那半侧唯一的依赖 —— 字段名写错、状态码写错，前端只会显示「加载中…」或者红字，
 * 而纯函数测试全都看不见。
 *
 * 桥用注入的假实现（memoryBridge.request），不 spawn python：单测不该依赖本机
 * 真实记忆库，也不该让测试进程去起解释器。真实链路由 test/smoke-memory-bridge.mjs 覆盖。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { handleHttp, installMemoryApiRoute, registerMemoryApiRoute } from '../index.js'
import {
  BRIDGE_OPS, MEMORY_BRIDGE_SCRIPT, MemoryBridgeError, OP_TIMEOUTS,
  buildBridgeArgs, buildBridgeEnv, buildModelEnv, createMemoryBridge,
  resolvePython, timeoutFor,
} from '../lib/memory-bridge.js'

/* ────────────────────────── mock 宿主 ────────────────────────── */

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

/** 假桥：记录每次 request(op, args)，按 handler 返回结果或抛错 */
function makeBridge(handler) {
  const calls = []
  return {
    calls,
    bridge: {
      request: async (op, args) => {
        calls.push({ op, args })
        if (typeof handler === 'function') return await handler(op, args)
        return {}
      },
    },
  }
}

function makeDeps({ bridge, connection, run, read, bridgeForUser } = {}) {
  // bridge 传的是 makeBridge() 的返回值 {calls, bridge}：calls 是测试断言用的记录器
  const made = bridge || makeBridge()
  const auth = connection === undefined ? { requestRejection: () => 0 } : connection
  return {
    calls: made.calls || [],
    deps: {
      ctx: { get: (name, fallback) => (name === 'connection' ? auth : fallback) },
      // read 可以按需覆盖（plugin 通道要从配置里读 minVec/minSkillCoverage/injectMax）
      read: read || (() => ({ enabled: true, projectPath: 'E:/tmp/no-such-project' })),
      // run 显式传 null 用于测「执行器未就绪」；不传则给个空执行器
      run: run === undefined ? (async () => ({ stdout: '' })) : run,
      getSettings: () => null,
      caches: { probe: { clear() {} }, stats: { get: (k, fn) => fn(), clear() {} } },
      recall: () => ({ query: '', at: null, text: '' }),
      memoryBridge: made.bridge,
      // 可选：召回预览按用户切桥。不传时路由仍把 userId 交给默认桥。
      ...(bridgeForUser ? { bridgeForUser } : {}),
    },
  }
}

async function callRoute(path, {
  method = 'GET', body, bridge, connection, batteryDir, run, read, bridgeForUser,
} = {}) {
  const made = makeDeps({ bridge, connection, run, read, bridgeForUser })
  const res = makeRes()
  const deps = made.deps
  if (batteryDir !== undefined) deps.batteryDir = batteryDir
  await handleHttp(makeReq({ method, path, body }), res, deps)
  return { res, body: res.json(), calls: made.calls, deps }
}

/* ───────────────────── 路由生命周期（热重载事故回归） ───────────────────── */

test('registerMemoryApiRoute：返回的 disposer 能移除路由且可重复调用', () => {
  const routes = []
  const webServer = {
    register(route) {
      routes.push(route)
      return () => { const i = routes.indexOf(route); if (i >= 0) routes.splice(i, 1) }
    },
  }
  const remove = registerMemoryApiRoute(webServer, () => 'handler')
  assert.equal(routes.length, 1)
  assert.equal(routes[0].kind, 'prefix')
  assert.equal(routes[0].path, '/api/memory-agent')
  assert.equal(typeof routes[0].handler, 'function')

  remove()
  assert.equal(routes.length, 0, 'disposer 必须真的移除路由，否则热重载会留下旧路由')
  remove()
  assert.equal(routes.length, 0, 'disposer 应幂等（两次 cleanup 不能把别人的路由删掉/重复删）')
})

test('registerMemoryApiRoute：webServer 不可用时明确报错', () => {
  assert.throws(() => registerMemoryApiRoute(null, () => {}), /webServer\.register/)
  assert.throws(() => registerMemoryApiRoute({}, () => {}), /webServer\.register/)
})

test('installMemoryApiRoute：已有旧路由时接管 handler，而不是 duplicate 炸掉插件', () => {
  const oldHandler = () => 'old'
  const existing = { kind: 'prefix', path: '/api/memory-agent', handler: oldHandler }
  const webServer = {
    prefixes: new Map([['/api/memory-agent', existing]]),
    register() { throw new Error('webserver: duplicate prefix route "/api/memory-agent"') },
  }
  const hub = {}
  assert.equal(installMemoryApiRoute(webServer, hub, null), true, '应能接管旧路由')
  assert.notEqual(existing.handler, oldHandler, '旧 handler 必须换成稳定 dispatcher')
  assert.equal(typeof existing.handler, 'function')
  assert.equal(hub.installed, true)
})

/* ────────────────────────── 总览 ────────────────────────── */

test('GET /memory/overview：透传 overview 并保持契约字段', async () => {
  const overview = {
    db: { sizeBytes: 37580800, path: 'x/memory.db' },
    semantic: { total: 616, active: 395, archived: 147, superseded: 74, pending: 0, dirty: 0 },
    episodic: { total: 184, active: 5 },
    procedural: { total: 72, active: 65 },
    conflicts: { open: 0, resolved: 76 },
    probes: [{ id: 1, name: 'python 版本', lastStatus: 'ok', lastValue: 'Python 3.14.6' }],
    vcs: { head: 1862, commits: 1860, versions: 3194, integrity: true },
    entities: 160,
  }
  const made = makeBridge(() => ({ overview }))
  const { res, body, calls } = await callRoute('/memory/overview', { bridge: made })

  assert.equal(res.status, 200)
  assert.equal(body.ok, true)
  assert.deepEqual(body.overview, overview)
  assert.deepEqual(calls, [{ op: 'overview', args: {} }])
})

test('GET /memory/overview?userId=ke：浏览接口也能切到该用户桥', async () => {
  const base = makeBridge(() => ({ overview: { conflicts: { open: 7 } } }))
  const routed = makeBridge(() => ({ overview: { conflicts: { open: 0 } } }))
  const seen = []
  const bridgeForUser = (uid) => { seen.push(uid); return routed.bridge }
  const { res, body, calls } = await callRoute('/memory/overview?userId=ke', {
    bridge: base, bridgeForUser,
  })

  assert.equal(res.status, 200)
  assert.deepEqual(seen, ['ke'])
  assert.deepEqual(calls, [])
  assert.deepEqual(routed.calls, [{ op: 'overview', args: {} }])
  assert.equal(body.overview.conflicts.open, 0)

  const bad = await callRoute('/memory/overview?userId=../x', { bridge: base, bridgeForUser })
  assert.equal(bad.res.status, 400)
  assert.match(bad.body.error, /userId/)
  assert.deepEqual(seen, ['ke'])
})


test('GET /memory/overview：桥异常 -> 500 + {ok:false,error}', async () => {
  const made = makeBridge(() => { throw new MemoryBridgeError('python 起不来', { code: 'SPAWN' }) })
  const { res, body } = await callRoute('/memory/overview', { bridge: made })

  assert.equal(res.status, 503)   // SPAWN 是「服务不可用」，不是「后端 bug」
  assert.equal(body.ok, false)
  assert.match(body.error, /python 起不来/)
  assert.equal(body.code, 'SPAWN')
  // 错误必须自带「怎么办 + 能否自动恢复」，前端不用猜
  assert.match(body.hint, /Python 路径/)
  assert.equal(body.retryable, true)
  assert.ok(body.at, '错误响应应带时间戳，便于对照日志')
})

test('GET /memory/users：返回注册用户与当前用户', async () => {
  const payload = {
    current: 'default',
    users: [
      { id: 'default', name: '默认用户', current: true, dbExists: true, builtin: true },
      { id: 'ke', name: '克', current: false, dbExists: true, builtin: false },
    ],
  }
  const made = makeBridge(() => payload)
  const { res, body, calls } = await callRoute('/memory/users', { bridge: made })

  assert.equal(res.status, 200)
  assert.deepEqual(body.users, payload.users)
  assert.equal(body.current, 'default')
  assert.deepEqual(calls, [{ op: 'users.list', args: {} }])
})

test('POST /memory/inject：userId 选择独立桥，非法 id 400 且不触发桥', async () => {
  const base = makeBridge(() => ({ result: { hits: [], injected: [] } }))
  const routed = makeBridge((op) => op === 'recall'
    ? { context: '', hits: [], rawCount: 0, injectedCount: 0 }
    : { result: { hits: [], injected: [] } })
  const seen = []
  const bridgeForUser = (uid) => { seen.push(uid); return routed.bridge }

  const upstream = await callRoute('/memory/inject', {
    method: 'POST',
    body: { query: 'q', pipeline: 'upstream', userId: 'ke' },
    bridge: base,
    bridgeForUser,
  })
  assert.equal(upstream.res.status, 200)
  assert.deepEqual(seen, ['ke'])
  assert.deepEqual(routed.calls.map((c) => c.op), ['inject'])
  assert.deepEqual(base.calls, [])
  assert.equal(upstream.body.userId, 'ke')

  const plugin = await callRoute('/memory/inject', {
    method: 'POST',
    body: { query: 'q', pipeline: 'plugin', userId: 'ke' },
    bridge: base,
    bridgeForUser,
  })
  assert.equal(plugin.res.status, 200)
  assert.deepEqual(routed.calls.map((c) => c.op), ['inject', 'recall'])
  assert.deepEqual(base.calls, [])
  assert.equal(plugin.body.userId, 'ke')

  const bad = await callRoute('/memory/inject', {
    method: 'POST', body: { query: 'q', userId: '../x' }, bridge: base, bridgeForUser,
  })
  assert.equal(bad.res.status, 400)
  assert.match(bad.body.error, /userId/)
  assert.equal(seen.length, 2)
})

test('GET /memory/tokens：默认 7d，透传 totals/categories/series', async () => {
  const payload = {
    generatedAt: '2026-11-29T08:00:00+00:00',
    range: { key: '7d', label: '近 7 天', bucket: 'day', bucketLabel: '按天',
      since: '2026-11-23T00:00:00+00:00', until: '2026-11-29T08:00:00+00:00' },
    totals: { prompt: 100, completion: 20, total: 120, calls: 2, estimated: 0 },
    groups: { memory: { total: 20 }, probe: { total: 100 }, other: { total: 0 } },
    categories: [{ key: 'probe', label: '探针分析', total: 100, percent: 83.3 }],
    series: [{ key: '2026-11-29', label: '11-29', total: 120, probe: 100, memory: 20, other: 0 }],
    recent: [],
  }
  const made = makeBridge(() => payload)
  const { res, body, calls } = await callRoute('/memory/tokens', { bridge: made })
  assert.equal(res.status, 200)
  assert.equal(body.ok, true)
  assert.deepEqual(body.totals, payload.totals)
  assert.deepEqual(body.categories, payload.categories)
  assert.deepEqual(calls, [{ op: 'tokens.summary', args: { range: '7d' } }])
})

test('GET /memory/tokens：range 只认 24h/7d/30d/all，非法值 400 不触达桥', async () => {
  const made = makeBridge(() => ({}))
  for (const range of ['24h', '7d', '30d', 'all']) {
    const r = await callRoute('/memory/tokens?range=' + range, { bridge: made })
    assert.equal(r.res.status, 200, range)
  }
  const seen = made.calls.map((c) => c.args.range)
  assert.deepEqual(seen, ['24h', '7d', '30d', 'all'])
  const bad = await callRoute('/memory/tokens?range=90d', { bridge: made })
  assert.equal(bad.res.status, 400)
  assert.equal(made.calls.length, 4, '非法 range 不应触达桥')
})

test('GET /memory/health：不调用桥，返回插件代次与桥状态', async () => {
  const made = makeBridge()
  const { res, body, calls } = await callRoute('/memory/health', { bridge: made })
  assert.equal(res.status, 200)
  assert.equal(body.ok, true)
  assert.equal(body.bridge, null, '假桥没有 status 时给 null，不能因此报错')
  assert.equal(typeof body.plugin, 'object')
  assert.ok(body.at)
  assert.equal(calls.length, 0, '健康检查不能顺带 spawn / 查询桥')
})

test('桥返回 DISPOSED 时自动 recover 并重试一次，不让用户重启', async () => {
  let recovered = 0
  let n = 0
  const fake = {
    calls: [],
    bridge: {
      request: async (op) => {
        fake.calls.push(op)
        if (n++ === 0) throw new MemoryBridgeError('记忆桥已关闭', { code: 'DISPOSED' })
        return { ok: true, overview: { semantic: { total: 1 } } }
      },
      recover: () => { recovered++; return true },
      status: () => ({ disposed: false }),
    },
  }
  const { res, body } = await callRoute('/memory/overview', { bridge: fake })
  assert.equal(res.status, 200)
  assert.equal(body.ok, true)
  assert.equal(fake.calls.length, 2, '第一次 DISPOSED 后应自动重试一次')
  assert.equal(recovered, 1)
})

/* ────────────────────────── 语义事实 ────────────────────────── */

test('GET /memory/facts：默认参数（limit=50 / offset=0 / sort=id）', async () => {
  const made = makeBridge(() => ({ kind: 'semantic', total: 2, items: [{ id: 1 }], offset: 0, limit: 50, q: '' }))
  const { res, body, calls } = await callRoute('/memory/facts', { bridge: made })

  assert.equal(res.status, 200)
  assert.equal(body.ok, true)
  assert.equal(body.total, 2)
  assert.equal(body.kind, 'semantic')
  assert.equal(calls[0].op, 'facts')
  assert.equal(calls[0].args.limit, 50)
  assert.equal(calls[0].args.offset, 0)
  assert.equal(calls[0].args.sort, 'id')
  assert.equal(calls[0].args.q, '')
})

test('GET /memory/facts：参数校验失败一律 400，且不打扰桥', async () => {
  const made = makeBridge(() => ({}))
  const cases = [
    '/memory/facts?limit=0',
    '/memory/facts?limit=101',
    '/memory/facts?limit=abc',
    '/memory/facts?offset=-1',
    '/memory/facts?status=deleted',
    '/memory/facts?sort=random',
  ]
  for (const path of cases) {
    const { res, body } = await callRoute(path, { bridge: made })
    assert.equal(res.status, 400, path + ' 应当 400，实际 ' + res.status)
    assert.equal(body.ok, false, path)
    assert.match(body.error, /参数|缺少/, path)
  }
  assert.equal(made.calls.length, 0, '参数没通过校验时不该调用桥')
})

test('GET /memory/facts：q/status/entity/trust 透传并驼峰化', async () => {
  const made = makeBridge(() => ({ kind: 'semantic', total: 0, items: [] }))
  const { calls } = await callRoute(
    '/memory/facts?q=' + encodeURIComponent('node 版本') + '&status=active&entity=user&trust=probe_verified&limit=10&offset=20&sort=confidence',
    { bridge: made },
  )

  assert.deepEqual(calls[0].args, {
    q: 'node 版本', status: 'active', entity: 'user', relation: '',
    trust: 'probe_verified', limit: 10, offset: 20, sort: 'confidence',
  })
})

test('GET /memory/fact：id 必填且必须是正整数', async () => {
  const made = makeBridge(() => ({}))
  for (const path of ['/memory/fact', '/memory/fact?id=0', '/memory/fact?id=x']) {
    const { res, body } = await callRoute(path, { bridge: made })
    assert.equal(res.status, 400, path)
    assert.equal(body.ok, false, path)
  }
  assert.equal(made.calls.length, 0)
})

test('GET /memory/fact：返回 fact/versions/deps/conflicts/sources 五块', async () => {
  const payload = {
    fact: { id: 430, entity: 'user', relation: 'prefers', value: '简洁' },
    versions: [{ id: 2973, commitId: 1860, op: 'update', message: 'auto: semantic.update' }],
    deps: [{ depKind: 'env', depRef: 'python' }],
    conflicts: [{ conflictId: 1, status: 'resolved', resolution: 'both' }],
    sources: ['184', '185'],
  }
  const made = makeBridge(() => payload)
  const { res, body, calls } = await callRoute('/memory/fact?id=430', { bridge: made })

  assert.equal(res.status, 200)
  assert.deepEqual(calls[0].args, { id: 430 })
  for (const key of ['fact', 'versions', 'deps', 'conflicts', 'sources']) {
    assert.deepEqual(body[key], payload[key], key)
  }
})

test('GET /memory/fact：桥报 NOT_FOUND -> 404', async () => {
  const made = makeBridge(() => { throw new MemoryBridgeError('事实 #9 不存在', { code: 'NOT_FOUND' }) })
  const { res, body } = await callRoute('/memory/fact?id=9', { bridge: made })

  assert.equal(res.status, 404)
  assert.equal(body.code, 'NOT_FOUND')
})

/* ────────────────────── 情景 / 技能 / 冲突 / VCS ────────────────────── */

test('GET /memory/episodes：status 白名单与字段形状', async () => {
  const items = [{
    id: 184, summary: 's', context: 'c', action: 'a', outcome: 'o',
    importance: 0.5, strength: 0.6, accessCount: 3, createdAt: '2026-11-25',
    status: 'folded', isSummary: false,
  }]
  const made = makeBridge(() => ({ kind: 'episodic', total: 1, items, offset: 0, limit: 30 }))
  const { res, body, calls } = await callRoute(
    '/memory/episodes?status=folded&limit=30&offset=0', { bridge: made },
  )

  assert.equal(res.status, 200)
  assert.equal(body.kind, 'episodic')
  assert.deepEqual(body.items, items)
  assert.equal(calls[0].args.status, 'folded')

  const bad = await callRoute('/memory/episodes?status=deleted', { bridge: made })
  assert.equal(bad.res.status, 400)
})

test('GET /memory/procedures：未给 status 时不传（= 全部）', async () => {
  const made = makeBridge(() => ({ kind: 'procedural', total: 0, items: [] }))
  const { res, calls } = await callRoute('/memory/procedures', { bridge: made })

  assert.equal(res.status, 200)
  assert.equal(calls[0].op, 'procedures')
  assert.equal(calls[0].args.status, undefined)
  assert.equal(calls[0].args.limit, 50)
})

test('GET /memory/conflicts：limit 上限 200（页面一次拿 100）', async () => {
  const made = makeBridge(() => ({ kind: 'conflict', total: 76, items: [] }))
  const { res, calls } = await callRoute('/memory/conflicts?status=all&limit=100',
    { bridge: made })

  assert.equal(res.status, 200)
  assert.equal(calls[0].args.limit, 100)
  assert.equal(calls[0].args.status, 'all')

  const bad = await callRoute('/memory/conflicts?limit=201', { bridge: made })
  assert.equal(bad.res.status, 400)
})

test('GET /memory/vcs：limit 默认 30，返回 commits/totalCommits/head', async () => {
  const made = makeBridge(() => ({
    commits: [{ id: 1, author: 'system', message: 'auto: semantic.update', createdAt: 'x', versions: 2 }],
    totalCommits: 2405, totalVersions: 3739, head: 2405,
  }))
  const { res, body, calls } = await callRoute('/memory/vcs', { bridge: made })

  assert.equal(res.status, 200)
  assert.equal(calls[0].args.limit, 30)
  assert.equal(body.totalCommits, 2405)
  assert.equal(body.head, 2405)
  assert.equal(body.commits[0].versions, 2)

  const bad = await callRoute('/memory/vcs?limit=999', { bridge: made })
  assert.equal(bad.res.status, 400)
})

/* ────────────────────────── 题库（读文件，不过桥） ────────────────────────── */

function makeBatteryDir(files) {
  const dir = mkdtempSync(join(tmpdir(), 'ma-battery-'))
  for (const [name, data] of Object.entries(files)) {
    writeFileSync(join(dir, name), typeof data === 'string' ? data : JSON.stringify(data), 'utf8')
  }
  return dir
}

test('GET /memory/battery：core/negative 返回 items，baseline 单独回 baseline', async () => {
  const dir = makeBatteryDir({
    'battery-core.json': { items: [{ id: 'core-01', query: '本机 node 版本', want_hit: ['24.17'], expect: { hitAny: true } }] },
    'battery-negative.json': [{ id: 'neg-01', query: '今天天气怎么样', expect: { maxInjected: 1 } }],
    'battery-baseline.json': { at: '2026-11-25', metrics: { hitAny: '14/14', avgChars: 741.7 } },
  })
  try {
    const core = await callRoute('/memory/battery?set=core', { batteryDir: dir })
    assert.equal(core.res.status, 200)
    assert.equal(core.body.ok, true)
    assert.equal(core.body.items[0].id, 'core-01')

    const neg = await callRoute('/memory/battery?set=negative', { batteryDir: dir })
    assert.equal(neg.body.items[0].id, 'neg-01')

    const base = await callRoute('/memory/battery?set=baseline', { batteryDir: dir })
    assert.equal(base.body.baseline.metrics.avgChars, 741.7)

    // 题库是静态文件：不该为了它去起 python
    assert.equal(core.calls.length, 0)
    assert.equal(base.calls.length, 0)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('GET /memory/battery：非法 set 400；文件缺失不是错误；坏 JSON 500', async () => {
  const dir = makeBatteryDir({ 'battery-core.json': '{ this is not json' })
  try {
    const bad = await callRoute('/memory/battery?set=nope', { batteryDir: dir })
    assert.equal(bad.res.status, 400)

    const missing = await callRoute('/memory/battery?set=negative', { batteryDir: dir })
    assert.equal(missing.res.status, 200)
    assert.deepEqual(missing.body.items, [])
    assert.match(missing.body.note, /尚未生成/)

    const broken = await callRoute('/memory/battery?set=core', { batteryDir: dir })
    assert.equal(broken.res.status, 500)
    assert.equal(broken.body.ok, false)
    assert.match(broken.body.error, /JSON/)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

/* ────────────────────────── 测试台 inject ────────────────────────── */

test('POST /memory/inject：query 必填，topK/maxChars 有范围', async () => {
  const made = makeBridge(() => ({ result: {} }))
  const cases = [
    {},
    { query: '' },
    { query: '   ' },
    { query: 'x', topK: 0 },
    { query: 'x', topK: 51 },
    { query: 'x', topK: 'many' },
    { query: 'x', maxChars: 10 },
    { query: 'x', maxChars: 999999 },
  ]
  for (const body of cases) {
    const { res, body: out } = await callRoute('/memory/inject', {
      method: 'POST', body, bridge: made,
    })
    assert.equal(res.status, 400, JSON.stringify(body))
    assert.equal(out.ok, false, JSON.stringify(body))
  }
  assert.equal(made.calls.length, 0)
})

test('POST /memory/inject：透传 query/topK/maxChars，返回 result 五件套', async () => {
  const result = {
    query: '本机 node 版本',
    elapsedMs: 912,
    retrieveMs: 540,
    contextChars: 712,
    injected: ['- node 24.17.0'],
    context: '- node 24.17.0',
    advisory: '- [约束] 别装两个模型',
    hits: [{ kind: 'semantic', id: 570, score: 1, entity: '本机探针', relation: '状态', value: 'v24.17.0' }],
    candidates: [{ kind: 'semantic', id: 570, score: 0.85, vec: true, fts: true }],
    statusHits: [{ id: 570, text: 'ok' }],
    skills: [],
  }
  const made = makeBridge(() => ({ result }))
  const { res, body, calls } = await callRoute('/memory/inject', {
    method: 'POST',
    body: { query: ' 本机 node 版本 ', topK: 5, maxChars: 800 },
    bridge: made,
  })

  assert.equal(res.status, 200)
  assert.deepEqual(calls[0].args, { query: '本机 node 版本', topK: 5, maxChars: 800 })
  assert.equal(body.ok, true)
  assert.deepEqual(body.result.hits, result.hits)
  assert.equal(body.result.elapsedMs, 912)
})

test('POST /memory/inject：maxChars 留空传 null（走上游默认预算）', async () => {
  const made = makeBridge(() => ({ result: { hits: [] } }))
  const { calls } = await callRoute('/memory/inject', {
    method: 'POST', body: { query: 'x' }, bridge: made,
  })
  assert.equal(calls[0].args.maxChars, null)
  assert.equal(calls[0].args.topK, 5)
})

/* ─────────────────── pipeline：生产召回路径（plugin） ─────────────────── */

const GATE_LINES = [
  '- (semantic:0.72) [本机开发环境] node.js 版本 v24.17.0 (证据×3 / 验证于0天前)',
  '- (episodic:0.41) 昨天把 node 从 22 升到 24，npm 也一起升级了',
]

function makeRecallBridge({ context = GATE_LINES.join('\n'), hits, payload } = {}) {
  return makeBridge((op) => {
    if (op !== 'recall') throw new Error(`Unexpected operation: ${op}`)
    return payload || {
      context,
      injectedCount: hits ? hits.length : 2,
      rawCount: 7,
        afterGateCount: 3,
        diagnostics: { skip_reasons: { budget: 1 } },
        embedding: { mode: 'hash', reason: 'authentication', status: 401 },
      hits: hits || [
        {
          kind: 'semantic', score: 0.72, text: '[本机开发环境] node.js 版本 v24.17.0',
          vec: 0.72, fts: false, associated: false, injected: true, truncated: false,
        },
        {
          kind: 'episodic', score: 0.41, text: '昨天把 node 从 22 升到 24，npm 也一起升级了', vec: 0.41, fts: true, associated: null,
        },
      ],
    }
  })
}

const PLUGIN_READ = () => ({
  enabled: true,
  projectPath: 'E:/tmp/no-such-project',
  profile: 'work',
  userId: 'bridge-dev',
  autoRecallMinVec: 0.55,
  autoRecallMinSkillCoverage: 0.3,
  autoRecallInjectMax: 5,
  autoRecallTopK: 25,
})

test('POST /memory/inject pipeline=plugin：走常驻桥的生产召回', async () => {
  const plugin = makeRecallBridge()
  const { res, body, calls } = await callRoute('/memory/inject', {
    method: 'POST',
    body: { query: ' 本机 node 版本 ', topK: 7, pipeline: 'plugin' },
    bridge: plugin,
    read: PLUGIN_READ,
  })

  assert.equal(res.status, 200)
  assert.equal(body.ok, true)
  assert.equal(calls.length, 1)
  assert.equal(calls[0].op, 'recall')

  // 参数透传：生产口径的预算/门槛/topK 全部来自配置（Desktop autoRecallTopK=25），
  // 测试页的 topK 输入框只影响 upstream 通道 —— 复现生产不能改用请求里的 7。
  const passed = plugin.calls[0].args
  assert.deepEqual(passed, {
    query: '本机 node 版本', topK: 25, maxChars: 2400, minVec: 0.55, minSkillCoverage: 0.3, gate: true,
  })

  const r = body.result
  assert.equal(r.pipeline, 'plugin')
  assert.equal(r.topK, 25)
  assert.equal(r.query, '本机 node 版本')
  assert.match(r.context, /【记忆库召回】/)          // 与自动召回同一段说明头
  assert.match(r.context, /node\.js 版本 v24\.17\.0/)
  assert.ok(r.context.includes('npm 也一起升级了'))
  assert.equal(r.contextChars, r.context.length)     // 与基线 avgChars 同口径
  assert.deepEqual(r.injected, [
    '[本机开发环境] node.js 版本 v24.17.0',
    '昨天把 node 从 22 升到 24，npm 也一起升级了',
  ])
  assert.deepEqual(r.candidates, [])
  assert.deepEqual(r.statusHits, [])
  assert.deepEqual(r.skills, [])
  assert.equal(r.advisory, '')                       // 生产路径里 advisory 会被 condenseRecall 丢掉
  assert.equal(r.rawCount, 7)
  assert.equal(r.gateCount, 2)
  assert.equal(r.afterGateCount, 3)
  assert.equal(r.budgetSkipped, 1)
  assert.deepEqual(r.embedding, { mode: 'hash', reason: 'authentication', status: 401 })

  // 命中形状：semantic 拆出 entity/relation/value，其它类型只留 text
  assert.equal(r.hits.length, 2)
  assert.equal(r.hits[0].kind, 'semantic')
  assert.equal(r.hits[0].entity, '本机开发环境')
  assert.equal(r.hits[0].relation, 'node.js')
  assert.equal(r.hits[0].value, '版本 v24.17.0')
  assert.equal(r.hits[0].vec, 0.72)
  assert.equal(r.hits[0].injected, true)
  assert.equal(r.hits[0].truncated, false)
  assert.equal(r.hits[1].injected, null)
  assert.equal(r.hits[1].kind, 'episodic')
  assert.equal(r.hits[1].text, '昨天把 node 从 22 升到 24，npm 也一起升级了')
  assert.equal(r.hits[1].value, '昨天把 node 从 22 升到 24，npm 也一起升级了')
})

test('POST /memory/inject pipeline=plugin：maxChars 覆盖上游预算，injectMax 来自配置', async () => {
  const plugin = makeRecallBridge({
    context: [
      '- (semantic:0.9) [甲] 事实一',
      '- (semantic:0.8) [乙] 事实二',
      '- (semantic:0.7) [丙] 事实三',
    ].join('\n'),
  })
  const { res, body } = await callRoute('/memory/inject', {
    method: 'POST',
    body: { query: 'q', topK: 3, maxChars: 900, pipeline: 'plugin' },
    bridge: plugin,
    read: () => ({ ...PLUGIN_READ(), autoRecallInjectMax: 2 }),
  })

  assert.equal(res.status, 200)
  const passed = plugin.calls[0].args
  assert.equal(passed.maxChars, 900)
  assert.equal(passed.topK, 25)
  assert.equal(body.result.maxChars, 900)
  assert.equal(body.result.injected.length, 2)        // condenseRecall 按 injectMax 封顶
})

test('POST /memory/inject pipeline=plugin：配置没给 autoRecallTopK 时退回请求 topK', async () => {
  const plugin = makeRecallBridge()
  const { body } = await callRoute('/memory/inject', {
    method: 'POST',
    body: { query: 'q', topK: 7, pipeline: 'plugin' },
    bridge: plugin,
    read: () => ({ enabled: true }),     // 老配置/缺省：没有 autoRecallTopK
  })
  const passed = plugin.calls[0].args
  assert.equal(passed.topK, 7)
  assert.equal(passed.minVec, undefined)         // 门槛也不注入，完全沿用上游判定
  assert.equal(passed.maxChars, 2400)
  assert.equal(body.result.topK, 7)
})

test('POST /memory/inject pipeline=plugin：非法取值 400，run 与桥都不触发', async () => {
  const made = makeBridge(() => ({ result: {} }))
  for (const pipeline of ['bogus', 123, 'UPSTREAM-PLUGIN']) {
    const { res, body } = await callRoute('/memory/inject', {
      method: 'POST', body: { query: 'q', pipeline }, bridge: made, read: PLUGIN_READ,
    })
    assert.equal(res.status, 400, String(pipeline))
    assert.equal(body.ok, false)
    assert.match(body.error, /pipeline/)
  }
  assert.deepEqual(made.calls, [])
})

test('POST /memory/inject pipeline=plugin：桥未就绪 503、后端失败 500', async () => {
  const missing = await callRoute('/memory/inject', {
    method: 'POST', body: { query: 'q', pipeline: 'plugin' }, bridge: { bridge: null }, read: PLUGIN_READ,
  })
  assert.equal(missing.res.status, 503)
  assert.equal(missing.body.code, 'NO_BRIDGE')

  const boom = await callRoute('/memory/inject', {
    method: 'POST',
    body: { query: 'q', pipeline: 'plugin' },
    bridge: makeBridge(() => { throw new MemoryBridgeError('recall failed', { code: 'INTERNAL' }) }),
    read: PLUGIN_READ,
  })
  assert.equal(boom.res.status, 500)
  assert.equal(boom.body.ok, false)
  assert.match(boom.body.error, /recall failed/)
})

test('POST /memory/inject pipeline=upstream（默认）：使用诊断注入操作', async () => {
  for (const body of [{ query: 'q' }, { query: 'q', pipeline: 'upstream' }]) {
    const made = makeBridge(() => ({ result: { query: 'q', hits: [] } }))
    const { res, calls } = await callRoute('/memory/inject', {
      method: 'POST', body, bridge: made, run: async () => { throw new Error('CLI was called') }, read: PLUGIN_READ,
    })
    assert.equal(res.status, 200)
    assert.deepEqual(calls.map((c) => c.op), ['inject'])
  }
})

/* ────────────────────── 探针 / 归档 / 冲突裁决 ────────────────────── */

test('POST /memory/probes/run：透传 elapsedMs/probes', async () => {
  const payload = {
    elapsedMs: 2100,
    probeCount: 5,
    probes: [{ id: 1, name: 'python 版本', lastStatus: 'ok', lastValue: 'Python 3.14.6' }],
  }
  const made = makeBridge(() => payload)
  const { res, body, calls } = await callRoute('/memory/probes/run', {
    method: 'POST', bridge: made,
  })

  assert.equal(res.status, 200)
  assert.deepEqual(calls[0].op, 'probes.run')
  assert.equal(body.elapsedMs, 2100)
  assert.equal(body.probes[0].lastStatus, 'ok')
})

test('POST /memory/probes/autogen：默认 dry-run，显式 apply 才写库', async () => {
  const payload = {
    analyzed: { facts: 405, eligible: 150 },
    candidates: [{ name: '自动·git 版本', kind: 'cmd_version', target: 'git', expect: '2.54.0' }],
    covered: [],
    stats: { candidates: 1, covered: 0 },
  }
  const made = makeBridge(() => payload)

  const dry = await callRoute('/memory/probes/autogen', { method: 'POST', body: {}, bridge: made })
  assert.equal(dry.res.status, 200)
  assert.deepEqual(made.calls[0], { op: 'probes.autogen', args: { apply: false, limit: 40 } })
  assert.equal(dry.body.candidates.length, 1)

  const applied = await callRoute('/memory/probes/autogen', {
    method: 'POST', body: { apply: true, limit: 12 }, bridge: made,
  })
  assert.equal(applied.res.status, 200)
  assert.deepEqual(made.calls[1], { op: 'probes.autogen', args: { apply: true, limit: 12 } })
})

test('POST /memory/probes/autogen：apply 非布尔与 limit 越界 -> 400，且不触达桥', async () => {
  const made = makeBridge(() => ({}))
  const badApply = await callRoute('/memory/probes/autogen', {
    method: 'POST', body: { apply: 'yes' }, bridge: made,
  })
  assert.equal(badApply.res.status, 400)
  const badLimit = await callRoute('/memory/probes/autogen', {
    method: 'POST', body: { limit: 0 }, bridge: made,
  })
  assert.equal(badLimit.res.status, 400)
  assert.equal(made.calls.length, 0)
})

test('POST /memory/probes/analyze：分片参数校验与透传', async () => {
  const payload = {
    analyzed: { facts: 1200, eligible: 300, shards: 3, shardSize: 500 },
    candidates: [{ name: '自动·LLM·python 版本', rule: 'llm' }],
    applied: [], stats: { candidates: 1, applied: 0 },
    analysis: { runId: 9, startedAt: '2026-11-29T06:00:00+00:00',
      finishedAt: '2026-11-29T06:00:01+00:00', status: 'ok', llmStatus: 'ok' },
  }
  const made = makeBridge(() => payload)
  const ok = await callRoute('/memory/probes/analyze', {
    method: 'POST',
    body: { apply: true, limit: 100, shardMax: 500, useLlm: true, reconcile: true },
    bridge: made,
  })
  assert.equal(ok.res.status, 200)
  assert.deepEqual(made.calls[0], {
    op: 'probes.analyze',
    args: { apply: true, limit: 100, shardMax: 500, useLlm: true, reconcile: true },
  })
  assert.equal(ok.body.analysis.runId, 9)

  const badApply = await callRoute('/memory/probes/analyze', {
    method: 'POST', body: { apply: 'yes' }, bridge: made,
  })
  assert.equal(badApply.res.status, 400)
  const badShard = await callRoute('/memory/probes/analyze', {
    method: 'POST', body: { shardMax: 2 }, bridge: made,
  })
  assert.equal(badShard.res.status, 400)
  const badLimit = await callRoute('/memory/probes/analyze', {
    method: 'POST', body: { limit: 501 }, bridge: made,
  })
  assert.equal(badLimit.res.status, 400)
  assert.equal(made.calls.length, 1, '非法参数不应触达桥')
})

test('POST /memory/probes/reconcile：只透传 staleDays', async () => {
  const made = makeBridge(() => ({ mergedGroups: 1, archivedCount: 2 }))
  const ok = await callRoute('/memory/probes/reconcile', {
    method: 'POST', body: { staleDays: 30 }, bridge: made,
  })
  assert.equal(ok.res.status, 200)
  assert.deepEqual(made.calls[0], { op: 'probes.reconcile', args: { staleDays: 30 } })
  assert.equal(ok.body.archivedCount, 2)
})

test('POST /memory/fact/archive：id 必填；restore 只收布尔；默认归档', async () => {
  const made = makeBridge(() => ({ action: 'archive', status: 'archived' }))

  const missing = await callRoute('/memory/fact/archive', { method: 'POST', body: {}, bridge: made })
  assert.equal(missing.res.status, 400)

  const badRestore = await callRoute('/memory/fact/archive', {
    method: 'POST', body: { id: 1, restore: 'yes' }, bridge: made,
  })
  assert.equal(badRestore.res.status, 400)
  assert.equal(made.calls.length, 0)

  const ok = await callRoute('/memory/fact/archive', {
    method: 'POST', body: { id: 123 }, bridge: made,
  })
  assert.equal(ok.res.status, 200)
  assert.deepEqual(made.calls[0].args, { id: 123, restore: false })

  await callRoute('/memory/fact/archive', {
    method: 'POST', body: { id: 123, restore: true }, bridge: made,
  })
  assert.deepEqual(made.calls[1].args, { id: 123, restore: true })
})

test('POST /memory/fact/archive：桥报 BAD_STATE -> 409', async () => {
  const made = makeBridge(() => {
    throw new MemoryBridgeError('只有已归档的事实可以恢复（当前 active）', { code: 'BAD_STATE' })
  })
  const { res, body } = await callRoute('/memory/fact/archive', {
    method: 'POST', body: { id: 5, restore: true }, bridge: made,
  })
  assert.equal(res.status, 409)
  assert.equal(body.code, 'BAD_STATE')
})

test('POST /memory/conflict/resolve：resolution 三选一', async () => {
  const made = makeBridge((op, args) => ({
    conflictId: args.id, resolution: args.resolution, status: 'resolved',
  }))

  for (const resolution of ['accept-new', 'keep-old', 'both']) {
    const r = await callRoute('/memory/conflict/resolve', {
      method: 'POST', body: { id: 12, resolution }, bridge: made,
    })
    assert.equal(r.res.status, 200, resolution)
    assert.equal(r.body.resolution, resolution)
  }

  const bad = await callRoute('/memory/conflict/resolve', {
    method: 'POST', body: { id: 12, resolution: 'maybe' }, bridge: made,
  })
  assert.equal(bad.res.status, 400)

  const none = await callRoute('/memory/conflict/resolve', {
    method: 'POST', body: { id: 12 }, bridge: made,
  })
  assert.equal(none.res.status, 400)

  const noId = await callRoute('/memory/conflict/resolve', {
    method: 'POST', body: { resolution: 'both' }, bridge: made,
  })
  assert.equal(noId.res.status, 400)
})

test('POST /memory/conflict/resolve-all：一次请求批量裁决', async () => {
  const made = makeBridge(() => ({ total: 2, resolved: 1, pending: 1, errors: 0, items: [] }))
  const { res, body, calls } = await callRoute('/memory/conflict/resolve-all', {
    method: 'POST', bridge: made,
  })
  assert.equal(res.status, 200)
  assert.equal(body.resolved, 1)
  assert.equal(body.pending, 1)
  assert.equal(calls[0].op, 'conflict.resolve-all')
  assert.deepEqual(calls[0].args, {})
})

/* ────────────────────────── 路由/鉴权边界 ────────────────────────── */

test('未知 /memory 端点与错误方法一律 404', async () => {
  const made = makeBridge(() => ({}))
  const unknown = await callRoute('/memory/nope', { bridge: made })
  assert.equal(unknown.res.status, 404)
  assert.equal(unknown.body.ok, false)

  const wrongMethod = await callRoute('/memory/overview', { method: 'POST', bridge: made })
  assert.equal(wrongMethod.res.status, 404)

  const postOnGetOnly = await callRoute('/memory/facts', { method: 'POST', body: {}, bridge: made })
  assert.equal(postOnGetOnly.res.status, 404)
})

test('鉴权沿用 requestRejection：401 时不触达桥', async () => {
  const made = makeBridge(() => ({}))
  const { res, calls } = await callRoute('/memory/overview', {
    bridge: made,
    connection: { requestRejection: () => 401 },
  })
  assert.equal(res.status, 401)
  assert.equal(calls.length, 0)
  const unavailable = await callRoute('/memory/overview', {
    bridge: made,
    connection: null,
  })
  assert.equal(unavailable.res.status, 503)
  assert.equal(unavailable.res.json().code, 'AUTH_UNAVAILABLE')
  assert.equal(unavailable.calls.length, 0)
})

test('桥未注入 -> 503，而不是 500（插件加载中与真 bug 要能区分）', async () => {
  const res = makeRes()
  const deps = makeDeps().deps
  deps.memoryBridge = null
  await handleHttp(makeReq({ path: '/memory/overview' }), res, deps)

  assert.equal(res.status, 503)
  assert.equal(res.json().code, 'NO_BRIDGE')
})

test('超时映射 504，未知错误映射 500', async () => {
  const timeoutBridge = makeBridge(() => {
    throw new MemoryBridgeError('记忆桥请求超时（30s）：inject', { code: 'TIMEOUT' })
  })
  const timedOut = await callRoute('/memory/inject', {
    method: 'POST', body: { query: 'x' }, bridge: timeoutBridge,
  })
  assert.equal(timedOut.res.status, 504)

  const brokenBridge = makeBridge(() => { throw new Error('boom') })
  const broken = await callRoute('/memory/overview', { bridge: brokenBridge })
  assert.equal(broken.res.status, 500)
  assert.equal(broken.body.code, 'UNKNOWN')
})

/* ────────────────────────── 桥 Node 半侧纯函数 ────────────────────────── */

test('op 超时表：浏览 8s / inject 30s / probes 60s，新增 op 必须有默认值', () => {
  assert.equal(OP_TIMEOUTS.overview, 8000)
  assert.equal(OP_TIMEOUTS.facts, 8000)
  assert.equal(OP_TIMEOUTS.battery, 8000)
  assert.equal(OP_TIMEOUTS.inject, 30000)
  assert.equal(OP_TIMEOUTS['probes.run'], 60000)
  assert.equal(OP_TIMEOUTS['probes.autogen'], 20000)
  assert.equal(OP_TIMEOUTS['tokens.summary'], 8000)
  assert.equal(OP_TIMEOUTS['conflict.resolve-all'], 300000)
  assert.ok(BRIDGE_OPS.has('conflict.resolve-all'), '批量裁决必须在桥白名单')
  assert.ok(BRIDGE_OPS.has('users.list'), '召回预览选择用户必须在桥白名单')
  for (const op of BRIDGE_OPS) {
    assert.ok(timeoutFor(op) > 0, op + ' 缺少超时')
  }
  assert.equal(timeoutFor('not-an-op'), 15000, '未知 op 也要有兜底超时')
})

test('桥脚本存在，且启动参数只带白名单里的 profile/user', () => {
  assert.ok(existsSync(MEMORY_BRIDGE_SCRIPT), '桥脚本不存在：' + MEMORY_BRIDGE_SCRIPT)

  const plain = buildBridgeArgs({ pythonPath: 'python' })
  assert.equal(plain.command, 'python')
  assert.deepEqual(plain.argv, ['-u', MEMORY_BRIDGE_SCRIPT])

  const named = buildBridgeArgs({ pythonPath: 'python', profile: 'desktop', userId: 'yuyu' })
  assert.deepEqual(named.argv, ['-u', MEMORY_BRIDGE_SCRIPT, '--profile', 'desktop', '--user', 'yuyu'])
})

test('python 解析：空配置用 PATH 上的 python，坏路径也回落', () => {
  assert.equal(resolvePython(''), 'python')
  assert.equal(resolvePython('   '), 'python')
  assert.equal(resolvePython('python'), 'python')
  assert.equal(resolvePython('C:/definitely/not/here/python.exe'), 'python')
  assert.equal(resolvePython('C:\\definitely\\not\\here\\python.exe'), 'python')
})

test('模型通道 env：与 runner 的 modelEnv 同口径（留空不注入）', () => {
  const env = buildModelEnv({
    chatBaseUrl: 'https://api.example.com/v1', chatModel: 'chat-m', chatApiKey: 'k1',
    maintenanceBaseUrl: ' ', maintenanceModel: 'maint-m', maintenanceApiKey: '',
    embedBaseUrl: 'https://embed.example.com/v1', embedModel: 'bge-m3', embedApiKey: 'k3',
    decisionBaseUrl: 'https://dec.example.com/v1', decisionModel: 'dec-m', decisionApiKey: 'k4',
    profile: 'desktop', userId: 'yuyu',
  })
  assert.equal(env.MEMAGENT_CLOUD_URL, 'https://api.example.com/v1')
  assert.equal(env.MEMAGENT_CLOUD_MODEL, 'chat-m')
  assert.equal(env.MEMAGENT_CLOUD_API_KEY, 'k1')
  assert.equal(env.MEMAGENT_MAINT_URL, undefined, '空白字符串不注入，交给项目 .env')
  assert.equal(env.MEMAGENT_MAINT_MODEL, 'maint-m')
  assert.equal(env.MEMAGENT_MAINT_API_KEY, undefined)
  assert.equal(env.MEMAGENT_CLOUD_EMBED_MODEL, 'bge-m3')
  assert.equal(env.MEMAGENT_DECISION_MODEL, 'dec-m')
  assert.equal(env.MEMAGENT_OPENCODE_SESSION, 'dsh-supermemory-plugin:desktop:yuyu')
})

test('子进程 env：UTF-8 三件套 + 继承宿主 + 模型覆盖', () => {
  process.env.MA_BRIDGE_TEST_INHERIT = '1'
  try {
    const env = buildBridgeEnv({ chatModel: 'chat-m' })
    assert.equal(env.PYTHONIOENCODING, 'utf-8')
    assert.equal(env.PYTHONUTF8, '1')
    assert.equal(env.PYTHONUNBUFFERED, '1')
    assert.equal(env.MA_BRIDGE_TEST_INHERIT, '1')
    assert.equal(env.MEMAGENT_CLOUD_MODEL, 'chat-m')
  } finally {
    delete process.env.MA_BRIDGE_TEST_INHERIT
  }
})

test('createMemoryBridge：未知 op / 关闭后调用都立即 reject，不 spawn python', async () => {
  const bridge = createMemoryBridge(() => ({ projectPath: 'E:/tmp/no-such-project' }))
  await assert.rejects(
    () => bridge.request('drop.table', {}),
    (err) => err instanceof MemoryBridgeError && err.code === 'BAD_OP',
  )
  assert.deepEqual(bridge.status(), {
    running: false, pid: null, active: null, queued: 0, startsLastMinute: 0, disposed: false,
    lastError: null, stderrTail: '',
  })

  bridge.dispose()
  await assert.rejects(
    () => bridge.request('overview', {}),
    (err) => err instanceof MemoryBridgeError && err.code === 'DISPOSED',
  )
  assert.equal(bridge.status().disposed, true)

  // 自动救命：DISPOSED 后允许恢复（旧路由回调 / 热重载窗口用），恢复是幂等的
  assert.equal(bridge.recover(), true)
  assert.equal(bridge.status().disposed, false)
  assert.equal(bridge.recover(), false)
})
