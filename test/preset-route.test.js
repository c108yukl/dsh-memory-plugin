// /preset 与 /models/test 的路由级回归测试。
//
// 这两条路由一个会写配置、一个会替用户做凭证回落，都是「点一下按钮」背后真正干活的路径；
// 只测 providers.js 的纯函数不够——字段名写错、key 取错来源、头漏加，纯函数测试全都看不见。
// 这里直接调 handleHttp（已导出），用假 req/res/settings/fetch 把请求走完整条路由。
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { handleHttp, name } from '../index.js'

const GO_BASE = 'https://opencode.ai/inference/go/openai/v1'

function makeReq(body, path) {
  const req = new EventEmitter()
  req.method = 'POST'
  req.url = `/api/memory-agent${path}`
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
    json() { return JSON.parse(this.body || '{}') },
  }
}

function makeDeps({ config = {}, rows, updates } = {}) {
  const dir = mkdtempSync(join(tmpdir(), 'ma-preset-'))
  const allRows = rows ?? [{ ns: name, revision: 7 }]
  const calls = updates ?? []
  return {
    dir,
    updates: calls,
    deps: {
      ctx: { get: (key, fallback) => key === 'connection'
        ? { requestRejection: () => 0 }
        : (key === 'tools' ? { schemas: () => [] } : fallback) },
      read: () => ({
        enabled: true,
        profile: 'desktop',
        userId: 'yuyu',
        projectPath: dir,
        ...config,
      }),
      run: async () => ({ stdout: '' }),
      getSettings: () => ({
        describe: () => allRows,
        update: (...args) => { calls.push(args) },
      }),
      caches: { probe: { clear() {} }, stats: { get: (k, fn) => fn(), clear() {} } },
      recall: () => ({ query: '', at: null, text: '' }),
    },
  }
}

test('/config：白名单外的字段会被丢掉（writeConfigPatch 重构后的回归）', async () => {
  const made = makeDeps({ config: {
    chatApiKey: 'sk-chat-secret', embedApiKey: 'sk-embed-secret', decisionApiKey: 'decision-secret',
  } })
  const res = makeRes()
  await handleHttp(makeReq({ patch: { chatBaseUrl: GO_BASE, evil: 'x' } }, '/config'), res, made.deps)
  const readRes = makeRes()
  const readReq = makeReq(undefined, '/config')
  readReq.method = 'GET'
  await handleHttp(readReq, readRes, made.deps)
  rmSync(made.dir, { recursive: true, force: true })

  assert.equal(res.status, 200)
  assert.equal(made.updates.length, 1)
  assert.deepEqual(made.updates[0][1], { chatBaseUrl: GO_BASE })
  const safe = readRes.json().config
  assert.equal(safe.chatApiKey, undefined)
  assert.equal(safe.hasChatKey, true)
  assert.equal(safe.hasEmbedKey, true)
  assert.doesNotMatch(readRes.body, /sk-chat-secret|sk-embed-secret|decision-secret/)
})

test('/config：空 API Key 不会擦除已配置的 key', async () => {
  const made = makeDeps({ config: { chatApiKey: 'sk-existing' } })
  const res = makeRes()
  await handleHttp(makeReq({ patch: { chatBaseUrl: GO_BASE, chatApiKey: '' } }, '/config'), res, made.deps)
  rmSync(made.dir, { recursive: true, force: true })

  assert.equal(res.status, 200)
  assert.equal(made.updates.length, 1)
  assert.deepEqual(made.updates[0][1], { chatBaseUrl: GO_BASE })
  assert.equal(made.deps.read().chatApiKey, 'sk-existing')
})

test('/preset：把主对话与维护切到 Go，并清掉旧 key', async () => {
  const old = process.env.OPENCODE_GO_API_KEY
  process.env.OPENCODE_GO_API_KEY = 'oc_sk_from_env'
  try {
    const made = makeDeps()
    const res = makeRes()
    await handleHttp(makeReq({ id: 'opencode-go' }, '/preset'), res, made.deps)
    rmSync(made.dir, { recursive: true, force: true })

    assert.equal(res.status, 200)
    const body = res.json()
    assert.equal(body.ok, true)
    assert.equal(body.keyFound, true)

    assert.equal(made.updates.length, 1)
    const [ns, patch, revision] = made.updates[0]
    assert.equal(ns, name)
    assert.equal(revision, 7)
    assert.deepEqual(patch, {
      chatBaseUrl: GO_BASE,
      chatModel: 'deepseek-v4.1-flash',
      chatApiKey: '',
      maintenanceBaseUrl: GO_BASE,
      maintenanceModel: 'deepseek-v4.1-flash',
      maintenanceApiKey: '',
    })
    // 嵌入/决策通道绝不跟着动：Go 既没有 embeddings 也没有 SystemOne
    assert.equal('embedBaseUrl' in patch, false)
    assert.equal('decisionBaseUrl' in patch, false)
    assert.match(body.note, /OpenCode Go/)
  } finally {
    if (old === undefined) delete process.env.OPENCODE_GO_API_KEY
    else process.env.OPENCODE_GO_API_KEY = old
  }
})

test('/preset：未知 id 返回 400 且不写配置', async () => {
  const made = makeDeps()
  const res = makeRes()
  await handleHttp(makeReq({ id: 'nope' }, '/preset'), res, made.deps)
  rmSync(made.dir, { recursive: true, force: true })

  assert.equal(res.status, 400)
  assert.equal(res.json().ok, false)
  assert.equal(made.updates.length, 0)
})

test('/models/test：Go 地址补 UA + 会话头，key 从 DSH 凭证回落', async () => {
  const old = process.env.OPENCODE_GO_API_KEY
  const oldFetch = globalThis.fetch
  process.env.OPENCODE_GO_API_KEY = 'oc_sk_from_env'
  const seen = {}
  globalThis.fetch = async (url, init) => {
    seen.url = url
    seen.headers = init.headers
    return {
      ok: true,
      status: 200,
      text: async () => JSON.stringify({
        choices: [{ message: { content: 'pong' } }],
        usage: { opencode: { billing_source: 'go', list_cost: 0.00003366 } },
      }),
    }
  }
  try {
    const { dir, deps } = makeDeps()
    const res = makeRes()
    await handleHttp(makeReq({
      channel: 'chat',
      baseUrl: GO_BASE,
      model: 'deepseek-v4.1-flash',
      apiKey: '',
    }, '/models/test'), res, deps)
    rmSync(dir, { recursive: true, force: true })

    assert.equal(res.status, 200)
    assert.equal(seen.url, `${GO_BASE}/chat/completions`)
    assert.equal(seen.headers.authorization, 'Bearer oc_sk_from_env')
    assert.equal(seen.headers['x-opencode-session'], 'dsh-supermemory-plugin:desktop:yuyu')
    assert.match(seen.headers['user-agent'], /dsh-supermemory-plugin/)

    const body = res.json()
    assert.equal(body.ok, true)
    assert.match(body.detail, /Go 订阅（计价 \$0\.000034）/)
  } finally {
    globalThis.fetch = oldFetch
    if (old === undefined) delete process.env.OPENCODE_GO_API_KEY
    else process.env.OPENCODE_GO_API_KEY = old
  }
})

test('/models/test：非 Go 网关一个 OpenCode 头都不加', async () => {
  const oldFetch = globalThis.fetch
  const seen = {}
  globalThis.fetch = async (url, init) => {
    seen.headers = init.headers
    return { ok: true, status: 200, text: async () => JSON.stringify({ ok: true }) }
  }
  try {
    const { dir, deps } = makeDeps()
    const res = makeRes()
    await handleHttp(makeReq({
      channel: 'chat',
      baseUrl: 'https://api.deepseek.com/v1',
      model: 'deepseek-chat',
      apiKey: 'sk-other',
    }, '/models/test'), res, deps)
    rmSync(dir, { recursive: true, force: true })

    assert.equal(res.json().ok, true)
    assert.equal(seen.headers.authorization, 'Bearer sk-other')
    assert.equal('x-opencode-session' in seen.headers, false)
    assert.equal('user-agent' in seen.headers, false)
  } finally {
    globalThis.fetch = oldFetch
  }
})

test('/models/test：没有任何 baseUrl 时给 400 而不是空打请求', async () => {
  const { dir, deps } = makeDeps()
  const res = makeRes()
  await handleHttp(makeReq({ channel: 'chat' }, '/models/test'), res, deps)
  rmSync(dir, { recursive: true, force: true })

  assert.equal(res.status, 400)
  assert.match(res.json().error, /接口地址/)
})

test('/models/test：嵌入使用本地密钥，保留供应商错误并校验向量响应', async (t) => {
  const { dir, deps } = makeDeps({ config: {
    embedBaseUrl: 'https://api.siliconflow.cn/v1', embedModel: 'BAAI/bge-m3',
  } })
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  writeFileSync(join(dir, '.env'), 'MEMAGENT_CLOUD_EMBED_API_KEY=local-test-key\n')
  const config = makeRes()
  const req = makeReq(undefined, '/config')
  req.method = 'GET'
  await handleHttp(req, config, deps)
  assert.equal(config.json().runtime.hasEmbedEnvKey, true)
  assert.equal(config.json().models.embed.keySource, 'file')
  assert.doesNotMatch(config.body, /local-test-key/)

  const probes = [
    { status: 401, payload: { message: 'Token is invalid' }, expected: { ok: false, code: 'authentication', detail: 'Token is invalid' } },
    { status: 200, payload: { data: [] }, expected: { ok: false, code: 'invalid_response', detail: '嵌入接口没有返回有效向量' } },
    { status: 200, payload: { data: [{ embedding: [0.2, 0.4] }] }, expected: { ok: true, detail: '维度 2' } },
  ]
  for (const { status, payload, expected } of probes) {
    t.mock.method(globalThis, 'fetch', async (url, init) => {
      assert.equal(url, 'https://api.siliconflow.cn/v1/embeddings')
      assert.equal(init.headers.authorization, 'Bearer local-test-key')
      return { ok: status === 200, status, text: async () => JSON.stringify(payload) }
    })
    const probe = makeRes()
    await handleHttp(makeReq({ channel: 'embed' }, '/models/test'), probe, deps)
    assert.equal(probe.status, 200)
    const { latencyMs, ...result } = probe.json()
    assert.equal(typeof latencyMs, 'number')
    assert.deepEqual(result, { status, ...expected })
    t.mock.restoreAll()
  }
})

test('/models/test：独立服务缺嵌入密钥，不使用聊天密钥', async (t) => {
  const { dir, deps } = makeDeps({ config: {
    chatBaseUrl: 'https://example.chat/v1', chatApiKey: 'test-chat-key',
    embedBaseUrl: 'https://example.embed/v1',
  } })
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  let calls = 0
  t.mock.method(globalThis, 'fetch', async () => { calls++; throw new Error('unexpected request') })
  const res = makeRes()
  await handleHttp(makeReq({ channel: 'embed' }, '/models/test'), res, deps)
  assert.equal(res.json().code, 'missing_key')
  assert.equal(calls, 0)
})
