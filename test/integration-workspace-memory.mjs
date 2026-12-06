import assert from 'node:assert/strict'
import { once } from 'node:events'
import { mkdtemp, rm } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { Config, apply } from '../index.js'
import { createMemoryBridge } from '../lib/memory-bridge.js'
import { workspaceOf } from '../lib/workspace-memory.js'

const dataDir = await mkdtemp(join(tmpdir(), 'dsh-workspace-memory-'))
Object.assign(process.env, {
  SUPERMEMORY_DATA_DIR: dataDir, MEMAGENT_USER: '', MEMAGENT_PROFILE: '',
  MEMAGENT_DB: '', MEMAGENT_LOCAL_EMBED: '0', MEMAGENT_LOCAL_LLM: '0',
  MEMAGENT_CLOUD_API_KEY: '', MEMAGENT_CLOUD_EMBED_API_KEY: '',
})
delete process.env.MEMAGENT_DB
const requests = []
const probeRequests = []
const provider = createServer(async (req, res) => {
  res.setHeader('content-type', 'application/json')
  if (req.url === '/v1/models') {
    res.end(JSON.stringify({ data: [{ id: 'workspace-test' }] }))
    return
  }
  if (req.url !== '/v1/chat/completions') { res.writeHead(404).end('{}'); return }
  const body = JSON.parse((await Array.fromAsync(req)).join(''))
  const prompt = body.messages.at(-1).content
  let candidates
  if (body.messages[0].content.includes('探针设计器')) {
    probeRequests.push(prompt)
    const id = Number(prompt.match(/#(\d+)\t[^\n]*git 2\.54\.0/)?.[1])
    candidates = [{ name: 'Git 版本', kind: 'cmd_version', target: 'git', expect: '2.54.0', sourceFactIds: [id] }]
  } else {
    const input = JSON.parse(prompt)
    requests.push(input)
    candidates = [{ entity: '项目', relation: '包管理器', value: 'pnpm', seq: input[0].seq, quote: input[0].text }]
  }
  res.end(JSON.stringify({
    choices: [{ message: { content: JSON.stringify(candidates) }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 31, completion_tokens: 9, total_tokens: 40 },
  }))
}).listen(0, '127.0.0.1')
await once(provider, 'listening')
const cfg = {
  enabled: true, projectPath: '', pythonPath: process.env.MEMAGENT_PYTHON || 'python',
  registerTools: false, injectPrompt: false, registerSkill: false, exposeHttp: false,
  autoRecall: false, autoMemory: true, projectCards: true,
  maintenanceBaseUrl: 'http://127.0.0.1:' + provider.address().port + '/v1',
  maintenanceModel: 'workspace-test', maintenanceApiKey: 'integration-test-key',
}
const readBridge = createMemoryBridge(() => cfg)
const hooks = new Map()
const disposers = []
const tools = {}
const ctx = {
  tools,
  get: () => undefined,
  inject: (_deps, use) => use({ tools }),
  effect: (setup) => disposers.push(setup()),
  on(event, listener) {
    hooks.set(event, listener)
    return () => hooks.delete(event)
  },
}

async function waitForReceipt(args) {
  const until = Date.now() + 12000
  while (Date.now() < until) {
    const result = await readBridge.request('workspace.status', args)
    if (result.receipts[0]) return result.receipts[0]
    await delay(100)
  }
  throw new Error('No persisted receipt for completed turn')
}

try {
  apply(ctx, Config(cfg))
  const dispatch = hooks.get('session/event')
  assert.equal(typeof dispatch, 'function')
  const a = { header: { cwd: join(dataDir, 'alpha'), id: 'workspace-chat-a' } }
  const b = { header: { cwd: join(dataDir, 'beta'), id: 'workspace-chat-b' } }
  const text = '项目统一用 pnpm'
  const scope = { workspaceKey: workspaceOf(a.header).key, sessionId: a.header.id }
  dispatch(a, { type: 'turn/start', data: { turn: 1 } })
  dispatch(a, { type: 'user/message', seq: 4, data: { source: { kind: 'user' },
    content: [{ type: 'text', text }] } })
  dispatch(a, { type: 'turn/end', data: { turn: 1, reason: { kind: 'completed' } } })
  const receipt = await waitForReceipt(scope)
  assert.equal(receipt.status, 'saved')
  assert.deepEqual(requests, [[{ seq: 4, text }]])
  const id = receipt.items[0].id
  const fact = await readBridge.request('fact', { ...scope, id })
  assert.deepEqual(fact.originEvents, [{ sessionId: a.header.id, seq: 4 }])
  assert.equal(fact.fact.value, 'pnpm')
  const history = await readBridge.request('facts.at', { ...scope, entity: '项目', at: new Date().toISOString() })
  assert.equal(history.items[0].value, 'pnpm')
  assert.deepEqual((await readBridge.request('facts', { workspaceKey: workspaceOf(b.header).key })).items, [])
  assert.deepEqual((await readBridge.request('facts', {})).items, [])
  const tokens = await readBridge.request('tokens.summary', { range: 'all' })
  assert.ok(tokens.recent.some((row) => row.operation === 'turn_review' && row.total === 40))
  const card = await readBridge.request('workspace.card', scope)
  assert.equal(card.card.facts[0].id, id)
  console.log('✓ DSH event hook → HTTP maintenance model → SQLite workspace → audit, history, card, token meter')
  await readBridge.request('workspace.save', {
    sessionId: a.header.id, operationId: 'probe-seed-1', seq: 4, entity: 'git', relation: '版本', value: '2.54.0',
  })
  const analyzed = await readBridge.request('probes.analyze', { apply: true, useLlm: true })
  const replayed = await readBridge.request('probes.analyze', { apply: true, useLlm: true })
  assert.equal(analyzed.analysis.llmStatus, 'ok')
  assert.ok(analyzed.applied.some((probe) => probe.target === 'git' && probe.expect === '2.54.0'))
  assert.equal(replayed.analyzed.reusedFacts, 1)
  assert.equal(replayed.budget.llmCallsUsed, 0)
  assert.equal(probeRequests.length, 1)
  console.log('✓ Probe analysis generated a Git check via HTTP and reused it with zero repeat model calls')
} finally {
  readBridge.dispose()
  for (const stop of disposers.reverse()) stop?.()
  await new Promise((resolve) => provider.close(resolve))
  await rm(dataDir, { recursive: true, force: true, maxRetries: 6, retryDelay: 120 })
}
