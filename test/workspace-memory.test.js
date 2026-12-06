import assert from 'node:assert/strict'
import { once } from 'node:events'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setImmediate as tick } from 'node:timers/promises'
import { test } from 'node:test'
import { Config, handleHttp } from '../index.js'
import { createWorkspaceWorkflow, explicitLessonArgs, explicitSaveArgs, findSaveEvent, originalEvent, workspaceOf } from '../lib/workspace-memory.js'

const cwd = join(tmpdir(), 'workspace-alpha')
const user = (text, seq = 2, kind = 'user') =>
  ({ type: 'user/message', seq, data: { source: { kind }, content: [{ type: 'text', text }] } })
const answer = { type: 'assistant/message', seq: 6, data: {
  message: { id: 'assistant-1', content: [{ type: 'text', text: '发布区域为华南' }] },
} }
const end = (turn, kind = 'completed') => ({ type: 'turn/end', data: { turn, reason: { kind } } })

test('automatic memory is default-on and processes completed ordinary turns in the background', async () => {
  assert.equal(Config({}).autoMemory.get(), true)
  assert.equal(Config({}).projectCards.get(), false)
  let onEvent
  let release
  const wait = new Promise((resolve) => { release = resolve })
  const calls = []
  const cfg = { enabled: true, autoMemory: true }
  const workflow = createWorkspaceWorkflow({ on: (_event, listener) => { onEvent = listener } },
    () => cfg, async (op, args) => { calls.push({ op, args }); await wait })
  const parent = { header: { id: 'chat-a', cwd } }
  const branch = { header: { id: 'chat-branch', cwd, origin: 'side' } }
  const emit = (s, turn, reason) => {
    onEvent(s, { type: 'turn/start', data: { turn } })
    onEvent(s, user('项目统一用 pnpm'))
    onEvent(s, user('系统生成文本', 3, 'tool'))
    onEvent(s, user('api_key: fake-secret', 4))
    onEvent(s, end(turn, reason))
  }
  try {
    emit(branch, 1)
    emit(parent, 2, 'aborted')
    emit(parent, 3)
    onEvent(parent, end(3))
    assert.equal(workflow.status('chat-a')[0].status, 'queued')
    await tick()
    assert.equal(calls.length, 1)
    assert.equal(calls[0].op, 'workspace.turn')
    assert.equal(calls[0].args.workspaceKey, workspaceOf(parent.header).key)
    assert.deepEqual(calls[0].args.messages, [{ seq: 2, text: '项目统一用 pnpm' }])
    cfg.autoMemory = false
    emit(parent, 4)
    release()
    await tick()
    assert.deepEqual(workflow.status('chat-a'), [])
    assert.equal(calls.length, 1)
  } finally {
    release()
    workflow.dispose()
  }
})

test('audit loads the precise event and blocks a source from another workspace', async () => {
  const entries = {
    'chat-a': { header: { id: 'chat-a', cwd }, snapshotEvents: () => [answer] },
    'chat-peer': { header: { id: 'chat-peer', cwd } },
    'chat-b': { header: { id: 'chat-b', cwd: cwd + '-other' } },
  }
  const ctx = { get: (name) => ({
    sessions: { get: (id) => entries[id] },
    sessionQuery: { readEvent: async ({ sessionId, seq }) =>
      ({ session: entries[sessionId].header, target: seq === 2 ? user('项目统一用 pnpm') : null }) },
  })[name] }
  assert.deepEqual(findSaveEvent(entries['chat-a'], 'assistant-1'), { seq: 6, text: '发布区域为华南' })
  assert.deepEqual(await originalEvent(ctx, entries['chat-a'], 'chat-peer', 2),
    { sessionId: 'chat-peer', seq: 2, text: '项目统一用 pnpm', role: 'user' })
  await assert.rejects(originalEvent(ctx, entries['chat-a'], 'chat-peer', 99), { code: 'NOT_FOUND' })
  await assert.rejects(originalEvent(ctx, entries['chat-a'], 'chat-b', 2), { code: 'NOT_FOUND' })
})

test('chat save binds the receipt to a verified quote from the current turn', () => {
  const start = { type: 'turn/start', data: { turn: 1 } }
  const second = { type: 'turn/start', data: { turn: 2 } }
  const session = { header: { id: 'chat-a', cwd }, snapshotEvents: () =>
    [start, user('旧环境是华北', 1), second, user('请记住项目统一用 pnpm', 4)] }
  const fields = { entity: '项目', relation: '包管理器', value: 'pnpm', quote: '项目统一用 pnpm' }
  const first = explicitSaveArgs(session, fields)
  assert.equal(first.seq, 4)
  assert.equal(first.workspaceKey, workspaceOf(session.header).key)
  assert.equal(explicitSaveArgs(session, fields).operationId, first.operationId)
  assert.equal(explicitSaveArgs(session, { ...fields, scope: 'global' }).workspaceKey, undefined)
  assert.throws(() => explicitSaveArgs(session, { ...fields, value: '华北', quote: '旧环境是华北' }),
    { code: 'BAD_ARGS' })
})

test('project card reads bounded project documentation only when enabled', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'memory-workspace-test-'))
  t.after(() => rm(dir, { recursive: true, force: true }))
  await mkdir(join(dir, 'docs'))
  await writeFile(join(dir, 'README.md'), '# 项目\n正文不进入卡片\n## 密钥：fake-secret\n## 部署\n')
  await writeFile(join(dir, 'docs', 'README.md'), '## 参考资料\n')
  await writeFile(join(dir, '.env'), '# 无关文件\n')
  const workflow = createWorkspaceWorkflow({ on() {} }, () => ({}), () => {})
  const documents = await workflow.documentsOf({ cwd: dir })
  assert.deepEqual(documents.map(({ path, headings }) => [path, headings]),
    [['README.md', ['项目', '部署']], ['docs/README.md', ['参考资料']]])
})

test('lesson save binds goal/outcome/lesson to a verified current-turn quote', () => {
  const start = { type: 'turn/start', data: { turn: 1 } }
  const session = { header: { id: 'chat-a', cwd }, snapshotEvents: () =>
    [start, user('这次发布失败是因为漏跑迁移脚本，补跑后加检查，下次先跑迁移', 4)] }
  const fields = {
    goal: '发布 2.1.0', outcome: 'failure', cause: '漏跑迁移脚本',
    fix: '补跑迁移并加发布前检查', lesson: '发布前先跑迁移脚本',
    quote: '这次发布失败是因为漏跑迁移脚本',
  }
  const first = explicitLessonArgs(session, fields)
  assert.equal(first.seq, 4)
  assert.equal(first.workspaceKey, workspaceOf(session.header).key)
  assert.equal(first.outcome, 'failure')
  assert.equal(explicitLessonArgs(session, fields).operationId, first.operationId)
  assert.equal(explicitLessonArgs(session, { ...fields, scope: 'global' }).workspaceKey, undefined)
  assert.throws(() => explicitLessonArgs(session, { ...fields, quote: '不在本轮' }), { code: 'BAD_ARGS' })
  assert.throws(() => explicitLessonArgs(session, { ...fields, outcome: 'ok' }), { code: 'BAD_ARGS' })
  assert.throws(() => explicitLessonArgs(session, { ...fields, goal: '', cause: '', fix: '', lesson: '' }),
    { code: 'BAD_ARGS' })
})

test('authenticated save uses the DSH workspace and the actual assistant event', async (t) => {
  const live = { header: { id: 'chat-a', cwd }, snapshotEvents: () => [answer] }
  const calls = []
  const ctx = { get: (name) => ({
    connection: { requestRejection: () => 0 },
    sessions: { get: (id) => id === live.header.id ? live : null },
  })[name] }
  const server = createServer((req, res) => {
    handleHttp(req, res, { ctx, read: () => ({ enabled: true }),
      memoryBridge: { async request(op, args) {
        calls.push({ op, args })
        return { status: 'saved', items: [{ id: 1 }] }
      } },
    }).catch((error) => { res.statusCode = 500; res.end(String(error)) })
  }).listen(0, '127.0.0.1')
  await once(server, 'listening')
  t.after(() => new Promise((resolve) => server.close(resolve)))
  const url = 'http://127.0.0.1:' + server.address().port + '/api/memory-agent/memory/workspace/save'
  const req = { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({
    messageId: 'assistant-1', operationId: 'operation-test', workspaceKey: '1'.repeat(64),
    seq: 999, entity: '发布', relation: '地区', value: '华南',
  }) }
  const response = await fetch(url + '?scope=workspace&session=chat-a', req)
  assert.equal(response.status, 200, JSON.stringify(await response.clone().json()))
  assert.equal((await response.json()).status, 'saved')
  assert.equal(calls[0].op, 'workspace.save')
  assert.equal(calls[0].args.seq, 6)
  assert.equal(calls[0].args.workspaceKey, workspaceOf(live.header).key)
  const invalid = await fetch(url + '?scope=workspace&session=chat-b', req)
  assert.equal(invalid.status, 404)
  assert.equal(calls.length, 1)
})
