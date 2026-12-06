/**
 * lib/tools.js 的真单测：工具定义的结构 + memory_status 的缓存行为。
 *
 * 这里不启动 Python —— run 是注入进来的，用假的就能测到分支。
 * 真起 Python 的那部分在 test/integration-agent-isolation.mjs。
 */
import test from 'node:test'
import assert from 'node:assert/strict'

import { buildTools } from '../lib/tools.js'

/** 假 runner：记录被调用的参数，返回可指定输出 */
const fakeRun = (output = 'STATUS-OK') => {
  const calls = []
  const run = async (args, opts = {}) => {
    calls.push({ args, opts })
    return { stdout: output }
  }
  run.calls = calls
  return run
}

const cfg = () => ({ topK: 5 })

test('返回 11 个工具，名称都是 memory_ 前缀且不重复', () => {
  const tools = buildTools(fakeRun(), cfg)
  assert.equal(tools.length, 11)
  const names = tools.map((t) => t.name)
  assert.equal(new Set(names).size, names.length, '工具名不能重复')
  for (const name of names) assert.match(name, /^memory_/)
  // forget 故意不做工具（破坏性操作只放设置页）
  assert.ok(!names.includes('memory_forget'), 'forget 不该暴露成工具')
})

test('每个工具的结构符合宿主契约', () => {
  for (const tool of buildTools(fakeRun(), cfg)) {
    assert.equal(typeof tool.name, 'string', `${tool.name}: name`)
    assert.equal(typeof tool.description, 'string', `${tool.name}: description`)
    assert.ok(tool.description.length > 10, `${tool.name}: description 不能是空壳`)
    assert.equal(tool.parameters?.type, 'object', `${tool.name}: parameters 必须是 object`)
    assert.equal(typeof tool.output?.schema, 'object', `${tool.name}: output.schema`)
    assert.equal(typeof tool.output?.render, 'function', `${tool.name}: output.render`)
    assert.equal(typeof tool.execute, 'function', `${tool.name}: execute`)
  }
})

test('output.render 把字符串包成 text 片段', () => {
  const [tool] = buildTools(fakeRun(), cfg)
  assert.deepEqual(tool.output.render({}, 'hello'), [{ type: 'text', text: 'hello' }])
})

test('memory_status 没有 probe 时直接跑 CLI', async () => {
  const run = fakeRun('channels...')
  const tools = buildTools(run, cfg)
  const status = tools.find((t) => t.name === 'memory_status')
  const out = await status.execute({}, {})
  assert.equal(out, 'channels...')
  assert.equal(run.calls.length, 1)
  assert.deepEqual(run.calls[0].args, ['status'])
})

test('memory_status 有 probe 时走缓存，不再 spawn', async () => {
  const run = fakeRun('should-not-run')
  const probeCalls = []
  const probe = async (opts) => {
    probeCalls.push(opts)
    return { ok: true, status: 'CACHED-STATUS' }
  }
  const tools = buildTools(run, cfg, { probe })
  const status = tools.find((t) => t.name === 'memory_status')

  const out = await status.execute({}, {})
  assert.equal(out, 'CACHED-STATUS')
  assert.equal(run.calls.length, 0, '有 probe 就不该 spawn Python')
  assert.equal(probeCalls.length, 1, '只探一次')
  assert.notEqual(probeCalls[0]?.force, true, '不带 fresh 时不能强制重测')
})

test('memory_status 命中缓存时明确告诉模型这是旧的', async () => {
  const probe = async () => ({ ok: true, status: 'OLD', cached: true, cachedAgeMs: 42_000 })
  const tools = buildTools(fakeRun(), cfg, { probe })
  const status = tools.find((t) => t.name === 'memory_status')

  const out = await status.execute({}, {})
  assert.match(out, /OLD/)
  assert.match(out, /42 秒前/, '必须带上年龄，否则模型会当成刚测的')
  assert.match(out, /未重新测/)
})

test('memory_status fresh=true 强制重测', async () => {
  const probeCalls = []
  const probe = async (opts) => {
    probeCalls.push(opts)
    return { ok: true, status: 'FRESH' }
  }
  const tools = buildTools(fakeRun(), cfg, { probe })
  const status = tools.find((t) => t.name === 'memory_status')

  const out = await status.execute({ fresh: true }, {})
  assert.equal(out, 'FRESH')
  assert.deepEqual(probeCalls, [{ force: true }], 'fresh 必须翻成 force:true')
})

test('memory_status 探活失败时抛错，让模型看到真实原因', async () => {
  const probe = async () => ({ ok: false, status: '', error: 'python 找不到' })
  const tools = buildTools(fakeRun(), cfg, { probe })
  const status = tools.find((t) => t.name === 'memory_status')

  await assert.rejects(() => status.execute({}, {}), /探活失败|python 找不到/)
})

test('fresh 参数在 schema 里声明成可选布尔', () => {
  const status = buildTools(fakeRun(), cfg).find((t) => t.name === 'memory_status')
  const fresh = status.parameters.properties.fresh
  assert.equal(fresh.type, 'boolean')
  assert.ok(!status.parameters.required, 'fresh 不能是必填')
})

test('写入类工具绝不走缓存（add 必须真的落库）', async () => {
  const probe = async () => ({ ok: true, status: 'CACHED', cached: true, cachedAgeMs: 1 })
  const run = fakeRun('added #123')
  const tools = buildTools(run, cfg, { probe })
  const add = tools.find((t) => t.name === 'memory_add')

  const out = await add.execute({ content: 'x' }, {})
  assert.equal(out, 'added #123')
  assert.equal(run.calls.length, 1, 'add 必须走真 CLI，不能被探活缓存吃掉')
  assert.deepEqual(run.calls[0].args[0], 'add')
})

test('retrieve 默认带 topK，deep 时加 --deep', async () => {
  const run = fakeRun('- (semantic:0.9) something')
  const tools = buildTools(run, cfg)
  const retrieve = tools.find((t) => t.name === 'memory_retrieve')

  await retrieve.execute({ query: '显卡' }, {})
  assert.deepEqual(run.calls[0].args.slice(0, 2), ['retrieve', '显卡'])
  assert.ok(run.calls[0].args.includes('--top-k'))

  await retrieve.execute({ query: '显卡', deep: true }, {})
  assert.ok(run.calls[1].args.includes('--deep'))
})

test('repetition 的 quality 越界要拒绝', async () => {
  const tools = buildTools(fakeRun(), cfg)
  const rep = tools.find((t) => t.name === 'memory_repetition')
  await assert.rejects(() => rep.execute({ action: 'review', id: 1, quality: 9 }, {}), /0|5|质量/)
})

test('memory_conflicts：工作区 0 条时回退全局冲突', async () => {
  const calls = []
  const run = async (args, opts = {}) => {
    calls.push({ args, opts })
    return { stdout: opts.env ? '待裁决冲突 (0 条):' : '待裁决冲突 (25 条):' }
  }
  const tools = buildTools(run, cfg, { workspaceFor: () => 'a'.repeat(64) })
  const conflicts = tools.find((t) => t.name === 'memory_conflicts')

  const out = await conflicts.execute({ action: 'list' }, {})
  assert.equal(calls.length, 2, '工作区为空时必须再查一次全局')
  assert.ok(calls[0].opts.env?.MEMAGENT_WORKSPACE_KEY)
  assert.match(out, /25 条/)
  assert.match(out, /【全部冲突】/)
})

test('会话级用户路由：memory_retrieve 给本次 CLI 调用带上 --user', async () => {
  const run = fakeRun('- (semantic:0.9) [user] 测试')
  const tools = buildTools(run, cfg, {
    userFor: () => 'ke',
    workspaceFor: () => 'a'.repeat(64),
  })
  const retrieve = tools.find((t) => t.name === 'memory_retrieve')
  await retrieve.execute({ query: '测试' }, {})
  assert.equal(run.calls[0].opts.userId, 'ke')
  assert.equal(run.calls[0].opts.env, undefined, '路由用户已有独立库，不能再套工作区子库')
})

test('会话级用户路由：没有命中的普通会话不传 userId，继续用全局配置', async () => {
  const run = fakeRun('ok')
  const tools = buildTools(run, cfg, { userFor: () => '' })
  const retrieve = tools.find((t) => t.name === 'memory_retrieve')
  await retrieve.execute({ query: '测试' }, {})
  assert.equal(run.calls[0].opts.userId, undefined)
})
