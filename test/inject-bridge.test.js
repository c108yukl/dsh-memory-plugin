/**
 * lib/inject-bridge.js 的单元测试。
 *
 * 这个模块的价值全在「Python 侧输出不可信时别把整条召回搞挂」，
 * 所以重点测三件事：
 *   1. lastJson 能不能从混杂输出里挑出真正的 JSON 行
 *   2. 上游没有 injector（老版本）/ 抛异常 / 输出乱码时，能否明确抛错让调用方降级
 *   3. 参数有没有真的送到 Python 侧（stdin 与 env 两条线）
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { injectViaUpstream, lastJson } from '../lib/inject-bridge.js'

test('lastJson：从混杂输出里取最后一个 JSON 行', () => {
  const out = [
    'some warning from a third-party lib',
    '{"ok":true,"context":"旧结果","injectedCount":1}',
    '[INFO] 中间又打了一行日志',
    '{"ok":true,"context":"新结果","injectedCount":2}',
  ].join('\n')
  assert.equal(lastJson(out).context, '新结果')
})

test('lastJson：CRLF 输出也能解析（Windows 实测过）', () => {
  assert.equal(lastJson('warn\r\n{"ok":true,"context":"x"}\r\n').context, 'x')
})

test('lastJson：没有 JSON 行时返回 null', () => {
  assert.equal(lastJson('Traceback (most recent call last):\n  ModuleNotFoundError'), null)
  assert.equal(lastJson(''), null)
  assert.equal(lastJson(undefined), null)
})

test('lastJson：半截 JSON 不会误判成成功', () => {
  assert.equal(lastJson('{"ok":true,"context":"被截'), null)
})

test('injectViaUpstream：正常返回时透传 context 与计数', async () => {
  const run = async () => ({
    stdout: '{"ok":true,"context":"- (semantic:0.7) [user] 显卡 5060","injectedCount":1,"rawCount":9,"hits":[{"kind":"semantic"}]}',
  })
  const r = await injectViaUpstream(run, { query: '我的显卡是什么型号？' })
  assert.equal(r.context, '- (semantic:0.7) [user] 显卡 5060')
  assert.equal(r.injectedCount, 1)
  assert.equal(r.rawCount, 9)
  assert.equal(r.hits.length, 1)
})

test('injectViaUpstream：上游没有 injector 时抛错，将错误返回给调用方', async () => {
  const run = async () => ({ stdout: '{"ok":false,"error":"no-injector: No module named memagent.agent.injector"}' })
  await assert.rejects(
    () => injectViaUpstream(run, { query: 'x' }),
    /no-injector/,
  )
})

test('单次评测委托给常驻桥使用的 Python 召回策略', async () => {
  const run = async (args) => {
    assert.match(args[1], /from memory_bridge import _bootstrap, op_recall/)
    assert.match(args[2], /py$/)
    return { stdout: '{"ok":true,"context":"","injectedCount":0,"rawCount":25,"hits":[]}' }
  }
  const result = await injectViaUpstream(run, { query: '我电脑装的是什么操作系统？' })
  assert.equal(result.rawCount, 25)
})

test('injectViaUpstream：门槛参数经 stdin 传给 Python 侧', async () => {
  let payload = null
  const run = async (_args, opts) => {
    payload = JSON.parse(opts.stdin)
    return { stdout: '{"ok":true,"context":"","injectedCount":0,"rawCount":0,"hits":[]}' }
  }
  await injectViaUpstream(run, {
    query: 'q', topK: 20, maxChars: 2400, minVec: 0.55, minSkillCoverage: 0.3, profile: 'memlab', userId: 'u1',
  })
  assert.equal(payload.query, 'q')
  assert.equal(payload.topK, 20)
  assert.equal(payload.maxChars, 2400)
  assert.equal(payload.minVec, 0.55)
  assert.equal(payload.minSkillCoverage, 0.3)
})

test('injectViaUpstream：输出完全不是 JSON 时抛错，不能静默返回空串', async () => {
  const run = async () => ({ stdout: 'Traceback ...\nUnicodeEncodeError' })
  await assert.rejects(() => injectViaUpstream(run, { query: 'x' }), /无法解析/)
})

test('injectViaUpstream：走 -c 且带 raw，用 stdin 传参（避开 Windows 命令行长度与转义）', async () => {
  let seen = null
  const run = async (args, opts) => {
    seen = { args, opts }
    return { stdout: '{"ok":true,"context":"","injectedCount":0,"rawCount":0,"hits":[]}' }
  }
  await injectViaUpstream(run, { query: '带 "引号" 与换行\n的查询', minVec: 0.55, minSkillCoverage: 0.3, topK: 20 })
  assert.equal(seen.args[0], '-c')
  assert.equal(seen.opts.raw, true)
  const payload = JSON.parse(seen.opts.stdin)
  assert.equal(payload.query, '带 "引号" 与换行\n的查询')   // 引号换行都原样到达
  assert.equal(payload.minVec, 0.55)
  assert.equal(payload.minSkillCoverage, 0.3)
})

test('injectViaUpstream：profile/user 必须经环境变量传（settings 在 import 时就吃）', async () => {
  let seen = null
  const run = async (_a, opts) => {
    seen = opts
    return { stdout: '{"ok":true,"context":"","injectedCount":0,"rawCount":0,"hits":[]}' }
  }
  await injectViaUpstream(run, { query: 'x', profile: 'memtest', userId: 'yuyu' })
  assert.equal(seen.env.MEMAGENT_PROFILE, 'memtest')
  assert.equal(seen.env.MEMAGENT_USER, 'yuyu')
})

test('injectViaUpstream：不给 profile/user 时不注入空环境变量（否则会盖掉 .env）', async () => {
  let seen = null
  const run = async (_a, opts) => {
    seen = opts
    return { stdout: '{"ok":true,"context":"","injectedCount":0,"rawCount":0,"hits":[]}' }
  }
  await injectViaUpstream(run, { query: 'x' })
  assert.equal('MEMAGENT_PROFILE' in seen.env, false)
  assert.equal('MEMAGENT_USER' in seen.env, false)
})

test('injectViaUpstream：hits 不是数组时给空数组，不让上层崩', async () => {
  const run = async () => ({ stdout: '{"ok":true,"context":"x","injectedCount":0,"rawCount":0,"hits":"oops"}' })
  const r = await injectViaUpstream(run, { query: 'x' })
  assert.deepEqual(r.hits, [])
})
