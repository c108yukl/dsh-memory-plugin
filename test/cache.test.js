/**
 * TTL 缓存的真单测。
 *
 * 这个文件存在的原因：上一版仓库里 `lab/_verify/ut-test.mjs` 把函数抄了一份当测试，
 * 改实现测试照样绿。这里直接 import 线上代码，缓存坏掉必须红。
 */
import test from 'node:test'
import assert from 'node:assert/strict'

import { makeTtlCache } from '../lib/cache.js'

/** 可控时钟：避免测试靠 sleep 等 TTL 过期 */
const withClock = async (fn) => {
  const realNow = Date.now
  let now = 1_700_000_000_000
  Date.now = () => now
  const advance = (ms) => { now += ms }
  try {
    return await fn(advance)
  } finally {
    Date.now = realNow
  }
}

test('第一次调用真跑 producer，第二次命中缓存', async () => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const producer = async () => { calls += 1; return { ok: true, status: 'ok-1' } }

  const first = await cache.get('status', producer)
  const second = await cache.get('status', producer)

  assert.equal(calls, 1, '第二次不该再跑 producer')
  assert.equal(first.cached, undefined, '第一次是真跑的，不该带 cached 标记')
  assert.equal(second.cached, true, '命中必须明确告诉调用方这是缓存')
  assert.equal(second.status, 'ok-1', '缓存内容要原样保留')
})

test('命中时带上 cachedAgeMs，让调用方能说「这是 N 秒前的」', () => withClock(async (advance) => {
  const cache = makeTtlCache(60_000)
  await cache.get('status', async () => ({ ok: true }))
  advance(12_000)
  const hit = await cache.get('status', async () => ({ ok: false }))
  assert.equal(hit.ok, true, '不该重跑 producer')
  assert.equal(hit.cachedAgeMs, 12_000)
}))

test('过了 TTL 会重新跑 producer', () => withClock(async (advance) => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const producer = async () => { calls += 1; return { ok: true, n: calls } }

  await cache.get('status', producer)
  advance(59_999)
  await cache.get('status', producer)
  assert.equal(calls, 1, 'TTL 内仍是缓存')

  advance(2)
  const fresh = await cache.get('status', producer)
  assert.equal(calls, 2, '过期后必须重跑')
  assert.equal(fresh.n, 2)
  assert.equal(fresh.cached, undefined, '重跑的结果不该带 cached')
}))

test('producer 抛错不写缓存 —— 一次抖动不能缓存一分钟', async () => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const failing = async () => { calls += 1; throw new Error('boom') }

  await assert.rejects(() => cache.get('status', failing), /boom/)
  assert.equal(cache.has('status'), false, '失败不能留下任何缓存')

  await assert.rejects(() => cache.get('status', failing), /boom/)
  assert.equal(calls, 2, '第二次仍要真跑，证明上次失败没被缓存')
})

test('返回的是副本，调用方改返回值不能污染缓存', async () => {
  const cache = makeTtlCache(60_000)
  await cache.get('status', async () => ({ ok: true, elapsedMs: 1 }))

  const first = await cache.get('status', async () => ({ ok: false }))
  first.elapsedMs = 9999
  first.ok = false

  const second = await cache.get('status', async () => ({ ok: false }))
  assert.equal(second.elapsedMs, 1, '缓存里那份不能被上一次调用改脏')
  assert.equal(second.ok, true)
})

test('第一次返回的副本也被隔离（不是同一个对象）', async () => {
  const cache = makeTtlCache(60_000)
  const produced = { ok: true, nested: { a: 1 } }
  const first = await cache.get('k', async () => produced)
  first.ok = false

  const second = await cache.get('k', async () => ({ ok: false }))
  assert.equal(second.ok, true, '缓存应保存生产时的值，而非调用方改过的值')
})

test('同 key 并发只真跑一次', async () => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const producer = async () => {
    calls += 1
    await new Promise((r) => setTimeout(r, 20))
    return { ok: true, n: calls }
  }

  const [a, b, c] = await Promise.all([
    cache.get('status', producer),
    cache.get('status', producer),
    cache.get('status', producer),
  ])

  assert.equal(calls, 1, '三个并发只该跑一次 producer')
  assert.equal(a.ok, true)
  assert.equal(b.ok, true)
  assert.equal(c.ok, true)
})

test('并发的 producer 失败后，后续调用还能重新尝试', async () => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const flaky = async () => {
    calls += 1
    await new Promise((r) => setTimeout(r, 10))
    if (calls === 1) throw new Error('first fails')
    return { ok: true }
  }

  const results = await Promise.allSettled([
    cache.get('status', flaky),
    cache.get('status', flaky),
  ])
  assert.equal(results[0].status, 'rejected')
  assert.equal(results[1].status, 'rejected')
  assert.equal(calls, 1, '并发折叠成一次，两个调用方都拿到同一个失败')

  const later = await cache.get('status', flaky)
  assert.equal(later.ok, true, '失败后必须能重新尝试，不能被卡在 dead promise 上')
  assert.equal(calls, 2)
})

test('has() 不触发生产，且按 TTL 判断', () => withClock(async (advance) => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  assert.equal(cache.has('status'), false)

  await cache.get('status', async () => { calls += 1; return { ok: true } })
  assert.equal(cache.has('status'), true)
  assert.equal(calls, 1, 'has 不该触发 producer')

  advance(60_001)
  assert.equal(cache.has('status'), false, '过期后 has 应为 false')
}))

test('clear() 之后一定重跑（/probe?force=1 依赖这个）', async () => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const producer = async () => { calls += 1; return { ok: true, n: calls } }

  await cache.get('status', producer)
  cache.clear()
  assert.equal(cache.has('status'), false)

  const fresh = await cache.get('status', producer)
  assert.equal(calls, 2, 'clear 后必须真跑')
  assert.equal(fresh.cached, undefined)
})

test('不同 key 互不干扰', async () => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const producer = async () => { calls += 1; return { ok: true, n: calls } }

  await cache.get('a', producer)
  await cache.get('b', producer)
  assert.equal(calls, 2, '不同 key 各跑一次')
  assert.equal((await cache.get('a', producer)).n, 1)
  assert.equal((await cache.get('b', producer)).n, 2)
})

test('标量值也能缓存（不能被展开成 {0:..,1:..}）', async () => {
  let calls = 0
  const cache = makeTtlCache(60_000)
  const producer = async () => { calls += 1; return 'ok' }

  assert.equal(await cache.get('s', producer), 'ok')
  assert.equal(await cache.get('s', producer), 'ok', '标量命中要原样返回，不能变成对象')
  assert.equal(calls, 1)
})
