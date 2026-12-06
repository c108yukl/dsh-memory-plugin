/**
 * 召回状态按 agent 隔离的回归测试。
 *
 * 背景：原实现是 `const recallState = {...}` 一个模块级单例。团队模式下同一进程里
 * lead 和若干 teammate 会各自触发 `agent/pre-step`，而 `systemPrompt.context` 的
 * `text()` 每轮按 agent 重新求值 —— 单例会让后检索的 agent 覆盖前一个，
 * 导致 A 在自己的系统提示里读到 B 的召回内容（串味，也可能是隐私泄漏）。
 *
 * 这份测试把「不同 agent 的召回互不覆盖」钉成契约。
 * 由于 recallStateOf/recallLast 依赖模块私有的 Map，这里用同样的算法在测试内复刻槽位逻辑
 * 会失去意义，因此改为**直接测 index.js 的真实导出面**不可行（它们是私有的），
 * 于是把逻辑抽到 lib/recall-store.js 并从这里 import —— 测的是真源码。
 */
import test from 'node:test'
import assert from 'node:assert/strict'

import { createRecallStore } from '../lib/recall-store.js'

const agent = (id) => ({ id, name: `agent-${id}` })

test('不同 agent 的召回互不覆盖', () => {
  const store = createRecallStore()
  const a = agent('A')
  const b = agent('B')

  store.stateOf(a).text = 'A 的记忆'
  store.stateOf(b).text = 'B 的记忆'

  assert.equal(store.stateOf(a).text, 'A 的记忆')
  assert.equal(store.stateOf(b).text, 'B 的记忆')
})

test('prevQuery 也按 agent 隔离（短消息补全不能串话题）', () => {
  const store = createRecallStore()
  const a = agent('A')
  const b = agent('B')

  store.stateOf(a).prevQuery = '在聊显卡'
  store.stateOf(b).prevQuery = '在聊晚饭'

  assert.equal(store.stateOf(a).prevQuery, '在聊显卡')
  assert.equal(store.stateOf(b).prevQuery, '在聊晚饭')
})

test('同一个 agent 反复取拿到同一个槽位对象（状态能累积）', () => {
  const store = createRecallStore()
  const a = agent('A')
  const first = store.stateOf(a)
  first.text = '第一轮'
  first.at = 1000

  const second = store.stateOf(a)
  assert.equal(second, first)
  assert.equal(second.text, '第一轮')
  assert.equal(second.at, 1000)
})

test('拿不到 agent 时落到同一个全局槽（不该每次新建）', () => {
  const store = createRecallStore()
  const g1 = store.stateOf(undefined)
  g1.text = '无 agent 的召回'
  assert.equal(store.stateOf(null).text, '无 agent 的召回')
  assert.equal(store.stateOf(undefined), g1)
})

test('没有 id 的对象用对象身份区分，不会被合并成一槽', () => {
  const store = createRecallStore()
  const x = { name: 'x' }
  const y = { name: 'y' }
  store.stateOf(x).text = 'x 的内容'
  store.stateOf(y).text = 'y 的内容'
  assert.equal(store.stateOf(x).text, 'x 的内容')
  assert.equal(store.stateOf(y).text, 'y 的内容')
})

test('last() 返回最近更新的那一条，供设置页预览', () => {
  const store = createRecallStore()
  store.stateOf(agent('A')).at = 1000
  store.stateOf(agent('B')).at = 5000
  store.stateOf(agent('C')).at = 3000
  assert.equal(store.last().at, 5000)
})

test('last() 在空库时返回空状态而不是 undefined', () => {
  const store = createRecallStore()
  const last = store.last()
  assert.equal(last.text, '')
  assert.equal(last.at, 0)
})

test('last() 的 key 能反查是哪个 agent（便于排查）', () => {
  const store = createRecallStore()
  store.stateOf(agent('A')).at = 100
  store.stateOf(agent('B')).at = 900
  assert.equal(store.keyOfLast(), 'id:B')
})

test('槽位数超过上限时淘汰最久未更新的，且不淘汰刚写入的', () => {
  const store = createRecallStore({ max: 3 })
  const agents = ['A', 'B', 'C', 'D'].map(agent)
  store.stateOf(agents[0]).at = 100
  store.stateOf(agents[1]).at = 200
  store.stateOf(agents[2]).at = 300
  // 第 4 个进来，应当淘汰 at 最小的 A
  store.stateOf(agents[3]).at = 400

  assert.equal(store.size(), 3, '槽位数必须被压在上限内')
  assert.equal(store.has(agents[0]), false, '最久未更新的 A 应被淘汰')
  assert.equal(store.has(agents[3]), true, '刚写入的 D 必须还在')
  assert.equal(store.stateOf(agents[3]).at, 400)
})

test('淘汰后重新出现的 agent 拿到全新空槽（不会读到别人的内容）', () => {
  const store = createRecallStore({ max: 2 })
  const a = agent('A')
  const b = agent('B')
  const c = agent('C')
  store.stateOf(a).at = 100
  store.stateOf(a).text = 'A 的记忆'
  store.stateOf(b).at = 200
  store.stateOf(c).at = 300   // 触发淘汰 A

  const revived = store.stateOf(a)
  assert.equal(revived.text, '', '被淘汰的槽重建后必须是空的，绝不能残留别人的内容')
})

test('并发的两个 agent 交替写不会互相干扰（模拟团队轮转）', () => {
  const store = createRecallStore()
  const lead = agent('lead')
  const mate = agent('mate')

  for (let turn = 0; turn < 5; turn += 1) {
    store.stateOf(lead).text = `lead 第 ${turn} 轮`
    store.stateOf(mate).text = `mate 第 ${turn} 轮`
    assert.equal(store.stateOf(lead).text, `lead 第 ${turn} 轮`)
    assert.equal(store.stateOf(mate).text, `mate 第 ${turn} 轮`)
  }
})
