/**
 * 自动召回状态仓库：每个 agent 一槽。
 *
 * 为什么需要它：`agent/pre-step` 是每个 agent 各自触发的，而
 * `systemPrompt.context.text()` 每一轮按 agent 重新求值。若共用一份状态，
 * 团队模式下 B 的召回会覆盖 A 的，A 甚至会在自己的系统提示里读到 B 的内容。
 *
 * 宿主侧依据（dsh-agent/lib/index.js:291）：
 *   `assembleContextFor(agent, signal)` → `{ agent, scope: agent, signal }`
 * 也就是 `text(context)` 收到的 `context.scope` 就是当前 agent 对象本身，
 * 所以在插件侧按 agent 取槽即可完成隔离，不需要改 DSH。
 *
 * key 的选择：优先 `Agent.id`（SessionId 字符串，可枚举，`/recall/last` 才能反查）；
 * 没有 id 的对象退到 WeakMap 分配的稳定序号 —— 用对象身份做键，不会被误合并。
 */

const EMPTY = () => ({ text: '', query: '', at: 0, ms: 0, prevQuery: '' })

const GLOBAL_KEY = 'global'

export function createRecallStore({ max = 16 } = {}) {
  /** @type {Map<string, ReturnType<typeof EMPTY>>} */
  const states = new Map()
  /** 没有 id 的对象 → 稳定 key；WeakMap 保证对象被回收后条目也消失 */
  const objectKeys = new WeakMap()
  let objectSeq = 0

  const keyOf = (agent) => {
    if (!agent || (typeof agent !== 'object' && typeof agent !== 'function')) return GLOBAL_KEY
    if (typeof agent.id === 'string' && agent.id) return `id:${agent.id}`
    let key = objectKeys.get(agent)
    if (!key) {
      objectSeq += 1
      key = `obj:${objectSeq}`
      objectKeys.set(agent, key)
    }
    return key
  }

  /** 淘汰最久未更新的槽（at 最小的那个）。代价只是那个 agent 下轮重跑一次检索。 */
  const evictIfNeeded = (protectedKey) => {
    while (states.size > max) {
      let oldestKey = null
      let oldestAt = Infinity
      for (const [k, v] of states) {
        if (k === protectedKey) continue
        if (v.at < oldestAt) { oldestAt = v.at; oldestKey = k }
      }
      // 只剩受保护的这一个（或一个都没有）时停止，避免死循环
      if (!oldestKey) return
      states.delete(oldestKey)
    }
  }

  const stateOf = (agent) => {
    const key = keyOf(agent)
    let state = states.get(key)
    if (state) return state
    state = EMPTY()
    states.set(key, state)
    evictIfNeeded(key)
    return state
  }

  /** 最近更新的一条，供设置页「召回预览」 */
  const last = () => {
    let best = null
    for (const v of states.values()) {
      if (!best || v.at > best.at) best = v
    }
    return best || EMPTY()
  }

  /** last() 对应的 agent key，排查「这条是谁的召回」时用 */
  const keyOfLast = () => {
    let bestKey = null
    let best = null
    for (const [k, v] of states) {
      if (!best || v.at > best.at) { best = v; bestKey = k }
    }
    return best && best.at ? bestKey : null
  }

  return {
    stateOf,
    last,
    keyOfLast,
    keyOf,
    size: () => states.size,
    has: (agent) => states.has(keyOf(agent)),
    clear: () => { states.clear() },
  }
}
