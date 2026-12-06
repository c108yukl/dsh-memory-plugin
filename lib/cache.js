/**
 * 极简 TTL 缓存。
 *
 * 为什么需要：`status` 每次都要探活所有模型通道（本地 LM Studio 超时 2s + 云端 3s），
 * 实测 4.7 秒、`test` 6.1 秒，是整个插件里最慢的调用。但这些结果在一分钟内
 * 不会有意义上的变化 —— 尤其是模型自己连着调两次 `memory_status` 的时候。
 *
 * 四条纪律（都是踩出来的）：
 *  1. **抛错不写缓存**：一次网络抖动会被缓存一分钟，之后怎么查都是失败，比慢更坑。
 *  2. **返回副本**：调用方会往返回值上加字段，缓存里那份不能被改脏。
 *  3. **命中时带 cached/cachedAgeMs**：让调用方（和模型）知道这是旧结论。
 *  4. **同 key 并发只真跑一次**：团队模式下两个 agent 同时问状态，没理由起两遍 Python。
 *
 * 单独成文件是为了能直接单测 —— 上一版的「空壳测试」教训就是没有可测的边界。
 */

/** 命中时给对象补上 cached 标记；标量没法加字段，原样返回 */
const withCachedFlag = (value, ageMs) =>
  (value && typeof value === 'object' ? { ...value, cached: true, cachedAgeMs: ageMs } : value)

export function makeTtlCache(ttlMs) {
  const store = new Map()
  /** 正在进行中的生产，用来把并发调用折叠成一次 */
  const pending = new Map()

  /** 缓存里存一份、交给调用方一份 —— 调用方通常会往返回值上补 elapsedMs 之类，别改脏缓存 */
  const copy = (v) => (v && typeof v === 'object' ? { ...v } : v)

  return {
    async get(key, producer) {
      const hit = store.get(key)
      if (hit && Date.now() - hit.at < ttlMs) {
        return withCachedFlag(copy(hit.value), Date.now() - hit.at)
      }

      const inflight = pending.get(key)
      if (inflight) return copy(await inflight)

      const task = (async () => {
        try {
          const value = await producer()
          store.set(key, { at: Date.now(), value: copy(value) })
          return value
        } finally {
          // 成功失败都要摘掉，否则一次失败会把后续所有调用永久挂在同一个 rejected promise 上
          pending.delete(key)
        }
      })()

      pending.set(key, task)
      return copy(await task)
    },

    /** 有没有还活着的值（不触发生产） */
    has(key) {
      const hit = store.get(key)
      return Boolean(hit && Date.now() - hit.at < ttlMs)
    },

    clear() {
      store.clear()
    },
  }
}
