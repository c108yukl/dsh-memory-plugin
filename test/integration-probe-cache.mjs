/**
 * 探活缓存的端到端验证：真起 Python 跑 status，看第二次是不是真的不再 spawn。
 *
 * 这一步单测替代不了 —— 单测里的 producer 是假的，这里量的是 4.7 秒的真实开销
 * 到底能不能被缓存吃掉。
 */
import { createRunner } from '../lib/runner.js'
import { makeTtlCache } from '../lib/cache.js'
import { buildTools } from '../lib/tools.js'

const projectPath = process.env.MEMAGENT_PROJECT
if (!projectPath) throw new Error('MEMAGENT_PROJECT 必须指向独立评测库')

const cfg = {
  projectPath,
  pythonPath: 'python',
  profile: '',
  userId: '',
  topK: 5,
  timeoutMs: 120_000,
  chatBaseUrl: '', chatModel: '', chatApiKey: '',
  maintenanceBaseUrl: '', maintenanceModel: '', maintenanceApiKey: '',
  embedBaseUrl: '', embedModel: '', embedApiKey: '',
  decisionBaseUrl: '', decisionModel: '', decisionApiKey: '',
}

const read = () => cfg
const run = createRunner(read)
const caches = { probe: makeTtlCache(60_000) }

const probe = async ({ force = false } = {}) => {
  if (force) caches.probe.clear()
  try {
    const r = await caches.probe.get('status', async () => {
      const { stdout } = await run(['status'], { timeoutMs: 60_000 })
      return { ok: true, status: stdout.trim() }
    })
    return r
  } catch (err) {
    return { ok: false, status: '', error: err?.message ?? String(err) }
  }
}

const status = buildTools(run, read, { probe }).find((t) => t.name === 'memory_status')

const t = async (label, fn) => {
  const started = Date.now()
  const out = await fn()
  const ms = Date.now() - started
  console.log(`${label}: ${ms} ms, ${String(out).length} chars`)
  return { ms, out }
}

let failed = 0
const check = (cond, msg) => {
  console.log(`${cond ? 'PASS' : 'FAIL'} ${msg}`)
  if (!cond) failed += 1
}

console.log('=== memory_status 探活缓存端到端 ===')

const cold = await t('冷启动（真探活）', () => status.execute({}, {}))
const warm = await t('热命中（应走缓存）', () => status.execute({}, {}))
const warm2 = await t('再命中一次', () => status.execute({}, {}))
const forced = await t('fresh=true 强制重测', () => status.execute({ fresh: true }, {}))

// 把「冷启动够慢」改成「冷启动比命中慢得多」这种相对断言。
// 之前写的是 cold.ms > 1000 —— 那是在主聊天通道 8787 还在、连接要等超时的时候量的（4724 ms）。
// 通道停掉后连接被立刻拒绝，status 只要 600 ms 就回来了，含「必须 > 1000」的测试就假红。
// 绝对值依赖机器上哪些模型服务在跑，不是这段代码的性质。
const SLOW_FLOOR = 200
check(cold.ms > SLOW_FLOOR, `冷启动确实走了真探活（${cold.ms} ms > ${SLOW_FLOOR} ms）`)
check(warm.ms < 200, `热命中必须快（${warm.ms} ms < 200）`)
check(warm2.ms < 200, `第二次命中也要快（${warm2.ms} ms < 200）`)
check(cold.ms / Math.max(warm.ms, 1) > 5, `加速倍数 > 5（实际 ${(cold.ms / Math.max(warm.ms, 1)).toFixed(1)}×）`)
check(warm.out.includes('秒前'), '命中时明确告诉模型这是旧结论')
check(warm.out.includes('未重新测'), '命中时说明未重新测')
check(!cold.out.includes('秒前'), '冷启动结果不该带「N 秒前」')
check(forced.ms > SLOW_FLOOR, `fresh=true 必须真的重测（${forced.ms} ms > ${SLOW_FLOOR} ms）`)
check(!forced.out.includes('秒前'), '强制重测不该带缓存标记')
check(cold.out.includes('正常') || cold.out.includes('OK') || cold.out.length > 100, '状态正文有真实内容')

console.log(failed === 0 ? '\n全部通过' : `\n${failed} 项失败`)
process.exit(failed === 0 ? 0 : 1)
