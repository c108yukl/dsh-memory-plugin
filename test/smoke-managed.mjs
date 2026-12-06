/**
 * test/smoke-managed.mjs —— 内置后端的端到端冒烟（需要本机 python）
 *
 * 不放进 npm test：单元测试不应该依赖解释器；发布前手动跑这一条。
 * 它真的会：
 *   1. 用 createRunner 跑 status / add / retrieve；
 *   2. 用 createMemoryBridge 跑 overview 与同 tick 三并发（防 pump 竞态回归）；
 *   3. 数据全部写临时目录，跑完删除。
 *
 * 运行：npm run test:managed
 */
import assert from 'node:assert/strict'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

import { createRunner } from '../lib/runner.js'
import { createMemoryBridge } from '../lib/memory-bridge.js'

const data = mkdtempSync(join(tmpdir(), 'supermemory-managed-'))
process.env.SUPERMEMORY_DATA_DIR = data

const cfg = {
  projectPath: '', pythonPath: 'python', profile: '', userId: '',
  topK: 5, timeoutMs: 120000, debugTiming: false,
}

function cleanup(dir) {
  // Windows 上 python 刚被 kill 时句柄可能还没释放；重试几次，别让冒烟本身报假红。
  for (let i = 0; i < 8; i++) {
    try {
      rmSync(dir, { recursive: true, force: true })
      return
    } catch (err) {
      if (i === 7) throw err
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 200)
    }
  }
}

let failed = false
try {
  const run = createRunner(() => cfg)

  const status = await run(['status'], { timeoutMs: 60000 })
  assert.match(status.stdout, /LLM:/, 'status 应返回后端状态')
  console.log('✓ runner status')

  const add = await run(
    ['add', '记住：用户喜欢在测试环境使用纯离线记忆库', '--no-llm', '--type', 'preference'],
    { timeoutMs: 60000 },
  )
  assert.match(add.stdout, /情景记忆已写入/, 'add 应写入情景记忆')
  console.log('✓ runner add')

  const retrieve = await run(['retrieve', '用户喜欢什么', '--top-k', '3'], { timeoutMs: 60000 })
  assert.match(retrieve.stdout, /episodic|semantic/, 'retrieve 应返回命中')
  console.log('✓ runner retrieve')

  const bridge = createMemoryBridge(() => cfg)
  try {
    // 同 tick 三并发：旧实现会让第一个请求永远 pending。
    const [overview, facts, episodes] = await Promise.all([
      bridge.request('overview', {}),
      bridge.request('facts', { limit: 3 }),
      bridge.request('episodes', { limit: 3 }),
    ])
    assert.ok(overview.overview?.db?.path, 'overview 应返回数据库路径')
    assert.ok(Array.isArray(facts.items), 'facts 应返回数组')
    assert.ok(Array.isArray(episodes.items), 'episodes 应返回数组')
    assert.ok(overview.overview.db.path.startsWith(data), '数据应写到临时目录，不能写进插件包')
    console.log('✓ bridge concurrent requests')
  } finally {
    bridge.dispose()
  }

  await delay(300)
} catch (err) {
  failed = true
  console.error('✗ managed backend smoke failed')
  console.error(err)
} finally {
  try { cleanup(data) } catch (err) {
    console.error('临时目录清理失败（不影响结论）：', err.message)
  }
}

if (failed) process.exitCode = 1
