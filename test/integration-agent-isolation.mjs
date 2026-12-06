import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout as delay } from 'node:timers/promises'

import { apply, Config } from '../index.js'
import { createRunner } from '../lib/runner.js'

const scratch = fileURLToPath(new URL('../.tmp/', import.meta.url))
mkdirSync(scratch, { recursive: true })
const data = mkdtempSync(join(scratch, 'recall-integration-'))
Object.assign(process.env, {
  SUPERMEMORY_DATA_DIR: data,
  TMPDIR: data, TMP: data, TEMP: data,
  MEMAGENT_LOCAL_EMBED: '0', MEMAGENT_LOCAL_LLM: '0',
  MEMAGENT_CLOUD_API_KEY: '', MEMAGENT_CLOUD_EMBED_API_KEY: '',
  MEMAGENT_USER: '', MEMAGENT_PROFILE: '',
})
const cfg = {
  enabled: true, projectPath: '', pythonPath: process.env.MEMAGENT_PYTHON || 'python',
  registerTools: false, injectPrompt: false, registerSkill: false, exposeHttp: false,
  autoRecall: true, autoRecallTopK: 5, autoRecallMinVec: 0.85,
}
const run = createRunner(() => cfg)
const blank = '（记忆库本轮暂无相关内容）'

function mount() {
  const contexts = []
  const hooks = new Map()
  const cleanup = []
  const services = {
    systemPrompt: { context: (entry) => contexts.push(entry) },
    tools: {},
  }
  const ctx = {
    ...services,
    get: (name, fallback) => services[name] || fallback,
    inject: (_deps, install) => { install(services) },
    on: (event, handler) => { hooks.set(event, handler); return () => hooks.delete(event) },
    effect: (activate) => cleanup.push(activate()),
  }
  apply(ctx, Config(cfg))
  const context = contexts.find((entry) => entry.name === 'memory-agent-recall')
  const preStep = hooks.get('agent/pre-step')
  assert.ok(context && preStep)
  const text = (agent) => context.text({ scope: agent })
  return {
    text,
    async turn(agent, query) {
      const messages = [{ role: 'user', content: [{ type: 'text', text: query }] }]
      await preStep({ agent }, async () => ({ kind: 'enter', messages }))
      return text(agent)
    },
    dispose() { for (const dispose of cleanup) dispose() },
  }
}

function snapshot() {
  const program = [
    'import hashlib, pathlib, sqlite3, sys',
    'uri = pathlib.Path(sys.argv[1]).as_uri() + "?mode=ro"',
    'with sqlite3.connect(uri, uri=True) as db:',
    '    print(hashlib.sha256(chr(10).join(db.iterdump()).encode()).hexdigest())',
  ].join('\n')
  return execFileSync(cfg.pythonPath, ['-c', program, join(data, 'memory.db')], { encoding: 'utf8' }).trim()
}

const a = { id: 'test-a' }
const b = { id: 'test-b' }
const textA = '我使用紫色沙漏做专注计时'
const textB = '我喜欢白桃乌龙茶'
const mounted = []

try {
  await run(['init'])
  const app = mount()
  mounted.push(app)
  const empty = snapshot()
  assert.equal(await app.turn(a, '空库中的纪念地点是什么'), blank)
  assert.equal(snapshot(), empty, '空召回不会写入审计或访问记录')

  for (const text of [textA, textB]) {
    await run(['add', text, '--type', 'preference_statement', '--no-llm'])
  }
  const written = snapshot()
  const [foundA, foundB] = await Promise.all([app.turn(a, textA), app.turn(b, textB)])
  assert.match(foundA, /紫色沙漏/)
  assert.doesNotMatch(foundA, /白桃乌龙茶/)
  assert.match(foundB, /白桃乌龙茶/)
  assert.doesNotMatch(foundB, /紫色沙漏/)
  assert.equal(app.text(a), foundA)
  assert.equal(app.text(b), foundB)
  assert.equal(snapshot(), written, '自动召回不会更改证据、强度或 VCS')

  const second = mount()
  mounted.push(second)
  assert.equal(second.text(a), blank, '新插件实例没有旧实例的提示词')
  assert.equal(await app.turn(a, 'zzzzqqqqxxxx'), blank, '无关问句不回退到通用画像或上一轮')
  assert.equal(app.text(b), foundB)

  await run(['add', '我使用蓝色沙漏做专注计时', '--type', 'preference_statement', '--no-llm'])
  const changed = await app.turn(a, '我使用蓝色沙漏做专注计时')
  assert.match(changed, /蓝色沙漏/, '常驻桥可见其他进程新写入的记忆')
  console.log('✓ 自动召回离线集成：命中、弃答、串话隔离、零写回、跨进程更新')
} finally {
  for (const app of mounted.reverse()) app.dispose()
  await delay(350)
  rmSync(data, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
}
