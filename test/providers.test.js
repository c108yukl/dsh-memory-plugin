/**
 * lib/providers.js 的行為鎖定測試。
 *
 * 這裡的東西一旦壞，症狀都很隱蔽：
 *  - 憑證解析錯段落（records 當 refs）→ 拿著登錄態去當 API Key，401 但頁面顯示「有 key」
 *  - 會話頭拼錯 → Go 網關按匿名流量限流，測試卻可能因為 /models 探測而「看起來正常」
 *  - 預設寫錯通道 → 嵌入通道被指到 Go（沒有 /embeddings），召回直接退化成 hash
 * 所以用純函數 + 臨時憑證文件把規則釘死，不碰真實 ~/.dsh。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import {
  isOpenCodeUrl, openCodeHeaders, PROVIDER_PRESETS, readDshCredential,
  OPENCODE_GO_BASE, OPENCODE_GO_MODEL,
} from '../lib/providers.js'

function withCredFile(content, fn) {
  const dir = mkdtempSync(join(tmpdir(), 'ma-cred-'))
  const file = join(dir, '.credentials.yaml')
  try {
    writeFileSync(file, content, 'utf8')
    return fn(file)
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
}

const SAMPLE = `version: 1
refs:
  DEEPSEEK_API_KEY: sk-deepseek
  OPENCODE_GO_API_KEY: oc_sk_from_refs
records:
  OPENCODE_GO_API_KEY: "not-a-key"
  client-connection/browser-session:
    token: abc
`

test('readDshCredential 只读 refs 段，不把 records 当 key', () => {
  withCredFile(SAMPLE, (file) => {
    const r = readDshCredential('OPENCODE_GO_API_KEY', { env: {}, file })
    assert.deepEqual(r, { key: 'oc_sk_from_refs', source: 'credentials' })
  })
})

test('readDshCredential：环境变量优先于凭证文件', () => {
  withCredFile(SAMPLE, (file) => {
    const r = readDshCredential('OPENCODE_GO_API_KEY', {
      env: { OPENCODE_GO_API_KEY: 'oc_sk_from_env' }, file,
    })
    assert.deepEqual(r, { key: 'oc_sk_from_env', source: 'env' })
  })
})

test('readDshCredential：文件不存在/键不存在都返回空且不抛错', () => {
  const missing = readDshCredential('OPENCODE_GO_API_KEY', {
    env: {}, file: join(tmpdir(), 'definitely-not-here', '.credentials.yaml'),
  })
  assert.deepEqual(missing, { key: '', source: '' })

  withCredFile(SAMPLE, (file) => {
    assert.deepEqual(readDshCredential('NO_SUCH_KEY', { env: {}, file }),
      { key: '', source: '' })
  })
})

test('isOpenCodeUrl 只认 opencode.ai 的推理网关', () => {
  assert.equal(isOpenCodeUrl(OPENCODE_GO_BASE), true)
  assert.equal(isOpenCodeUrl('https://opencode.ai/inference/openai/v1'), true)
  assert.equal(isOpenCodeUrl('https://opencode.ai/v1'), false)
  assert.equal(isOpenCodeUrl('https://api.siliconflow.cn/v1'), false)
  assert.equal(isOpenCodeUrl('http://127.0.0.1:8787/v1'), false)
  assert.equal(isOpenCodeUrl(''), false)
  assert.equal(isOpenCodeUrl('not a url'), false)
})

test('openCodeHeaders：非 Go 网关返回空对象', () => {
  assert.deepEqual(openCodeHeaders('https://api.deepseek.com/v1', 'desktop', 'yuyu'), {})
})

test('openCodeHeaders：会话 id 按 profile/user 拼且稳定', () => {
  const a = openCodeHeaders(OPENCODE_GO_BASE, 'desktop', 'yuyu')
  const b = openCodeHeaders(OPENCODE_GO_BASE, 'desktop', 'yuyu')
  assert.deepEqual(a, b)
  assert.equal(a['x-opencode-session'], 'dsh-supermemory-plugin:desktop:yuyu')
  const manifest = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))
  assert.equal(a['user-agent'].split(' ')[0], `${manifest.name}/${manifest.version}`)

  const bare = openCodeHeaders(OPENCODE_GO_BASE)
  assert.equal(bare['x-opencode-session'], 'dsh-supermemory-plugin')
})

test('OpenCode Go 预设只覆盖主对话 + 维护，模型是 deepseek-v4.1-flash', () => {
  const preset = PROVIDER_PRESETS['opencode-go']
  assert.ok(preset, '缺少 opencode-go 预设')
  assert.equal(preset.baseUrl, OPENCODE_GO_BASE)
  assert.equal(preset.model, OPENCODE_GO_MODEL)
  assert.deepEqual(preset.channels, ['chat', 'maintenance'])
  assert.equal(preset.credential, 'OPENCODE_GO_API_KEY')
  // 嵌入与决策绝不能出现在预设通道里：Go 没有 /embeddings，也没有 SystemOne
  assert.ok(!preset.channels.includes('embed'))
  assert.ok(!preset.channels.includes('decision'))
})
