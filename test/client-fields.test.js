/**
 * 设置页字段名与 Config 的交叉校验。
 *
 * client.js 是手写 `createElement` 的非 ESM 脚本，本机又拿不到 React（DSH 运行时外没有），
 * 没法真渲染。但它最容易犯的错不是渲染，而是**字段名打错**：
 *   `save({ autoRecallMInVec: 0.6 })`  → 保存请求进了白名单校验，报「没有可写入的字段」
 *   `cfg.autoRecallMInVec`             → 输入框永远显示空，用户以为没保存
 * 这两类错都只在「用户打开设置页并点保存」时才暴露，而那时候你并不在看日志。
 *
 * 所以退一步做静态校验：把 client.js 里出现的所有 cfg 字段引用与写回字段名
 * 跟 Config 的声明一一对照。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'
import { Config } from '../index.js'

const DIR = join(dirname(fileURLToPath(import.meta.url)), '..')
const CLIENT = readFileSync(join(DIR, 'client.js'), 'utf8')

const FIELDS = new Set(Object.keys(Config({})))

/** 写回：save({ x: ... }) 与 setLocal('x', ...) */
function writeTargets() {
  const out = new Set()
  for (const m of CLIENT.matchAll(/save\(\{\s*([A-Za-z][A-Za-z0-9]*)\s*:/g)) out.add(m[1])
  for (const m of CLIENT.matchAll(/setLocal\(\s*'([A-Za-z][A-Za-z0-9]*)'/g)) out.add(m[1])
  return [...out]
}

/** 读取：cfg.x */
function readTargets() {
  const out = new Set()
  for (const m of CLIENT.matchAll(/\bcfg\.([A-Za-z][A-Za-z0-9]*)/g)) out.add(m[1])
  return [...out]
}

test('设置页写回的每个字段都在 Config 里', () => {
  const bad = writeTargets().filter((k) => !FIELDS.has(k))
  assert.deepEqual(bad, [], `client.js 往这些不存在的字段写：${bad.join(', ')}（保存会报「没有可写入的字段」）`)
})

test('设置页读取的每个字段都在 Config 里', () => {
  // 这条会抓到「拼写错一个字母 → 输入框永远空」
  const bad = readTargets().filter((k) => !FIELDS.has(k))
  assert.deepEqual(bad, [], `client.js 读了这些不存在的字段：${bad.join(', ')}（页面会显示 undefined）`)
})

test('模型密钥由用户显式保存，空白不会覆盖已配置密钥', () => {
  assert.match(CLIENT, /apiKey: ''/)
  assert.match(CLIENT, /if \(value !== defaults\[field\]\.trim\(\)\)/)
  assert.match(CLIENT, /onClick: \(\) => saveAndTest\(key, patch\)/)
  assert.doesNotMatch(CLIENT, /onBlur:[^\n]+ApiKey/)
})

test('已删除的 autoRecallQuery 不再出现在设置页/Config', () => {
  assert.equal(CLIENT.includes('autoRecallQuery'), false, '设置页仍引用已删除字段')
  assert.equal(FIELDS.has('autoRecallQuery'), false, 'Config 仍保留已删除字段')
})

test('门槛三个字段在设置页里既可读也可写', () => {
  // 2026-11-03 加的三个字段最初只进了 Config 和白名单，没有 UI —— 这条守着别再漏
  for (const k of ['autoRecallGate', 'autoRecallMinVec', 'autoRecallMinSkillCoverage']) {
    assert.ok(readTargets().includes(k), `设置页没有读 ${k}，用户看不到当前值`)
    assert.ok(writeTargets().includes(k), `设置页不能写 ${k}，用户改不了`)
  }
})

/**
 * 取出所有 `'data-ma-h'` 后面紧跟的那个分组标题文本。
 *
 * 两个坑：
 *   1. 要配平的选项对象在 `'data-ma-h'` **之前**就开括号了，往后找 `{` 会找到一个无关的对象
 *   2. 危险区那个标题里还嵌了 `style: { color: … }`，所以必须真配平、不能用 `[^}]*`
 */
function sectionHeads() {
  const heads = []
  for (const m of CLIENT.matchAll(/'data-ma-h':/g)) {
    // 往前找这个选项对象的开括号
    const open = CLIENT.lastIndexOf('{', m.index)
    if (open === -1) continue
    let depth = 0
    let j = open
    for (; j < CLIENT.length; j++) {
      if (CLIENT[j] === '{') depth++
      else if (CLIENT[j] === '}') { depth--; if (depth === 0) break }
    }
    const after = /^\s*,\s*'([^']*)'/.exec(CLIENT.slice(j + 1))
    if (after) heads.push(after[1])
  }
  return heads
}

test('设置页每个分组标题都非空', () => {
  const heads = sectionHeads()
  assert.ok(heads.length >= 10, `分组标题只解析到 ${heads.length} 个，预期至少 10 个`)
  const empty = heads.filter((s) => !s.trim())
  assert.deepEqual(empty, [], `存在空的分组标题（共 ${heads.length} 个分组）`)
})

test('写回字段的类型与 Config 声明不冲突（数字字段别写成字符串）', () => {
  // 典型错法：把 number 字段的 input 值直接 save 成字符串，schema 校验不过
  for (const m of CLIENT.matchAll(/save\(\{\s*([A-Za-z][A-Za-z0-9]*)\s*:\s*([^,}]+)/g)) {
    const [, key, value] = m
    const isNumberField = /Min|Max|TopK|Top|Ms|K$/.test(key)
    if (!isNumberField) continue
    assert.ok(
      /Number\(|Math\.|\|\|\s*\d|^\s*\d/.test(value),
      `${key} 是数字字段，但写回的值是 \`${value.trim()}\`（可能把字符串塞进了 number schema）`,
    )
  }
})
