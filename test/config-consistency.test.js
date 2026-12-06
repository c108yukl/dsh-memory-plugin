/**
 * 三方一致性：`Config` 声明 / `read()` 暴露 / `/config` POST 白名单。
 *
 * 为什么值得单独一个测试文件：这三处不同步的后果都是**静默**的，报错信息不会指向真凶 ——
 *   Config 有、read 没有   → 运行时该字段是 undefined，静默走错分支
 *   read 引用 Config 没声明 → config.xxx.get() 抛 TypeError，整个 apply 崩溃（插件直接不激活）
 *   白名单里没有            → 设置页保存报「没有可写入的字段」，还不说缺哪一项
 *
 * 这原先是我手敲的一段 node -e 自检，每次改 Config 都要手动跑一遍。
 * 而且那段脚本还踩过坑：`read` 是箭头函数 `const read = () => ({...})`，
 * 按 `function read()` 去找会得 -1、把所有字段都误报成「read 里没有」。
 * 与其靠记忆，不如让测试守着。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'
import { Config } from '../index.js'

const SRC = readFileSync(join(dirname(fileURLToPath(import.meta.url)), '..', 'index.js'), 'utf8')

/** Config 里声明的字段名（传空对象让每个字段取默认值） */
function declaredKeys() {
  return Object.keys(Config({}))
}

/** `/config` POST 里 allowed 白名单的字段名 */
function allowedKeys() {
  const at = SRC.indexOf('const allowed')
  assert.ok(at > 0, '找不到 allowed 白名单，可能被改名了 —— 这个测试需要跟着改')
  const end = SRC.indexOf(']', at)
  assert.ok(end > at, 'allowed 白名单没有闭合方括号')
  return [...SRC.slice(at, end).matchAll(/'([A-Za-z][A-Za-z0-9]*)'/g)].map((m) => m[1])
}

/** `read()` 返回对象的字段名 */
function readKeys() {
  const at = SRC.indexOf('const read = () => ({')
  assert.ok(at > 0, '找不到 `const read = () => ({`，可能被改名了 —— 这个测试需要跟着改')
  const end = SRC.indexOf('})', at)
  assert.ok(end > at, 'read() 的返回对象没有闭合')
  return [...SRC.slice(at, end).matchAll(/^\s{4}([A-Za-z][A-Za-z0-9]*): config\./gm)].map((m) => m[1])
}

test('三方字段数量一致', () => {
  const d = declaredKeys()
  assert.equal(allowedKeys().length, d.length, '白名单字段数与 Config 不一致')
  assert.equal(readKeys().length, d.length, 'read() 字段数与 Config 不一致')
})

test('Config 声明的每个字段，read() 都要暴露', () => {
  const missing = declaredKeys().filter((k) => !readKeys().includes(k))
  assert.deepEqual(missing, [], `read() 少了这些字段：${missing.join(', ')}（运行时会得到 undefined，静默走错分支）`)
})

test('Config 声明的每个字段，白名单都要放行', () => {
  const missing = declaredKeys().filter((k) => !allowedKeys().includes(k))
  assert.deepEqual(missing, [], `白名单少了这些字段：${missing.join(', ')}（设置页保存会报「没有可写入的字段」）`)
})

test('白名单与 read() 里不能有 Config 未声明的字段', () => {
  // 这类字段一旦出现，read() 里那行 config.xxx.get() 会抛 TypeError，整个 apply 挂掉
  const ghostAllowed = allowedKeys().filter((k) => !declaredKeys().includes(k))
  const ghostRead = readKeys().filter((k) => !declaredKeys().includes(k))
  assert.deepEqual(ghostAllowed, [], `白名单里有 Config 未声明的字段：${ghostAllowed.join(', ')}`)
  assert.deepEqual(ghostRead, [], `read() 里有 Config 未声明的字段：${ghostRead.join(', ')}（apply 会崩）`)
})

test('没有重复字段', () => {
  for (const [name, keys] of [['Config', declaredKeys()], ['allowed', allowedKeys()], ['read', readKeys()]]) {
    const dup = keys.filter((k, i) => keys.indexOf(k) !== i)
    assert.deepEqual(dup, [], `${name} 里有重复字段：${dup.join(', ')}`)
  }
})

test('相关性门槛的三个字段都在（2026-11-03 加）', () => {
  // 这三个少一个，注入门槛就会静默失效：要么不收紧、要么保存不了
  for (const k of ['autoRecallGate', 'autoRecallMinVec', 'autoRecallMinSkillCoverage']) {
    assert.ok(declaredKeys().includes(k), `Config 缺 ${k}`)
    assert.ok(readKeys().includes(k), `read() 缺 ${k}`)
    assert.ok(allowedKeys().includes(k), `白名单缺 ${k}`)
  }
})

test('门槛默认值符合标定结论', () => {
  const c = Config({})
  assert.equal(c.autoRecallGate.get(), true, '门槛默认应开启')
  assert.equal(c.autoRecallMinVec.get(), 0.55, '向量阈值标定值是 0.55')
  assert.equal(c.autoRecallMinSkillCoverage.get(), 0.3, '技能覆盖率标定值是 0.3')
})

test('所有字段都是 volatile（否则设置页改完不生效）', () => {
  // Volatile 是 DSH 的约定：不 volatile 的字段不会触发 loader/volatile-update，改完要重启
  const body = SRC.slice(SRC.indexOf('export const Config'), SRC.indexOf('export function apply'))
  // 字段声明可以跨多行（带注释的字段基本都跨行），所以要按「下一处同缩进的 `名字: z.`」切片
  const starts = [...body.matchAll(/^ {2}([A-Za-z][A-Za-z0-9]*): z\./gm)]
  assert.ok(starts.length > 0, '没解析到任何字段声明')
  const plain = []
  for (let i = 0; i < starts.length; i++) {
    const from = starts[i].index
    const to = i + 1 < starts.length ? starts[i + 1].index : body.length
    if (!body.slice(from, to).includes(".extra('volatile', true)")) plain.push(starts[i][1])
  }
  assert.deepEqual(plain, [], `这些字段没有 .extra('volatile', true)：${plain.join(', ')}`)
})
