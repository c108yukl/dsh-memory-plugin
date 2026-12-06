/**
 * 注入门槛的端到端验证（真起 Python，走真实上游 injector）。
 *
 * 为什么需要这个脚本：单测只能证明「参数传对了、异常降级了」，
 * 证明不了「门槛调得对不对」。而门槛这件事的判据是两组数字：
 *   1. 该注入的 16 道题，答案事实还在正文里（假阴性）
 *   2. 不该注入的 8 道题，一条都别塞进来（假阳性）
 * 只看一边都会调歪 —— 只看 (1) 会把门槛放到形同虚设，只看 (2) 会一刀切死。
 *
 * 跑法：$env:PYTHONIOENCODING="utf-8"; node test/integration-recall-gate.mjs
 */
import { createRunner } from '../lib/runner.js'
import { injectViaUpstream } from '../lib/inject-bridge.js'
import { condenseRecall } from '../lib/recall-text.js'
import { QUESTIONS } from './eval-questions.mjs'

const PROJECT = process.env.MEMAGENT_PROJECT
if (!PROJECT) throw new Error('MEMAGENT_PROJECT 必须指向独立评测库')
const cfg = {
  projectPath: PROJECT, pythonPath: process.env.MEMAGENT_PYTHON || 'python',
  profile: process.env.MEMAGENT_PROFILE || '', userId: process.env.MEMAGENT_USER || '',
  timeoutMs: 120000,
  chatBaseUrl: '', chatModel: '', chatApiKey: '',
  maintenanceBaseUrl: '', maintenanceModel: '', maintenanceApiKey: '',
  embedBaseUrl: '', embedModel: '', embedApiKey: '',
  decisionBaseUrl: '', decisionModel: '', decisionApiKey: '',
}
const run = createRunner(() => cfg)

// 与 Desktop 实际配置一致的默认阈值
const GATE = {
  topK: 20,
  maxChars: 2400,   // 与 index.js 一致：上游放宽，真正的预算在本插件的 condenseRecall
  minVec: 0.55,
  minSkillCoverage: 0.3,
}

/** 判定：顶层并列＝任一出现；嵌套数组＝组内全含 */
const norm = (s) => String(s || '').toLowerCase().replace(/\s+/g, '')
const has = (body, expect) => {
  const b = norm(body)
  return expect.some((item) => (Array.isArray(item)
    ? item.every((x) => b.includes(norm(x)))
    : b.includes(norm(item))))
}

const IRRELEVANT = [
  '今天天气怎么样？',
  '帮我写一个快排',
  '给我讲个笑话',
  '推荐一部好看的电影',
  '北京是哪个国家的首都？',
  '怎么提高英语口语？',
  '1+1 等于几',
  '把这段话翻译成英文：hello world',
]

let pass = 0
let fail = 0
const check = (ok, label, detail = '') => {
  if (ok) { pass++; console.log(`  PASS  ${label}`) }
  else { fail++; console.log(`  FAIL  ${label}${detail ? ' — ' + detail : ''}`) }
}

console.log(`\n=== 第一层：该命中的 ${QUESTIONS.length} 道题，答案事实必须还在正文里 ===`)
// 注意：index.js 的 recallStep 在 retrieveText 之后还要走 condenseRecall，
// 这里必须同样走一遍 —— 否则测的是「上游给了什么」，不是「模型真正看到什么」。
let missed = []
for (const item of QUESTIONS) {
  const r = await injectViaUpstream(run, { ...GATE, query: item.q })
  const body = condenseRecall(r.context, 5)
  const ok = has(body, item.expect)
  if (!ok) missed.push(item.topic)
  console.log(`  ${ok ? '✓' : '✗'} ${String(item.topic).padEnd(14)} kept=${String(r.injectedCount).padStart(2)} len=${String(body.length).padStart(3)}`)
}
// 门槛的代价：允许漏 1 道（上游检索排序本身的缺陷不在门槛层）
check(missed.length <= 1, `召回覆盖 ${QUESTIONS.length - missed.length}/${QUESTIONS.length}（允许漏 1）`, `漏: ${missed.join(', ')}`)

console.log(`\n=== 第二层：${IRRELEVANT.length} 道无关题，不该塞任何东西进来 ===`)
let junkTotal = 0
let junkDetail = []
for (const q of IRRELEVANT) {
  const r = await injectViaUpstream(run, { ...GATE, query: q })
  const body = condenseRecall(r.context, 5)
  const n = body.split('\n').filter(Boolean).length
  if (n > 0) {
    junkTotal += n
    junkDetail.push(`${q}→${n}条/${body.length}字`)
  }
  console.log(`  ${n === 0 ? '✓ 干净' : '✗ 残留 ' + n}  ${q}  len=${body.length}`)
}
check(junkTotal === 0, `无关题零注入（实际残留 ${junkTotal} 条）`, junkDetail.join('; '))

console.log(`\n=== 第三层：门槛关闭时必须能复现旧行为（说明门槛确实起作用，而不是碰巧为空）===`)
const probe = '1+1 等于几'
const gated = await injectViaUpstream(run, { ...GATE, query: probe })
const ungated = await injectViaUpstream(run, { ...GATE, query: probe, minVec: undefined, minSkillCoverage: undefined })
check(ungated.injectedCount > gated.injectedCount,
  `关闭门槛时注入更多（开=${gated.injectedCount} 关=${ungated.injectedCount}）`)

console.log(`\n${'='.repeat(64)}\n通过 ${pass} / 失败 ${fail}`)
process.exit(fail === 0 ? 0 : 1)
