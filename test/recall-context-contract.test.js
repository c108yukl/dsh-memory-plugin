/**
 * test/recall-context-contract.test.js —— 召回上下文契约（task-11 召回端质量）
 *
 * 同一个文件锁两侧契约：
 * 1) 前端 lib/recall-text.js：长粘贴时检索 query 保留头 + 尾（问题常在末尾），
 *    不再只 slice(0, 500) 丢查询意图；噪音过滤仍在截断之前生效。
 * 2) 后端 backend/memagent/retrieval/ranker.py：溯源时间改用 last_verified_at
 *    （为空如实显示「验证时间未知」，绝不回退 valid_from 冒充验证时间）；
 *    build_context 预算优先保最高分命中（正文可截断，来源/条件保留）；
 *    注入 / 被预算跳过及原因可区分（injected 只表示写进提示词，不是模型采纳）。
 *
 * 为什么 Python 侧也从 node:test 跑：本任务写域只含这一个测试文件（pytest 目录
 * 不在写域内），用一次 python -c 探针跨层验证真实实现，避免「JS 测试绿、
 * Python 行为没人测」。python 不可用时整组 skip，不静默假绿。
 *
 * 跑法：node --test test/recall-context-contract.test.js
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { USER_TEXT_MAX, clipUserText, userTextOf } from '../lib/recall-text.js'

const BACKEND_DIR = fileURLToPath(new URL('../backend', import.meta.url))
const PYTHON = process.env.MEMAGENT_PYTHON || 'python'
const ELLIPSIS = '\n…\n'

const um = (...texts) => [{ role: 'user', content: texts.map((text) => ({ type: 'text', text })) }]

/* ────────────────────── 前端：lib/recall-text.js ────────────────────── */

test('长日志 + 末尾问题：query 同时保留开头背景与末尾问题', () => {
  const logLines = Array.from({ length: 80 }, (_, i) =>
    '2026-11-29 10:00:' + String(i).padStart(2, '0')
    + ' ERROR connect failed 127.0.0.1:8788 retry=' + i)
  const question = '以上是构建日志。最后想问：我的机械革命笔记本显卡是什么型号？'
  const text = logLines.join('\n') + '\n' + question
  assert.ok(text.length > 2000, '用例本身要足够长（旧实现必然截掉问题）')
  assert.ok(!text.slice(0, USER_TEXT_MAX).includes('显卡是什么型号'),
    '前置条件：旧的 slice(0, 500) 确实看不到问题')

  const q = userTextOf(um(text))
  assert.ok(q.length <= USER_TEXT_MAX, 'query 长度必须仍受限，不能把整段日志塞进检索')
  assert.equal(q.length, USER_TEXT_MAX)
  assert.ok(q.includes('显卡是什么型号'), '末尾的问题必须完整进入 query')
  assert.ok(q.includes(question), '末句应完整保留，而不是从半句开始')
  assert.ok(q.includes(logLines[0].slice(0, 24)), '开头背景也要保留（不是只取末尾）')
  assert.ok(q.includes(ELLIPSIS), '中间省略要有明确标记')
  assert.notEqual(q, text.slice(0, USER_TEXT_MAX), '不能退回旧的只保开头行为')
})

test('clipUserText：尾部对齐到完整句子，不从半句开始', () => {
  // 400 个「开」+ 40 个「甲」+「。」+ 300 个「乙」：
  // 尾部预算起点落在「乙」段前 3 个字，完整句子对齐应回到「。」之后。
  const s = '开'.repeat(400) + '甲'.repeat(40) + '。' + '乙'.repeat(300)
  const out = clipUserText(s)
  assert.equal(out.length, USER_TEXT_MAX)
  assert.ok(out.startsWith('开'), '头部仍然保留')
  const tail = out.slice(out.indexOf(ELLIPSIS) + ELLIPSIS.length)
  assert.equal(tail, '乙'.repeat(300), '尾部应从「。」之后开始，不能把上一句切成半句')
})

test('clipUserText：没有句读的长单行同样「头 + 尾」，结论不丢', () => {
  const s = 'H'.repeat(1200) + '最终结论：选A'
  const out = clipUserText(s)
  assert.equal(out.length, USER_TEXT_MAX)
  assert.ok(out.startsWith('H'.repeat(50)), '开头要保留')
  assert.ok(out.endsWith('最终结论：选A'), '末尾结论必须完整保留')
  assert.ok(out.includes(ELLIPSIS))
})

test('clipUserText / userTextOf：短消息逐字符不变（不引入省略号）', () => {
  for (const text of ['', '嗯', '我的显卡是什么型号', 'x'.repeat(USER_TEXT_MAX), 'a。b！c？']) {
    assert.equal(clipUserText(text), text)
  }
  assert.equal(userTextOf(um('短问题')), '短问题')
})

test('userTextOf：长运行时上下文 / 技能目录仍先被噪音过滤，不因截断漏网', () => {
  const runtime = 'Current runtime context. This snapshot supersedes earlier ones.\n'
    + '日志'.repeat(800)
  assert.equal(userTextOf(um(runtime)), '')
  assert.equal(userTextOf(um('<system-reminder>' + 'x'.repeat(1200) + '</system-reminder>')), '')
})

test('userTextOf：长粘贴在前、最后一条短发言在后 -> 仍取最后一条', () => {
  const messages = [
    ...um('日志'.repeat(500)),
    { role: 'assistant', content: [{ type: 'text', text: '好' }] },
    ...um('最后的问题：内存多大？'),
  ]
  assert.equal(userTextOf(messages), '最后的问题：内存多大？')
})

/* ────────────────────── 后端：ranker.py 真实实现（python 探针） ────────────────────── */

/* python 探针本身（跨层契约的唯一可执行实现） */
const PY_CONTRACT = [
  "import json, os, sys",
  "from datetime import datetime, timezone",
  "",
  "sys.path.insert(0, os.getcwd())",
  "",
  "from memagent.core import EpisodicMemory, RetrievalHit, SemanticFact",
  "from memagent.core.clock import now_ts",
  "from memagent.retrieval.ranker import build_context, inject_provenance, provenance_suffix",
  "",
  "",
  "def iso(ts):",
  "    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec=\"seconds\")",
  "",
  "",
  "now = now_ts()",
  "",
  "",
  "class _Rows:",
  "    def __init__(self, rows):",
  "        self._rows = rows",
  "",
  "    def get(self, row_id):",
  "        return self._rows.get(row_id)",
  "",
  "",
  "class FakeStore:",
  "    def __init__(self, semantic=None, episodic=None):",
  "        self.semantic = _Rows(semantic or {})",
  "        self.episodic = _Rows(episodic or {})",
  "",
  "",
  "out = {}",
  "",
  "# 1) semantic：验证时间优先 last_verified_at；valid_from 是 2020 也不能冒充",
  "recent = SemanticFact(id=1, entity=\"user\", relation=\"prefers\", value=\"要点式回答\",",
  "                      confidence=0.9, evidence_count=3,",
  "                      valid_from=\"2020-01-01T00:00:00+00:00\",",
  "                      last_verified_at=iso(now - 9 * 86400))",
  "hit = RetrievalHit(kind=\"semantic\", id=1, text=\"[user] prefers 要点式回答\", score=0.91)",
  "inject_provenance(hit, FakeStore(semantic={1: recent}))",
  "out[\"recent_days\"] = hit.meta.get(\"days_since_valid\")",
  "out[\"recent_suffix\"] = provenance_suffix(hit)",
  "out[\"recent_unknown\"] = bool(hit.meta.get(\"verified_unknown\"))",
  "",
  "# 2) legacy：last_verified_at 为空 -> 验证时间未知，不回退 valid_from、不标 stale",
  "legacy = SemanticFact(id=2, entity=\"user\", relation=\"prefers\", value=\"旧的偏好\",",
  "                      confidence=0.8, evidence_count=2,",
  "                      valid_from=\"2020-01-01T00:00:00+00:00\", last_verified_at=\"\")",
  "hit2 = RetrievalHit(kind=\"semantic\", id=2, text=\"[user] prefers 旧的偏好\", score=0.7)",
  "store2 = FakeStore(semantic={2: legacy})",
  "inject_provenance(hit2, store2)",
  "out[\"legacy_days\"] = hit2.meta.get(\"days_since_valid\")",
  "out[\"legacy_unknown\"] = bool(hit2.meta.get(\"verified_unknown\"))",
  "out[\"legacy_stale\"] = bool(hit2.meta.get(\"stale\"))",
  "out[\"legacy_suffix\"] = provenance_suffix(hit2)",
  "out[\"legacy_ctx\"] = build_context([hit2], max_chars=800, store=store2)",
  "",
  "# 3) episodic：仍按 created_at",
  "episode = EpisodicMemory(id=5, summary=\"很久前的经历\",",
  "                         created_at=iso(now - 200 * 86400), importance=0.5)",
  "hit3 = RetrievalHit(kind=\"episodic\", id=5, text=\"很久前的经历\", score=0.6)",
  "inject_provenance(hit3, FakeStore(episodic={5: episode}))",
  "out[\"epi_days\"] = hit3.meta.get(\"days_since_valid\")",
  "out[\"epi_suffix\"] = provenance_suffix(hit3)",
  "",
  "# 4) 预算：长 top1 + 短 top2，top1 必须以截断形式出现且来源/条件不丢",
  "long_value = \"很长的结论。\" + \"中间细节\" * 300 + \"最终结论：选A。\"",
  "long_fact = SemanticFact(id=10, entity=\"user\", relation=\"env_state\", value=long_value,",
  "                         confidence=0.95, evidence_count=5,",
  "                         last_verified_at=iso(now - 2 * 86400))",
  "short_fact = SemanticFact(id=11, entity=\"user\", relation=\"prefers\", value=\"短事实\",",
  "                          confidence=0.7, evidence_count=1,",
  "                          last_verified_at=iso(now))",
  "store3 = FakeStore(semantic={10: long_fact, 11: short_fact})",
  "hit_long = RetrievalHit(kind=\"semantic\", id=10,",
  "                        text=\"[user] env_state \" + long_value, score=0.95)",
  "hit_short = RetrievalHit(kind=\"semantic\", id=11, text=\"[user] prefers 短事实\", score=0.5)",
  "collected = []",
  "diag = {}",
  "ctx = build_context([hit_long, hit_short], max_chars=800, store=store3,",
  "                    collected=collected, diagnostics=diag)",
  "out[\"budget_ctx_len\"] = len(ctx)",
  "out[\"budget_has_head\"] = \"很长的结论\" in ctx",
  "out[\"budget_has_tail\"] = \"最终结论\" in ctx",
  "out[\"budget_has_evidence\"] = \"证据×5\" in ctx",
  "out[\"budget_has_ellipsis\"] = \"…\" in ctx",
  "out[\"budget_top1_injected\"] = bool(hit_long.meta.get(\"injected\"))",
  "out[\"budget_top1_truncated\"] = bool(hit_long.meta.get(\"truncated\"))",
  "out[\"budget_top2_injected\"] = bool(hit_short.meta.get(\"injected\"))",
  "out[\"budget_top2_reason\"] = hit_short.meta.get(\"skip_reason\")",
  "out[\"budget_collected_ids\"] = [row.id for row in collected]",
  "out[\"budget_diag\"] = diag",
  "",
  "# 5) 预算小到连最小可用行都放不下：不注入半行残句",
  "hit_tiny = RetrievalHit(kind=\"semantic\", id=10,",
  "                        text=\"[user] env_state \" + long_value, score=0.95)",
  "tiny_diag = {}",
  "tiny_ctx = build_context([hit_tiny], max_chars=20, store=store3, diagnostics=tiny_diag)",
  "out[\"tiny_ctx\"] = tiny_ctx",
  "out[\"tiny_injected\"] = bool(hit_tiny.meta.get(\"injected\"))",
  "out[\"tiny_reason\"] = hit_tiny.meta.get(\"skip_reason\")",
  "out[\"tiny_diag\"] = tiny_diag",
  "",
  "# 6) 无 store：渲染向后兼容（不注入溯源），只留注入标记",
  "plain_hit = RetrievalHit(kind=\"semantic\", id=99, text=\"[user] prefers 无溯源\", score=0.42)",
  "out[\"nostore_ctx\"] = build_context([plain_hit], max_chars=800)",
  "out[\"nostore_has_unknown\"] = \"verified_unknown\" in plain_hit.meta",
  "short_hit = RetrievalHit(kind=\"working\", id=1, text=\"会话上下文\", score=0.5)",
  "out[\"normal_ctx\"] = build_context([short_hit], max_chars=800)",
  "",
  "print(json.dumps(out, ensure_ascii=False))",
].join('\n')

const HAS_PYTHON = (() => {
  try {
    execFileSync(PYTHON, ['-c', 'print(1)'], { stdio: 'ignore', timeout: 20000 })
    return true
  } catch {
    return false
  }
})()

let pyProbeError = ''
let report = null
if (HAS_PYTHON) {
  const dataDir = mkdtempSync(join(tmpdir(), 'supermemory-recall-contract-'))
  try {
    const stdout = execFileSync(PYTHON, ['-c', PY_CONTRACT], {
      cwd: BACKEND_DIR,
      encoding: 'utf8',
      timeout: 120000,
      env: {
        ...process.env,
        PYTHONIOENCODING: 'utf-8',
        PYTHONUTF8: '1',
        PYTHONDONTWRITEBYTECODE: '1',
        MEMAGENT_DATA_DIR: dataDir,
      },
    })
    const lines = stdout.trim().split(/\r?\n/).filter(Boolean)
    report = JSON.parse(lines[lines.length - 1])
  } catch (err) {
    const detail = err && err.stderr ? String(err.stderr) : String(err)
    pyProbeError = detail
  } finally {
    rmSync(dataDir, { recursive: true, force: true })
  }
}

function pyTest(name, fn) {
  test(name, {
    skip: HAS_PYTHON ? false : '本机没有可用的 python，跳过 Python 召回端契约',
  }, () => {
    assert.equal(pyProbeError, '', 'Python 契约探针执行失败：' + pyProbeError)
    assert.ok(report, 'Python 契约探针没有产出 JSON')
    fn(report)
  })
}

pyTest('ranker：semantic 溯源按 last_verified_at，valid_from 不冒充验证时间', (r) => {
  assert.ok(Number.isInteger(r.recent_days), '验证天数必须从 last_verified_at 算出')
  assert.ok(r.recent_days >= 8 && r.recent_days <= 10,
    '9 天前验证过应显示约 9 天，而不是 valid_from 的 2000+ 天：' + r.recent_days)
  assert.match(r.recent_suffix, /验证于\d+天前/)
  assert.ok(!r.recent_suffix.includes('2000'), '绝不能把 2020 年 valid_from 的天数当验证时间')
  assert.equal(r.recent_unknown, false)
})

pyTest('ranker：last_verified_at 为空 -> 「验证时间未知」，不回退 valid_from、不标久未验证', (r) => {
  assert.equal(r.legacy_days, null, '为空时不得伪造 days_since_valid（valid_from 不算）')
  assert.equal(r.legacy_unknown, true, '必须显式标记验证时间未知')
  assert.equal(r.legacy_stale, false, '未知不等于已过期，不能标 [久未验证]')
  assert.ok(r.legacy_suffix.includes('验证时间未知'))
  assert.ok(r.legacy_suffix.includes('证据×2'))
  assert.ok(!r.legacy_suffix.includes('验证于'), '不能出现「验证于」冒充验证时间')
  assert.ok(r.legacy_ctx.includes('验证时间未知'))
  assert.ok(!r.legacy_ctx.includes('验证于'))
})

pyTest('ranker：episodic 仍按 created_at 显示「发生于」', (r) => {
  assert.ok(Number.isInteger(r.epi_days) && r.epi_days >= 199 && r.epi_days <= 200,
    'episodic 必须按创建时间起算：' + r.epi_days)
  assert.match(r.epi_suffix, /^\(发生于\d+天前\)\[久未验证\]$/)
})

pyTest('build_context：长 top1 + 短 top2 时 top1 仍被注入（截断形式），来源/结论不丢', (r) => {
  assert.ok(r.budget_ctx_len <= 800)
  assert.equal(r.budget_ctx_len, 800, '截断形式应把预算用满，而不是把首条整条丢掉')
  assert.equal(r.budget_has_head, true, '正文头部要保留')
  assert.equal(r.budget_has_tail, true, '结论常在尾部，截断必须是头尾保留式')
  assert.equal(r.budget_has_evidence, true, '溯源（证据×5）不能被截断丢掉')
  assert.equal(r.budget_has_ellipsis, true, '截断要有省略标记')
  assert.equal(r.budget_top1_injected, true, '最相关命中必须真的进了上下文')
  assert.equal(r.budget_top1_truncated, true, '超长 top1 以截断形式出现')
  assert.deepEqual(r.budget_collected_ids, [10], 'collected 只收真正进了上下文的命中')
})

pyTest('build_context：诊断区分候选 / 实际注入 / 预算跳过及原因（不宣称模型采纳）', (r) => {
  const d = r.budget_diag
  assert.equal(d.candidates, 2)
  assert.equal(d.injected, 1)
  assert.equal(d.truncated, 1)
  assert.equal(d.skipped, 1)
  assert.deepEqual(d.skip_reasons, { budget: 1 })
  assert.equal(d.injected + d.skipped, d.candidates)
  assert.equal(d.budget, 800)
  assert.equal(d.chars, 800)
  assert.equal(r.budget_top2_injected, false)
  assert.equal(r.budget_top2_reason, 'budget')
  assert.deepEqual(Object.keys(d).sort(),
    ['budget', 'candidates', 'chars', 'injected', 'skip_reasons', 'skipped', 'truncated'],
    '诊断只有注入/跳过口径，没有宣称模型采纳的字段')
})

pyTest('build_context：预算小到放不下最小可用行时不注入半行残句', (r) => {
  assert.equal(r.tiny_ctx, '')
  assert.equal(r.tiny_injected, false)
  assert.equal(r.tiny_reason, 'min_line')
  assert.equal(r.tiny_diag.injected, 0)
  assert.deepEqual(r.tiny_diag.skip_reasons, { min_line: 1 })
})

pyTest('build_context：无 store 时渲染向后兼容（不注入溯源）', (r) => {
  assert.equal(r.nostore_ctx, '- (semantic:0.42) [user] prefers 无溯源')
  assert.equal(r.nostore_has_unknown, false, '无 store 不应凭空标「验证时间未知」')
  assert.equal(r.normal_ctx, '- (working:0.50) 会话上下文 (会话级)')
})
