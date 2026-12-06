/**
 * lib/recall-text.js 的回归测试。
 *
 * 关键点：**直接 import 线上源码**，不再复制函数体。
 * 上一版把函数抄了一份放在这里，改实现时测试照样绿，等于没有测试。
 *
 * 跑法：node --test test/
 */
import test from 'node:test'
import assert from 'node:assert/strict'

import {
  AGENT_NOISE, SINGLE_MAX_CHARS, SYSTEM_NOTICE, cleanQuery, condenseRecall, ellipsize, makeRecallSection,
  mergeRecallResults, planQuery, userTextOf,
} from '../lib/recall-text.js'

const um = (...texts) => [{ role: 'user', content: texts.map((text) => ({ type: 'text', text })) }]

test('userTextOf：取最后一条真实用户发言', () => {
  const messages = [
    { role: 'user', content: [{ type: 'text', text: '第一句' }] },
    { role: 'assistant', content: [{ type: 'text', text: '回复' }] },
    ...um('第二句'),
  ]
  assert.equal(userTextOf(messages), '第二句')
})

test('userTextOf：拼合同一条消息里的多个 text 片段', () => {
  assert.equal(userTextOf(um('前半段', '后半段')), '前半段后半段')
})

test('userTextOf：跳过 runtime-context / system-prompt / tool 来源', () => {
  const messages = [
    ...um('真正的用户发言'),
    { role: 'user', content: [{ type: 'text', text: '运行时注入' }], source: { kind: 'runtime-context' } },
    { role: 'user', content: [{ type: 'text', text: '系统提示' }], source: { kind: 'system-prompt' } },
    { role: 'user', content: [{ type: 'text', text: '工具回传' }], source: { kind: 'tool' } },
  ]
  // 三条注入都在后面，但都应该被跳过，回到真正的那条
  assert.equal(userTextOf(messages), '真正的用户发言')
})

test('userTextOf：未知 kind 保守放行（曾经写成白名单导致召回全失效）', () => {
  const messages = [
    { role: 'user', content: [{ type: 'text', text: 'headless 里的真实发言' }], source: { kind: 'unknown-ish' } },
  ]
  assert.equal(userTextOf(messages), 'headless 里的真实发言')
})

test('userTextOf：挡掉 DSH 注入的运行时上下文', () => {
  const messages = um(
    'Current runtime context. This snapshot supersedes earlier ones.\nCurrent working directory: C:\\Sample Workspace\\DSH',
  )
  assert.equal(userTextOf(messages), '')
})

test('userTextOf：挡掉技能目录提醒', () => {
  assert.equal(userTextOf(um('<system-reminder>skills</system-reminder>')), '')
  assert.equal(userTextOf(um('<available_skills>x</available_skills>')), '')
})

test('userTextOf：挡掉团队/子 agent 消息（AGENT_NOISE）', () => {
  for (const noise of [
    'Team message from lead: 去做 X',
    'Background subagent ccfe6445-3c3e 结果如下',
    'Status check from lead',
    'The approval policy changed from ask to fullAccess',
    '[subagent] 任务',
  ]) {
    assert.ok(AGENT_NOISE.test(noise), `应当匹配：${noise}`)
    assert.equal(userTextOf(um(noise)), '', `应当被过滤：${noise}`)
  }
})

test('userTextOf：挡掉 DSH 界面渲染的重试失败通知（SYSTEM_NOTICE）', () => {
  // 真实日志里抓到的那条：模型请求重试失败，界面把它当 user 消息塞进 pre-step，
  // 插件拿它检索了 812ms 并注入 491 字符无关记忆。
  for (const notice of [
    '失败原因：503 "acp-proxy failure: connect-refused 127.0.0.1:8788',
    '重试延迟：2000ms',
    '本轮运行失败',
    '任务已停止',
    '已达到输出 token 上限',
    '当前请求的额度已用尽',
    'API 密钥无效',
    '正在重试模型请求',
    '模型请求重试已取消',
  ]) {
    assert.ok(SYSTEM_NOTICE.test(notice), `应当匹配：${notice}`)
    assert.equal(userTextOf(um(notice)), '', `应当被过滤：${notice}`)
  }
})

test('userTextOf：SYSTEM_NOTICE 不能误伤正常提问', () => {
  // 用户真的会问「为什么失败了」「重试一下」，这类必须放行
  for (const real of ['为什么失败了', '重试一下刚才那步', '这个任务已停止了吗']) {
    assert.equal(userTextOf(um(real)), real)
  }
})

test('userTextOf：没有用户消息 / 空内容返回空串', () => {
  assert.equal(userTextOf([]), '')
  assert.equal(userTextOf(null), '')
  assert.equal(userTextOf([{ role: 'assistant', content: [{ type: 'text', text: 'x' }] }]), '')
  assert.equal(userTextOf([{ role: 'user', content: [] }]), '')
  assert.equal(userTextOf([{ role: 'user' }]), '')
})

test('userTextOf：超长输入截断到 500 字', () => {
  assert.equal(userTextOf(um('x'.repeat(2000))).length, 500)
})

test('cleanQuery：剥掉「不要调用工具」这类指令分句', () => {
  assert.equal(cleanQuery('我的笔记本是什么型号？不要调用工具'), '我的笔记本是什么型号？')
  assert.equal(cleanQuery('显卡是什么型号，别使用 tool'), '显卡是什么型号')
  assert.equal(cleanQuery('禁止调用任何工具'), '禁止调用任何工具')  // 剥空了就退回原文
})

test('cleanQuery：不含指令时原样返回', () => {
  assert.equal(cleanQuery('我喜欢吃什么'), '我喜欢吃什么')
  assert.equal(cleanQuery('  多余  空格  '), '多余 空格')
})

test('planQuery：长发言自立话题', () => {
  const { effQuery, nextPrev } = planQuery('我的显卡是什么型号', '')
  assert.equal(effQuery, '我的显卡是什么型号')
  assert.equal(nextPrev, '我的显卡是什么型号')
})

test('planQuery：中文短问句是真提问，不能被当成续句（按长度判会误伤）', () => {
  // 「我的显卡是什么型号」只有 9 个字，按「<10 字算短消息」会被误判成续句，
  // 于是它反而进不了话题记忆，下一轮「继续」就落到空话题上。
  const r = planQuery('我的显卡是什么型号', '关于笔记本的旧话题')
  assert.equal(r.effQuery, '我的显卡是什么型号')          // 独立检索，不拼旧话题
  assert.equal(r.nextPrev, '我的显卡是什么型号')          // 且更新话题
})

test('planQuery：短消息拼上一轮话题', () => {
  const { effQuery, nextPrev } = planQuery('继续', '我的显卡是什么型号')
  assert.equal(effQuery, '我的显卡是什么型号 继续')
  // 短消息不改写话题
  assert.equal(nextPrev, '我的显卡是什么型号')
})

test('planQuery：连续短消息不能把话题冲成「继续 继续」（曾经的退化）', () => {
  // 轮1：正常提问 → 话题是显卡
  const r1 = planQuery('我的显卡是什么型号', '')
  assert.equal(r1.nextPrev, '我的显卡是什么型号')
  // 轮2：继续 → 拼上岸话题
  const r2 = planQuery('继续', r1.nextPrev)
  assert.equal(r2.effQuery, '我的显卡是什么型号 继续')
  // 轮3：又一句继续 → 话题仍然是显卡，绝不能变成「继续 继续」
  const r3 = planQuery('继续', r2.nextPrev)
  assert.equal(r3.nextPrev, '我的显卡是什么型号')
  assert.equal(r3.effQuery, '我的显卡是什么型号 继续')
  assert.ok(!r3.effQuery.includes('继续 继续'))
})

test('planQuery：没有话题时短消息就单独检索', () => {
  const { effQuery, nextPrev } = planQuery('继续', '')
  assert.equal(effQuery, '继续')
  assert.equal(nextPrev, '')
})

test('planQuery：用的是 cleanQuery 之后的文本（指令分句不污染话题）', () => {
  const { effQuery, nextPrev } = planQuery('我的笔记本是什么型号？不要调用工具', '')
  assert.equal(effQuery, '我的笔记本是什么型号？')
  assert.equal(nextPrev, '我的笔记本是什么型号？')
})

test('planQuery：话题记忆有长度上限', () => {
  const long = '显'.repeat(400)
  const { nextPrev } = planQuery(long, '')
  assert.equal(nextPrev.length, 200)
})

test('condenseRecall：剥分数/证据数，保留低置信标记', () => {
  const raw = [
    '- (semantic:0.69) [用户机器] 显存容量 8gb (证据×1 / 验证于0天前)',
    '- [低置信] (episodic:0.35) 我把能试的都试了',
  ].join('\n')
  const out = condenseRecall(raw, 5)
  assert.equal(out.split('\n').length, 2)
  assert.ok(out.includes('显存容量 8gb'))
  assert.ok(!out.includes('0.69'), '不该保留浮点分数')
  assert.ok(!out.includes('证据×1'), '不该保留证据数')
  assert.ok(out.includes('[低置信] 我把能试的都试了'))
})

test('condenseRecall：Windows CRLF 也能逐行命中（曾经的坑）', () => {
  const raw = '- (semantic:0.7) [人物] 喜欢喝美式\r\n- (semantic:0.6) [机器] 显卡 5060\r\n'
  const out = condenseRecall(raw, 5)
  assert.equal(out.split('\n').length, 2, `CRLF 下应解析出两行，实际：${JSON.stringify(out)}`)
})

test('condenseRecall：同一 entity 最多两条', () => {
  // 三条内容必须彼此不相似，否则会先被「同一件事」那条规则挡掉，测不到 entity 名额
  const raw = [
    '- (semantic:0.9) [机器] 处理器 amd ryzen 9 9955hx',
    '- (semantic:0.9) [机器] 内存容量 16gb ddr5',
    '- (semantic:0.9) [机器] 屏幕刷新率 165hz',
  ].join('\n')
  assert.equal(condenseRecall(raw, 10).split('\n').length, 2)
})

test('压缩只去除同一条事实，保留实体身份和不同条件', () => {
  const raw = [
    '- (semantic:0.95) [台式机] 显存容量 8gb',
    '- (semantic:0.93) [台式机] 显存容量 8gb (证据×3 / 验证于0天前)',
    '- (semantic:0.90) [笔记本] 显存容量 8gb',
    '- (semantic:0.85) [项目] 可写入缓存 ｜生效条件: 本地调试',
    '- (semantic:0.84) [项目] 不可写入缓存 ｜生效条件: 生产运行',
  ].join('\n')
  const lines = condenseRecall(raw, 5).split('\n')
  assert.equal(lines.length, 4)
  assert.ok(lines.some(line => line.includes('[笔记本]')))
  assert.ok(lines.some(line => line.includes('本地调试')))
  assert.ok(lines.some(line => line.includes('不可写入缓存') && line.includes('生产运行')))
})

test('压缩保留低置信、规律和久未验证标记', () => {
  const raw = [
    '- [低置信] [规律] (semantic:0.35) 先验证构建 ｜失效: 换工具后',
    '- (semantic:0.90) [电脑] 旧内存容量 (证据×1 / 验证于150天前)[久未验证]',
  ].join('\n')
  assert.equal(condenseRecall(raw, 5), [
    '[低置信] [规律] 先验证构建 ｜失效: 换工具后',
    '[久未验证] [电脑] 旧内存容量',
  ].join('\n'))
})

test('condenseRecall：单条超长时头尾都留，不能只留开头', () => {
  const long = '开头关键信息'.repeat(40) + '结尾的结论在最后面'
  const out = condenseRecall(`- (semantic:0.9) [x] ${long}`, 5)
  assert.ok(out.length <= SINGLE_MAX_CHARS + 1, `实际长度 ${out.length}`)
  assert.ok(out.includes('…'), '应有省略号')
  assert.ok(out.includes('开头关键'), '头部要留')
  assert.ok(out.includes('结论在最后'), '尾部也要留 —— 事实的结论常在句末')
})

test('ellipsize：结构化后缀要整条保住，不能被正文截断切掉', () => {
  // 真实样本：「为什么不愿装 C 盘」的答案整条在这个后缀里
  const meta = ' ｜生效条件: 安装大文件、模型权重、依赖包、虚拟环境；环境: C盘为系统盘且占用率高；失效: C盘空间充足或存储布局变更'
  const s = `${'很长很长的正文内容'.repeat(20)}${meta}`
  const out = ellipsize(s, 160)
  assert.ok(out.length <= 160, `实际 ${out.length}`)
  assert.ok(out.includes('C盘为系统盘且占用率高'), '后缀里的答案被切掉了')
  assert.ok(out.includes('…'), '正文该省略的地方要省略')
})

test('压缩在共享预算内保留完整语义事实及其余条目', () => {
  const long = `[场地] ${'前段交接'.repeat(27)} 中段编号是中枢-K6N。${'后段备注'.repeat(22)} ｜生效条件: 白班`
  const short = '[清单] 值班确认'
  const raw = `- [低置信] (semantic:0.9) ${long}\n- (semantic:0.8) ${short}`
  const restored = condenseRecall(raw, 2, { maxChars: 1000 })
  assert.equal(restored, `[低置信] ${long}\n${short}`)
  assert.ok(restored.length <= 2 * SINGLE_MAX_CHARS + 1)

  const tight = condenseRecall(raw, 2, { maxChars: 180 })
  assert.equal(tight, condenseRecall(raw, 2))
  assert.ok(tight.endsWith(`\n${short}`))
  assert.ok(tight.length <= 180)
})

test('ellipsize：后缀过长时退回普通头尾截断（不把正文挤没）', () => {
  const meta = ` ｜${'超长旁注'.repeat(60)}`
  const s = `正文${meta}`
  const out = ellipsize(s, 160)
  assert.ok(out.length <= 160)
  assert.ok(out.includes('正文'), '正文不能整条消失')
})

test('ellipsize：没有后缀时行为不变', () => {
  const s = 'a'.repeat(500)
  assert.equal(ellipsize(s, 160).length, 160)
})

test('ellipsize：短文本原样返回，长文本头尾各留一段', () => {
  assert.equal(ellipsize('短句子', 120), '短句子')
  const out = ellipsize('A'.repeat(100) + 'B'.repeat(100), 120)
  assert.equal(out.length, 120)
  assert.ok(out.startsWith('A'), '必须有头')
  assert.ok(out.endsWith('B'), '必须有尾')
  assert.equal(out.split('…').length, 2, '只应有一个省略号')
})

test('condenseRecall：尾部事实不能被截断丢掉（2026-11-03 评估发现的真 bug）', () => {
  // 真实案例：内存 16GB 只在整条 env_state 的后半段出现
  const raw = '- (semantic:0.80) [amd] env_state 用户电脑是机械革命蛟龙笔记本:amd ryzen 9 9955hx(16核32线程,zen5,基频2.5ghz加速约5.4ghz)+ nvidia rtx 5060 laptop gpu(8gb显存)+ 16gb 内存(可扩展至64gb)'
  const out = condenseRecall(raw, 5)
  assert.ok(out.includes('16gb'), `尾部的事实被截掉了：${out}`)
})

test('condenseRecall：agent 自己的工具旁白要挡掉（2026-11-03 评估发现的浪费）', () => {
  const raw = [
    '- (semantic:0.72) [list_dir] env_state 我已经调用了工具,刚才用 list_dir 查看了项目根目录(c:\\sample workspace\\005-memory-agent)',
    '- (semantic:0.71) [人物] 真实事实要留下',
  ].join('\n')
  assert.equal(condenseRecall(raw, 10), '[人物] 真实事实要留下')
})

test('condenseRecall：正文里正常提到工具不算旁白', () => {
  const raw = '- (semantic:0.9) [skill] 安装 DSH 插件时不要调用工具去猜参数，先看 schema'
  const out = condenseRecall(raw, 5)
  assert.ok(out.includes('不要调用工具'), `被误伤了：${out}`)
})

test('condenseRecall：过滤工具输出行', () => {
  const raw = [
    '- (semantic:0.9) [命令] 退出码 1',
    '- (semantic:0.9) [命令] 工具轮次 3',
    '- (semantic:0.9) [命令] 结果如下',
    '- (semantic:0.9) [人物] 保留这条',
  ].join('\n')
  assert.equal(condenseRecall(raw, 10), '[人物] 保留这条')
})

test('condenseRecall：尊重 maxItems 上限', () => {
  const raw = Array.from({ length: 10 }, (_, i) => `- (semantic:0.5) [e${i}] 内容 ${i}`).join('\n')
  assert.equal(condenseRecall(raw, 3).split('\n').length, 3)
})

test('condenseRecall：空输入与全是噪音时返回空串', () => {
  assert.equal(condenseRecall('', 5), '')
  assert.equal(condenseRecall(null, 5), '')
  assert.equal(condenseRecall('随便一行没有前缀的文本', 5), '')
})

test('condenseRecall：括号里的技能统计算元数据要剥，但 [技能·x] 是 entity 前缀要留', () => {
  const raw = [
    '- (semantic:0.66) [技能·python] 熟练度 0.8 (技能·python 命中 12 次)',
  ].join('\n')
  assert.equal(condenseRecall(raw, 5), '[技能·python] 熟练度 0.8')
})

test('condenseRecall：真实检索输出端到端（含 CRLF + 元数据 + 低置信）', () => {
  const raw = [
    '- (semantic:0.82) [用户身份] 前端工程师，做 Electron 桌面端 (证据×3 / 验证于2天前)',
    '- (semantic:0.71) [用户机器] RTX 5060 Laptop，显存 8GB (证据×5 / 验证于0天前)',
    '- [低置信] (episodic:0.40) 好像提过一次想做播客 (证据×1 / 发生于 2026-10-01)',
    '- (semantic:0.66) [技能·python] 熟练度 0.8',
  ].join('\r\n')
  const out = condenseRecall(raw, 5)
  const lines = out.split('\n')
  assert.equal(lines.length, 4, `四条都该保留（技能行是 entity 前缀不是元数据），实际：\n${out}`)
  assert.ok(lines[0].includes('[用户身份] 前端工程师'))
  assert.ok(!out.includes('证据×'), '元数据必须剥干净')
  assert.ok(lines[2].startsWith('[低置信] '))
})

test('makeRecallSection：带上免责说明与正文', () => {
  const out = makeRecallSection('- [人物] 喜欢美式')
  assert.ok(out.includes('【记忆库召回】'))
  assert.ok(out.includes('不是用户本轮的发言'))
  assert.ok(out.includes('[低置信] 的不得当事实引用'))
  assert.ok(out.includes('喜欢美式'))
})

test('mergeRecallResults：项目与个人并存时两边都保留，项目同字段优先', () => {
  const workspace = {
    context: [
      '- (semantic:0.9) [项目] 发布方式 蓝绿部署 (证据×2 / 验证于0天前)',
      '- (episodic:0.8) 上次发布失败，漏跑迁移脚本',
    ].join('\n'),
    hits: [
      { kind: 'semantic', id: 1, text: '[项目] 发布方式 蓝绿部署' },
      { kind: 'episodic', id: 2, text: '上次发布失败，漏跑迁移脚本' },
    ], injectedCount: 2, rawCount: 2, afterGateCount: 2,
  }
  const personal = {
    context: [
      '- (semantic:0.9) [项目] 发布方式 滚动发布 (证据×1 / 验证于2天前)',
      '- (semantic:0.8) [user] 通知习惯 企业微信',
      '- (episodic:0.7) 上次发布失败，漏跑迁移脚本',
    ].join('\n'),
    hits: [
      { kind: 'semantic', id: 3, text: '[项目] 发布方式 滚动发布' },
      { kind: 'semantic', id: 4, text: '[user] 通知习惯 企业微信' },
      { kind: 'episodic', id: 5, text: '上次发布失败，漏跑迁移脚本' },
    ], injectedCount: 3, rawCount: 3, afterGateCount: 3,
  }
  const merged = mergeRecallResults(workspace, personal)
  assert.equal(merged.mergedScopes, true)
  assert.match(merged.context, /蓝绿部署[^\n]*〔项目〕/)
  assert.doesNotMatch(merged.context, /滚动发布/, '同字段冲突时项目值应胜出')
  assert.match(merged.context, /\[user\] 通知习惯 企业微信 〔个人〕/)
  assert.equal(merged.context.split('\n').length, 3, '重复的失败经历只保留项目那份')
  assert.equal(merged.scopeNote.includes('以〔项目〕为准'), true)
})

test('mergeRecallResults：只有一侧有内容时原样返回，不加标记', () => {
  const only = { context: '- (semantic:0.9) [user] 喜欢美式', hits: [], injectedCount: 1 }
  assert.equal(mergeRecallResults(only, { context: '', hits: [] }), only)
  assert.equal(mergeRecallResults({ context: '' }, only), only)
})
