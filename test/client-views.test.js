/**
 * client.js 的会话页签静态校验。
 *
 * client.js 不是 ESM（走 window.__ModuleLoader__ 自注册），测试环境里没有 React / DOM，
 * 真渲染不了；但页签最容易犯的错不是渲染，而是**注册错了**：
 * 少注册一个、id 拼错、label 写错、order 抢了既有页签的位置，
 * 或者为了塞视图去改 app root —— 这些只在重启 Desktop 后才暴露，而那时看的人往往不是写的人。
 * 所以退一步：把源码里的 conversation.view 注册对象抠出来逐个对。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

const DIR = join(dirname(fileURLToPath(import.meta.url)), '..')
const CLIENT = readFileSync(join(DIR, 'client.js'), 'utf8')
const BACKTICK = '\u0060'

/* 从 index 往回找包住它的对象字面量的开括号，再从开括号配平到闭括号。 */
function enclosingObject(src, index) {
  let open = -1
  let depth = 0
  for (let i = index; i >= 0; i--) {
    const ch = src[i]
    if (ch === '}') depth++
    else if (ch === '{') {
      if (depth === 0) { open = i; break }
      depth--
    }
  }
  if (open === -1) return null
  let d = 0
  for (let i = open; i < src.length; i++) {
    const ch = src[i]
    if (ch === "'" || ch === '"' || ch === BACKTICK) {
      i = skipString(src, i)
      if (i === -1) return null
      continue
    }
    if (ch === '/' && src[i + 1] === '/') {
      const nl = src.indexOf('\n', i + 2)
      if (nl === -1) return null
      i = nl
      continue
    }
    if (ch === '/' && src[i + 1] === '*') {
      const end = src.indexOf('*/', i + 2)
      if (end === -1) return null
      i = end + 1
      continue
    }
    if (ch === '{') d++
    else if (ch === '}') {
      d--
      if (d === 0) return src.slice(open, i + 1)
    }
  }
  return null
}

function skipString(src, i) {
  const quote = src[i]
  for (let j = i + 1; j < src.length; j++) {
    const ch = src[j]
    if (ch === '\\') { j++; continue }
    if (ch === quote) return j
  }
  return -1
}

function stringField(literal, key) {
  const re = new RegExp(key + "\\s*:\\s*'([^']*)'")
  const m = re.exec(literal)
  return m ? m[1] : null
}

function numberField(literal, key) {
  const re = new RegExp(key + '\\s*:\\s*(-?\\d+)')
  const m = re.exec(literal)
  return m ? Number(m[1]) : NaN
}

const VIEW_NAME_RE = /name\s*:\s*'conversation\.view'/g

function collectViews(src) {
  const views = []
  for (const m of src.matchAll(VIEW_NAME_RE)) {
    const literal = enclosingObject(src, m.index)
    if (!literal) continue
    views.push({
      at: m.index,
      literal: literal,
      id: stringField(literal, 'id'),
      label: stringField(literal, 'label'),
      order: numberField(literal, 'order'),
    })
  }
  return views.sort((a, b) => a.at - b.at)
}

const VIEWS = collectViews(CLIENT)
const byId = new Map(VIEWS.map((v) => [v.id, v]))

test('client.js 通过 slots.inject 注册了一个 conversation.view 页签', () => {
  assert.equal(
    VIEWS.length,
    1,
    '顶部只保留一个「记忆库」页签（测试台合并进页面内），当前 ' + VIEWS.length + ' 个',
  )
  assert.match(
    CLIENT,
    /slots\.inject\(\s*'conversation\.view'/,
    '页签必须经 slots.inject 注册，不能绕过 slot 直接动宿主 DOM',
  )
})

test('记忆库页签：id=memory、label=记忆库、order 在 20 附近', () => {
  const v = byId.get('memory')
  assert.ok(v, '没有找到 id=memory 的 conversation.view 注册')
  assert.equal(v.label, '记忆库', 'memory 页签的 label 应为「记忆库」')
  assert.ok(Number.isFinite(v.order), 'memory 页签缺 order')
  assert.ok(Math.abs(v.order - 20) <= 10, 'memory 的 order=' + v.order + '，应排在 20 附近')
})

test('测试台已合并进记忆库页面（二级切换，不再占顶部页签）', () => {
  assert.equal(byId.has('memory-lab'), false, '不应再注册 memory-lab 顶部页签')
  assert.match(CLIENT, /function LabView\(props\)/, '测试台组件应保留')
  assert.match(CLIENT, /embedded/, '测试台应支持在记忆库页内嵌渲染')
  assert.match(CLIENT, /value: 'lab', label: '召回预览'/, '记忆库页内应有召回预览入口')
  assert.match(CLIENT, /h\(LabView, \{\s*embedded: true\b/, '记忆库页应内嵌渲染 LabView')
})

test('Token 消耗面板：独立视图、范围切换与桥端点', () => {
  assert.match(CLIENT, /function TokenDashboard\(\{ userId = '' \} = \{\}\)/, '需要独立的 Token 面板组件，并接收当前用户库')
  assert.match(CLIENT, /value: 'tokens', label: '用量'/, '记忆库顶部需要有用量入口')
  assert.match(CLIENT, /\/memory\/tokens\?range=/, '面板应调用 /memory/tokens')
  assert.match(CLIENT, /TOKEN_RANGES/, '范围按钮 24h/7d/30d/all 应由同一份配置生成')
  assert.match(CLIENT, /tokPieWrap/, '需要按类别饼图')
  assert.match(CLIENT, /tokBars/, '需要分时间段柱状图')
  assert.match(CLIENT, /tokRecent/, '需要最近调用明细')
  assert.match(CLIENT, /tokenReport\?\.key === range/, '只显示当前所选范围的数字')
  assert.match(CLIENT, /@keyframes tokBarGrow/, '柱状图入场动画')
  assert.match(CLIENT, /prefers-reduced-motion/, '应尊重减少动态偏好')
})

test('探针页有「分析记忆生成探针」预览与登记闭环', () => {
  assert.match(CLIENT, /分析记忆生成探针/, '需要有从记忆生成探针的入口')
  assert.match(CLIENT, /\/memory\/probes\/autogen/, '应调用后端 autogen 端点')
  assert.match(CLIENT, /apply: false/, '第一次必须 dry-run 预览')
  assert.match(CLIENT, /apply: true/, '确认后才 apply 写库')
  assert.match(CLIENT, /renderAutogen/, '需要候选预览面板')
  assert.match(CLIENT, /origin === 'autogen'/, '自动生成的探针应有「自动」标记')
})

test('冲突页默认只看待裁决，可切全部', () => {
  assert.match(CLIENT, /status === 'pending' \? 'pending' : 'all'/, '冲突请求应支持 pending/all')
  assert.match(CLIENT, /'待裁决'/, '冲突筛选应有「待裁决」')
  assert.match(CLIENT, /没有待裁决冲突/, '空态应说明不是坏了')
})

test('冲突页有 AI Agent 全部裁决入口', () => {
  assert.match(CLIENT, /AI Agent 全部裁决/, '需要一键批量裁决按钮')
  assert.match(CLIENT, /\/memory\/conflict\/resolve-all/, '应调用批量裁决端点')
  assert.match(CLIENT, /AI Agent 将逐条裁决/, '批量动作必须先说明会逐条判断')
  assert.match(CLIENT, /置信度不足.*保留待裁决/, '必须说明低置信度不会被硬判')
  assert.match(CLIENT, /AI 冲突裁决/, '必须说明 Token 计入哪个分类')
})

test('每条待裁冲突都保留人工「保留旧事实」入口', () => {
  assert.match(CLIENT, /'keep-old': \['保留旧事实'/, '人工保留旧事实必须存在')
  assert.match(CLIENT, /const conflictActions = \(\) => \[/, '不能按 requiresUser 隐藏人工裁决')
})

test('记忆库页顶部有用户库切换器', () => {
  assert.match(CLIENT, /data-ma-x': 'userPick'/, '页头应有用户下拉容器')
  assert.match(CLIENT, /切换当前浏览的用户记忆库/, '下拉必须说明只影响浏览')
  assert.match(CLIENT, /withUserParam\(path, userId\)/, '所有记忆请求应带 userId 查询参数')
  assert.match(CLIENT, /h\(TokenDashboard, \{ key: 'tokens', userId \}\)/, 'Token 面板应跟随当前用户库')
})

test('桥错误带 code/hint/retryable，前端展示并自动重试', () => {
  assert.match(CLIENT, /err\.retryable = data\.retryable/, '应保留后端给的 retryable')
  assert.match(CLIENT, /err\.hint = data\.hint/, '应保留后端给的 hint')
  assert.match(CLIENT, /callRetry/, 'GET 请求应有自动重试通道')
  assert.match(CLIENT, /err\.retryable && i === tries - 1|!err\.retryable/, '只对 retryable 错误重试')
  assert.match(CLIENT, /'诊断'/, '错误卡片应有诊断入口')
})

test('视图有错误边界：渲染异常不炸整个会话页，可恢复', () => {
  assert.match(CLIENT, /class ViewBoundary extends React\.Component/, '需要视图级错误边界')
  assert.match(CLIENT, /getDerivedStateFromError/, '需要 React 错误边界协议')
  assert.match(CLIENT, /h\(ViewBoundary, null, h\(MemoryView/, 'MemoryView 必须被边界包住')
  assert.match(CLIENT, /恢复页面/, '失败态要能恢复')
})

test('请求失败不清空旧列表（抖动不装成空库）', () => {
  assert.match(CLIENT, /保留旧列表/, '错误时保留已有数据')
  assert.doesNotMatch(CLIENT, /setErr\(e\.message\); setItems\(\[\]\)/, '不应因一次失败清空列表')
})

test('记忆库页签占位时收起底部对话输入框，切走即恢复', () => {
  assert.match(CLIENT, /data-ma-explorer/, '需要 documentElement 标记')
  assert.match(CLIENT, /data-composer-seat/, '需要作用域 CSS 收起 composer')
  assert.match(CLIENT, /removeAttribute\('data-ma-explorer'\)/, '卸载时必须恢复 composer')
})

const DANGEROUS = [
  { why: '改写 document.body.innerHTML', re: /\bdocument\.body\.innerHTML\s*=/ },
  { why: '改写 document.body.outerHTML', re: /\bdocument\.body\.outerHTML\s*=/ },
  { why: '改写 document.documentElement.innerHTML', re: /\bdocument\.documentElement\.innerHTML\s*=/ },
  { why: 'replaceChildren 清空 document.body', re: /\bdocument\.body\.replaceChildren\s*\(/ },
  { why: 'replaceWith 替换 document.body', re: /\bdocument\.body\.replaceWith\s*\(/ },
  { why: 'remove 掉 document.body', re: /\bdocument\.body\.remove\s*\(\s*\)/ },
  { why: 'document.write 重写文档', re: /\bdocument\.write\s*\(/ },
  { why: 'document.open 重写文档', re: /\bdocument\.open\s*\(/ },
  { why: '给节点赋 outerHTML', re: /\.outerHTML\s*=\s*[^=]/ },
  { why: '用 ReactDOM 直接渲染宿主根节点', re: /\bReactDOM\.(?:render|createRoot)\s*\(/ },
  { why: '在 document.body 上 createRoot', re: /\bcreateRoot\s*\(\s*document\.body/ },
  { why: '直接抓宿主根节点', re: /\bdocument\.(?:getElementById|querySelector)\(\s*'(?:root|app|main)'/ },
]

test('没有替换 app root 的危险 DOM 操作', () => {
  const bad = DANGEROUS.filter((d) => d.re.test(CLIENT)).map((d) => d.why)
  assert.deepEqual(bad, [], 'client.js 里出现危险操作：' + bad.join('；') + '（页签插件只能注册 slot，不能接管宿主 DOM）')
})

test('既有设置页与插件配置入口没被页签改动挤掉', () => {
  assert.match(CLIENT, /slots\.inject\(\s*'settings\.section'/, '设置页注册（settings.section）被删了')
  assert.match(CLIENT, /slots\.inject\(\s*'plugins\.bundle\.config'/, '插件配置入口（plugins.bundle.config）被删了')
  assert.match(CLIENT, /data-plugin-css/, '样式仍应通过 data-plugin-css 注入')
  assert.match(CLIENT, /style\.remove\(\)/, '样式应在 effect 清理时移除')
})