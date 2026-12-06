/**
 * 自动召回里的「文本判断」部分：从本轮消息里挑出真正的用户发言，把检索结果压成可注入的精简事实。
 *
 * 为什么单独放一个文件：这些全是正则与文本变换，是最容易写错、最需要回归测试的地方。
 * 之前 `lab/_verify/ut-test.mjs`、`condense-fn.mjs` 把函数**抄了一份**再 export，
 * 测的根本不是线上跑的那份代码 —— 改了实现、测试照样绿。抽出来之后单测可以直接
 * `import` 真源码，副本问题从结构上消失。
 *
 * 纯函数，不碰 ctx / 文件 / 子进程，可以随便单测。
 */

/**
 * DSH 会把运行时上下文、系统提醒、技能目录作为 user-role 消息塞进 pre-step 的
 * messages 里。直接拼接会把几万字上下文当成检索词 —— 既慢（2.5s vs 0.8s）又完全跑偏。
 */
export const INJECTED_NOISE = /Current runtime context|Current working directory|Current DSH file policy|Approval policy:|<system-reminder>|<available_skills>|This snapshot supersedes/i

/**
 * 同样是 role=user、但并不是「用户说的话」的输入。
 * 实测踩过：团队 agent 之间的消息、后台子 agent 的任务提示、审批策略变更事件，
 * 都会以 user 消息形式出现在 pre-step 里，误当成用户发言会白跑一次检索（约 0.8 秒），
 * 还会把无关内容注入上下文。
 */
export const AGENT_NOISE = /^(Team message from|Background subagent|Status check from|The approval policy changed|\[subagent)/i

/**
 * DSH 界面自己产生的「系统通知」，同样以 role=user 消息进 pre-step。
 *
 * 实测（2026-11-03 的 timing 日志）：模型请求重试失败后，界面渲染的
 * `失败原因：503 "acp-proxy failure: connect-refused 127.0.0.1:8788` 被当成用户发言，
 * 白跑一次检索（812ms）并注入 491 字符与话题无关的记忆。
 *
 * 这些文案来自 dsh-client-ui-chat 的 i18n 表（message.retry.* / message.failure.* /
 * message.turnError / message.maxTokens），用户不会把整段通知原样当提问发出来，
 * 所以按前缀挡掉。宁可少召回一轮，也不要把无关记忆塞进上下文。
 */
export const SYSTEM_NOTICE = /^(失败原因：|重试延迟：|本轮运行失败|任务已停止|已达到输出 token 上限|当前请求的额度已用尽|API 密钥无效|正在重试模型请求|已重试模型请求|等待重试模型请求|模型请求重试已取消|任务已因退出 DeepSeek 登录而停止|请先登录 DeepSeek)/

/**
 * 检索前剥掉指令性分句。
 * 实测：「我的笔记本是什么型号？不要调用工具」会召回「技术工具/适配/环境」这类无关条目，
 * 去掉后半句后立刻命中「机械革命蛟龙16 pro 笔记本」。指令不携带任何主题信息，只会稀释语义。
 */
export const QUERY_NOISE = /[，,。;；]?\s*(不要|别|禁止|请勿|不允许)\s*(调用|使用|用)\s*(任何)?\s*(工具|tool)[^。！？]*/gi

/**
 * 自己（agent）叙述「我刚调用了什么工具」的旁白。
 *
 * 2026-11-03 召回质量评估实测：16 道题里有 3 道的召回正文被这类条目挤掉了真正的事实 ——
 *   `[list_dir] env_state 我已经调用了工具,刚才用 list_dir 查看了项目根目录(c:\projects\005-memory-agent)`
 * 它既不是用户的事实，也不是可复用的经验，纯粹是上一轮 agent 的对话残渣。
 * 但它长得像「有信息量的陈述」，语义检索照样给它高分，于是把真事实挤出了 maxItems 名额。
 */
export const TOOL_NARRATION = /^(我已经调用了工具|我调用了工具|刚才用|我用(?:了)?\s*\w+\s*查看了|已经调用(?:了)?工具|工具调用(?:完成|结果))/

export function cleanQuery(text) {
  const out = String(text).replace(QUERY_NOISE, ' ').replace(/\s+/g, ' ').trim()
  return out || String(text)
}

/**
 * 「继续」「嗯」「然后呢」这类续句：本身不携带任何话题，必须接上一轮。
 *
 * 为什么不用「字数 < 10」来判断：中文问句天然短，
 * 「我的显卡是什么型号」只有 9 个字却是完整的提问，按长度判会把它误当成续句，
 * 于是它的内容反而进不了话题记忆（写测试时被这条打回过一次）。
 * 按语义识别续句，才既救得了「继续」，又不会吃掉正常提问。
 */
export const CONTINUATION = /^(继续|接着|然后呢?|还有呢?|再来|下一步|下面呢?|嗯+|哦+|好+|行|可以|对的?|是的?|没错|ok|go on|continue|next)[\s。！？!?.,，…]*$/i

/**
 * 一个字都舍不得丢的「弱消息」：续句，或者短到不可能自带话题的片段（「显卡」「显存呢」）。
 * 这类消息接上话题去检索会显著更准；但**绝不能拿它们去改写话题**。
 */
const WEAK_MAX_CHARS = 4

/** 话题记忆的封顶长度，防止长文一路累积 */
const PREV_QUERY_MAX = 200

/**
 * 决定本轮真正拿去检索的字符串，以及要留给下一轮的「话题记忆」。
 *
 * 「继续」这类续句单独拿去检索几乎没有信息量，必须接上上一轮的话题。
 * 但接上去的必须是**有内容的那一句**，不能是另一个「继续」。
 *
 * 踩过的退化：原先实现是 `state.prevQuery = text`（存本轮原始短消息），于是
 *   轮1「继续」→ prevQuery = '继续'
 *   轮2「继续」→ effQuery = '继续 继续'
 * 原来「我显卡是什么型号」的话题被彻底冲掉，5 分钟缓存还会继续复用这份错结果。
 * 实测日志里能直接看到 `recall-memo-hit q=继续 继续`。
 *
 * 另一条被测试打回来的教训：不能按「字数 < 10 算短消息」来判续句 ——
 * 中文问句天然短，「我的显卡是什么型号」只有 9 个字却是完整的提问，
 * 那样判会让它反而进不了话题记忆。所以续句按语义认，弱消息才看长度。
 *
 * @param {string} text 本轮用户发言原文
 * @param {string} prevQuery 上一轮留下的话题
 * @returns {{effQuery: string, nextPrev: string}}
 */
export function planQuery(text, prevQuery) {
  const ask = cleanQuery(text)
  const topic = String(prevQuery || '')
  const weak = CONTINUATION.test(ask) || ask.length <= WEAK_MAX_CHARS

  if (!weak) return { effQuery: ask, nextPrev: ask.slice(0, PREV_QUERY_MAX) }
  // 弱消息：拼上话题去检索，但话题本身原样保留
  return { effQuery: topic ? `${topic} ${ask}` : ask, nextPrev: topic }
}

/** 检索 query 的最大长度：长粘贴不能整段塞进检索（既慢又跑偏）。 */
export const USER_TEXT_MAX = 500

/** 头尾都保留：问题/结论通常压在末尾，尾部拿更大份额（60%），开头只当背景。 */
const USER_TEXT_TAIL_RATIO = 0.6

/** 省略标记：用一行省略号隔开首尾两段，比单字符 `…` 更容易一眼看出中间被跳过。 */
const USER_TEXT_ELLIPSIS = '\n…\n'

/** 尾部对齐到完整句子时最多向前的回退量占正文预算的比例（防止把整段日志拖进来）。 */
const SENTENCE_LOOKBACK_RATIO = 0.5

/** 句子/行边界：中文句末标点、问号感叹号分号、换行，以及后接空白/行尾的英文句点。 */
function isSentenceBoundaryAt(text, i) {
  const ch = text[i]
  if (ch === undefined) return false
  if ('。！？!?；;\n'.includes(ch)) return true
  if (ch === '.') {
    const next = text[i + 1]
    return next === undefined || /\s/.test(next)
  }
  return false
}

/** 区域内最后一个句子边界下标；没有则 -1。 */
function lastSentenceBoundary(text) {
  for (let i = text.length - 1; i >= 0; i -= 1) {
    if (isSentenceBoundaryAt(text, i)) return i
  }
  return -1
}

/**
 * 长用户发言的头尾保留式截断（替代单纯的 slice(0, 500)）。
 *
 * 2026-11 召回质量实测：用户把整段构建日志/报错贴进来时，真正的问题往往在**最后一行**
 * （「…以上是日志，我显卡是什么型号？」）。旧的 `slice(0, 500)` 只留下开头 500 字日志，
 * 检索 query 里完全没有查询意图，召回结果自然答非所问。
 *
 * 取舍：
 * - 头尾都留（尾 60%）：开头保留「粘贴的是什么」的背景，末尾保住真正的问题；
 * - 尾部尽量对齐到**完整句子**起点（最多向前回退尾部预算一半），避免 query 从半句开始；
 * - 总长仍严格限制在 max（默认 500），绝不会把整段日志塞进检索——500 是既有上限，
 *   长消息仍挤掉中间部分，只是不再固定只保开头。
 */
export function clipUserText(text, max = USER_TEXT_MAX) {
  const s = String(text == null ? '' : text)
  if (s.length <= max) return s
  const room = max - USER_TEXT_ELLIPSIS.length
  if (room < 8) return s.slice(0, max)

  const tailBudget = Math.max(1, Math.round(room * USER_TEXT_TAIL_RATIO))
  // 头部至少保留 room 的 30%（且不少于 20 字符）：开头是「这段粘贴在讲什么」的背景。
  const headMin = Math.min(room - tailBudget, Math.max(20, Math.round(room * 0.3)))
  let tailStart = s.length - tailBudget

  // 完整句子优先：尾部起点若落在句子中间，向前对齐到最近的句末/行尾之后。
  const maxLookback = Math.min(
    Math.floor(tailBudget * SENTENCE_LOOKBACK_RATIO),
    room - headMin - tailBudget,
  )
  if (maxLookback > 0) {
    const from = tailStart - maxLookback
    const boundary = lastSentenceBoundary(s.slice(from, tailStart))
    if (boundary >= 0) tailStart = from + boundary + 1
  }
  // 对齐可能让尾巴变长：再钳一次，保证头部预算不被吃光。
  tailStart = Math.max(tailStart, s.length - (room - headMin))

  const tail = s.slice(tailStart)
  const head = s.slice(0, room - tail.length)
  return `${head}${USER_TEXT_ELLIPSIS}${tail}`
}

/**
 * 取出本轮最后一条**真正的用户发言**，长消息按「头 + 尾」截断到 500 字。
 *
 * 来源过滤必须用黑名单：曾写成 `kind !== 'user'` 的白名单判断，结果把 headless 等
 * 未知 kind 的真实用户消息一起挡掉了，表现为自动召回彻底失效。未知 kind 一律保守放行。
 *
 * 截断走 clipUserText（头尾保留）：长粘贴的问题在末尾，只保开头会丢查询意图。
 */
export function userTextOf(messages) {
  const users = (messages || []).filter((m) => m && m.role === 'user' && Array.isArray(m.content))
  for (let i = users.length - 1; i >= 0; i -= 1) {
    const kind = users[i].source && users[i].source.kind
    if (kind === 'runtime-context' || kind === 'system-prompt' || kind === 'tool') continue
    const text = users[i].content
      .filter((c) => c && c.type === 'text' && typeof c.text === 'string')
      .map((c) => c.text)
      .join('')
      .trim()
    if (!text) continue
    if (INJECTED_NOISE.test(text)) continue   // 上下文/提醒/技能目录，不是用户发言
    if (AGENT_NOISE.test(text)) continue      // agent 间消息/子任务提示/系统事件
    if (SYSTEM_NOTICE.test(text)) continue    // 界面渲染的重试/失败通知，不是用户提问
    return clipUserText(text)
  }
  return ''
}

/**
 * 召回正文 → 系统提示里的一段文字。
 *
 * 为什么要走系统提示而不是往 messages 里塞消息：
 * pre-step 只能追加 user 消息，那会在会话窗口里渲染成一条巨大的「用户发言」，
 * 实测占满整屏、观感极差。改走 systemPrompt 的动态 context 后，模型照样看到，界面干净。
 */
export function makeRecallSection(body, scopeNote = '') {
  return `\n\n【记忆库召回】以下是系统从用户长期记忆库检索到的相关条目，供参考。`
    + `它们不是用户本轮的发言，只在确实相关时引用；标了 [低置信] 的不得当事实引用。标了 [久未验证] 的需先确认。`
    + (scopeNote ? `\n${scopeNote}` : '')
    + `\n\n${body}`
}

/** 召回行的语义键：同一实体/字段视为同一事实，供「项目优先、个人去重」使用。 */
function recallLineKey(kind, body) {
  if (kind === 'semantic') {
    const match = /^\[([^\]]+)\]\s*(\S+)/.exec(body)
    if (match) return 'semantic|' + match[1].toLowerCase() + '|' + match[2].toLowerCase()
  }
  return kind + '|' + body.replace(/\s*\((?:证据×[^)]*|发生于[^)]*|技能·[^)]*)\)\s*$/, '')
    .replace(/\s+/g, ' ').trim()
}

function recallLines(context, scope) {
  const lines = []
  for (const raw of String(context || '').replace(/\r\n?/g, '\n').split('\n')) {
    const match = /^-\s+(?:\[[^\]]+\]\s+)*\((semantic|episodic|procedural|working):[^)]+\)\s+(.*)$/.exec(raw)
    if (!match) continue
    lines.push({ scope, kind: match[1], body: match[2], key: recallLineKey(match[1], match[2]), line: raw })
  }
  return lines
}

/**
 * 合并「当前工作区」与「个人」两路召回。
 *
 * - 项目条目在前；同一 semantic 实体/字段在两边都有时保留项目值（项目规则覆盖个人默认）。
 * - 只在一侧有内容时原样返回，避免给单层召回加噪音。
 * - 两边都有时给每行追加〔项目〕/〔个人〕，并在段落头说明冲突优先级。
 */
export function mergeRecallResults(workspace, personal) {
  const ws = workspace && typeof workspace === 'object' ? workspace : null
  const ps = personal && typeof personal === 'object' ? personal : null
  if (!ws?.context) return ps || ws || { context: '', hits: [], injectedCount: 0 }
  if (!ps?.context) return ws
  const wsLines = recallLines(ws.context, 'workspace')
  const psLines = recallLines(ps.context, 'personal')
  if (!wsLines.length || !psLines.length) return ws.context.length >= ps.context.length ? ws : ps
  const seen = new Set(wsLines.map((line) => line.key))
  const kept = [...wsLines]
  for (const line of psLines) {
    if (seen.has(line.key)) continue
    seen.add(line.key)
    kept.push(line)
  }
  const context = kept.map((line) => line.line + (line.scope === 'workspace' ? ' 〔项目〕' : ' 〔个人〕')).join('\n')
  const wsKeys = new Set(wsLines.map((line) => line.key))
  const personalHits = (ps.hits || []).filter((hit) => {
    const kind = String(hit?.kind || '')
    const text = String(hit?.text || '')
    return !wsKeys.has(recallLineKey(kind, text))
  })
  return {
    ...ws,
    context,
    hits: [...(ws.hits || []).map((hit) => ({ ...hit, scope: 'workspace' })),
      ...personalHits.map((hit) => ({ ...hit, scope: 'personal' }))],
    injectedCount: kept.length,
    rawCount: (Number(ws.rawCount) || 0) + (Number(ps.rawCount) || 0),
    afterGateCount: (Number(ws.afterGateCount) || 0) + (Number(ps.afterGateCount) || 0),
    mergedScopes: true,
    scopeNote: '〔项目〕来自当前工作区，〔个人〕来自个人记忆；同一实体/字段冲突时以〔项目〕为准。',
  }
}

/**
 * 单条事实注入时的长度上限。
 *
 * 为什么不是简单 slice(0, 90)：
 * 2026-11-03 的召回质量评估实测发现，事实的「结论」经常在句子尾部 ——
 *   `[amd] ...9955hx(16核32线程,zen5,基频2.5ghz加速约5.4ghz) + nvidia …`  → 16GB 内存被切掉
 *   `[user] 安装位置偏好 ...不要往c盘塞 ｜生效条件: … ；环境: C盘为系统盘且占用率高…` → 「紧张/85%」被切掉
 *   `[user] prefers 给 dsh 桌面版装插件不能走 dsh plugin --profile desktop add(electro…` → 「electron 保留名」被切掉
 * 盲截断头部会把「因为…所以…」的后半句整个扔掉，模型拿到半句话反而更容易答错。
 * 改为头 + 尾各留一段，中间用 … 表示省略。
 *
 * 上限为什么是 160 而不是 90：实测库里 active 语义事实的长度分布
 *   p50=30 / p80=230 / p90=389 / p95=521 字
 * 90 字只能完整保留 7 成，160 能保留 76%，而每条多出来的几十字
 * 远比「模型答错后再问一遍」便宜。真正的预算控制靠 maxItems（默认 5 条），
 * 不靠把单条切到残废。
 */
export const SINGLE_MAX_CHARS = 160

/** 头部保留比例（剩下的给尾部） */
const HEAD_RATIO = 0.62

/**
 * 事实正文后面常跟一条结构化旁注：` ｜生效条件: …；环境: …；失效: …`。
 *
 * 它不是正文的延伸，而是检索侧给的「这条事实在什么条件下成立」，
 * 恰恰经常正是答案所在 —— 「为什么不愿装 C 盘」的答案
 * `环境: C盘为系统盘且占用率高` 就整条待在这个后缀里。
 * 硬按字符数截会把后缀切掉一半，所以先把它单独拿出来按整体保留。
 */
const META_SPLIT = ' ｜'
/** 后缀最多占单条预算的比例：超过就说明这不是旁注而是正文，退回普通截断 */
const META_MAX_SHARE = 0.55

/**
 * 头尾保留式截断：`abc…xyz`，总长不超过 max。
 *
 * 有 ` ｜` 结构化后缀时先拆开：后缀够短就整条留住，正文吃剩下的额度。
 * 这样「条件/环境/失效」这类元数据不会因为正文太长而被切掉。
 */
export function ellipsize(text, max = SINGLE_MAX_CHARS) {
  const s = String(text || '')
  if (s.length <= max) return s

  const at = s.indexOf(META_SPLIT)
  if (at > 0) {
    const body = s.slice(0, at)
    const meta = s.slice(at)
    if (meta.length <= Math.floor(max * META_MAX_SHARE) && meta.length < max - 20) {
      const room = Math.max(20, max - meta.length - 1)
      return `${body.length <= room ? body : ellipsizeBody(body, room)}${meta}`
    }
  }
  return ellipsizeBody(s, max)
}

/** 纯头尾截断（不处理结构化后缀，避免递归） */
function ellipsizeBody(text, max) {
  const head = Math.max(1, Math.floor(max * HEAD_RATIO))
  const tail = Math.max(1, max - head - 1)   // -1 给省略号本身
  return `${text.slice(0, head)}…${text.slice(-tail)}`
}

/**
 * Keep ranked facts distinct by content, entity and conditions. Trim only after deduplication,
 * so facts that differ in a value hidden by the display budget still keep separate identities.
 */
export function condenseRecall(stdout, maxItems, { maxChars = 0 } = {}) {
  const out = []
  const perEntity = new Map()
  const seen = new Set()
  for (const raw of String(stdout || '').replace(/\r\n?/g, '\n').split('\n')) {
    const match = raw.match(/^-\s+(\[低置信\]\s+)?(\[规律\]\s+)?\(([a-z]+):-?[\d.]+\)\s+(.*)$/)
    if (!match) continue
    const [, low, rule, kind, body] = match
    const text = body
      .replace(/\s*\((?:证据×\d+[^)]*|发生于[^)]*|技能·[^)]*)\)/g, '')
      .replace(/\s+/g, ' ')
      .trim()
    if (!text || /退出码|工具轮次|结果如下|\|\s*---\s*\||\^\s*$/i.test(text)) continue
    if (TOOL_NARRATION.test(text.replace(/^\[[^\]]*\]\s*/, '').replace(/^[a-z_]+\s+/i, ''))) continue

    const key = JSON.stringify([kind, Boolean(rule), text])
    if (seen.has(key)) continue
    const entity = /^\[([^\]]+)\]/.exec(text)?.[1]
    if (entity && (perEntity.get(entity) || 0) >= 2) continue

    const flags = `${low ? '[低置信] ' : ''}${rule ? '[规律] ' : ''}`
    const stale = text.includes('[久未验证]') ? '[久未验证] ' : ''
    const content = stale ? text.replace('[久未验证]', '').replace(/ {2,}/g, ' ').trim() : text
    const prefix = flags + stale
    out.push({
      compact: prefix + ellipsize(content, SINGLE_MAX_CHARS - prefix.length),
      full: kind === 'semantic' ? prefix + content : null,
    })
    seen.add(key)
    if (entity) perEntity.set(entity, (perEntity.get(entity) || 0) + 1)
    if (out.length >= maxItems) break
  }
  // Reserve the existing compact text for every selected row first.
  // A whole fact may use spare room without displacing another row.
  const separators = Math.max(0, out.length - 1)
  const budget = Math.min(maxChars, maxItems * SINGLE_MAX_CHARS + Math.max(0, maxItems - 1))
  let spare = budget - separators - out.reduce((sum, item) => sum + item.compact.length, 0)
  return out.map(({ compact, full }) => {
    const extra = full ? full.length - compact.length : 0
    if (extra <= 0 || extra > spare) return compact
    spare -= extra
    return full
  }).join('\n')
}
