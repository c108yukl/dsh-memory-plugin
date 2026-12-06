import { createHash } from 'node:crypto'
import { open, realpath } from 'node:fs/promises'
import { basename, isAbsolute, join, normalize, relative } from 'node:path'

const SESSION = /^[\w-]{1,180}$/
const PROJECT_FILES = ['README.md', 'README.zh.md', 'AGENTS.md', 'docs/README.md']
const MAX_QUEUE = 48

function inputError(message, code = 'BAD_ARGS') {
  return Object.assign(new Error(message), { code })
}

export function workspaceOf(header) {
  if (typeof header?.cwd !== 'string' || !isAbsolute(header.cwd) || header.cwd.includes('\0')) return null
  let cwd = normalize(header.cwd)
  if (process.platform === 'win32') cwd = cwd.replace(/^[a-z]:/i, (drive) => drive.toUpperCase())
  return { cwd, key: createHash('sha256').update(cwd, 'utf8').digest('hex'), name: basename(cwd) || cwd }
}

function textOf(message) {
  return Array.isArray(message?.content) ? message.content
    .filter((block) => block?.type === 'text' && typeof block.text === 'string')
    .map((block) => block.text).join('\n').trim() : ''
}

const SENSITIVE = /\b(?:sk-[\w-]{8,}|gh[pousr]_[\w]{12,}|hf_[\w]{12,}|AKIA[A-Z0-9]{16}|xox[baprs]-[\w-]{8,})\b|-----BEGIN [^\n]*PRIVATE KEY-----|(?:api[ _-]?key|access[ _-]?token|secret|password|passwd|bearer|密钥|密码|令牌)\s*[:=：]\s*\S+/iu

function safeText(value) {
  return SENSITIVE.test(value) ? '（原文包含疑似凭证，已隐藏）' : value
}

async function documentsOf(workspace) {
  let root
  try { root = await realpath(workspace.cwd) } catch { return [] }
  const documents = []
  for (const name of PROJECT_FILES) {
    const file = join(root, name)
    let handle
    try {
      if (await realpath(file) !== file || relative(root, file).startsWith('..')) continue
      handle = await open(file, 'r')
      const stat = await handle.stat()
      if (!stat.isFile() || stat.size > 512 * 1024) continue
      const buffer = Buffer.alloc(4096)
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0)
      const source = buffer.subarray(0, bytesRead).toString('utf8')
      const headings = source.split(/\r?\n/).filter((line) => /^#{1,4} /.test(line) && !SENSITIVE.test(line))
        .slice(0, 6).map((line) => line.replace(/^#+ /, '').slice(0, 150))
      documents.push({ path: name, headings, updatedAt: stat.mtime.toISOString() })
    } catch {
      // Missing or unreadable project files are simply unavailable.
    } finally {
      await handle?.close()
    }
  }
  return documents
}

function service(ctx, key) {
  try { return ctx?.get?.(key, false) } catch { return undefined }
}

export async function sessionAuthority(ctx, sessionId) {
  if (typeof sessionId !== 'string' || !SESSION.test(sessionId)) throw inputError('会话编号无效')
  const live = service(ctx, 'sessions')?.get?.(sessionId)
  if (live?.header?.id === sessionId) return { header: live.header, live }
  const query = service(ctx, 'sessionQuery')
  const rows = await query?.filterSessions?.([{ kind: 'id', values: [sessionId] }], AbortSignal.timeout(5000))
  const header = rows?.find((record) => record.header?.id === sessionId)?.header
  if (!header) throw inputError('DSH 找不到这条会话', 'NOT_FOUND')
  return { header, live: null }
}

export async function originalEvent(ctx, caller, sessionId, seq) {
  const org = await sessionAuthority(ctx, sessionId)
  const expected = workspaceOf(caller.header)?.key
  const actual = workspaceOf(org.header)?.key
  if (caller.header.id !== sessionId && (!expected || actual !== expected)) {
    throw inputError('该来源不在当前工作区内', 'NOT_FOUND')
  }
  const query = service(ctx, 'sessionQuery')
  let data
  try {
    data = query?.readEvent
      ? await query.readEvent({ sessionId, seq, before: 0, after: 0 }, AbortSignal.timeout(5000))
      : { target: org.live?.eventAt?.(seq), session: org.header }
  } catch (error) {
    if (['SESSION_QUERY_EVENT_NOT_FOUND', 'SESSION_QUERY_SESSION_NOT_FOUND'].includes(error?.code)) {
      throw inputError('原始消息已不可用', 'NOT_FOUND')
    }
    throw error
  }
  if (data?.session?.id !== sessionId || workspaceOf(data.session)?.key !== actual) {
    throw inputError('来源会话不匹配', 'NOT_FOUND')
  }
  const event = data.target
  const text = event?.type === 'assistant/message' ? textOf(event.data.message)
    : event?.type === 'user/message' && event.data?.source?.kind === 'user' ? textOf(event.data) : ''
  if (!text) throw inputError('找不到对应的原始消息', 'NOT_FOUND')
  return { sessionId, seq, role: event.type === 'user/message' ? 'user' : 'assistant', text: safeText(text).slice(0, 16000) }
}

export function findSaveEvent(live, messageId) {
  if (typeof messageId !== 'string' || !messageId || messageId.length > 300) throw inputError('消息编号无效')
  const event = live?.snapshotEvents?.().findLast((record) =>
    record.type === 'assistant/message' && !record.data.interrupted && record.data.message?.id === messageId)
  const text = textOf(event?.data.message)
  if (!event || !text) throw inputError('回复尚未落盘，或原消息不在当前会话', 'NOT_FOUND')
  return { seq: event.seq, text: safeText(text).slice(0, 12000) }
}

export async function sourceForSave(ctx, authority, messageId) {
  if (authority.live) return findSaveEvent(authority.live, messageId)
  const snapshot = await service(ctx, 'sessionQuery')?.readSession?.(authority.header.id)
  if (snapshot?.session?.id !== authority.header.id
    || workspaceOf(snapshot.session)?.key !== workspaceOf(authority.header)?.key) {
    throw inputError('原始会话已不可用', 'NOT_FOUND')
  }
  return findSaveEvent({ snapshotEvents: () => snapshot.events }, messageId)
}

export function explicitSaveArgs(session, args) {
  const { entity, relation, value, quote } = args
  if ([entity, relation, value, quote].some((item) => typeof item !== 'string' || !item.trim())
    || quote.length > 1000 || !quote.includes(value)) {
    throw inputError('请引用当前轮用户原话，记忆值必须出现在所引用的原话中')
  }
  if (SENSITIVE.test([entity, relation, value, quote].join('\n'))) throw inputError('内容疑似含有凭证')
  const header = session?.header
  if (!header || header.origin) throw inputError('需要在当前聊天中保存')
  const events = session.snapshotEvents?.() ?? []
  const turnStart = events.findLastIndex((event) => event.type === 'turn/start')
  const original = turnStart < 0 ? undefined : events.slice(turnStart + 1).findLast((event) =>
    event.type === 'user/message' && event.data?.source?.kind === 'user' && textOf(event.data).includes(quote))
  if (!original || SENSITIVE.test(textOf(original.data))) throw inputError('当前轮没有可核对的用户原话')
  const workspace = args.scope === 'global' ? null : workspaceOf(header)
  const operationId = createHash('sha256').update(JSON.stringify([original.seq, entity, relation, value])).digest('hex')
  return { sessionId: header.id, workspaceKey: workspace?.key, workspaceName: workspace?.name,
    seq: original.seq, operationId, entity, relation, value }
}

export function explicitLessonArgs(session, args) {
  const { goal = '', outcome = 'failure', cause = '', fix = '', lesson = '', quote = '' } = args || {}
  const values = [goal, outcome, cause, fix, lesson, quote]
  if (values.some((item) => item != null && typeof item !== 'string')) {
    throw inputError('经历字段必须是字符串')
  }
  if (!quote.trim() || quote.length > 1000) {
    throw inputError('请引用本轮用户原话作为这条经历的来源')
  }
  if (!['success', 'failure', 'mixed'].includes(outcome)) {
    throw inputError('结果只能是 success / failure / mixed')
  }
  if (![goal, cause, fix, lesson].some((item) => item.trim())) {
    throw inputError('至少要填写目标、原因、修复或教训中的一项')
  }
  if (SENSITIVE.test(values.join('\n'))) throw inputError('内容疑似含有凭证')
  const header = session?.header
  if (!header || header.origin) throw inputError('需要在当前聊天中保存')
  const events = session.snapshotEvents?.() ?? []
  const turnStart = events.findLastIndex((event) => event.type === 'turn/start')
  const original = turnStart < 0 ? undefined : events.slice(turnStart + 1).findLast((event) =>
    event.type === 'user/message' && event.data?.source?.kind === 'user' && textOf(event.data).includes(quote))
  if (!original || SENSITIVE.test(textOf(original.data))) throw inputError('当前轮没有可核对的用户原话')
  const workspace = args?.scope === 'global' ? null : workspaceOf(header)
  const operationId = createHash('sha256').update(JSON.stringify([
    original.seq, goal, outcome, cause, fix, lesson,
  ])).digest('hex')
  return {
    sessionId: header.id, workspaceKey: workspace?.key, workspaceName: workspace?.name,
    seq: original.seq, operationId, goal, outcome, cause, fix, lesson, quote,
  }
}

export function createWorkspaceWorkflow(ctx, read, request) {
  const current = new WeakMap()
  const pending = new Map()
  const recent = new Map()
  let tail = Promise.resolve()
  let queued = 0
  let active = false
  const identity = (cfg) => JSON.stringify([cfg.projectPath, cfg.profile, cfg.userId])
  const jobId = (session, turn) => JSON.stringify([session, turn])
  const notify = (key, value) => {
    recent.set(key, value)
    if (recent.size > 128) recent.delete(recent.keys().next().value)
  }

  const dispose = ctx.on('session/event', (session, event) => {
    const cfg = read()
    if (!active || !cfg.enabled || !cfg.autoMemory || session?.header?.origin) return
    const workspace = workspaceOf(session.header)
    if (event?.type === 'turn/start') {
      current.set(session, { turn: event.data.turn, messages: [], hasUserText: false })
      return
    }
    const state = current.get(session)
    if (!state) return
    if (event.type === 'user/message' && event.data?.source?.kind === 'user') {
      const text = textOf(event.data)
      if (text) state.hasUserText = true
      if (text && !SENSITIVE.test(text) && state.messages.length < 6) {
        state.messages.push({ seq: event.seq, text: text.slice(0, 4000) })
      }
    }
    if (event.type !== 'turn/end') return
    current.delete(session)
    if (event.data?.reason?.kind !== 'completed' || state.turn !== event.data.turn || !state.hasUserText) return
    const sessionId = session.header.id
    const key = jobId(sessionId, state.turn)
    const owner = identity(cfg)
    if (pending.has(key)) return
    if (queued >= MAX_QUEUE) {
      notify(key, { sessionId, turn: state.turn, status: 'failed', code: 'QUEUE_FULL', owner })
      return
    }
    queued++
    pending.set(key, { sessionId, turn: state.turn, status: 'queued', owner })
    tail = tail.then(async () => {
      const live = read()
      if (!active || !live.enabled || !live.autoMemory || identity(live) !== owner) return
      pending.get(key).status = 'running'
      const args = { sessionId, turn: state.turn, messages: state.messages,
        workspaceKey: workspace?.key, workspaceName: workspace?.name, refreshCard: live.projectCards === true }
      try {
        if (args.refreshCard && workspace) args.documents = await documentsOf(workspace)
        const latest = read()
        if (!active || !latest.enabled || !latest.autoMemory || identity(latest) !== owner) return
        if (!latest.projectCards) {
          args.refreshCard = false
          delete args.documents
        }
        await request('workspace.turn', args)
        recent.delete(key)
      } catch (error) {
        notify(key, { sessionId, turn: state.turn, status: 'failed', code: error?.code || 'FAILED', owner })
      }
    }).finally(() => { queued--; pending.delete(key) })
  })
  active = true

  return {
    dispose() { active = false; dispose?.() },
    status(sessionId) {
      return [...pending.values(), ...recent.values()].filter((item) =>
        item.sessionId === sessionId && item.owner === identity(read())).slice(-10)
        .map(({ owner, ...item }) => item)
    },
    documentsOf,
  }
}
