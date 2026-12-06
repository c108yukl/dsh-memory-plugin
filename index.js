/**
 * dsh-supermemory-plugin —— 把本机 memory-agent 类脑记忆系统接进 DeepSeek Harness
 *
 * 架构：不重写 Python，只做壳。
 *   宿主侧（本文件）：注册工具 / 系统提示词 / skill / 设置页后端路由
 *   浏览器侧（client.js）：设置面板
 *   执行层（lib/runner.js）：spawn `python main.py <子命令>`
 *
 * 一个必须处理好的细节：设置页只能改 volatile 字段，而 volatile 变更**不会**重跑
 * apply()（Cordis 只替换引用，不重建 fiber）。所以「总开关」这类会影响挂载的字段，
 * 必须自己监听 loader/volatile-update 并手动卸载/重挂。
 */

import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import z from '@deepseek-ai/schemastery'

import { appendTiming, createRunner, MemoryAgentError } from './lib/runner.js'
import {
  isOpenCodeUrl, openCodeHeaders, PROVIDER_PRESETS, readDshCredential, OPENCODE_CREDENTIAL,
  buildModelEnv, CHANNEL_ENV,
} from './lib/providers.js'
import { createMemoryBridge, MemoryBridgeError } from './lib/memory-bridge.js'
import { condenseRecall, makeRecallSection, mergeRecallResults, planQuery, userTextOf } from './lib/recall-text.js'
import { createRecallStore } from './lib/recall-store.js'
import { makeTtlCache } from './lib/cache.js'
import { buildTools } from './lib/tools.js'
import { readEnvFile, resolveBackend } from './lib/backend-runtime.js'
import { createWorkspaceWorkflow, explicitLessonArgs, explicitSaveArgs, originalEvent, sessionAuthority, sourceForSave, workspaceOf } from './lib/workspace-memory.js'
import {
  computeContentRevision, createScheduleController, MAINTENANCE_BUSY_CODE,
  nextDailyRunAt, SCHEDULE_STATE_FILE, shouldSkipUnchanged,
} from './lib/schedule.js'

export const name = 'dsh-supermemory-plugin'
export const inject = ['tools']

/** 默认项目路径（用户机器上的实际位置） */
const DEFAULT_PROJECT = process.env.MEMAGENT_HOME || process.env.MEMAGENT_PROJECT || ''

export const Config = z.object({
  /** 总开关：关掉后工具、提示词、HTTP 全部卸载 */
  enabled: z.boolean().default(true).extra('volatile', true),

  /* ── 连接 ── */
  projectPath: z.string().default(DEFAULT_PROJECT).extra('volatile', true),
  pythonPath: z.string().default('python').extra('volatile', true),
  profile: z.string().default('').extra('volatile', true),
  userId: z.string().default('').extra('volatile', true),
  /** 按工作区路由到独立记忆用户：JSON 对象 {绝对路径: 用户ID}，未命中走 userId */
  sessionUserRoutes: z.string().default('').extra('volatile', true),

  /* ── 检索 ── */
  topK: z.natural().default(5).extra('volatile', true),
  timeoutMs: z.natural().default(120000).extra('volatile', true),

  /* ── 挂载开关 ── */
  registerTools: z.boolean().default(true).extra('volatile', true),
  injectPrompt: z.boolean().default(true).extra('volatile', true),
  registerSkill: z.boolean().default(true).extra('volatile', true),
  exposeHttp: z.boolean().default(true).extra('volatile', true),

  /* ── 自动召回 ── */
  /** 每轮模型请求前自动检索并注入相关记忆。默认关：实测每次多花约 0.6 秒 */
  autoRecall: z.boolean().default(false).extra('volatile', true),
  autoMemory: z.boolean().default(true).extra('volatile', true),
  projectCards: z.boolean().default(false).extra('volatile', true),
  /**
   * 召回触发方式。
   * - always：只要本轮有真实的用户发言就召回（真·自动，默认）
   * - keyword：只有命中关键词才召回，省性能但会漏
   * 早期只有 keyword 一种，结果「你能看到记忆吗」这种问法完全触发不了，属于设计错误。
   */
  autoRecallMode: z.string().default('always').extra('volatile', true),
  /** 召回条数 */
  autoRecallTopK: z.natural().default(3).extra('volatile', true),
  /** 单次召回的超时；超时即静默跳过 */
  autoRecallTimeoutMs: z.natural().default(25000).extra('volatile', true),
  /** 实际注入几条：检索可以多取，注入要精简，省上下文 */
  autoRecallInjectMax: z.natural().default(5).extra('volatile', true),
  /** autoRecallMode=keyword 时才生效的触发词 */
  autoRecallHints: z.string()
    .default('记得|还记得|之前|以前|上次|我说过|我喜欢|我不喜欢|我讨厌|我是|我叫|我的|习惯|偏好|约定|记忆|记住|知道|了解|背景|情况')
    .extra('volatile', true),
  /** 给自动召回应用来源与相关性过滤。失败时跳过本轮。 */
  autoRecallGate: z.boolean().default(true).extra('volatile', true),
  /**
   * 注入的向量相似度门槛（0~1）。
   *
   * 不能只信上游 injector 的默认门槛：它的判定是「FTS 命中 **或** vec ≥ 0.65」，
   * 而中文是 2-gram 分词，「今天天气怎么样」的 今天/天天/天气/怎么/么样 能撞上一大堆
   * 记忆词 —— 实测 8 道无关题的 `fts` 几乎全为 true，上游门槛等于不过滤
   * （平均残留 6.75 条）。真正的区分度只来自 meta.vec。
   *
   * 16 道「该命中」+ 8 道「不该命中」的扫描结果（`test/_gate-sweep.py`）：
   *   vec≥0.65 → 召回 12/16、无关残留 10 条
   *   vec≥0.60 → 召回 15/16、无关残留 10 条
   *   vec≥0.55 → 召回 **16/16**、无关残留 10 条  ← 选它
   *   上游默认 → 召回 14/16、无关残留 54 条
   * 0.55 以下不再更差但也没更好，取「全召回 + 最低假阳性」的这一档。
   * 设为 0 可关掉这层额外收紧，完全交给上游。
   */
  autoRecallMinVec: z.number().default(0.55).extra('volatile', true),
  /**
   * 技能（procedural）触发词对查询的 2-gram 覆盖率门槛。
   *
   * 上游只要求「有 1 个 bigram 交集」就带出技能，中文下这对短问句太松：
   * 「1+1 等于几」的 1+/+1/1等/等于 撞上「Tencent 聊天记录解密」的 trigger，
   * 覆盖率 12.5% 也会被带出并注入 742 字。实测 0.2 → 0.3 能把 8 道无关题
   * 的残留从 4 条压到 0 条，而该命中的题保留条数几乎不变。
   */
  autoRecallMinSkillCoverage: z.number().default(0.3).extra('volatile', true),

  /* ── 探针自动分析（分片 / 定期回收）── */
  /** 是否定期跑「分片 LLM 分析 → 登记探针 → 合并回收」。默认开：每 24h 一次，维护模型不可用时只跑规则 */
  probeAutoAnalyze: z.boolean().default(true).extra('volatile', true),
  /** 自动分析间隔（小时）。只在 probeAutoAnalyze 开启时生效 */
  probeAutoAnalyzeHours: z.natural().default(24).extra('volatile', true),
  /** 每次交给 LLM 的最大事实条数；默认 500（0.5k），大库自动切片 */
  probeShardMax: z.natural().default(500).extra('volatile', true),

  /* ── 自动睡眠巩固（NREM×3 + REM）── */
  /** 每天固定时刻自动跑睡眠巩固。默认开：用户可在设置里关闭 */
  sleepAuto: z.boolean().default(true).extra('volatile', true),
  /** 睡眠巩固的执行小时（本地时间，0-23）。只在 sleepAuto 开启时生效 */
  sleepAutoHour: z.natural().default(4).extra('volatile', true),

  /* ── 模型通道：留空就完全用项目 .env 里的配置 ── */
  /** 主对话通道（记忆整理、冲突裁决用） */
  chatBaseUrl: z.string().default('').extra('volatile', true),
  chatModel: z.string().default('').extra('volatile', true),
  /** 维护通道 */
  maintenanceBaseUrl: z.string().default('').extra('volatile', true),
  maintenanceModel: z.string().default('').extra('volatile', true),
  maintenanceApiKey: z.string().default('').extra('volatile', true),
  chatApiKey: z.string().default('').extra('volatile', true),
  /** 嵌入通道 —— 召回质量全靠它，欠费时会退化成 hash 兜底 */
  embedBaseUrl: z.string().default('').extra('volatile', true),
  embedModel: z.string().default('').extra('volatile', true),
  embedApiKey: z.string().default('').extra('volatile', true),
  /** 决策通道（SystemOne 门控），留空则继承主对话 */
  decisionBaseUrl: z.string().default('').extra('volatile', true),
  decisionModel: z.string().default('').extra('volatile', true),
  decisionApiKey: z.string().default('').extra('volatile', true),

  /** 记录每次 CLI 调用的耗时到临时文件，用于排查慢在哪 */
  debugTiming: z.boolean().default(false).extra('volatile', true),
})

const USER_ROUTE_ID = /^[a-z0-9][a-z0-9_-]{0,31}$/
const normalizeRouteCwd = (cwd) => String(cwd || '').replace(/[\\/]+$/, '').toLowerCase()

/**
 * 解析 sessionUserRoutes：{"C:/Users/.../.dsh-qqbot/workspace":"ke"}。
 * 只接受绝对工作区路径 + 合法 ASCII 用户 ID；坏条目跳过而不是让整个插件起不来。
 */
export function parseSessionUserRoutes(raw) {
  if (!raw || typeof raw !== 'string') return []
  let map
  try { map = JSON.parse(raw) } catch { return [] }
  if (!map || typeof map !== 'object' || Array.isArray(map)) return []
  const routes = []
  for (const [workspace, userId] of Object.entries(map)) {
    const uid = String(userId || '').trim().toLowerCase()
    if (!USER_ROUTE_ID.test(uid)) continue
    const ws = workspaceOf({ cwd: String(workspace || '') })
    if (!ws) continue
    routes.push({ cwd: normalizeRouteCwd(ws.cwd), key: ws.key, userId: uid })
  }
  return routes
}

export function apply(ctx, config) {
  // —— 启动快照：apply 是否真的跑了、各服务是否就绪（调试用，失败不影响功能）——
  // 注意别和下面的 probe() 函数混了：这个是启动那一刻的一次性记录，
  // 那个是每次要探活 LLM 通道、带 60 秒缓存的函数。
  try {
    const bootSnapshot = {
      at: new Date().toISOString(),
      enabled: config.enabled.get(),
      services: Object.fromEntries(
        ['tools', 'systemPrompt', 'skills', 'webServer', 'connection', 'settings']
          .map((n) => [n, (() => { try { return !!ctx.get(n, false) } catch (e) { return 'ERR:' + e.message } })()]),
      ),
    }
    writeFileSync(join(tmpdir(), 'dsh-supermemory-plugin-probe.json'), JSON.stringify(bootSnapshot, null, 2), 'utf8')
  } catch { /* 探针失败忽略 */ }

  /**
   * 解包 volatile 字段。**每次调用都现取，绝不缓存** ——
   * Volatile 的内部指针是整块替换的，缓存下来的 .get() 结果永远不会更新。
   */
  const read = () => ({
    enabled: config.enabled.get(),
    projectPath: config.projectPath.get(),
    pythonPath: config.pythonPath.get(),
    profile: config.profile.get(),
    userId: config.userId.get(),
    sessionUserRoutes: config.sessionUserRoutes.get(),
    topK: config.topK.get(),
    timeoutMs: config.timeoutMs.get(),
    registerTools: config.registerTools.get(),
    injectPrompt: config.injectPrompt.get(),
    registerSkill: config.registerSkill.get(),
    exposeHttp: config.exposeHttp.get(),
    autoRecall: config.autoRecall.get(),
    autoMemory: config.autoMemory.get(),
    projectCards: config.projectCards.get(),
    autoRecallMode: config.autoRecallMode.get(),
    autoRecallTopK: config.autoRecallTopK.get(),
    autoRecallTimeoutMs: config.autoRecallTimeoutMs.get(),
    autoRecallInjectMax: config.autoRecallInjectMax.get(),
    autoRecallHints: config.autoRecallHints.get(),
    autoRecallGate: config.autoRecallGate.get(),
    autoRecallMinVec: config.autoRecallMinVec.get(),
    autoRecallMinSkillCoverage: config.autoRecallMinSkillCoverage.get(),
    probeAutoAnalyze: config.probeAutoAnalyze.get(),
    probeAutoAnalyzeHours: config.probeAutoAnalyzeHours.get(),
    probeShardMax: config.probeShardMax.get(),
    sleepAuto: config.sleepAuto.get(),
    sleepAutoHour: config.sleepAutoHour.get(),
    debugTiming: config.debugTiming.get(),
    chatBaseUrl: config.chatBaseUrl.get(),
    chatModel: config.chatModel.get(),
    maintenanceBaseUrl: config.maintenanceBaseUrl.get(),
    maintenanceModel: config.maintenanceModel.get(),
    embedBaseUrl: config.embedBaseUrl.get(),
    embedModel: config.embedModel.get(),
    chatApiKey: config.chatApiKey.get(),
    maintenanceApiKey: config.maintenanceApiKey.get(),
    embedApiKey: config.embedApiKey.get(),
    decisionBaseUrl: config.decisionBaseUrl.get(),
    decisionModel: config.decisionModel.get(),
    decisionApiKey: config.decisionApiKey.get(),
  })

  const run = createRunner(read)

  /**
   * 记忆浏览器 / 测试台的常驻 Python 桥。
   * 懒启动：第一次 /memory/* 请求才 spawn（没人打开记忆库页签就不该多一个
   * python 进程）；放在 apply 作用域而不是 mountApi 里，是因为 exposeHttp
   * 热开关会重挂路由 —— 桥不能跟着重建，否则每改一次设置就丢一次进程。
   */
  const memoryBridge = createMemoryBridge(read)
  const recallStore = createRecallStore()

  // 多用户路由：QQ 机器人等工作区可以锁到独立 memory.db，其他会话仍走 userId。
  // 每条路由单独一条常驻桥（不同 --user 无法共享同一个 Python 进程）。
  const routeBridges = new Map()
  const userRoutes = () => parseSessionUserRoutes(read().sessionUserRoutes)
  const bridgeForUser = (userId) => {
    const uid = String(userId || '').trim().toLowerCase()
    const baseUser = String(read().userId || '').trim().toLowerCase()
    if (!uid || uid === baseUser) return memoryBridge
    let bridge = routeBridges.get(uid)
    if (!bridge) {
      bridge = createMemoryBridge(() => ({ ...read(), userId: uid }))
      routeBridges.set(uid, bridge)
    }
    return bridge
  }
  const routeUserIdForHeader = (header) => {
    const ws = workspaceOf(header)
    if (!ws) return ''
    const cwd = normalizeRouteCwd(ws.cwd)
    return userRoutes().find((route) => route.cwd === cwd)?.userId || ''
  }
  const bridgeForHeader = (header) => bridgeForUser(routeUserIdForHeader(header))
  const bridgeForWorkspaceKey = (key) => {
    if (!key) return memoryBridge
    const route = userRoutes().find((item) => item.key === key)
    return bridgeForUser(route?.userId)
  }
  const workspaceRequest = (op, args, options) => (
    bridgeForWorkspaceKey(args?.workspaceKey).request(op, args, options)
  )

  const workspaceWorkflow = createWorkspaceWorkflow(ctx, read, workspaceRequest)
  ctx.effect(() => () => workspaceWorkflow.dispose(), 'memory-agent workspace workflow')
  ctx.effect(() => () => {
    for (const bridge of routeBridges.values()) {
      try { bridge.dispose() } catch { /* 卸载时的桥关闭失败不该阻塞其他清理 */ }
    }
    routeBridges.clear()
  }, 'memory-agent user route bridges')

  /**
   * 维护调度：自动探针 / 自动睡眠 / 手动分析 / 手动 consolidate 共用一把锁，
   * 并把 lastAttempt/lastSuccess/lastFailure/nextRun/running 落到
   * dataDir/schedule-state.json（lib/schedule.js）。放在 apply 作用域而不是
   * mountFeatures 里，原因与 memoryBridge 相同：exposeHttp / 功能开关热改会
   * 重挂 feature，但锁和运行历史不能跟着重置，否则重挂瞬间就可能两个任务并行。
   */
  const maintenance = createScheduleController({
    stateFile: () => join(resolveBackend(read()).dataDir, SCHEDULE_STATE_FILE),
    logger: ctx.logger ?? null,
  })

  /** @type {Array<() => void>} */
  let apiTeardown = []
  /** @type {Array<() => void>} */
  let featureTeardown = []

  /** 探活结果缓存 60s，统计缓存 10s —— 写操作后要主动清掉 */
  const caches = {
    probe: makeTtlCache(60000),
    stats: makeTtlCache(10000),
  }

  /**
   * 探活器：设置页 `/probe` 和模型的 `memory_status` 工具共用同一份缓存。
   *
   * 为什么必须共用：两处各建一个缓存会出现「刚在设置页点过测试连接，转头问模型
   * 记忆系统状态，模型又等 4.7 秒重测一遍」的割裂感；更糟的是两个缓存会在
   * 不同时刻过期，同一分钟内给出互相矛盾的结论。
   *
   * 失败不写缓存（cache.js 里的纪律）：一次网络抖动不能被缓存一分钟。
   */
  const probe = async ({ force = false } = {}) => {
    if (force) caches.probe.clear()
    try {
      const r = await caches.probe.get('status', async () => {
        const { stdout } = await run(['status'], { timeoutMs: 60000 })
        return { ok: true, status: stdout.trim() }
      })
      return r
    } catch (err) {
      return {
        ok: false,
        status: '',
        error: err?.message ?? String(err),
        code: err instanceof MemoryAgentError ? err.code : 'UNKNOWN',
      }
    }
  }

  /**
   * 宿主侧的 settings 服务。浏览器半侧拿不到它（实测 ctx.get('settings') 为 false），
   * 所以配置写回必须由宿主代劳，设置页只发 HTTP。
   */
  let settingsSvc = null

  const disposeAll = (list) => {
    for (const dispose of list.reverse()) {
      try { dispose() } catch (err) { ctx.logger?.warn?.(`[memory-agent] 卸载失败: ${err?.message ?? err}`) }
    }
    return []
  }

  /**
   * 把一个 ctx.inject 子 fiber 转成可调用的 dispose。
   * 为什么必须用 ctx.inject 而不是 ctx.get 一次性探测？
   * 因为服务是**陆续挂载**的：插件 apply 时 webServer / connection 可能还没就绪，
   * 用 ctx.get 判断一次就永远跳过注册了，而且没有任何报错。
   */
  const disposeFiber = (fiber) => () => { try { fiber?.dispose?.() } catch { /* 已卸载 */ } }

  /* ── 接口层：与总开关无关，否则关掉后就再也打不开了（自锁） ── */
  const mountApi = () => {
    const hub = getMemoryApiHub()
    const generation = ++hub.generation
    // 新实例接管前先清掉旧 handler：窗口期内请求会拿到 RESTARTING（可重试），
    // 而不是打进旧实例已 dispose 的桥。
    hub.handler = null
    if (!read().exposeHttp) return

    const handler = (req, res) => handleHttp(req, res, {
      ctx, read, run, getSettings: () => settingsSvc, caches, recall: recallStore.last, recallStore,
      memoryBridge, maintenance, apiHub: hub, workspaceWorkflow, bridgeForUser,
    })
    hub.handler = handler
    apiTeardown.push(() => {
      // 只有「当前这一代」卸载时才清：旧实例的延迟 cleanup 不能把新实例的 handler 清掉。
      if (hub.generation === generation && hub.handler === handler) hub.handler = null
    })

    apiTeardown.push(disposeFiber(ctx.inject(['settings'], (c) => {
      settingsSvc = c.settings
      c.effect(() => () => { settingsSvc = null }, 'dsh-supermemory-plugin: settings 引用')
    })))
    apiTeardown.push(disposeFiber(ctx.inject(['webServer'], (c) => {
      // 路由常驻 + dispatcher 稳定：热重载只换 handler，不再 register 同 path，
      // 从结构上消灭「duplicate route + 旧桥 DISPOSED」这一类事故。
      installMemoryApiRoute(c.webServer, hub, ctx.logger)
    })))
  }

  /* ── 功能层：受总开关与各功能开关控制 ── */
  const mountFeatures = () => {
    const cfg = read()
    if (!cfg.enabled) return

    // ── 工具（tools 是硬依赖，apply 时已就绪）──
    if (cfg.registerTools) {
      for (const tool of buildTools(run, read, {
        probe, workspaceFor: (exec) => workspaceOf(exec?.agent?.session?.header)?.key,
        userFor: (exec) => routeUserIdForHeader(exec?.agent?.session?.header),
        saveInChat: (args, exec) => {
          const input = explicitSaveArgs(exec?.agent?.session, args)
          return bridgeForHeader(exec?.agent?.session?.header).request('workspace.save', {
            ...input, refreshCard: !!input.workspaceKey && read().projectCards,
          }, { signal: exec?.signal })
        },
        saveLesson: (args, exec) => {
          const input = explicitLessonArgs(exec?.agent?.session, args)
          return bridgeForHeader(exec?.agent?.session?.header).request('workspace.lesson', input, { signal: exec?.signal })
        },
        historical: (args, exec) => bridgeForHeader(exec?.agent?.session?.header).request('facts.at', {
          entity: memoryTextParam(args.entity, 80),
          relation: memoryTextParam(args.relation, 80), at: String(args.at || ''),
          workspaceKey: args.scope === 'global' ? undefined : workspaceOf(exec?.agent?.session?.header)?.key,
        }),
      })) {
        featureTeardown.push(ctx.tools.register(tool))
      }
    }

    // ── 系统提示词：等 systemPrompt 出现再挂 ──
    if (cfg.injectPrompt) {
      featureTeardown.push(disposeFiber(ctx.inject(['systemPrompt'], (c) => {
        c.systemPrompt.section({
          name: 'memory-agent',
          order: 3000,
          text: [
            '【长期记忆库】你接了一个跨会话的 memory-agent 记忆系统。',
            '规则：',
            '1. 回答涉及用户个人情况（偏好、身份、背景、历史决策、项目上下文）之前，先用 `memory_retrieve` 查库，不要凭印象回答。',
            '2. 用户明确说「记住…」时使用 `memory_save` 写入，带上支持这条事实的逐字原话，再把保存范围、编号或待裁决状态告诉用户。',
            '3. 隐式自动记忆由设置控制，助手不要自行调用写入工具保存用户未要求保存的内容。',
            '4. 写入内容是用户原话或忠实转述，不夹带你的推测。不确定时先问一句。',
            '5. 检索结果里标了 `[低置信]` 的不得当事实引用；标了「久未验证」（>90 天）的旧事实，引用前先向用户确认。',
            '6. 检索结果与用户当前说法矛盾时，以用户当下的话为准。用户要求更新记忆时使用 `memory_save`。',
            '7. `memory_consolidate` 很慢，只在用户明确要求「整理记忆」时跑。',
            '8. 用 `memory_retrieve` 时**不要**加 `deep` 参数：普通检索约 0.6 秒，深搜要 4.8 秒。'
              + '只有用户明确说「仔细找/深挖/全面查」时才开 deep。',
            '9. 一次回答里不要反复换关键词重试检索。第一次没命中就如实说没找到，问用户要不要放宽条件。',
          ].join('\n'),
        })
      })))
    }

    // ── skill：把项目自带的 SKILL.md 暴露成可按需加载的技能 ──
    if (cfg.registerSkill) {
      featureTeardown.push(disposeFiber(ctx.inject(['skills'], (c) => {
        const content = readSkillDoc(read())
        if (!content) return
        c.skills.register({
          name: 'memory-agent',
          description:
            '接入本机 memory-agent 类脑记忆系统：何时检索、何时写入、如何解读置信度与证据计数、冲突裁决与红线。',
          content,
          whenToUse: '需要深入了解记忆库的使用纪律，或处理冲突/遗忘等敏感操作时',
          invocation: { modelInvocable: true, userInvocable: true },
        })
      })))
    }

    // ── 自动召回 ──
    //
    // 为什么不用 systemPrompt.section：
    // dsh-agent-loop 的 preStep()（第 902 行）先 `systemPrompt.assemble()`，再跑 `agent/pre-step`，
    // 所以钩子里写的东西这一轮的系统提示根本读不到，只能滞后一轮。
    //
    // 正确通道是往 decision.messages 追加一条 source.kind='runtime-context' 的消息：
    //   · role 仍是 user，模型看得到
    //   · source 是 runtime-context（DSH 自己的 SOURCE 常量），UI 归到「上下文」，不算你的发言
    if (cfg.autoRecall) {
      // 注册成 context 而不是 section：
      // buildRequest 里会调 systemPrompt.refreshContext(assembly) 重新求值所有 context，
      // 而这一步发生在 agent/pre-step 之后 —— 所以 pre-step 里检索到的东西，这一轮就能用上。
      // 同时 context 最终会被渲染成 source.kind='runtime-context' 的消息，UI 归到「上下文」，不进对话窗口。
      featureTeardown.push(disposeFiber(ctx.inject(['systemPrompt'], (c) => {
        c.systemPrompt.context({
          name: 'memory-agent-recall',
          order: 2999,
          // 必须始终非空：空文本可能让这个 context 在初始组装时就被排除，
          // 那样 refreshContext 也不会再管它，后续永远不刷新。
          //
          // 按 context.scope 取槽：宿主保证 scope 就是当前 agent 对象
          // （dsh-agent/lib/index.js:291 `{ agent, scope: agent }`），
          // 所以团队模式下每个 agent 只会读到自己那一份召回。
          text: (context) => recallStore.stateOf(context?.agent ?? context?.scope).text
            || '（记忆库本轮暂无相关内容）',
        })
      })))
      featureTeardown.push(ctx.on('agent/pre-step', (payload, next) => (
        recallStep(payload, next, read, bridgeForHeader, recallStore.stateOf(payload?.agent))
      )))
    }

    // ── 维护任务：自动探针 / 自动睡眠 / 手动分析 / 手动 consolidate ──
    //
    // 这四类重任务共享 apply 作用域里的 maintenance 控制器（lib/schedule.js）：
    // 同一时刻只允许一个任务写 SQLite / 调维护模型。后到的自动任务记
    // lastSkip(reason=busy) 并在 10 分钟后重试；手动入口直接返回 409，
    // 不排队 —— 让用户干等 10 分钟再跑没有意义。
    // 锁、lastAttempt/lastSuccess/lastFailure/nextRun/running 与内容修订都落在
    // dataDir/schedule-state.json，设置页 / Token 面板 / /config 读同一份快照。

    // ── 探针定期分析 / 回收 ──
    //
    // 后端 probes.analyze 自己会分片（默认 500 条/片），这里只负责「什么时候跑」：
    // 启动时先查最近一次分析时间（持久化状态优先），提前到点就等剩余时间，避免
    // DSH 每天重启导致 24h 定时器永远轮不到；内容修订没变则跳过重任务并记录原因。
    if (cfg.probeAutoAnalyze) {
      let timer = null
      let stopped = false
      const hours = Math.max(1, Math.min(720, Number(cfg.probeAutoAnalyzeHours) || 24))
      const intervalMs = hours * 3600 * 1000
      // 内容没变时不必按完整周期再跑重任务，但也不能等一整天：每小时花一次
      // overview（毫秒级）确认，有变化就立刻进入正常周期。
      const unchangedRecheckMs = Math.min(intervalMs, 3600 * 1000)
      const runProbeAnalyze = async (trigger = 'auto') => {
        const nowCfg = read()
        if (stopped || !nowCfg.probeAutoAnalyze) return { status: 'stopped' }
        const result = await maintenance.runExclusive('probeAnalyze', {
          trigger,
          force: trigger === 'manual',
          precheck: trigger === 'auto'
            ? async () => {
              const revision = await readContentRevision(memoryBridge)
              return {
                ...shouldSkipUnchanged({ job: maintenance.job('probeAnalyze'), revision }),
                revision,
              }
            }
            : null,
          revisionOf: () => readContentRevision(memoryBridge),
        }, async () => {
          const d = await memoryBridge.request('probes.analyze', {
            apply: true,
            limit: 100,
            shardMax: Math.max(50, Math.min(5000, Number(nowCfg.probeShardMax) || 500)),
            useLlm: true,
            reconcile: true,
          }, { timeoutMs: 600000 })
          ctx.logger?.info?.('[memory-agent] 探针定期分析完成：'
            + '候选 ' + ((d.candidates || []).length)
            + ' / 登记 ' + ((d.applied || []).length)
            + ' / 分片 ' + ((d.shards || []).length))
          return d
        })
        if (result.status === 'busy') {
          maintenance.noteSkip('probeAnalyze', 'busy', { busy: result.busy })
          ctx.logger?.info?.('[memory-agent] 探针定期分析跳过：另一个维护任务正在运行')
        } else if (result.status === 'skipped') {
          ctx.logger?.info?.('[memory-agent] 探针定期分析跳过（' + result.reason + '）')
        } else if (result.status === 'failed') {
          ctx.logger?.warn?.('[memory-agent] 探针定期分析失败：' + (result.error?.message ?? result.error))
        }
        return result
      }
      const schedule = async (delayHint) => {
        if (stopped) return
        let delay = delayHint
        if (!Number.isFinite(delay)) {
          try {
            const st = await memoryBridge.request('probes.status', {}, { timeoutMs: 8000 })
            const last = String(st?.latestAnalysis?.finishedAt || st?.latestAnalysis?.startedAt || '')
            const at = last ? Date.parse(last) : NaN
            // 持久化的 lastSuccess 优先：重启后不用再问一次最新分析时间就能续排
            const persisted = Date.parse(String(maintenance.job('probeAnalyze').lastSuccess || ''))
            const anchor = Number.isFinite(persisted) ? persisted : at
            if (!Number.isFinite(anchor) || Date.now() - anchor >= intervalMs) {
              delay = 10000          // 从未跑过或已过期：启动后 10s 再跑，别和首屏抢资源
            } else {
              delay = Math.max(10000, intervalMs - (Date.now() - anchor))
            }
          } catch {
            // 桥/库还没就绪：1 小时后再试，避免配置错时变成重启风暴
            delay = Math.min(intervalMs, 3600 * 1000)
          }
        }
        maintenance.setNextRun('probeAnalyze', Date.now() + delay)
        timer = setTimeout(async () => {
          const r = await runProbeAnalyze('auto')
          if (stopped) return
          if (r.status === 'ok') schedule()
          else if (r.status === 'skipped' && r.reason === 'unchanged-content') schedule(unchangedRecheckMs)
          else if (r.status === 'stopped') return
          else schedule(10 * 60 * 1000)
        }, Math.min(delay, 2147483647))
        if (typeof timer.unref === 'function') timer.unref()
      }
      schedule()
      featureTeardown.push(() => {
        stopped = true
        if (timer) clearTimeout(timer)
        maintenance.clearNextRun('probeAnalyze')
      })
    }

    // ── 每天固定时刻睡眠巩固 ──
    //
    // 与探针不同：巩固按本地墙钟排「每天 hh:00」，重启不会漂成「上次 + 24h」；
    // 内容修订与上次成功相同则跳过（自动），手动触发永远执行。
    if (cfg.sleepAuto) {
      let timer = null
      let stopped = false
      const hour = Math.max(0, Math.min(23, Number(cfg.sleepAutoHour) || 0))
      const runSleep = async (trigger = 'auto') => {
        const nowCfg = read()
        if (stopped || !nowCfg.sleepAuto) return { status: 'stopped' }
        const result = await maintenance.runExclusive('sleep', {
          trigger,
          force: trigger === 'manual',
          precheck: trigger === 'auto'
            ? async () => {
              const revision = await readContentRevision(memoryBridge)
              return {
                ...shouldSkipUnchanged({ job: maintenance.job('sleep'), revision }),
                revision,
              }
            }
            : null,
          revisionOf: () => readContentRevision(memoryBridge),
        }, async () => {
          ctx.logger?.info?.('[memory-agent] 开始自动睡眠巩固')
          const { stdout } = await run(['consolidate'], { timeoutMs: 900000 })
          return String(stdout || '')
        })
        if (result.status === 'ok') {
          const firstLine = String(result.value || '').trim().split('\n')[0]
          ctx.logger?.info?.('[memory-agent] 自动睡眠巩固完成：' + firstLine)
        } else if (result.status === 'skipped') {
          ctx.logger?.info?.('[memory-agent] 自动睡眠巩固跳过（' + result.reason + '）')
        } else if (result.status === 'failed') {
          ctx.logger?.warn?.('[memory-agent] 自动睡眠巩固失败：' + (result.error?.message ?? result.error))
        }
        return result
      }
      const schedule = (delayHint) => {
        if (stopped) return
        let delay = delayHint
        if (!Number.isFinite(delay)) {
          const lastRunAt = Date.parse(String(maintenance.job('sleep').lastSuccess || ''))
          delay = Math.max(30000, nextDailyRunAt(
            Date.now(), hour, Number.isFinite(lastRunAt) ? lastRunAt : NaN,
          ) - Date.now())
        }
        maintenance.setNextRun('sleep', Date.now() + delay)
        timer = setTimeout(async () => {
          const r = await runSleep('auto')
          if (stopped) return
          if (r.status === 'ok') {
            schedule()
            return
          }
          if (r.status === 'skipped' && r.reason === 'unchanged-content') {
            // 关键：跳过时不能再用 lastSuccess 重算 —— 现在是「今天到点、上次成功
            // 在昨天」，nextDailyRunAt 会走「错过补跑」分支返回 60 秒后，变成全天
            // 每 60 秒检查一次的循环。跳过就把下次排到下一个墙钟点（明天 4:00）。
            schedule(Math.max(30000, nextDailyRunAt(Date.now(), hour, Date.now()) - Date.now()))
            return
          }
          if (r.status === 'stopped') return
          schedule(10 * 60 * 1000)
        }, Math.min(delay, 2147483647))
        if (typeof timer.unref === 'function') timer.unref()
      }
      schedule()
      featureTeardown.push(() => {
        stopped = true
        if (timer) clearTimeout(timer)
        maintenance.clearNextRun('sleep')
      })
    }
  }

  // 首次挂载：接口层先起，功能层看开关
  mountApi()
  mountFeatures()

  // 热改开关：volatile 更新不会重跑 apply，必须自己重挂
  ctx.on('loader/volatile-update', (paths) => {
    const keys = new Set(paths.map((p) => p[0]))
    recallStore.clear()

    if (keys.has('exposeHttp')) {
      apiTeardown = disposeAll(apiTeardown)
      mountApi()
    }

    const featureKeys = ['enabled', 'registerTools', 'injectPrompt', 'registerSkill',
      'projectPath', 'autoRecall', 'probeAutoAnalyze', 'probeAutoAnalyzeHours', 'probeShardMax',
      'sleepAuto', 'sleepAutoHour']
    if (featureKeys.some((k) => keys.has(k))) {
      featureTeardown = disposeAll(featureTeardown)
      mountFeatures()
    }
  })

  // fiber 卸载时收干净
  ctx.effect(() => () => {
    featureTeardown = disposeAll(featureTeardown)
    apiTeardown = disposeAll(apiTeardown)
    // 桥是常驻子进程：不 kill 会留下一个 python 孤儿（Windows 上尤其明显）
    try { memoryBridge.dispose() } catch (err) {
      ctx.logger?.warn?.('[memory-agent] 记忆桥关闭失败: ' + (err?.message ?? err))
    }
  }, 'dsh-supermemory-plugin: 卸载')
}

/**
 * 读 SKILL.md：外部后端优先用它自己的；内置后端没有说明书时回落到插件包根目录。
 * 拿不到就算了，不影响插件——skill 只是补充资料，不是启动依赖。
 */
function readSkillDoc(cfg) {
  const backend = resolveBackend(cfg)
  const candidates = [
    join(backend.projectPath, 'SKILL.md'),
    join(PLUGIN_ROOT, 'SKILL.md'),
  ]
  for (const path of candidates) {
    try {
      const text = readFileSync(path, 'utf8')
      if (text.trim()) return text
    } catch { /* 下一个候选 */ }
  }
  return ''
}

/* ────────────────── 记忆 API 路由中心（跨热重载稳定） ────────────────── */

/**
 * 路由必须比插件实例活得久：DSH 热重载会 dispose 旧 fiber、再 apply 新实例，
 * 如果路由跟着旧实例生灭，就会出现「旧路由还在表里、指向已 dispose 的桥，
 * 新路由因 duplicate 注册失败」的事故（2026-11-25 实测）。反过来，如果路由
 * 常驻、handler 每次 apply 更新，就不会有窗口期和重复注册。
 *
 * hub 放在 globalThis 上，用 Symbol.for 做 key：DSH 重新 import 本模块时，
 * 模块级变量会重置，只有 globalThis 能跨模块实例保留同一个 hub。
 */
const MEMORY_API_HUB_KEY = Symbol.for('dsh-supermemory-plugin.memory-api-hub')

function getMemoryApiHub() {
  const g = globalThis
  let hub = g[MEMORY_API_HUB_KEY]
  if (!hub) {
    hub = { generation: 0, handler: null, dispatch: null, webServer: null, installed: false, remove: null }
    Object.defineProperty(g, MEMORY_API_HUB_KEY, { value: hub, configurable: true, writable: true })
  }
  return hub
}

function sendJson(res, status, body) {
  try {
    if (!res.headersSent && typeof res.writeHead === 'function') {
      res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' })
    }
    res.end(JSON.stringify(body))
  } catch { /* 连接已断 */ }
}

/** 稳定 dispatcher：永远转发到「当前这一代插件实例」的 handler */
function makeMemoryApiDispatch(hub) {
  return (req, res) => {
    const current = hub.handler
    if (typeof current !== 'function') {
      // 正常热重载的窗口只有几毫秒；让前端自动重试即可，不需要用户重启。
      sendJson(res, 503, {
        ok: false,
        code: 'RESTARTING',
        error: '记忆插件正在重载或接口已关闭',
        hint: '约 1 秒后自动重试；若持续出现，检查插件总开关和「HTTP 接口」开关',
        retryable: true,
      })
      return
    }
    return Promise.resolve(current(req, res)).catch((err) => {
      if (res.headersSent) { try { res.destroy?.() } catch { /* 忽略 */ } return }
      sendJson(res, 500, {
        ok: false,
        code: 'HANDLER_CRASH',
        error: err?.message ?? String(err),
        hint: '这是接口内部异常，已记录；可点「诊断」查看桥状态',
        retryable: true,
      })
    })
  }
}

/**
 * 把稳定 dispatcher 挂到 webServer 上。重复注册不再抛错：
 *  - 同一个 webServer 且已挂过 -> 直接复用（热重载的主路径）
 *  - 路由已存在（旧版本泄漏的）-> 把现有 route.handler 改指到新 dispatcher，
 *    实现「不重启也能接管」
 * 返回是否成功挂载/接管。
 */
export function installMemoryApiRoute(webServer, hub, logger) {
  if (!webServer || typeof webServer.register !== 'function') return false
  if (!hub.dispatch) hub.dispatch = makeMemoryApiDispatch(hub)
  if (hub.webServer === webServer && hub.installed) {
    // 正常情况下复用即可；但如果路由被外部移除 / 被别的实例换过 handler，
    // 继续往下走，重新注册或接管，避免「hub 以为挂好了、实际请求 404」。
    try {
      const table = webServer.prefixes
      if (!table || typeof table.get !== 'function') return true
      const current = table.get('/api/memory-agent')
      if (current && current.handler === hub.dispatch) return true
    } catch { return true }
  }

  try {
    const remove = webServer.register({
      kind: 'prefix', path: '/api/memory-agent', handler: hub.dispatch,
    })
    hub.remove = typeof remove === 'function' ? remove : null
    hub.webServer = webServer
    hub.installed = true
    return true
  } catch (err) {
    // duplicate route：说明进程里还有一条老路由。优先直接改它的 handler 接管，
    // 这样旧插件实例留下的 DISPOSED 桥不会再被请求。
    hub.webServer = webServer
    hub.installed = true
    let rebound = false
    try {
      const table = webServer.prefixes
      const existing = table && typeof table.get === 'function' ? table.get('/api/memory-agent') : null
      if (existing && typeof existing === 'object') {
        existing.handler = hub.dispatch
        rebound = true
      }
    } catch { /* 私有字段不可用就放弃接管 */ }
    logger?.warn?.('[memory-agent] 记忆 API 路由重复，' + (rebound ? '已接管现有路由' : '无法接管') + '：' + (err?.message ?? err))
    return rebound
  }
}

/**
 * 兼容旧单测的显式注册函数：带幂等 disposer，不参与常驻路由中心。
 * 新代码请用 installMemoryApiRoute + hub。
 */
export function registerMemoryApiRoute(webServer, handler) {
  if (!webServer || typeof webServer.register !== 'function') {
    throw new Error('webServer.register 不可用，记忆 API 路由未注册')
  }
  const remove = webServer.register({ kind: 'prefix', path: '/api/memory-agent', handler })
  let removed = false
  return () => {
    if (removed) return
    removed = true
    if (typeof remove === 'function') remove()
  }
}

/* ────────────────────── 自动召回 ────────────────────── */

function traceRecall(cfg, cmd, args = []) {
  if (!cfg.debugTiming) return
  try {
    appendTiming({ at: new Date().toISOString(), cmd, args, ms: 0, code: 0 })
  } catch { /* 诊断日志失败不影响本轮对话 */ }
}

async function recallStep(payload, next, read, bridgeForHeader, state) {
  const turn = Symbol()
  state.turn = turn
  state.text = ''
  state.query = ''
  state.at = 0
  const decision = await next()
  if (decision?.kind !== 'enter' || state.turn !== turn || payload?.signal?.aborted) return decision

  const cfg = read()
  if (!cfg.enabled || !cfg.autoRecall) return decision
  const text = userTextOf(decision.messages)
  if (text.length < 2) return decision

  if (cfg.autoRecallMode === 'keyword') {
    try {
      if (!new RegExp(cfg.autoRecallHints || '', 'i').test(text)) return decision
    } catch { /* 无效的自定义正则沿用默认的全量触发模式 */ }
  }

  const { effQuery, nextPrev } = planQuery(text, state.prevQuery)
  state.prevQuery = nextPrev
  try {
    const header = payload?.agent?.session?.header
    const workspaceKey = workspaceOf(header)?.key
    const bridge = bridgeForHeader(header)
    const request = async (op, args, options) => {
      if (op !== 'recall' || !workspaceKey) return bridge.request(op, args, options)
      // 项目与个人两路并行召回：不能因为工作区有内容就跳过个人库。
      const [scoped, personal] = await Promise.allSettled([
        bridge.request(op, { ...args, workspaceKey }, options),
        bridge.request(op, args, options),
      ])
      if (scoped.status === 'rejected') {
        if (scoped.reason?.code !== 'WORKSPACE_UNSUPPORTED') throw scoped.reason
        if (personal.status === 'fulfilled') return personal.value
        throw personal.reason
      }
      if (personal.status === 'fulfilled') return mergeRecallResults(scoped.value, personal.value)
      return scoped.value
    }
    const result = await injectViaPluginPath(request, {
      query: effQuery,
      ...pluginRecallOptions(cfg),
    })
    if (state.turn === turn && !payload?.signal?.aborted && result.context) {
      state.text = result.context
      state.query = text.slice(0, 200)
      state.at = Date.now()
      traceRecall(cfg, 'recall-inject', [`len=${state.text.length}`, `hits=${result.gateCount}`])
    }
  } catch (err) {
    traceRecall(cfg, 'recall-failed', [String(err?.code || 'UNKNOWN')])
  }
  return decision
}

/* ────────────────────────── HTTP ────────────────────────── */

const SAFE_COMMANDS = {
  status: ['status'],
  report: ['report'],
  inspect: ['inspect'],
  conflicts: ['conflicts', 'list'],
  sessions: ['session', 'list'],
  repetition: ['repetition'],
  alias: ['alias', 'list'],
  diag: ['test'],
}

/** 维护类命令：默认 dry-run，加 apply 必须带确认词 */
const MAINTENANCE_COMMANDS = new Set([
  'reembed', 'resolve-entities', 'rebuild-fts', 'dedupe-facts',
])

/**
 * 设置页的后端。只暴露**固定**端点，不接受任意参数拼接 ——
 * 否则这个路由就是一个 RCE 入口。
 */
export async function handleHttp(req, res, {
  ctx, read, run, getSettings, caches, recall, memoryBridge, maintenance, batteryDir, apiHub, recallStore, workspaceWorkflow,
  bridgeForUser,
}) {
  const json = (status, body) => {
    res.writeHead(status, { 'content-type': 'application/json; charset=utf-8' })
    res.end(JSON.stringify(body))
  }

  // 鉴权：webServer 本身不做认证，必须自己挡。拿不到宿主鉴权服务时拒绝请求，
  // 不能把受保护的配置和记忆接口变成 fail-open 的公开端点。
  const connection = ctx?.get?.('connection', false)
  if (!connection || typeof connection.requestRejection !== 'function') {
    res.writeHead(503, { 'content-type': 'application/json; charset=utf-8' })
    res.end(JSON.stringify({ ok: false, error: '鉴权服务尚未就绪', code: 'AUTH_UNAVAILABLE' }))
    return
  }
  let rejection
  try {
    rejection = connection.requestRejection({ headers: req.headers })
  } catch {
    res.writeHead(503, { 'content-type': 'application/json; charset=utf-8' })
    res.end(JSON.stringify({ ok: false, error: '鉴权服务不可用', code: 'AUTH_UNAVAILABLE' }))
    return
  }
  if (rejection) {
    res.writeHead(rejection)
    res.end(rejection === 403 ? 'forbidden' : 'unauthorized')
    return
  }

  const url = new URL(req.url || '/', 'http://127.0.0.1')
  const path = url.pathname.replace(/^\/api\/memory-agent/, '') || '/'
  const method = (req.method || 'GET').toUpperCase()

  try {
    if (path === '/config' && method === 'GET') {
      const cfg = read()
      const backend = resolveBackend(cfg)
      const models = Object.fromEntries(Object.entries(modelChannels(cfg, backend))
        .map(([channel, { apiKey, ...summary }]) => [channel, summary]))
      const safeConfig = { ...cfg }
      for (const key of ['chatApiKey', 'maintenanceApiKey', 'embedApiKey', 'decisionApiKey']) {
        const channel = key.slice(0, -6).replace(/Api$/, '')
        safeConfig[`has${channel[0].toUpperCase()}${channel.slice(1)}Key`] = Boolean(cfg?.[key])
        delete safeConfig[key]
      }
      // config 保持原始值（projectPath 为空 = 用内置后端）；runtime 单独回传解析结果，
      // 设置页据此显示「现在到底跑的是哪个后端、数据落在哪」，又不会把内部路径写回配置。
      return json(200, {
        ok: true,
        config: safeConfig,
        models,
        // 维护调度快照：上次尝试/成功/失败、下次计划、当前是否在跑。
        // 设置页据此显示调度状态；与 /memory/overview 里的 schedule 是同一份。
        schedule: maintenance?.snapshot?.() ?? null,
        runtime: {
          mode: backend.mode,
          projectPath: backend.projectPath,
          dataDir: backend.dataDir,
          envFile: backend.envFile,
          hasEmbedEnvKey: Boolean(readEnvFile(backend.envFile).MEMAGENT_CLOUD_EMBED_API_KEY),
          bundledAvailable: backend.bundledAvailable,
          warning: backend.warning,
        },
      })
    }

    // 写回配置：浏览器拿不到 settings 服务，只能由宿主代写
    if (path === '/config' && method === 'POST') {
      const body = await readJson(req)
      const patch = body?.patch
      if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
        return json(400, { ok: false, error: '缺少 patch 对象' })
      }
      // 只接受本插件声明过的字段，防止往配置里塞任意键。
      // 注意：每加一个 Config 字段，这里就必须同步加一条，否则前端保存会被判「没有可写入的字段」。
      const allowed = new Set([
        'enabled', 'projectPath', 'pythonPath', 'profile', 'userId', 'sessionUserRoutes', 'topK', 'timeoutMs',
        'registerTools', 'injectPrompt', 'registerSkill', 'exposeHttp', 'autoMemory', 'projectCards',
        'autoRecall', 'autoRecallMode', 'autoRecallTopK', 'autoRecallTimeoutMs', 'autoRecallInjectMax', 'autoRecallHints', 'autoRecallGate', 'autoRecallMinVec', 'autoRecallMinSkillCoverage',
        'probeAutoAnalyze', 'probeAutoAnalyzeHours', 'probeShardMax', 'sleepAuto', 'sleepAutoHour', 'debugTiming',
        'chatBaseUrl', 'chatModel', 'chatApiKey', 'maintenanceBaseUrl', 'maintenanceModel', 'maintenanceApiKey',
        'embedBaseUrl', 'embedModel', 'embedApiKey', 'decisionBaseUrl', 'decisionModel', 'decisionApiKey',
      ])
      const clean = {}
      for (const [k, v] of Object.entries(patch)) {
        if (!allowed.has(k)) continue
        // 空 API Key 一律视为“留空保持”：GET /config 已脱敏，客户端无法区分
        // “没改”和“清空”。显式清除走 /preset 或直接改配置文件。
        if (k.endsWith('ApiKey') && v === '') continue
        clean[k] = v
      }
      if (!Object.keys(clean).length) return json(400, { ok: false, error: '没有可写入的字段' })

      const svc = getSettings?.()
      if (!svc?.update) return json(503, { ok: false, error: 'settings 服务尚未就绪，稍后再试' })

      const r = await writeConfigPatch(clean, getSettings)
      if (!r.ok) return json(r.status, r)
      const publicPatch = Object.fromEntries(Object.entries(r.patch).filter(([k]) => !k.endsWith('ApiKey')))
      return json(200, { ok: true, patch: publicPatch })
    }

    // 供应商一键预设：目前只有 OpenCode Go 订阅。
    // 只写 baseUrl/model，不写 key —— key 在每次探测/执行时从 DSH 凭证库解析，
    // 用户轮换 key 后无需回来改插件配置，明文也不落进 cordis.patch.yml。
    if (path === '/preset' && method === 'POST') {
      const body = await readJson(req)
      const id = String(body?.id || '')
      const preset = PROVIDER_PRESETS[id]
      if (!preset) {
        return json(400, {
          ok: false,
          error: `未知预设「${id}」，可选：${Object.keys(PROVIDER_PRESETS).join(', ') || '（无）'}`,
        })
      }

      // 上一个网关的 key 必须清掉：留着会带着旧 key 去请求新网关，401 极难查。
      const patch = {
        chatBaseUrl: preset.baseUrl,
        chatModel: preset.model,
        chatApiKey: '',
        maintenanceBaseUrl: preset.baseUrl,
        maintenanceModel: preset.model,
        maintenanceApiKey: '',
      }
      if (preset.credential) {
        const cred = readDshCredential(preset.credential)
        if (!cred.key) {
          // 凭证库/环境变量都没有：也允许启用，但要明确告诉用户 key 还没着落
          const r = await writeConfigPatch(patch, getSettings)
          if (!r.ok) return json(r.status, r)
          caches.probe.clear()
          return json(200, {
            ok: true, id, patch: r.patch, keyFound: false,
            note: `已切到 ${preset.label}，但没找到 ${preset.credential}：请把 key 填进「主对话」通道，或写进项目 .env`,
          })
        }
      }

      const r = await writeConfigPatch(patch, getSettings)
      if (!r.ok) return json(r.status, r)
      caches.probe.clear()
      return json(200, {
        ok: true, id, patch: r.patch, keyFound: true,
        note: `已切到 ${preset.label}：${preset.note}`,
      })
    }

    if (path === '/probe' && method === 'GET') {
      const force = url.searchParams.get('force') === '1'
      const started = Date.now()
      // 走共享的 probe()：它内部已经处理了「force 先清缓存」「失败不写缓存」，
      // 而且和模型 memory_status 工具用的是同一份缓存，两处结论不会打架。
      const r = await probe({ force })
      return json(200, { ...r, elapsedMs: Date.now() - started })
    }

    if (path === '/tools' && method === 'GET') {
      let names = []
      try {
        names = (ctx.tools.schemas() || []).map((s) => s.name).filter((n) => n.startsWith('memory_'))
      } catch { /* schemas 不可用时返回空 */ }
      return json(200, { ok: true, tools: names })
    }

    // 最近一次自动召回的内容，设置页用来做「召回预览」
    // 团队模式下有多个 agent 各自召回，这里取「时间最近的一条」，并在返回里带上 key，
    // 方便排查「这条到底是哪个 agent 的」。
    if (path === '/recall/last' && method === 'GET') {
      const last = recall()
      return json(200, {
        ok: true,
        query: last.query,
        at: last.at ? new Date(last.at).toISOString() : null,
        length: last.text.length,
        text: last.text,
        agent: recallStore?.keyOfLast() ?? null,
        agents: recallStore?.size() ?? 0,
      })
    }

    if (path === '/stats' && method === 'GET') {
      // 不用 status：它每次都要探活 LLM 通道，稳定 5 秒（LM Studio 超时 2s + 云端 3s）。
      // report + session list 并行只要 ~300ms；再加 10 秒缓存，连续刷新页面几乎零成本。
      const stats = await caches.stats.get('stats', async () => {
        const [rep, ses] = await Promise.all([
          run(['report'], { timeoutMs: 60000 }),
          run(['session', 'list'], { timeoutMs: 30000 }).catch(() => null),
        ])
        const parsed = parseReport(rep.stdout)
        if (ses) parsed.sessions = parseSessionCount(ses.stdout)
        return parsed
      })
      return json(200, { ok: true, stats })
    }

    if (path === '/run' && method === 'POST') {
      const body = await readJson(req)
      const key = String(body?.command || '')
      const argv = SAFE_COMMANDS[key]
      if (!argv) return json(400, { ok: false, error: `不允许的命令：${key}` })
      const { stdout } = await run(argv, { timeoutMs: 120000 })
      return json(200, { ok: true, output: stdout.trim() })
    }

    if (path === '/consolidate' && method === 'POST') {
      if (!read().enabled) return json(409, { ok: false, error: '插件已关闭，先打开总开关' })
      // 手动巩固与自动睡眠共用 'sleep' 维护锁：谁先抢到谁跑，后到的 409。
      // 手动是 force=true（永远执行，不做「内容没变」跳过），但仍不能并发。
      const work = async () => {
        const { stdout } = await run(['consolidate'], { timeoutMs: 900000 })
        return String(stdout || '')
      }
      const outcome = maintenance
        ? await maintenance.runExclusive('sleep', {
          trigger: 'manual',
          force: true,
          revisionOf: () => readContentRevision(memoryBridge),
        }, work)
        : { status: 'ok', value: await work() }
      if (outcome.status === 'busy') return json(409, maintenanceBusyBody(outcome))
      if (outcome.status === 'failed') throw outcome.error
      caches.stats.clear()
      return json(200, {
        ok: true,
        output: String(outcome.value || '').trim(),
        schedule: maintenance?.snapshot?.() ?? null,
      })
    }

    // 连通性诊断（五项检查），只读
    if (path === '/diag' && method === 'POST') {
      const started = Date.now()
      try {
        const { stdout } = await run(['test'], { timeoutMs: 180000 })
        return json(200, { ok: true, elapsedMs: Date.now() - started, output: stdout.trim() })
      } catch (err) {
        // test 在「主聊天对话失败」时会以退出码 1 结束，此时 stdout 里仍有诊断结论
        return json(200, {
          ok: false,
          elapsedMs: Date.now() - started,
          output: String(err?.stdout || '').trim(),
          error: err?.message ?? String(err),
        })
      }
    }

    // 单通道连通性测试：由 Node 侧直接发请求，不 spawn Python，几毫秒就能出结果。
    // 只探测「这个地址+模型+key 能不能用」，不写任何记忆。
    if (path === '/models/test' && method === 'POST') {
      const body = await readJson(req)
      const channel = String(body?.channel || 'chat')
      if (!Object.hasOwn(CHANNEL_ENV, channel)) return json(400, { ok: false, error: '未知模型通道' })
      const cfgNow = read()
      const draft = { ...cfgNow }
      for (const [field, suffix] of [['baseUrl', 'BaseUrl'], ['model', 'Model'], ['apiKey', 'ApiKey']]) {
        if (typeof body?.[field] === 'string' && (field !== 'apiKey' || body[field].trim())) {
          draft[channel + suffix] = body[field].trim()
        }
      }
      const { baseUrl, model, apiKey } = modelChannels(draft)[channel]
      if (!baseUrl) return json(400, { ok: false, error: '请先填写接口地址' })
      if (channel === 'embed' && !apiKey && !isLoopbackModelUrl(baseUrl)) {
        return json(200, { ok: false, code: 'missing_key', detail: '请填写此嵌入服务的 API Key' })
      }

      const headers = { 'content-type': 'application/json' }
      if (apiKey) headers.authorization = `Bearer ${apiKey}`
      // Go 网关要求 UA + 会话头；非 opencode.ai 地址这里返回空对象，不影响其他网关
      Object.assign(headers, openCodeHeaders(baseUrl, cfgNow.profile, cfgNow.userId))
      const started = Date.now()

      try {
        const isEmbed = channel === 'embed'
        const res = await fetch(`${baseUrl}${isEmbed ? '/embeddings' : '/chat/completions'}`, {
          method: 'POST',
          headers,
          body: JSON.stringify(isEmbed
            ? { model: model || 'text-embedding-3-small', input: 'ping' }
            : { model, messages: [{ role: 'user', content: 'ping' }], max_tokens: 1 }),
          signal: AbortSignal.timeout(isEmbed ? 20000 : 30000),
        })
        const raw = await res.text()
        let payload = null
        try { payload = JSON.parse(raw) } catch { /* 有些服务出错时返回纯文本 */ }

        // 成功时的 detail：嵌入报维度；OpenCode Go 顺手把计费来源与本次成本带出来，
        // 一眼就能确认「真的走了订阅」而不是按量计费（list_cost=0 才算真走订阅额度）。
        let detail = '正常'
        let ok = res.ok
        if (!res.ok) {
          const message = payload?.error?.message ?? payload?.message
          detail = typeof message === 'string' && message.trim()
            ? (apiKey ? message.replaceAll(apiKey, '…') : message).slice(0, 180)
            : res.statusText || '服务返回错误'
        } else if (isEmbed) {
          const vector = payload?.data?.[0]?.embedding
          ok = Array.isArray(vector) && vector.length > 0 && vector.every(Number.isFinite)
          detail = ok ? `维度 ${vector.length}` : '嵌入接口没有返回有效向量'
        } else if (payload?.usage?.opencode) {
          const oc = payload.usage.opencode
          const cost = Number(oc.list_cost)
          detail = oc.billing_source === 'go'
            ? `Go 订阅${Number.isFinite(cost) ? `（计价 $${cost.toFixed(6)}）` : ''}`
            : `计费来源 ${oc.billing_source ?? '?'}`
        }

        return json(200, {
          ok,
          status: res.status,
          ...(ok ? {} : { code: modelProbeError(res.status, isEmbed) }),
          latencyMs: Date.now() - started,
          detail,
        })
      } catch (err) {
        return json(200, {
          ok: false,
          latencyMs: Date.now() - started,
          code: err?.name === 'TimeoutError' ? 'timeout' : 'connection',
          error: err?.name === 'TimeoutError' ? '等待服务响应超时' : '无法连接到服务地址',
        })
      }
    }

    // 手动备份：调 memory-agent 自己的 SqliteRepo.backup()，
    // 它用的是 sqlite3 的在线备份 API，热备安全，不用停服务。
    if (path === '/backup' && method === 'POST') {
      if (!read().enabled) return json(409, { ok: false, error: '插件已关闭，先打开总开关' })
      const cfg = read()
      const backend = resolveBackend(cfg)
      const script = [
        'import sys',
        `sys.path.insert(0, ${JSON.stringify(backend.projectPath)})`,
        'from memagent.storage.sqlite_repo import SqliteStore',
        'store = SqliteStore()',
        "print(store.backup('manual'))",
      ].join('\n')

      try {
        const { stdout } = await run(['-c', script], { timeoutMs: 120000, raw: true })
        caches.stats.clear()
        const saved = String(stdout || '').trim().split('\n').pop() || ''
        return json(200, { ok: true, path: saved })
      } catch (err) {
        return json(200, { ok: false, error: err?.message ?? String(err) })
      }
    }

    // 列出已有备份（只读，按时间倒序，最多 30 条）
    if (path === '/backups' && method === 'GET') {
      const backend = resolveBackend(read())
      const dir = backend.backupDir
      try {
        const files = readdirSync(dir)
          .filter((f) => f.endsWith('.bak'))
          .map((f) => {
            try {
              const st = statSync(join(dir, f))
              return { name: f, size: st.size, mtime: st.mtime.toISOString() }
            } catch { return null }
          })
          .filter(Boolean)
          .sort((a, b) => b.mtime.localeCompare(a.mtime))
          .slice(0, 30)
        return json(200, { ok: true, dir, files })
      } catch (err) {
        return json(200, { ok: true, dir, files: [], note: err?.message ?? String(err) })
      }
    }

    // 维护命令：默认 dry-run；真要写必须显式 apply + 确认词
    if (path === '/maintenance' && method === 'POST') {
      if (!read().enabled) return json(409, { ok: false, error: '插件已关闭，先打开总开关' })
      const body = await readJson(req)
      const command = String(body?.command || '')
      if (!MAINTENANCE_COMMANDS.has(command)) {
        return json(400, { ok: false, error: `不允许的维护命令：${command}` })
      }
      const apply = body?.apply === true
      if (apply && body?.confirm !== 'APPLY') {
        return json(400, { ok: false, error: '真正执行需要请求体带上 {"confirm":"APPLY"}；不带则只做 dry-run' })
      }
      const argv = [command]
      if (apply) argv.push('--apply')
      const work = async () => {
        const { stdout } = await run(argv, { timeoutMs: 900000 })
        return String(stdout || '')
      }
      // 迁移类命令会重写数据库：和自动维护任务共用锁，避免和 consolidate /
      // probes.analyze 同时写库。dry-run 是 preview，不算一次成功（不延后自动任务）。
      const outcome = maintenance
        ? await maintenance.runExclusive('maintenance', {
          trigger: 'manual',
          force: true,
          preview: !apply,
          revisionOf: () => readContentRevision(memoryBridge),
        }, work)
        : { status: 'ok', value: await work() }
      if (outcome.status === 'busy') return json(409, maintenanceBusyBody(outcome))
      if (outcome.status === 'failed') throw outcome.error
      if (apply) caches.stats.clear()
      return json(200, {
        ok: true,
        applied: apply,
        output: String(outcome.value || '').trim(),
        schedule: maintenance?.snapshot?.() ?? null,
      })
    }

    // 危险操作：必须带上确认词，防止误点
    if (path === '/forget' && method === 'POST') {
      // 总开关关掉后仍允许删除是危险的，直接拒绝
      if (!read().enabled) return json(409, { ok: false, error: '插件已关闭，先打开总开关再执行遗忘' })
      const body = await readJson(req)
      if (body?.confirm !== 'FORGET') {
        return json(400, { ok: false, error: '需要在请求体里带上 {"confirm":"FORGET"} 才会执行' })
      }
      const { stdout } = await run(['forget'], { timeoutMs: 900000 })
      caches.stats.clear()
      return json(200, { ok: true, output: stdout.trim() })
    }

    // ── 记忆浏览器 / 测试台（/memory/*）──
    // 数据全部来自常驻 Python 桥（lib/memory-bridge.js）；battery 是插件包里的
    // 静态题库，直接读文件，不经过桥（桥挂了测试页仍能显示题目）。
    if (path === '/memory' || path.startsWith('/memory/')) {
      return await handleMemoryRoute({
        req, url, path, method, json, memoryBridge, maintenance, batteryDir, read, apiHub, ctx, workspaceWorkflow, bridgeForUser,
      })
    }

    return json(404, { ok: false, error: `未知端点：${method} ${path}` })
  } catch (err) {
    return json(500, {
      ok: false,
      error: err?.message ?? String(err),
      code: err instanceof MemoryAgentError ? err.code : 'UNKNOWN',
    })
  }
}

/**
 * 把一份已经白名单过的 patch 写回本插件的配置行。
 * /config 与 /preset 共用：预设的字段是代码里写死的，不需要再过一遍白名单，
 * 但「找行 + 带 revision 更新」的逻辑必须只有一份，否则两处很容易漂移。
 */
async function writeConfigPatch(clean, getSettings) {
  const svc = getSettings?.()
  if (!svc?.update) return { ok: false, status: 503, error: 'settings 服务尚未就绪，稍后再试' }

  const rows = await Promise.resolve(svc.describe())
  const row = (rows || []).find((r) => r && r.ns === name)
  if (!row) {
    return {
      ok: false,
      status: 404,
      error: `找不到配置行「${name}」：entry id 必须与包名一致，且该条目要处于激活状态`,
    }
  }
  await svc.update(row.ns, clean, row.revision)
  return { ok: true, status: 200, patch: clean }
}

function readJson(req) {
  return new Promise((resolve) => {
    let raw = ''
    let aborted = false
    req.on('data', (c) => {
      // 上限 64KB：这个接口只收一个 patch 对象，不该有更大的载荷
      if (aborted) return
      raw += c
      if (raw.length > 65536) {
        aborted = true
        resolve({})
      }
    })
    req.on('end', () => {
      if (aborted) return
      if (!raw.trim()) return resolve({})
      try { resolve(JSON.parse(raw)) } catch { resolve({}) }
    })
    req.on('error', () => resolve({}))
  })
}

/**
 * 解析 `report` 的输出（约 250 ms，比 status 快 16 倍）。
 * 形如：- 情景记忆: {'active': 15, 'archived': 56, 'summarized': 3}
 */
function parseReport(text) {
  const s = String(text || '')
  const grab = (re) => {
    const m = s.match(re)
    return m ? Number(m[1]) : null
  }
  return {
    episodic: grab(/情景记忆:\s*\{[^}]*'active':\s*(\d+)/),
    episodicArchived: grab(/情景记忆:\s*\{[^}]*'archived':\s*(\d+)/),
    semantic: grab(/语义记忆:\s*\{[^}]*'active':\s*(\d+)/),
    semanticSuperseded: grab(/语义记忆:\s*\{[^}]*'superseded':\s*(\d+)/),
    procedural: grab(/程序记忆:\s*(\d+)/),
    sessions: null,
    user: null,
    source: 'report',
  }
}

/** 从 `session list` 里拿会话数 */
function parseSessionCount(text) {
  const m = String(text || '').match(/共\s*(\d+)\s*个/)
    || String(text || '').match(/(\d+)\s*个会话/)
  return m ? Number(m[1]) : null
}

function isLoopbackModelUrl(url) {
  try { return ['localhost', '127.0.0.1', '[::1]'].includes(new URL(url).hostname) }
  catch { return false }
}

function modelProbeError(status, isEmbed) {
  if (status === 401) return 'authentication'
  if (status === 403) return 'permission'
  if (status === 429) return 'rate_limit'
  return isEmbed && status >= 200 && status < 300 ? 'invalid_response' : 'service_error'
}

/** Resolve cloud settings without starting a worker or exposing the credential. */
function modelChannels(cfg, backend = resolveBackend(cfg)) {
  const managedFile = backend.mode === 'managed' ? readEnvFile(backend.envFile) : {}
  const rootFile = readEnvFile(join(backend.projectPath, '.env'))
  const profile = String(cfg.profile || process.env.MEMAGENT_PROFILE || managedFile.MEMAGENT_PROFILE
    || rootFile.MEMAGENT_PROFILE || '').trim()
  const profileFile = profile && !profile.includes('/') && !profile.includes(String.fromCharCode(92))
    ? join(backend.projectPath, 'config', profile + '.env') : null
  const file = profileFile && existsSync(profileFile) ? readEnvFile(profileFile) : rootFile
  const modelEnv = buildModelEnv(cfg)
  const get = (key) => modelEnv[key] ?? process.env[key] ?? managedFile[key] ?? file[key] ?? ''
  const url = (value) => String(value || '').trim().replace(/\/+$/, '')
  const chatUrl = url(get(CHANNEL_ENV.chat.url)) || 'https://api.siliconflow.cn/v1'
  const chatKey = String(get(CHANNEL_ENV.chat.key)).trim()

  return Object.fromEntries(Object.entries(CHANNEL_ENV).map(([channel, fields]) => {
    const baseUrl = url(get(fields.url)) || (channel !== 'chat' || chatKey ? chatUrl : '')
    const model = get(fields.model) || (channel === 'embed' ? 'BAAI/bge-m3' : '')
    let apiKey = String(get(fields.key)).trim()
    let keySource = ''
    if (apiKey) {
      keySource = String(cfg[channel + 'ApiKey'] || '').trim() ? 'settings'
        : modelEnv[fields.key] ? 'dsh' : process.env[fields.key] !== undefined ? 'environment' : 'file'
    } else if (channel !== 'chat' && baseUrl === chatUrl && chatKey) {
      apiKey = chatKey
      keySource = 'chat'
    } else if (channel !== 'embed' && isOpenCodeUrl(baseUrl)) {
      apiKey = readDshCredential(OPENCODE_CREDENTIAL).key
      if (apiKey) keySource = 'dsh'
    }
    return [channel, { baseUrl, model, apiKey, keySource }]
  }))
}

/* ────────────────── 记忆浏览器 / 测试台（/memory/*） ────────────────── */

/**
 * 插件包根目录。battery 题库从这里读 —— 用 import.meta.url 定位而不是
 * process.cwd()：宿主进程的 cwd 是用户工作区，不是插件目录。
 */
const PLUGIN_ROOT = dirname(fileURLToPath(import.meta.url))

const MEMORY_BATTERY_SETS = ['core', 'negative', 'baseline']

/**
 * 桥错误码 -> HTTP 状态码。约定：参数/状态类 4xx，桥故障 5xx。
 * 500 留给「真的不知道发生了什么」（INTERNAL），这样前端区分「我填错了」
 * 和「后端坏了」时不用解析中文错误文本。
 */
const MEMORY_ERROR_STATUS = {
  BAD_ARGS: 400,
  SENSITIVE_CONTENT: 422,
  MODEL_UNAVAILABLE: 503,
  MODEL_OUTPUT: 502,
  BAD_OP: 400,
  NOT_FOUND: 404,
  BAD_STATE: 409,
  SENSITIVE_CONTENT: 422,
  MODEL_OUTPUT: 502,
  MODEL_UNAVAILABLE: 503,
  WORKSPACE_UNSUPPORTED: 503,
  // 维护锁被占：不是错误输入也不是后端坏了，是「稍后再试」
  MAINTENANCE_BUSY: 409,
  BATTERY: 500,
  BRIDGE_RESTART_LIMIT: 503,
  NO_BRIDGE: 503,
  NO_RUNNER: 503,
  NO_PROJECT: 503,
  NO_SCRIPT: 503,
  SPAWN: 503,
  DISPOSED: 503,
  RESTARTING: 503,
  HANDLER_CRASH: 500,
  TIMEOUT: 504,
}

function memoryErrorStatus(code) {
  return MEMORY_ERROR_STATUS[code] || 500
}

/**
 * 错误码 -> 给人看的解释 + 是否值得自动重试。
 *
 * 为什么要做到后端：浏览器半侧只拿到一段中文报错时，用户看到「记忆桥已关闭」
 * 只能来问人。把「是什么、为什么、怎么办、能不能自动恢复」随错误一起下发，
 * 前端就能直接显示可操作的卡片，并在 retryable 时自动重试。
 */
const MEMORY_ERROR_META = {
  DISPOSED: { retryable: true, hint: '记忆桥刚被插件重载回收；已自动重建，点重试或等待 1 秒再试' },
  RESTARTING: { retryable: true, hint: '插件正在重载，约 1 秒后自动恢复；无需重启 Desktop' },
  TIMEOUT: { retryable: true, hint: '桥已自动重启；若反复超时，检查 memory-agent 后端是否卡住' },
  SPAWN: { retryable: true, hint: 'Python 启动失败：检查设置页「Python 路径」；用内置后端时不需要项目路径' },
  NO_PROJECT: { retryable: false, hint: '找不到后端：清空「项目路径」使用插件内置后端，或填含 main.py 与 memagent/ 的外部目录' },
  NO_SCRIPT: { retryable: false, hint: '插件包缺失 py/memory_bridge.py，请重装插件' },
  NO_BRIDGE: { retryable: true, hint: '插件尚未挂载完成；稍后重试' },
  BRIDGE_RESTART_LIMIT: { retryable: false, hint: '1 分钟内启动失败 3 次，通常是路径 / Python 配置错误；修正后重载插件' },
  EXIT: { retryable: true, hint: 'Python 桥异常退出，已准备自动重启；反复出现请看诊断里的 stderr 尾部' },
  BATTERY: { retryable: false, hint: '测试题库缺失或损坏，检查 test/battery-*.json' },
  HANDLER_CRASH: { retryable: true, hint: '接口内部异常，已兜住；可重试或查看诊断' },
  BAD_ARGS: { retryable: false, hint: '请求参数有误' },
  NOT_FOUND: { retryable: false, hint: '记录不存在或已被清理' },
  MAINTENANCE_BUSY: {
    retryable: true,
    hint: '另一个维护任务（探针分析 / 睡眠巩固 / 维护命令）正在运行；等它结束后再试，不要重复点击',
  },
}

function memoryErrorMeta(code) {
  return MEMORY_ERROR_META[code] || { retryable: false, hint: '可点「诊断」查看桥状态' }
}

/**
 * 从 overview 算「内容修订」给自动维护任务做跳过判定。
 * 桥不可用 / overview 形状不对时返回 null —— 调用方必须当「不能证明无变化」处理
 * （照跑），绝不能因为读不到状态就跳过真正的维护。
 */
async function readContentRevision(memoryBridge) {
  if (!memoryBridge || typeof memoryBridge.request !== 'function') return null
  const result = await memoryBridge.request('overview', {}, { timeoutMs: 8000 })
  return computeContentRevision(result?.overview || result)
}

/** 维护锁被占时的统一 HTTP 响应体：哪个任务、跑了多久、等不等 */
function maintenanceBusyBody(result) {
  const busy = result?.busy || {}
  const label = busy.label || busy.kind || '维护任务'
  return {
    ok: false,
    code: MAINTENANCE_BUSY_CODE,
    error: '另一个维护任务正在运行（' + label + '），本次未启动',
    hint: '同一时刻只允许一个维护任务写记忆库；等它结束后再试。'
      + '当前任务与下次计划可在设置页「调度状态」或 /config 的 schedule 里看到',
    retryable: true,
    busy,
    at: new Date().toISOString(),
  }
}

/** handleMemoryRoute 的错误通道：带 code 让 catch 统一映射 409 + hint */
function maintenanceBusyError(result) {
  const body = maintenanceBusyBody(result)
  const err = new MemoryBridgeError(body.error, { code: MAINTENANCE_BUSY_CODE })
  err.busy = body.busy
  return err
}

function badMemoryArg(message) {
  return new MemoryBridgeError(message, { code: 'BAD_ARGS' })
}

/** 读整数（query 与 body 通用）：缺省给 default，格式/范围错 -> 400 */
function memoryIntParam(raw, name, { def, min, max, required = false } = {}) {
  if (raw === undefined || raw === null || raw === '') {
    if (required) throw badMemoryArg('缺少参数 ' + name)
    return def
  }
  const text = String(raw).trim()
  if (!/^-?\d+$/.test(text)) throw badMemoryArg('参数 ' + name + ' 必须是整数')
  const value = Number(text)
  if (min !== undefined && value < min) throw badMemoryArg('参数 ' + name + ' 不能小于 ' + min)
  if (max !== undefined && value > max) throw badMemoryArg('参数 ' + name + ' 不能大于 ' + max)
  return value
}

/** 读枚举：大小写不敏感；非法值直接 400，不静默回落（否则用户以为筛选生效了） */
function memoryEnumParam(raw, name, allowed, def) {
  if (raw === undefined || raw === null || raw === '') return def
  const value = String(raw).trim().toLowerCase()
  if (!allowed.includes(value)) {
    throw badMemoryArg('参数 ' + name + ' 只能取 ' + allowed.join('/'))
  }
  return value
}

/** 读文本：去空白 + 截上限（防止把超长字符串塞进 SQL LIKE） */
function memoryTextParam(raw, maxLen = 200) {
  if (raw === undefined || raw === null) return ''
  return String(raw).trim().slice(0, maxLen)
}

/**
 * 读多用户 id：空 = 跟随当前配置；非空必须符合后端 users.normalize_user_id
 * 的白名单（小写字母/数字/下划线/连字符，1~32 位）。提前拦下非法值，避免
 * 桥启动时才报错；这也会挡住 ../ 之类的路径穿越尝试。
 */
function memoryUserIdParam(raw, name = 'userId') {
  if (raw === undefined || raw === null || raw === '') return ''
  const uid = String(raw).trim().toLowerCase()
  if (!/^[a-z0-9][a-z0-9_-]{0,31}$/.test(uid)) {
    throw badMemoryArg('参数 ' + name + ' 只能用小写字母、数字、下划线、连字符，1~32 位且不能以符号开头')
  }
  return uid
}

/**
 * 读测试题库（插件包 test/battery-*.json，eval-dev 交付）。
 * 文件缺失不是 500：题库还没生成时页面应该显示「尚未就绪」，而不是红字报错。
 */
function readBatterySet(set, batteryDir) {
  const dir = batteryDir || join(PLUGIN_ROOT, 'test')
  const path = join(dir, 'battery-' + set + '.json')
  let raw
  try {
    raw = readFileSync(path, 'utf8')
  } catch {
    return {
      ok: true, set, items: [], baseline: null, missing: path,
      note: '题库尚未生成：' + path,
    }
  }
  let data
  try {
    data = JSON.parse(raw)
  } catch (err) {
    throw new MemoryBridgeError(
      '测试题库不是合法 JSON（' + path + '）：' + (err?.message ?? err),
      { code: 'BATTERY' },
    )
  }
  if (set === 'baseline') {
    return {
      ok: true,
      set,
      baseline: data,
      items: Array.isArray(data?.items) ? data.items : [],
    }
  }
  const items = Array.isArray(data) ? data : (Array.isArray(data?.items) ? data.items : [])
  return { ok: true, set, items, path }
}

/* ────────────────── pipeline=plugin：复现生产自动召回路径 ────────────────── */

const MEMORY_INJECT_PIPELINES = ['upstream', 'plugin']
const PLUGIN_INJECT_CONTEXT_BUDGET = 2400

function pluginRecallOptions(cfg, topK = 5) {
  const threshold = (value) => Number(value) > 0 ? Math.min(1, Number(value)) : undefined
  return {
    topK: Number(cfg.autoRecallTopK) > 0 ? Math.min(50, Number(cfg.autoRecallTopK)) : topK,
    minVec: threshold(cfg.autoRecallMinVec),
    minSkillCoverage: threshold(cfg.autoRecallMinSkillCoverage),
    injectMax: cfg.autoRecallInjectMax,
    gate: cfg.autoRecallGate !== false,
    timeoutMs: cfg.autoRecallTimeoutMs,
  }
}

/**
 * 上游 build_context 的行正文是 `[entity] relation value`，没有 id/status。
 * 前端 renderHit 对 semantic 渲染 entity/relation/value，其余类型渲染 text，
 * 所以这里拆出前者、原样保留后者，缺的字段给空值而不是 undefined。
 */
function pluginHitItem(h) {
  const kind = String(h?.kind || '')
  const text = String(h?.text || '')
  let entity = ''
  let relation = ''
  let value = text
  if (kind === 'semantic') {
    const m = text.match(/^\[([^\]]+)\]\s*(\S+)?\s*([\s\S]*)$/)
    if (m) {
      entity = m[1]
      relation = m[2] || ''
      value = m[3] || ''
    }
  }
  return {
    kind,
    id: h?.id ?? null,
    score: Number(h?.score) || 0,
    vec: h?.vec ?? null,
    fts: h?.fts ?? null,
    associated: h?.associated ?? null,
    injected: h?.injected ?? null,
    truncated: h?.truncated ?? null,
    skipReason: h?.skipReason ?? null,
    status: null, // 生产路径只注入过门槛的条目，没有 status 直取这一层
    entity,
    relation,
    value: value.slice(0, 500),
    text: text.slice(0, 400),
  }
}

// The DSH hook and plugin test bench share the bridge operation and final prompt formatting.
export async function injectViaPluginPath(request, {
  query, topK, maxChars, minVec, minSkillCoverage, injectMax, gate = true, timeoutMs,
} = {}) {
  const q = String(query || '')
  const budget = Number(maxChars) > 0 ? Number(maxChars) : PLUGIN_INJECT_CONTEXT_BUDGET
  const startedAt = Date.now()
  const result = await request('recall', {
    query: q, topK, maxChars: budget, minVec, minSkillCoverage, gate,
  }, { timeoutMs })
  const builtMs = Date.now() - startedAt
  const maxItems = Math.max(1, Number(injectMax) || 5)
  const condensed = condenseRecall(result.context, maxItems, { maxChars: budget })
  const section = condensed ? makeRecallSection(condensed, result.scopeNote || '') : ''
  const injected = condensed ? condensed.split('\n').filter(Boolean) : []
  return {
    query: q,
    pipeline: 'plugin',
    topK,
    maxChars: budget,
    elapsedMs: Date.now() - startedAt,
    retrieveMs: builtMs,
    injectMs: Date.now() - startedAt - builtMs,
    // contextChars 量的是「真正进系统提示的那段正文」——含 makeRecallSection 的
    // 说明头，与基线（test/battery-baseline.json 的 avgChars）同一口径。
    contextChars: section.length,
    context: section,
    // 生产路径里 advisory 附在上游 context 末尾，随后被 condenseRecall 按行格式
    // 丢掉（它只认 `- (kind:score) text`），所以真正注入的正文里没有 advisory。
    // 如实返回空串，不要把生产不注入的东西显示成「注入了」。
    advisory: '',
    injected,
    hits: (result.hits || []).map(pluginHitItem),
    candidates: [],
    statusHits: [],
    skills: [],
    rawCount: result.rawCount,
    gateCount: result.injectedCount,
    afterGateCount: result.afterGateCount ?? null,
    embedding: result.embedding ?? null,
    budgetSkipped: result.diagnostics?.skip_reasons
      ? (result.diagnostics.skip_reasons.budget || 0) + (result.diagnostics.skip_reasons.min_line || 0)
      : null,
  }
}

/**
 * /memory/* 的统一入口。鉴权已在上层 handleHttp 做完（沿用 requestRejection），
 * 这里只负责：参数校验 -> 调桥 -> 形状透传 -> 错误码映射。
 *
 * 所有 GET 都无副作用；POST 里 probes.run 会写探针结果与 env_state 事实，
 * fact/archive 与 conflict/resolve 会写库（前端有二次确认）。
 */
async function handleMemoryRoute({
  req, url, path, method, json, memoryBridge, maintenance, batteryDir, read, apiHub, ctx, workspaceWorkflow,
  bridgeForUser,
}) {
  /** 调度快照：所有响应透传同一份，读不到也不能影响主数据 */
  const scheduleSnapshot = () => {
    try { return maintenance?.snapshot?.() ?? null } catch { return null }
  }
  // 健康检查：不 spawn 桥、不碰库，只回报当前这一代实例和桥状态。
  // 前端错误卡片里的「诊断」按钮用它，避免再出现「页面只说桥关了，不知道为什么」。
  if (path === '/memory/health' && method === 'GET') {
    let bridge = null
    try { bridge = typeof memoryBridge?.status === 'function' ? memoryBridge.status() : null } catch { /* 状态读不到不影响健康响应 */ }
    // 分通道诊断：前台召回慢到底是「维护道在跑」还是「前台道自己卡了」，
    // 健康接口里一眼能看出来（不 spawn 桥、不碰库，纯内存状态）。
    let lanes = null
    try { lanes = typeof memoryBridge?.statusDetail === 'function' ? memoryBridge.statusDetail().lanes : null } catch { /* 同上 */ }
    // 把「跑的是内置还是外部后端、数据在哪」一并回传：排障时先看这一行，
    // 比让用户猜 projectPath 到底生效没有快得多。
    let backend = null
    try {
      const b = resolveBackend(read())
      backend = {
        mode: b.mode,
        projectPath: b.projectPath,
        dataDir: b.dataDir,
        envFile: b.envFile,
        bundledAvailable: b.bundledAvailable,
        warning: b.warning,
      }
    } catch { /* 配置读不到也不影响健康响应 */ }
    return json(200, {
      ok: true,
      plugin: { generation: apiHub?.generation ?? null, routeInstalled: !!apiHub?.installed },
      backend,
      bridge,
      bridgeLanes: lanes,
      maintenance: scheduleSnapshot(),
      at: new Date().toISOString(),
    })
  }

  // 页面顶部的「切换用户记忆库」：所有 /memory/* 请求都可以带 ?userId=，
  // 后端据此换一条独立桥（不同 --user 不能共用同一个 Python 进程）。
  // 空 = 跟随当前插件配置；召回预览仍可用 body.userId 单次覆盖。
  let requestedUserId = ''
  const call = async (op, args, options) => {
    const target = requestedUserId && typeof bridgeForUser === 'function'
      ? bridgeForUser(requestedUserId)
      : memoryBridge
    if (!target || typeof target.request !== 'function') {
      throw new MemoryBridgeError('记忆桥尚未就绪（插件正在加载或已关闭）', { code: 'NO_BRIDGE' })
    }
    try {
      return await target.request(op, args || {}, options)
    } catch (err) {
      // 自动救命：旧路由 / 热重载窗口里撞上 DISPOSED 时，桥可以自己复活，
      // 不必让用户去重启 Desktop。只重试一次，避免坏配置引发风暴。
      if (err?.code === 'DISPOSED' && typeof target.recover === 'function' && target.recover()) {
        return await target.request(op, args || {}, options)
      }
      throw err
    }
  }
  // 浏览器里的召回预览可以指定用户：只换本次请求的桥，不动全局配置。
  const callForUser = (userId) => {
    const uid = String(userId || '').trim()
    if (!uid) return call
    const bridge = typeof bridgeForUser === 'function' ? bridgeForUser(uid) : memoryBridge
    return async (op, args, options) => {
      if (!bridge || typeof bridge.request !== 'function') {
        throw new MemoryBridgeError('记忆桥尚未就绪（插件正在加载或已关闭）', { code: 'NO_BRIDGE' })
      }
      try {
        return await bridge.request(op, args || {}, options)
      } catch (err) {
        if (err?.code === 'DISPOSED' && typeof bridge.recover === 'function' && bridge.recover()) {
          return await bridge.request(op, args || {}, options)
        }
        throw err
      }
    }
  }
  const q = (name) => url.searchParams.get(name)

  try {
    requestedUserId = memoryUserIdParam(q('userId'), 'userId')
    if (path.startsWith('/memory/workspace/') || path === '/memory/facts/at') {
      const authority = await sessionAuthority(ctx, q('session'))
      const workspace = workspaceOf(authority.header)
      const scope = memoryEnumParam(q('scope'), 'scope', ['workspace', 'global'], 'workspace')
      if (scope === 'workspace' && !workspace) throw badMemoryArg('当前会话没有工作区，请选择个人记忆')
      const cfg = read()
      const common = {
        sessionId: authority.header.id, workspaceKey: scope === 'workspace' ? workspace.key : undefined,
        workspaceName: workspace?.name, refreshCard: cfg.projectCards === true && scope === 'workspace',
      }
      if (path === '/memory/workspace/status' && method === 'GET') {
        const result = await call('workspace.status', common)
        const liveJobs = (scope === 'workspace' || !workspace) ? workspaceWorkflow?.status(common.sessionId) ?? [] : []
        const receipts = [...liveJobs, ...result.receipts.filter((receipt) =>
          receipt.turn == null || !liveJobs.some((job) => job.turn === receipt.turn))]
        return json(200, { ok: true, ...result, receipts, workspace: workspace?.name || '', scope,
          autoMemory: cfg.autoMemory, projectCards: cfg.projectCards, hasWorkspace: !!workspace })
      }
      if (path === '/memory/workspace/message' && method === 'GET') {
        return json(200, { ok: true, ...await sourceForSave(ctx, authority, q('message')) })
      }
      if (path === '/memory/workspace/save' && method === 'POST') {
        const body = await readJson(req)
        const event = await sourceForSave(ctx, authority, body?.messageId)
        if (typeof body.operationId !== 'string' || !/^[\w-]{8,100}$/.test(body.operationId)) {
          throw badMemoryArg('保存请求编号无效')
        }
        if (event.text === '（原文包含疑似凭证，已隐藏）') throw badMemoryArg('此消息含疑似凭证，无法保存')
        const documents = common.refreshCard ? await workspaceWorkflow?.documentsOf(workspace) : undefined
        const result = await call('workspace.save', { ...common, seq: event.seq, operationId: body.operationId,
          entity: body.entity, relation: body.relation, value: body.value, documents })
        return json(200, { ok: true, ...result, workspace: workspace?.name || '' })
      }
      if (path === '/memory/workspace/episodes' && method === 'GET') {
        const result = await call('episodes', { ...common,
          q: memoryTextParam(q('q')),
          status: memoryEnumParam(q('status'), 'status',
            ['active', 'archived', 'folded', 'summarized', 'all']),
          outcome: memoryEnumParam(q('outcome'), 'outcome', ['success', 'failure', 'mixed']),
          lessons: q('lessons') === '1' || q('lessons') === 'true',
          limit: memoryIntParam(q('limit'), 'limit', { def: 30, min: 1, max: 100 }),
          offset: memoryIntParam(q('offset'), 'offset', { def: 0, min: 0, max: 1000000 }) })
        return json(200, { ok: true, ...result })
      }
      if (path === '/memory/workspace/facts' && method === 'GET') {
        const result = await call('facts', { ...common, q: memoryTextParam(q('q')),
          status: memoryEnumParam(q('status'), 'status', ['active', 'pending', 'archived', 'superseded', 'all'], 'all'),
          limit: 30, offset: memoryIntParam(q('offset'), 'offset', { def: 0, min: 0, max: 1000000 }) })
        return json(200, { ok: true, ...result })
      }
      if (path === '/memory/workspace/fact' && method === 'GET') {
        const id = memoryIntParam(q('id'), 'id', { min: 1, required: true })
        return json(200, { ok: true, ...await call('fact', { ...common, id }) })
      }
      if (path === '/memory/workspace/archive' && method === 'POST') {
        const body = await readJson(req)
        const id = memoryIntParam(body?.id, 'id', { min: 1, required: true })
        return json(200, { ok: true, ...await call('fact.archive', { ...common, id, restore: body.restore === true }) })
      }
      if (path === '/memory/workspace/conflict' && method === 'POST') {
        const body = await readJson(req)
        const id = memoryIntParam(body?.id, 'id', { min: 1, required: true })
        const resolution = memoryEnumParam(body?.resolution, 'resolution', ['accept-new', 'keep-old', 'both', 'agent'])
        return json(200, { ok: true, ...await call('conflict.resolve', { ...common, id, resolution }) })
      }
      if (path === '/memory/workspace/source' && method === 'GET') {
        const id = memoryIntParam(q('id'), 'id', { min: 1, required: true })
        const seq = memoryIntParam(q('seq'), 'seq', { min: 0, required: true })
        const fact = await call('fact', { ...common, id })
        if (!fact.originEvents?.some((event) => event.sessionId === q('source') && event.seq === seq)) {
          throw Object.assign(new Error('没有这条来源'), { code: 'NOT_FOUND' })
        }
        return json(200, { ok: true, ...await originalEvent(ctx, authority, q('source'), seq) })
      }
      if (path === '/memory/facts/at' && method === 'GET') {
        const entity = memoryTextParam(q('entity'), 80)
        if (!entity) throw badMemoryArg('请输入实体名称')
        const result = await call('facts.at', { ...common, entity,
          relation: memoryTextParam(q('relation'), 80), at: memoryTextParam(q('at'), 60) })
        return json(200, { ok: true, ...result })
      }
      if (path === '/memory/workspace/card' && ['GET', 'POST'].includes(method)) {
        if (!common.refreshCard) throw badMemoryArg('项目卡片实验未开启，或当前会话没有工作区')
        const result = method === 'GET' ? await call('workspace.card', common)
          : await call('workspace.card.refresh', { ...common, documents: await workspaceWorkflow?.documentsOf(workspace) })
        return json(200, { ok: true, ...result })
      }
    }

    /* ── 只读浏览 ── */

    if (path === '/memory/overview' && method === 'GET') {
      const result = await call('overview', {})
      const schedule = scheduleSnapshot()
      // 调度状态随总览一起回：页面（和任何自动化）不必再单独读文件/加端点。
      return json(200, { ok: true, ...result, ...(schedule ? { schedule } : {}) })
    }

    if (path === '/memory/users' && method === 'GET') {
      // 召回预览的选择器：注册表里所有用户；current 是默认桥实际连的库。
      const result = await call('users.list', {})
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/tokens' && method === 'GET') {
      // range 必须显式白名单：非法值不能静默回落到 7d，否则用户以为切了范围。
      const range = memoryEnumParam(q('range'), 'range', ['24h', '7d', '30d', 'all'], '7d')
      const result = await call('tokens.summary', { range })
      const schedule = scheduleSnapshot()
      // Token 面板顺带显示「下次睡眠」与当前维护状态，不额外发请求。
      return json(200, { ok: true, ...result, ...(schedule ? { schedule } : {}) })
    }

    if (path === '/memory/facts' && method === 'GET') {
      const result = await call('facts', {
        q: memoryTextParam(q('q')),
        status: memoryEnumParam(q('status'), 'status',
          ['active', 'archived', 'superseded', 'pending', 'all']),
        entity: memoryTextParam(q('entity')),
        relation: memoryTextParam(q('relation')),
        trust: memoryTextParam(q('trust')),
        limit: memoryIntParam(q('limit'), 'limit', { def: 50, min: 1, max: 100 }),
        offset: memoryIntParam(q('offset'), 'offset', { def: 0, min: 0, max: 1000000 }),
        sort: memoryEnumParam(q('sort'), 'sort', ['id', 'confidence', 'evidence'], 'id'),
      })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/fact' && method === 'GET') {
      const id = memoryIntParam(q('id'), 'id', { min: 1, required: true })
      const result = await call('fact', { id })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/episodes' && method === 'GET') {
      const result = await call('episodes', {
        q: memoryTextParam(q('q')),
        status: memoryEnumParam(q('status'), 'status',
          ['active', 'archived', 'folded', 'summarized', 'all']),
        outcome: memoryEnumParam(q('outcome'), 'outcome', ['success', 'failure', 'mixed']),
        lessons: q('lessons') === '1' || q('lessons') === 'true',
        limit: memoryIntParam(q('limit'), 'limit', { def: 50, min: 1, max: 100 }),
        offset: memoryIntParam(q('offset'), 'offset', { def: 0, min: 0, max: 1000000 }),
      })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/procedures' && method === 'GET') {
      const result = await call('procedures', {
        q: memoryTextParam(q('q')),
        status: memoryEnumParam(q('status'), 'status', ['active', 'archived', 'all']),
        limit: memoryIntParam(q('limit'), 'limit', { def: 50, min: 1, max: 100 }),
        offset: memoryIntParam(q('offset'), 'offset', { def: 0, min: 0, max: 1000000 }),
      })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/conflicts' && method === 'GET') {
      const result = await call('conflicts', {
        status: memoryEnumParam(q('status'), 'status', ['pending', 'resolved', 'all']),
        limit: memoryIntParam(q('limit'), 'limit', { def: 100, min: 1, max: 200 }),
        offset: memoryIntParam(q('offset'), 'offset', { def: 0, min: 0, max: 1000000 }),
      })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/vcs' && method === 'GET') {
      const result = await call('vcs', {
        limit: memoryIntParam(q('limit'), 'limit', { def: 30, min: 1, max: 100 }),
      })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/battery' && method === 'GET') {
      const set = memoryEnumParam(q('set'), 'set', MEMORY_BATTERY_SETS, 'core')
      if (set === 'baseline' && !existsSync(join(batteryDir || join(PLUGIN_ROOT, 'test'), 'battery-baseline.json'))) {
        return json(200, { ok: true, available: false })
      }
      return json(200, readBatterySet(set, batteryDir))
    }

    /* ── 写操作 / 真实路径测试 ── */

    if (path === '/memory/probes/run' && method === 'POST') {
      const result = await call('probes.run', {})
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/probes/autogen' && method === 'POST') {
      // 默认 dry-run（只分析、不写库）；前端先预览候选，用户点「登记」才 apply。
      const body = await readJson(req)
      if (body?.apply !== undefined && typeof body.apply !== 'boolean') {
        throw badMemoryArg('参数 apply 必须是布尔值')
      }
      const limit = memoryIntParam(body?.limit, 'limit', { def: 40, min: 1, max: 100 })
      const result = await call('probes.autogen', { apply: body?.apply === true, limit })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/probes/analyze' && method === 'POST') {
      // 分片 LLM 分析。默认 dry-run；前端确认后才 apply（会写 probe 表并可选回收）。
      const body = await readJson(req)
      if (body?.apply !== undefined && typeof body.apply !== 'boolean') {
        throw badMemoryArg('参数 apply 必须是布尔值')
      }
      if (body?.useLlm !== undefined && typeof body.useLlm !== 'boolean') {
        throw badMemoryArg('参数 useLlm 必须是布尔值')
      }
      if (body?.reconcile !== undefined && typeof body.reconcile !== 'boolean') {
        throw badMemoryArg('参数 reconcile 必须是布尔值')
      }
      const limit = memoryIntParam(body?.limit, 'limit', { def: 100, min: 1, max: 500 })
      const shardMax = body?.shardMax === undefined || body?.shardMax === null
        ? read()?.probeShardMax
        : memoryIntParam(body.shardMax, 'shardMax', { def: 500, min: 50, max: 5000 })
      const staleDays = body?.staleDays === undefined || body?.staleDays === null
        ? undefined
        : memoryIntParam(body.staleDays, 'staleDays', { def: 0, min: 0, max: 365 })
      const work = async () => call('probes.analyze', {
        apply: body?.apply === true,
        limit,
        ...(shardMax === undefined ? {} : { shardMax }),
        ...(body?.useLlm === undefined ? {} : { useLlm: body.useLlm }),
        ...(body?.reconcile === undefined ? {} : { reconcile: body.reconcile }),
        ...(staleDays === undefined ? {} : { staleDays }),
      })
      // 手动分析和自动探针共用 'probeAnalyze' 锁：正在跑自动分析时这里直接 409，
      // 不再排进桥里等 10 分钟。手动永远执行（force），dry-run 只是 preview，
      // 不会把「上次成功」推后（否则点一次预览就能让自动任务多等一天）。
      const outcome = maintenance
        ? await maintenance.runExclusive('probeAnalyze', {
          trigger: 'manual',
          force: true,
          preview: body?.apply !== true,
          revisionOf: () => readContentRevision(memoryBridge),
        }, work)
        : { status: 'ok', value: await work() }
      if (outcome.status === 'busy') throw maintenanceBusyError(outcome)
      if (outcome.status === 'failed') throw outcome.error
      return json(200, { ok: true, ...outcome.value })
    }

    if (path === '/memory/probes/reconcile' && method === 'POST') {
      const body = await readJson(req)
      const staleDays = body?.staleDays === undefined || body?.staleDays === null
        ? undefined
        : memoryIntParam(body.staleDays, 'staleDays', { def: 0, min: 0, max: 365 })
      const result = await call('probes.reconcile', {
        ...(staleDays === undefined ? {} : { staleDays }),
      })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/inject' && method === 'POST') {
      const body = await readJson(req)
      const query = typeof body?.query === 'string' ? body.query.trim() : ''
      if (!query) throw badMemoryArg('缺少参数 query（非空字符串）')
      if (query.length > 2000) throw badMemoryArg('参数 query 最长 2000 字')
      const topK = memoryIntParam(body?.topK, 'topK', { def: 5, min: 1, max: 50 })
      let maxChars = null
      const rawMax = body?.maxChars
      if (rawMax !== undefined && rawMax !== null && rawMax !== '') {
        maxChars = memoryIntParam(rawMax, 'maxChars', { min: 50, max: 20000 })
      }
      const pipeline = memoryEnumParam(body?.pipeline, 'pipeline', MEMORY_INJECT_PIPELINES, 'upstream')
      // 可选用户：用于召回预览切换库；不传/为空仍走当前配置，和自动召回一致。
      const userId = memoryUserIdParam(body?.userId, 'userId')
      const request = callForUser(userId)

      if (pipeline === 'plugin') {
        const cfg = typeof read === 'function' ? (read() || {}) : {}
        const result = await injectViaPluginPath(request, {
          query, maxChars, ...pluginRecallOptions(cfg, topK),
        })
        return json(200, { ok: true, result, userId: userId || null })
      }

      const result = await request('inject', { query, topK, maxChars })
      return json(200, { ok: true, ...result, userId: userId || null })
    }

    if (path === '/memory/fact/archive' && method === 'POST') {
      const body = await readJson(req)
      const id = memoryIntParam(body?.id, 'id', { min: 1, required: true })
      if (body?.restore !== undefined && typeof body.restore !== 'boolean') {
        throw badMemoryArg('参数 restore 必须是布尔值')
      }
      const result = await call('fact.archive', { id, restore: body?.restore === true })
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/conflict/resolve-all' && method === 'POST') {
      const result = await call('conflict.resolve-all', {})
      return json(200, { ok: true, ...result })
    }

    if (path === '/memory/conflict/resolve' && method === 'POST') {
      const body = await readJson(req)
      const id = memoryIntParam(body?.id, 'id', { min: 1, required: true })
      const resolution = memoryEnumParam(body?.resolution, 'resolution',
        ['accept-new', 'keep-old', 'both', 'agent'])
      if (!resolution) throw badMemoryArg('缺少参数 resolution（accept-new/keep-old/both）')
      const result = await call('conflict.resolve', { id, resolution })
      return json(200, { ok: true, ...result })
    }

    return json(404, { ok: false, error: '未知端点：' + method + ' ' + path })
  } catch (err) {
    const code = err?.code || 'UNKNOWN'
    const meta = memoryErrorMeta(code)
    return json(memoryErrorStatus(code), {
      ok: false,
      error: err?.message ?? String(err),
      code,
      hint: meta.hint,
      retryable: meta.retryable === true,
      // 维护锁被占时带上是哪个任务、跑了多久：前端能直接显示，用户不用猜
      ...(err?.busy ? { busy: err.busy } : {}),
      at: new Date().toISOString(),
    })
  }
}
