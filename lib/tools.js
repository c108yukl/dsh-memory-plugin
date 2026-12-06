/**
 * lib/tools.js —— 把 memory-agent 的 CLI 能力映射成模型可调用的工具
 *
 * 设计取舍：
 *  - 统一输出 string（CLI 的人类可读文本），不再二次结构化 —— 模型读文本足够，
 *    而且能保留 memory-agent 自己的置信度标注（(semantic:0.83)、[低置信]、[技能]）。
 *  - `forget` 故意**不**在这里：它无参数、全量归档+硬删，属于破坏性操作，
 *    只放在设置页的危险区（见 index.js 的 /danger/forget 路由）。
 *  - `consolidate` 要跑 NREM×3+REM，超时单独放大。
 */

import { tidy } from './runner.js'

const str = (description) => ({ type: 'string', description })
const num = (description) => ({ type: 'number', description })
const bool = (description) => ({ type: 'boolean', description })

/** 写入时可用的记忆类型（memory-agent 的 --type 取值，见 SKILL.md） */
const MEMORY_TYPES = [
  'observation',
  'preference_statement',
  'identity_statement',
  'instruction',
  'experience',
  'env_statement',
]

/**
 * @param {ReturnType<import('./runner.js').createRunner>} run
 * @param {() => any} getConfig
 * @param {{ probe?: (opts?: { force?: boolean }) => Promise<{ ok: boolean, status: string, cached?: boolean, cachedAgeMs?: number }> }} [shared]
 *   宿主侧共享的探活器。传进来而不是在这里自己建缓存，是因为 HTTP 的 /probe
 *   和工具走的是同一份结论 —— 两处各建一个缓存会在切换页面后给出互相矛盾的答案。
 */
export function buildTools(run, getConfig, shared = {}) {
  const { probe, workspaceFor, userFor, historical, saveInChat, saveLesson } = shared

  /**
   * @param {string[]} args CLI 子命令
   * @param {any} exec 工具执行上下文
   * @param {number} [timeoutMs] 覆盖默认超时
   * @param {boolean} [useCache] 是否走探活缓存
   *
   * 缓存只给探活类命令用：`status` 实测 4.7 秒，模型连着查两次没理由等两遍。
   * 写入类命令绝不允许进缓存。
   */
  const call = async (args, exec, timeoutMs, useCache = false) => {
    if (useCache && probe) {
      const r = await probe()
      // 把真实原因带给模型：只抛「探活失败」它无法判断是 python 路径错了还是模型欠费
      if (!r.ok) throw new Error(r.status || r.error || '探活失败')
      if (!r.cached) return r.status
      // 明确告诉模型这是旧结论，否则它会把一分钟前的探活当成刚测的
      const ageSec = Math.max(1, Math.round((r.cachedAgeMs || 0) / 1000))
      return `${r.status}\n\n（以上是 ${ageSec} 秒前的探活结果，本轮未重新测）`
    }
    const workspaceKey = workspaceFor?.(exec)
    const userId = userFor?.(exec) || ''
    // 路由用户已经有独立库，再把工作区键传给 CLI 会落进 users/<id>/memory.db.workspaces/<key>，
    // 把同一个人的记忆拆成多份；路由用户统一用 base 库，工作区隔离交给 userId 本身。
    const scoped = workspaceKey && !userId && ['add', 'retrieve', 'history', 'conflicts', 'inject'].includes(args[0])
    const result = await run(args, { signal: exec?.signal, timeoutMs,
      ...(userId ? { userId } : {}),
      ...(scoped ? { env: { MEMAGENT_WORKSPACE_KEY: workspaceKey } } : {}) })
    let { stdout } = result
    const noScopedEvidence = args[0] === 'retrieve' && !/^\s*-\s+\(/m.test(stdout)
      || args[0] === 'history' && !/^== .* 版本链 ==$/m.test(stdout)
      // 冲突是全局队列：工作区没有冲突时不能拿「0 条」掩盖个人库里的待裁决项。
      || args[0] === 'conflicts' && /待裁决冲突\s*\(\s*0\s*条\s*\)/.test(stdout)
    if (scoped && noScopedEvidence) {
      const global = await run(args, { signal: exec?.signal, timeoutMs, ...(userId ? { userId } : {}) })
      const label = args[0] === 'conflicts' ? '【全部冲突】' : '【个人记忆】'
      stdout = global.stdout && stdout.trim() ? stdout + '\n\n' + label + '\n' + global.stdout : global.stdout
    }
    return tidy(stdout)
  }

  const output = {
    schema: { type: 'string' },
    render: (_args, value) => [{ type: 'text', text: value }],
  }

  return [
    ...(saveInChat ? [{
      name: 'memory_save',
      description: '用户明确要求「记住」时保存一条事实并取得回执。只引用本轮用户原话。明确要求记为个人记忆时使用 scope=global。请把保存回执或待裁决状态告诉用户。',
      parameters: { type: 'object', additionalProperties: false, properties: {
        entity: str('实体名称'), relation: str('字段名称'), value: str('原话中确实出现的值'),
        quote: str('当前轮用户逐字原话中支持这条记忆的片段'),
        scope: { type: 'string', enum: ['workspace', 'global'] },
      }, required: ['entity', 'relation', 'value', 'quote'] },
      output,
      async execute(args, exec) {
        return JSON.stringify(await saveInChat(args, exec))
      },
    }] : []),
    ...(saveLesson ? [{
      name: 'memory_save_lesson',
      description: '用户明确要求记录一次经历、失败或教训时使用：把当时目标、结果、原因、' +
        '修复办法和下次该遵守的规则保存为一条情景记忆，并关联本轮用户原话。' +
        '失败与教训在记忆库里可直接筛选。只记录用户原话支持的内容，不写猜测。',
      parameters: { type: 'object', additionalProperties: false, properties: {
        goal: str('当时想达成什么（必填）'),
        outcome: { type: 'string', enum: ['success', 'failure', 'mixed'], description: '结果：成功/失败/部分成功' },
        cause: str('失败或偏差的原因（可选）'),
        fix: str('后来怎么修的（可选）'),
        lesson: str('下次应该遵守的规则（可选）'),
        quote: str('当前轮用户逐字原话中支持这次经历的片段（必填）'),
        scope: { type: 'string', enum: ['workspace', 'global'], description: '默认记到当前项目；global 记到个人记忆' },
      }, required: ['goal', 'outcome', 'quote'] },
      output,
      async execute(args, exec) {
        return JSON.stringify(await saveLesson(args, exec))
      },
    }] : []),
    ...(historical ? [{
      name: 'memory_valid_at',
      description: '精确查询实体的历史有效值。按发生时间查询，不用当前值猜测。查个人记忆时明确设置 scope=global。',
      parameters: { type: 'object', additionalProperties: false, properties: {
        entity: str('实体名称'), relation: str('字段名称，可选'),
        at: str('带时区的 ISO 8601 日期时间'),
        scope: { type: 'string', enum: ['workspace', 'global'] },
      }, required: ['entity', 'at'] },
      output,
      async execute(args, exec) {
        if (!String(args.entity || '').trim()) throw new Error('请输入实体名称')
        return JSON.stringify(await historical(args, exec))
      },
    }] : []),
    {
      name: 'memory_retrieve',
      description:
        '检索长期记忆库（跨会话持久记忆）。回答涉及用户个人情况（偏好/身份/背景/历史决策）之前先查。' +
        '输出带置信度与证据计数：`(semantic:0.83)`、`(证据×3 / 验证于0天前)`、`[低置信]`、`[联想]`、`[技能]`。' +
        '标了[低置信]的不得当事实引用；标了「久未验证」的旧事实，引用前先向用户确认。' +
        '查找仍待裁决的候选时启用 includeDisputed。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          query: str('要检索的问题或关键词'),
          topK: num('返回条数，默认取插件设置的 top-k'),
          deep: bool('深搜模式：多轮线索扩展，慢约 8 倍（0.6s → 4.8s）。只在用户明确要求仔细找时才用'),
          includeDisputed: bool('另列匹配的待裁决值，供核对'),
        },
        required: ['query'],
      },
      output,
      async execute(args, exec) {
        const cfg = getConfig()
        const argv = ['retrieve', String(args.query)]
        const k = Number(args.topK ?? cfg.topK)
        if (Number.isFinite(k) && k > 0) argv.push('--top-k', String(Math.trunc(k)))
        if (args.deep) argv.push('--deep')
        if (args.includeDisputed) argv.push('--include-disputed')
        return call(argv, exec)
      },
    },

    {
      name: 'memory_add',
      description:
        '把一条值得长期保留的信息写入记忆库。' +
        '用于用户明确要求的批量迁移、经验记录等写入。聊天里明确要求「记住」时优先使用 memory_save 获取可审计回执。' +
        '**不要**写临时任务内容或纯代码上下文。内容是用户原话或忠实转述，不夹带推测。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          content: str('要记住的内容，用用户原话或忠实转述'),
          type: {
            type: 'string',
            enum: MEMORY_TYPES,
            description:
              '记忆类型。偏好用 preference_statement，身份用 identity_statement，' +
              '指令用 instruction，工作经验用 experience（需同时给 context），环境状态用 env_statement',
          },
          context: str('任务域（experience 类型必带）：同一任务域的新经验会自动取代旧版'),
          outcome: { type: 'string', enum: ['success', 'failure'], description: '经验型写入的结果' },
          noLlm: bool('跳过 LLM 打分，走规则打分（更快、纯离线）'),
        },
        required: ['content'],
      },
      output,
      async execute(args, exec) {
        const argv = ['add', String(args.content)]
        if (args.type) argv.push('--type', String(args.type))
        if (args.context) argv.push('--context', String(args.context))
        if (args.outcome) argv.push('--outcome', String(args.outcome))
        if (args.noLlm) argv.push('--no-llm')
        return call(argv, exec)
      },
    },

    {
      name: 'memory_history',
      description: '查看某条事实的版本链（谁在什么时候取代了谁）。用户问「我以前是不是说过…」时用它核对。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          entity: str('事实的实体名，例如 user'),
          relation: str('可选：关系名，例如 prefers'),
        },
        required: ['entity'],
      },
      output,
      async execute(args, exec) {
        const argv = ['history', String(args.entity)]
        if (args.relation) argv.push(String(args.relation))
        return call(argv, exec)
      },
    },

    {
      name: 'memory_conflicts',
      description:
        '查看或裁决待处理的事实冲突。action=list 列出冲突（含两侧原文）；' +
        'action=resolve 裁决一条：accept-new 采纳新版 / keep-old 保留旧版 / both 判定误报（互补偏好双方共存）。' +
        '裁决是写操作，先向用户说明再执行。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          action: { type: 'string', enum: ['list', 'resolve'], description: '默认 list' },
          id: num('冲突 id，resolve 时必填'),
          resolution: {
            type: 'string',
            enum: ['accept-new', 'keep-old', 'both'],
            description: 'resolve 时的裁决方式',
          },
        },
      },
      output,
      async execute(args, exec) {
        if (args.action === 'resolve') {
          if (args.id === undefined) throw new Error('resolve 需要提供 id')
          const how = String(args.resolution || 'accept-new')
          if (!['accept-new', 'keep-old', 'both'].includes(how)) {
            throw new Error(`未知裁决方式：${how}`)
          }
          return call(['conflicts', 'resolve', String(Math.trunc(Number(args.id))), `--${how}`], exec)
        }
        return call(['conflicts', 'list'], exec)
      },
    },

    {
      name: 'memory_sessions',
      description:
        '管理本地会话缓存（sessions.db）。list 列出会话 / show 查看某会话消息 / new 新建 / rename 改名 / delete 删除。' +
        '删除只清会话缓存，不动长期记忆。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          action: { type: 'string', enum: ['list', 'show', 'new', 'rename', 'delete'], description: '默认 list' },
          id: str('会话 id，show/rename/delete 必填'),
          title: str('标题，new/rename 用'),
        },
      },
      output,
      async execute(args, exec) {
        const action = args.action || 'list'
        if (action === 'list') return call(['session', 'list'], exec)
        if (!args.id) throw new Error(`${action} 需要提供会话 id`)
        if (action === 'show') return call(['session', 'show', String(args.id)], exec)
        if (action === 'delete') return call(['session', 'delete', String(args.id)], exec)
        if (action === 'new') {
          const argv = ['session', 'new']
          if (args.title) argv.push(String(args.title))
          return call(argv, exec)
        }
        if (action === 'rename') {
          if (!args.title) throw new Error('rename 需要提供 title')
          return call(['session', 'rename', String(args.id), String(args.title)], exec)
        }
        throw new Error(`未知 action：${action}`)
      },
    },

    {
      name: 'memory_inspect',
      description: '查看记忆库全部内容（情景 + 语义）。用户问「你记得我什么」「记忆里都有什么」时用。内容可能很长。',
      parameters: { type: 'object', additionalProperties: false, properties: {} },
      output,
      async execute(_args, exec) {
        return call(['inspect'], exec)
      },
    },

    {
      name: 'memory_report',
      description: '记忆健康报告：各项统计与体检结论。用户问「记忆健康吗」时用。',
      parameters: { type: 'object', additionalProperties: false, properties: {} },
      output,
      async execute(_args, exec) {
        return call(['report'], exec)
      },
    },

    {
      name: 'memory_status',
      description:
        '记忆系统状态：模型通道、配置档、用户、库统计。排查「记忆系统是不是坏了」时先看它。' +
        '结果有 60 秒缓存（探活一次要 4.7 秒），需要最新状态时传 fresh=true 强制重测。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          fresh: bool('强制重新探活，不用 60 秒缓存。只在怀疑通道刚刚变化时才用'),
        },
      },
      output,
      async execute(args, exec) {
        if (args.fresh && probe) {
          const r = await probe({ force: true })
          return r.ok ? r.status : (r.status || '探活失败')
        }
        return call(['status'], exec, undefined, true)
      },
    },

    {
      name: 'memory_repetition',
      description:
        '间隔重复（SM-2）队列：action=queue 看今天到期要复习的记忆；' +
        'action=review 记录一次复习，用 quality 表示回忆质量（0 完全想不起，5 轻松答对）。' +
        '越界值会扭曲记忆曲线，会被拒绝。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          action: { type: 'string', enum: ['queue', 'review'], description: '默认 queue' },
          id: num('要记录复习的语义记忆 id，review 时必填'),
          quality: { type: 'number', description: '回忆质量 0~5，默认 4' },
        },
      },
      output,
      async execute(args, exec) {
        if ((args.action || 'queue') === 'queue') return call(['repetition'], exec)
        if (args.id === undefined) throw new Error('review 需要提供记忆 id')
        const q = Math.trunc(Number(args.quality ?? 4))
        if (!(q >= 0 && q <= 5)) throw new Error(`quality 必须在 0~5 之间，收到 ${args.quality}`)
        return call(['repetition', '--review', String(Math.trunc(Number(args.id))), '--quality', String(q)], exec)
      },
    },

    {
      name: 'memory_alias',
      description:
        '实体别名表：把用户的不同说法归到同一个实体上（例如「老板」和「张总」）。' +
        'action=list 查看；action=add 需要 alias 与 canonical；action=remove 需要 alias。' +
        'add/remove 是写操作，先确认再执行。',
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          action: { type: 'string', enum: ['list', 'add', 'remove'], description: '默认 list' },
          alias: str('别名（用户可能使用的说法）'),
          canonical: str('归一到哪个标准实体名'),
        },
      },
      output,
      async execute(args, exec) {
        const action = args.action || 'list'
        if (action === 'list') return call(['alias', 'list'], exec)
        if (!args.alias) throw new Error(`${action} 需要提供 alias`)
        if (action === 'remove') return call(['alias', 'remove', String(args.alias)], exec)
        if (!args.canonical) throw new Error('add 需要同时提供 canonical')
        return call(['alias', 'add', String(args.alias), String(args.canonical)], exec)
      },
    },

    {
      name: 'memory_consolidate',
      description:
        '跑一次睡眠巩固（NREM×3 + REM 联想），整理记忆、生成跨夜联想。**耗时较长（可能数分钟）**，' +
        '只在用户明确要求「整理记忆」时调用，不要自动跑。',
      parameters: { type: 'object', additionalProperties: false, properties: {} },
      output,
      async execute(_args, exec) {
        return call(['consolidate'], exec, 600_000)
      },
    },
  ]
}
