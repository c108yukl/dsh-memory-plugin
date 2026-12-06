/**
 * apply() 装载测试：用 mock ctx 真跑一遍插件入口。
 *
 * 为什么需要：`node --check` 只证明语法没坏，`import()` 只证明模块能加载 ——
 * 两者都不会发现「apply 里引用了已删除/改名过的符号」这类错误。实际发生过：
 * 把 recallState 换成 recallStates 之后，`recallLast()` 里还残留旧引用，
 * 语法检查全绿、模块也能 import，要等 Desktop 重启才会炸。
 *
 * 这里用最小 mock 覆盖 apply 用到的宿主 API，断言插件能装、按开关注册、卸载干净。
 * 「多 agent 各读自己那份」的语义由 recall-store.test.js 直接测 store 保证。
 */
import test from 'node:test'
import assert from 'node:assert/strict'

import { apply, name, inject, Config, parseSessionUserRoutes } from '../index.js'

/** 造一个够 apply() 跑起来的假 ctx（模拟 headless：没有 settings / connection） */
function makeCtx() {
  const registered = { tools: [], contexts: [], sections: [], skills: [], listeners: [], http: [], effects: [] }

  const toolsSvc = {
    register: (def) => { registered.tools.push(def); return () => {} },
  }
  const systemPromptSvc = {
    context: (entry) => { registered.contexts.push(entry); return () => {} },
    section: (entry) => { registered.sections.push(entry); return () => {} },
  }
  const skillsSvc = {
    register: (def) => { registered.skills.push(def); return () => {} },
  }
  const webServerSvc = {
    // 跟真 webServer 一致：register 返回的 disposer 必须真的把路由移除，
    // 否则「热重载后旧路由没走」这类生命周期 bug 在单测里永远看不见。
    register: (route) => {
      registered.http.push(route)
      return () => {
        const i = registered.http.indexOf(route)
        if (i >= 0) registered.http.splice(i, 1)
      }
    },
  }

  const effect = (fn) => {
    const dispose = fn()
    const off = () => { if (typeof dispose === 'function') dispose() }
    registered.effects.push(off)
    return off
  }

  const ctx = {
    // 真 Cordis 里 inject 声明的服务会直接挂在 ctx 上，插件用的是属性访问
    tools: toolsSvc,
    systemPrompt: systemPromptSvc,
    skills: skillsSvc,
    webServer: webServerSvc,
    get(name_, fallback) {
      if (name_ === 'tools') return toolsSvc
      if (name_ === 'systemPrompt') return systemPromptSvc
      if (name_ === 'skills') return skillsSvc
      if (name_ === 'webServer') return webServerSvc
      // settings / connection 保持 false：模拟 headless 与「浏览器侧拿不到 settings」
      return fallback
    },
    // 真 Cordis 的 inject 回调收到的是完整子 ctx（含 effect / on 等），这里照做
    inject(deps, fn) {
      // 子 fiber 的 effect 要跟着 disposer 一起收：插件卸载时先走根 cleanup，
      // 再收各子 fiber；这里重放同一顺序，才能验证路由确实被移除。
      const childEffects = []
      const childEffect = (inner) => {
        const dispose = inner()
        const off = () => { if (typeof dispose === 'function') dispose() }
        childEffects.push(off)
        registered.effects.push(off)
        return off
      }
      fn({
        systemPrompt: systemPromptSvc,
        skills: skillsSvc,
        tools: toolsSvc,
        webServer: webServerSvc,
        settings: null,
        effect: childEffect,
        on: (event, handler) => {
          registered.listeners.push({ event, handler })
          return () => {}
        },
        get: ctx.get,
      })
      return () => {
        for (const off of childEffects.reverse()) off()
      }
    },
    on(event, handler) {
      registered.listeners.push({ event, handler })
      return () => {}
    },
    effect,
  }

  return { ctx, registered }
}

/**
 * 直接用真 Config 求值 —— 注意 `Config({...})` 返回的**已经是 Volatile 对象**
 * （每个字段形如 `{ get(), [cosmokit.volatile.write]() }`），这正是 `apply(ctx, config)`
 * 实际收到的形态。早先这里多包了一层 `{ get: () => values[k] }`，于是 `.get()` 返回的是
 * Volatile 对象本身、永远 truthy，`registerTools: false` 也照样注册了 11 个工具 ——
 * 测试自己造出的假绿灯，已被这条用例揪出来。
 */
function makeConfig(overrides = {}) {
  return Config({
    enabled: true,
    projectPath: 'E:/tmp/no-such-project',
    registerTools: true,
    injectPrompt: false,
    registerSkill: false,
    exposeHttp: false,
    autoRecall: true,
    ...overrides,
  })
}

test('插件身份：name / inject 与 DSH 约定一致', () => {
  assert.equal(name, 'dsh-supermemory-plugin')
  assert.deepEqual(inject, ['tools'])
})

test('apply() 在 mock ctx 上不抛异常', () => {
  const { ctx } = makeCtx()
  assert.doesNotThrow(() => apply(ctx, makeConfig()))
})

test('插件热重载：路由常驻、handler 换代，不 duplicate 也不留死路由', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ exposeHttp: true }))
  assert.equal(registered.http.length, 1, '首次 apply 应注册 /api/memory-agent')
  const route = registered.http[0]

  // 模拟宿主卸载旧 fiber：按注册逆序执行清理（真实 Cordis 也是这个顺序）
  for (const off of [...registered.effects].reverse()) off()
  assert.equal(registered.http.length, 1, '路由应常驻，跨热重载复用同一条 route')

  // 卸载后、新实例接管前：请求应拿到可重试的 RESTARTING，而不是旧桥 DISPOSED
  const res = { headersSent: false, writeHead() {}, end(chunk) { this.body = String(chunk) } }
  route.handler({}, res)
  assert.match(res.body, /RESTARTING/)
  assert.match(res.body, /retryable/)

  // 模拟重新 apply：同一条路由复用，不应再 register（也就不会 duplicate）
  assert.doesNotThrow(() => apply(ctx, makeConfig({ exposeHttp: true })))
  assert.equal(registered.http.length, 1, '重新 apply 后仍只有一条路由')
})

test('registerTools 打开时注册 14 个 memory_* 工具', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ registerTools: true }))
  const names = registered.tools.map((t) => t.name)
  assert.equal(names.length, 14, `实际注册：${names.join(',')}`)
  assert.ok(names.every((n) => n.startsWith('memory_')), '工具名必须带 memory_ 前缀')
  assert.ok(names.includes('memory_retrieve'))
  assert.ok(names.includes('memory_add'))
  assert.ok(names.includes('memory_valid_at'))
  assert.ok(names.includes('memory_save'))
  assert.ok(!names.includes('memory_forget'), 'forget 故意不暴露成工具（破坏性操作只在设置页执行）')
})

test('每个工具都带 parameters / output / execute（缺了 DSH 会拒收）', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ registerTools: true }))
  for (const tool of registered.tools) {
    assert.ok(tool.description, `${tool.name} 缺 description`)
    assert.equal(tool.parameters?.type, 'object', `${tool.name} 的 parameters 必须是 JSON Schema object`)
    assert.ok(tool.output?.schema, `${tool.name} 缺 output.schema`)
    assert.equal(typeof tool.output.render, 'function', `${tool.name} 缺 output.render`)
    assert.equal(typeof tool.execute, 'function', `${tool.name} 缺 execute`)
  }
})

test('registerTools 关闭时一个工具都不注册（总开关真的卸载）', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ registerTools: false }))
  assert.equal(registered.tools.length, 0)
})

test('autoRecall 打开时注册 prompt context 与 pre-step 监听', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ autoRecall: true }))

  const ctxEntry = registered.contexts.find((c) => c.name === 'memory-agent-recall')
  assert.ok(ctxEntry, '必须注册名为 memory-agent-recall 的 context')
  assert.equal(ctxEntry.order, 2999)
  assert.equal(
    typeof ctxEntry.text, 'function',
    'text 必须是函数；若是静态字符串，每轮就不会重新求值（滞后一轮的坑）',
  )
  assert.ok(
    registered.listeners.some((l) => l.event === 'agent/pre-step'),
    '必须监听 agent/pre-step 才能当轮检索',
  )
})

test('autoRecall 关闭时不注册 context（省掉每轮组装开销）', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ autoRecall: false }))
  assert.ok(!registered.contexts.some((c) => c.name === 'memory-agent-recall'))
  assert.ok(!registered.listeners.some((l) => l.event === 'agent/pre-step'))
})

test('context.text() 没内容时给兜底文案，绝不给空串', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ autoRecall: true }))
  const entry = registered.contexts.find((c) => c.name === 'memory-agent-recall')

  // 空文本会让这个 context 在初始组装时就被排除，之后 refreshContext 也不会再管它
  assert.ok(entry.text({}).length > 0)
  assert.ok(entry.text({ agent: { id: 'never-recalled' } }).length > 0)
})

test('injectPrompt 打开时注册 9 条规则的 section', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ injectPrompt: true }))
  const section = registered.sections.find((s) => s.name === 'memory-agent')
  assert.ok(section, '必须注册 memory-agent section')
  assert.ok(section.text.includes('memory_retrieve'), '规则里应指导模型使用检索工具')
})

test('loader/volatile-update 监听已挂上（热改配置不用重启）', () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig())
  assert.ok(registered.listeners.some((l) => l.event === 'loader/volatile-update'))
})

test('memory_status 接上了共享探活器（不是自己去 spawn）', async () => {
  const { ctx, registered } = makeCtx()
  apply(ctx, makeConfig({ registerTools: true }))
  const status = registered.tools.find((t) => t.name === 'memory_status')

  // projectPath 是假的，探活必然失败。关键看失败长什么样：
  //   - 走 probe()：MemoryAgentError 被 catch 包成 { ok:false, error }，
  //     工具再抛普通 Error，消息里是「找不到 …\main.py」这个真实原因，但**没有 code**
  //   - 没接 probe：MemoryAgentError 原样冒出来，带 code='ENOENT' 之类
  // 同时验证「真实原因要透给模型」：只说「探活失败」没法排查是路径错还是欠费。
  await assert.rejects(
    () => status.execute({}, {}),
    (err) => {
      assert.equal(err.constructor, Error, '应是普通 Error，不是 MemoryAgentError 直穿')
      assert.equal(err.code, undefined, 'code 必须被剥掉，证明经过了 probe() 的 catch')
      assert.match(err.message, /main\.py/, `失败原因要透出来，实际：${err.message}`)
      return true
    },
  )
})

test('parseSessionUserRoutes：绝对工作区 + 合法用户才能生效', () => {
  const routes = parseSessionUserRoutes('{"C:/Users/example/.dsh-qqbot/workspace":"ke"}')
  assert.equal(routes.length, 1)
  assert.equal(routes[0].userId, 'ke')
  assert.match(routes[0].cwd, /dsh-qqbot[\\/]workspace$/i)
  assert.equal(routes[0].key.length, 64)

  assert.deepEqual(parseSessionUserRoutes(''), [])
  assert.deepEqual(parseSessionUserRoutes('not-json'), [])
  assert.deepEqual(parseSessionUserRoutes('{"relative/path":"ke"}'), [], '相对路径不能当工作区')
  assert.deepEqual(parseSessionUserRoutes('{"C:/x":"BAD!"}'), [], '非法用户 ID 直接跳过')
})
