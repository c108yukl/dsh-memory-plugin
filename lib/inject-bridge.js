// Compatibility adapter for offline evaluation and older backends. Production DSH
// recall uses the persistent memory bridge and the public recall gate interface.
import { dirname } from 'node:path'
import { MEMORY_BRIDGE_SCRIPT } from './memory-bridge.js'

const SCRIPT = `
import json, sys
sys.path.insert(0, sys.argv[1])
try:
    from memory_bridge import _bootstrap, op_recall
    store = _bootstrap([])
    try:
        result = op_recall(store, json.loads(sys.stdin.read() or '{}'))
    finally:
        store.conn.close()
    print(json.dumps({"ok": True, **result}, ensure_ascii=False))
except Exception as exc:
    print(json.dumps({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}, ensure_ascii=False))
`

/** 取 stdout 里最后一行能解析成 JSON 的内容（前面可能有库的额外输出） */
export function lastJson(stdout) {
  const lines = String(stdout || '').trim().split(/\r?\n/).filter(Boolean)
  for (let i = lines.length - 1; i >= 0; i--) {
    const line = lines[i].trim()
    if (!line.startsWith('{')) continue
    try { return JSON.parse(line) } catch { /* 继续往上找 */ }
  }
  return null
}

export async function injectViaUpstream(run, {
  query, topK, maxChars, minVec, minSkillCoverage, profile, userId, gate,
} = {}) {
  const payload = JSON.stringify({ query: query || '', topK, maxChars, minVec, minSkillCoverage, gate })
  const { stdout } = await run(['-c', SCRIPT, dirname(MEMORY_BRIDGE_SCRIPT)], {
    raw: true,
    stdin: payload,
    timeoutMs: 30_000,
    env: {
      // settings 在 import 时就吃这两个变量，必须在这里注入（CLI 的 --profile/--user 走的是 argv 预扫描）
      ...(profile ? { MEMAGENT_PROFILE: String(profile) } : {}),
      ...(userId ? { MEMAGENT_USER: String(userId) } : {}),
    },
  })
  const data = lastJson(stdout)
  if (!data) throw new Error('injector 输出无法解析')
  if (!data.ok) throw new Error(data.error || 'injector 调用失败')
  return {
    context: String(data.context || ''),
    injectedCount: Number(data.injectedCount || 0),
    rawCount: Number(data.rawCount || 0),
    hits: Array.isArray(data.hits) ? data.hits : [],
  }
}
