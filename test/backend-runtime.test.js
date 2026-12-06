/**
 * test/backend-runtime.test.js —— 内置/外部后端解析的回归
 *
 * 这层一旦错，表现是「插件装完看起来正常，但所有 memory_* 工具报找不到 main.py」，
 * 或者更糟：悄悄读写到插件包自己的 backend/data 里，升级插件时把记忆库覆盖掉。
 * 所以路径、数据目录、.env 优先级都单独测。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import {
  BUNDLED_BACKEND, PLUGIN_ROOT, backendEnv, backendProblem, looksLikeBackend,
  readEnvFile, resolveBackend,
} from '../lib/backend-runtime.js'

function tempDir() {
  return mkdtempSync(join(tmpdir(), 'supermemory-runtime-'))
}

test('内置后端随包分发，路径完整', () => {
  assert.ok(existsSync(join(BUNDLED_BACKEND, 'main.py')), '缺少 backend/main.py')
  assert.ok(existsSync(join(BUNDLED_BACKEND, 'memagent')), '缺少 backend/memagent/')
  assert.equal(looksLikeBackend(BUNDLED_BACKEND), true)
  assert.equal(PLUGIN_ROOT, join(BUNDLED_BACKEND, '..'), 'PLUGIN_ROOT 应指向插件包根目录')
  assert.ok(existsSync(join(PLUGIN_ROOT, 'package.json')), '插件根目录应有 package.json')
})

test('projectPath 留空 -> managed，数据目录可被 SUPERMEMORY_DATA_DIR 重定向', () => {
  const dir = tempDir()
  const old = process.env.SUPERMEMORY_DATA_DIR
  process.env.SUPERMEMORY_DATA_DIR = dir
  try {
    const b = resolveBackend({})
    assert.equal(b.mode, 'managed')
    assert.equal(b.projectPath, BUNDLED_BACKEND)
    assert.equal(b.dataDir, dir)
    assert.equal(b.backupDir, join(dir, 'backups'))
    assert.equal(b.env.MEMAGENT_DATA_DIR, dir)
    assert.equal(b.env.PYTHONDONTWRITEBYTECODE, '1')
    assert.ok(existsSync(join(dir, 'logs')), '应自动建出 data/logs')
    assert.equal(b.warning, '')
  } finally {
    if (old === undefined) delete process.env.SUPERMEMORY_DATA_DIR
    else process.env.SUPERMEMORY_DATA_DIR = old
    rmSync(dir, { recursive: true, force: true })
  }
})

test('projectPath 非空 -> external，保留旧行为且不注入 MEMAGENT_DATA_DIR', () => {
  const b = resolveBackend({ projectPath: 'E:/tmp/no-such-memagent' })
  assert.equal(b.mode, 'external')
  assert.equal(b.env.MEMAGENT_DATA_DIR, undefined)
  assert.match(b.warning, /找不到 main\.py/)
  assert.match(b.warning, /清空/)
})

test('external 路径可用时 warning 为空', () => {
  const dir = tempDir()
  try {
    writeFileSync(join(dir, 'main.py'), '')
    mkdirSync(join(dir, 'memagent'))
    const b = resolveBackend({ projectPath: dir })
    assert.equal(b.mode, 'external')
    assert.equal(b.warning, '')
    assert.equal(backendProblem(b), '')
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('readEnvFile：注释/空行/引号/等号', () => {
  const dir = tempDir()
  const file = join(dir, '.env')
  try {
    writeFileSync(file, [
      '# comment',
      '',
      'A=1',
      'B = "two"',
      "C='three'",
      'D=x=y',
      'NOT_A_PAIR',
    ].join('\r\n'))
    assert.deepEqual(readEnvFile(file), { A: '1', B: 'two', C: 'three', D: 'x=y' })
    assert.deepEqual(readEnvFile(join(dir, 'missing.env')), {})
  } finally {
    rmSync(dir, { recursive: true, force: true })
  }
})

test('backendEnv 优先级：内置 .env < 真实环境；MEMAGENT_DATA_DIR 不被 .env 覆盖', () => {
  const dir = tempDir()
  const oldData = process.env.SUPERMEMORY_DATA_DIR
  const oldModel = process.env.MEMAGENT_CLOUD_MODEL
  process.env.SUPERMEMORY_DATA_DIR = dir
  process.env.MEMAGENT_CLOUD_MODEL = 'from-process'
  try {
    writeFileSync(join(dir, '.env'), [
      'MEMAGENT_CLOUD_MODEL=from-file',
      `MEMAGENT_DATA_DIR=${join(dir, 'should-not-win')}`,
    ].join('\n'))
    const env = backendEnv({ chatModel: 'from-settings' })
    assert.equal(env.MEMAGENT_CLOUD_MODEL, 'from-process', '真实环境变量应压过 .env')
    assert.equal(env.MEMAGENT_DATA_DIR, dir, '后端强制环境必须压过 .env 里的数据目录')
  } finally {
    if (oldData === undefined) delete process.env.SUPERMEMORY_DATA_DIR
    else process.env.SUPERMEMORY_DATA_DIR = oldData
    if (oldModel === undefined) delete process.env.MEMAGENT_CLOUD_MODEL
    else process.env.MEMAGENT_CLOUD_MODEL = oldModel
    rmSync(dir, { recursive: true, force: true })
  }
})

test('backendProblem 对缺 main.py / memagent 给出可执行提示', () => {
  assert.match(backendProblem(null), /没有可用的/)
  assert.match(backendProblem({ projectPath: 'E:/tmp/nope' }), /main\.py/)
})
