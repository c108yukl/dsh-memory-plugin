import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'

const manifest = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))
const [pack] = JSON.parse(readFileSync(0, 'utf8'))
assert.equal(pack.id, `${manifest.name}@${manifest.version}`)

const files = new Set(pack.files.map(({ path }) => path))
const required = [
  ...Object.values(manifest.exports).map((path) => path.slice(2)),
  'SKILL.md',
  'backend/main.py',
  'backend/memagent/__init__.py',
  'backend/memagent/storage/vector_search.py',
  'backend/scripts/backup.ps1',
  'py/memory_bridge.py',
  'py/plugin_recall.py',
]

for (const path of required) {
  assert.ok(files.has(path), `发布包缺少 ${path}`)
}

const excludedDirectories = /(?:^|\/)(?:__pycache__|\.pytest_cache|\.tmp|node_modules|data|evals|test|tests|archive)(?:\/|$)/i
const excludedFiles = /(?:^|\/)\.env(?:\.|$)|\.(?:pyc|pyo|db|sqlite3?)(?:-(?:wal|shm|journal))?$/i
for (const path of files) {
  assert.doesNotMatch(path, excludedDirectories, `发布包包含本地目录中的文件 ${path}`)
  assert.doesNotMatch(path, excludedFiles, `发布包包含本地文件 ${path}`)
}

console.log(`发布包检查通过（${pack.id}，${files.size} 个文件）`)
