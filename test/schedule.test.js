import test from 'node:test'
import assert from 'node:assert/strict'

import { nextDailyRunAt } from '../lib/schedule.js'

const at = (h, m = 0) => new Date(2026, 10, 29, h, m, 0, 0).getTime()
const day = 24 * 60 * 60 * 1000

test('今天还没到点：排今天', () => {
  assert.equal(nextDailyRunAt(at(3, 20), 4, NaN), at(4))
})

test('今天已过点且从未跑过：从明天开始，避免首次安装立刻跑重任务', () => {
  assert.equal(nextDailyRunAt(at(9), 4, NaN), at(4) + day)
})

test('今天已经跑过：排明天', () => {
  assert.equal(nextDailyRunAt(at(9), 4, at(4, 3)), at(4) + day)
})

test('昨天跑过、今天已过点：今天补跑', () => {
  assert.equal(nextDailyRunAt(at(9), 4, at(4) - day + 5 * 60 * 1000), at(9) + 60 * 1000)
})

test('小时越界会夹到 0-23', () => {
  assert.equal(nextDailyRunAt(at(3, 20), 99, NaN), at(23))
  assert.equal(nextDailyRunAt(at(3, 20), -5, NaN), at(0) + day)
})
