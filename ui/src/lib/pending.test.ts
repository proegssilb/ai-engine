// Run with: node --experimental-strip-types --test src/lib/pending.test.ts
// (no test framework is installed; node's own runner is enough for pure code)
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { newState, toIntent, type Ctx } from './pending.ts'

const ctx: Ctx = { moe: false, gpus: 0, sockets: 1 } as Ctx

function custom() {
  const st = newState()
  st.mode = 'custom'
  st.layerPct = { ram: 100 }
  st.bulkPct = { ram: 100 }
  return st
}

test('the saved backend is carried into the intent', () => {
  const st = custom()
  st.backend = 'candle'
  assert.equal(toIntent(st, ctx)?.backend, 'candle')
})

test('an intent without a backend stays without one (llama.cpp)', () => {
  const i = toIntent(custom(), ctx)
  assert.ok(i && !('backend' in i))
})

test('a saved RAM expert cache survives a UI save (round trip through the edit state)', () => {
  const st = custom()
  st.backend = 'candle'
  st.ramCacheGiB = 6
  const i = toIntent(st, ctx)
  assert.equal(i?.expert_ram_cache_bytes, 6 * 2 ** 30)
  assert.equal(i?.expert_cache_bytes, 0)
})

test('an edit state that never heard of the RAM cache saves it as 0, not undefined', () => {
  const st = custom()
  delete st.ramCacheGiB
  assert.equal(toIntent(st, ctx)?.expert_ram_cache_bytes, 0)
})
