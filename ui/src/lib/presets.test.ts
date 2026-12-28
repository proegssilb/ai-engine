// Run with: node --experimental-strip-types --test src/lib/presets.test.ts
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { placementSummary, validPresetName } from './presets.ts'

test('preset names', () => {
  for (const ok of ['a', 'coding-2', 'v1.5_x', 'x'.repeat(64)]) assert.ok(validPresetName(ok), ok)
  for (const bad of ['', '.a', 'a b', 'a/b', '<b>', 'é', 'x'.repeat(65)]) assert.ok(!validPresetName(bad), bad)
})

test('placement summary', () => {
  assert.equal(placementSummary({ model: 'm' }), 'saved or automatic placement')
  assert.equal(placementSummary({ model: 'm', n_ctx: 4096 }), 'saved or automatic placement · context 4096')
  const intent = {
    n_ctx: 8192,
    layers: [{ tier: { Gpu: 1 }, amount: 'Rest' as const }],
    subsystems: { RoutedExperts: [{ tier: 'Disk' as const, amount: 'Rest' as const }, { tier: { Gpu: 0 }, amount: { Fraction: 0.5 } }] },
    embeddings: 'Ram' as const,
    output: null,
    expert_cache_bytes: 0,
    allow_repack: false,
    backend: 'candle' as const,
  }
  assert.equal(placementSummary({ model: 'm', intent }), 'GPU 0 + 1 + RAM + Disk · context 8192 · candle')
})
