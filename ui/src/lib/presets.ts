// Pure helpers for the Presets section.

import { tierKey, tierLabel, type PresetModel } from './api.ts'

/** 1-64 of [A-Za-z0-9._-], not starting with a dot (the daemon's rule). */
export const validPresetName = (s: string) => /^[A-Za-z0-9_-][A-Za-z0-9._-]{0,63}$/.test(s)

/** "GPU 0 + 1 + RAM · context 8192": where a preset puts one model. */
export function placementSummary(m: PresetModel): string {
  const i = m.intent
  if (!i) return [m.automatic ? 'automatic placement' : 'saved or automatic placement', m.n_ctx ? `context ${m.n_ctx}` : ''].filter(Boolean).join(' · ')
  const tiers = new Set(
    [...i.layers, ...Object.values(i.subsystems).flat()].map((s) => tierKey(s.tier)).concat([i.embeddings, i.output].flatMap((t) => (t ? [tierKey(t)] : []))),
  )
  const gpus = [...tiers].filter((t) => t.startsWith('gpu')).map((t) => Number(t.slice(3))).sort((a, b) => a - b)
  const where = [...(gpus.length ? [`GPU ${gpus.join(' + ')}`] : []), ...['ram', 'disk'].filter((t) => tiers.has(t)).map(tierLabel)].join(' + ')
  const copies = i.copies && i.copies.count > 1 ? `${i.copies.count} copies` : ''
  return [where, i.n_ctx ? `context ${i.n_ctx}` : '', copies, i.backend === 'llama' ? 'llama.cpp' : (i.backend ?? '')].filter(Boolean).join(' · ')
}
