// Typed access to the daemon: ollama-compatible /api and placement /api/aie.

import type { Intent, Tier, Backend } from './pending'
export type { Amount, Intent, Share, Tier } from './pending'

export interface ModelTag {
  name: string
  size: number
  modified_at: string
  details: { family?: string; parameter_size?: string; quantization_level?: string; /** replaces the generated one-line description (demo fixtures) */ summary?: string }
}

export interface Running {
  name: string
  size: number
  /** bytes held on GPUs, all processes of this copy (usage.gpu) */
  size_vram: number
  /** bytes of weights in the model's files (what `size` was before `usage`); older daemons omit it */
  size_weights?: number
  usage?: Usage
  context_length: number
  expires_at: string
}

export interface Device {
  name: string
  description: string
  total: number
  free: number
  gpu: boolean
  pci_bus_id?: string | null
  /** the PCI device's NUMA node; null/absent when the kernel doesn't say */
  numa_node?: number | null
  /** what the device reports in use (older daemons: total - free) */
  used?: number
  /** of `used`: held by the loaded models */
  used_by_models?: number
  /** of `used`: everything else (other programs, the driver) */
  used_by_others?: number
  /** "estimated" when the driver didn't say */
  source?: Source
}

export type Source = 'measured' | 'estimated'

/** One device's (or host RAM's) share of a model copy's memory: weights + context + compute + other == bytes. */
export interface UsageParts {
  bytes: number
  source: Source
  weights: number
  context: number
  compute: number
  /** CUDA context, allocator, graphs, runtime */
  other: number
  /** parts the engine can only guess at, reported within `other` */
  in_other?: ('context' | 'compute')[]
}

/** What one loaded model copy holds, measured from outside its process. */
export interface Usage {
  /** sum over devices */
  gpu: number
  /** the process's own memory (mapped files not counted) */
  ram: number
  source: Source
  /** named as the daemon numbers devices: CUDA0, ... */
  devices: (UsageParts & { name: string })[]
  host: UsageParts & { mapped_files?: number; swapped?: number }
}

/** Latest value plus the min and max over the daemon's 60 s window (bytes). */
export interface Spread {
  latest: number
  min: number
  max: number
}

/** One RAM box (all RAM, or one NUMA node) over the window. Our models' own memory is exact (from the workers); the rest is fuzzy. */
export interface MemBox {
  node: number | null
  total: number
  /** ours | free | other (processes, kernel) | slab (reclaimable) | cache (droppable page cache) */
  segments: Record<'ours' | 'free' | 'other' | 'slab' | 'cache', Spread>
  /** where the four borders between those segments sit, bytes from the left */
  edges: [Spread, Spread, Spread, Spread]
  meminfo: Record<'free' | 'cached' | 'buffers' | 'sreclaimable' | 'shmem', Spread>
  /** loaded models: their disk tier's resident share is page cache (the kernel's) */
  models: {
    model: string
    ours: Spread
    weights: Spread
    kv: Spread
    scratch: Spread
    /** the rest of our own memory: ours = weights + kv + scratch + other */
    other?: Spread
    disk_tier_bytes: number
    disk_tier_resident: Spread
  }[]
}

export interface MemoryWindow {
  interval_secs: number
  window_secs: number
  samples: number
  system: MemBox
  /** only on machines with several NUMA nodes */
  nodes: MemBox[]
}

/** Where a model's host side is pinned and where it really is (aie_worker::numa::HostReport). */
export interface HostReport {
  node: number
  auto: boolean
  reason: string
  sockets: number
  threads: number
  affinity: { cpus: number; nodes: number[]; on_node: boolean; error: string | null }
  policy: { mode: string; node: number; verified: boolean; error: string | null }
  /** node -> bytes of the RAM tier (estimated from sampled pages) */
  ram_tier_by_node: Record<string, number>
  memory_by_node: Record<string, number>
  /** the model file's pages in the page cache, per node (reported, not placed) */
  file_cache_by_node?: Record<string, number>
  /** KV cache, compute buffers and other host allocations per node */
  host_buffers_by_node?: Record<string, number>
  /** host_buffers_by_node told apart (the KV cache and compute scratch as far as measured on that node) */
  kv_cache_by_node?: Record<string, number>
  compute_by_node?: Record<string, number>
  other_buffers_by_node?: Record<string, number>
  ram_tier_exact?: boolean
  problems: string[]
}

export interface DiskInfo {
  path: string
  total: number
  free: number
  /** NUMA node of the block device; null when unknown */
  numa_node?: number | null
  name?: string
}

export interface Machine {
  devices: Device[]
  ram: { total: number; available: number; used_by_models?: number; source?: Source }
  numa: { node: number; total: number; free: number; cpus: string }[]
  disk: DiskInfo
  disks: DiskInfo[]
  cuda_build: boolean
  /** null until the daemon has taken its first sample */
  memory: MemoryWindow | null
  models: MachineModel[]
}

export interface MachineModel {
  model: string
  /** which copy, when several are served side by side: one entry each */
  copy?: number
  /** absent from older daemons */
  usage?: Usage | null
  bytes_by_tier: Record<string, number>
  /** subsystem label -> tier key (gpu0, ram, disk) -> bytes */
  planned?: Record<string, Record<string, number>>
  /** what the loaded context allocated, per device and on the host */
  memory?: Measured[] | null
  n_ctx?: number
  misplaced: number
  store: string | null
  host?: HostReport | null
}

/** One row of llama.cpp's memory breakdown (aie_llama::fit::Measured). */
export interface Measured {
  name: string
  kind: 'device' | 'host' | 'buffer_type'
  total: number
  free: number
  /** weights */
  model: number
  /** KV cache and state */
  context: number
  /** compute scratch */
  compute: number
}

export interface Placement {
  model: string
  anatomy: {
    architecture: string
    supported: boolean
    /** a speech model: one piece, in RAM or on one GPU */
    speech?: boolean
    /** what a speech model does: "speech to text" or "text to speech" */
    task?: string | null
    layers: number
    moe: { experts: number; experts_used: number } | null
    /** KV cache shape; `layers` counts only layers with attention K/V */
    kv: { layers: number; kv_heads: number; key_len: number; value_len: number } | null
    /** hybrid models: fixed-size state of the layers without a KV cache, per sequence */
    recurrent: { layers: number; bytes_per_layer: number } | null
    bytes: number
    subsystems: Record<string, number>
    /** bytes of "other" in no layer: they stay in the model file; the rest follow their layer */
    other_outside_layers?: number
    /** what "other" holds, by tensor name with the layer number taken out, biggest first */
    other_parts?: OtherPart[]
  }
  intent: Intent | null
  /** a saved placement that isn't loaded: experts per tier for each layer (candle) */
  intended_expert_tiers?: ExpertTiers
  /** a saved placement that isn't loaded: subsystem -> tier key -> bytes it would use */
  intended?: Record<string, Record<string, number>>
  loaded: null | {
    description: string
    n_ctx: number
    /** the engine running it (absent from an older daemon) */
    backend?: Backend
    /** why that one, when the engine chose (the placement names none) */
    backend_reason?: string | null
    misplaced: number
    /** automatic placement: the plan is what the load check measured, so there's nothing to verify it against */
    plan_measured: boolean
    /** of those, weights the check never located, which keep llama.cpp's predicted tier */
    unmeasured: number
    load_ms: number
    /** subsystem label -> tier key (gpu0, ram, disk) -> bytes */
    planned: Record<string, Record<string, number>>
    /** llama.cpp's dry-run breakdown per device, before the load (null if not available) */
    measured: Measured[] | null
    /** weights verify found elsewhere than planned, by subsystem and planned tier */
    misplaced_detail?: { subsystem: string; planned: string; actual: string; tensors: number; bytes: number }[]
    /** how the expert cache is split over GPUs (empty when it isn't in use) */
    expert_cache: { gpu: number; bytes: number }[]
    /** candle: per layer, how many routed experts are on each tier */
    expert_tiers?: ExpertTiers | null
    routing_profile?: RoutingProfileState
    stats: Stats | null
    host: HostReport | null
    warnings: string[]
  }
}

/** Experts per tier for each MoE layer (aie placement API `expert_tiers`). */
export interface ExpertTiers {
  layers: { layer: number; experts: number; /** tier key (gpuN, ram, disk) -> experts */ by_tier: Record<string, number> }[]
  total: Record<string, number>
}

/** The candle engine's hot-expert cache (all 0 when no experts are on disk). */
export interface ExpertCache {
  budget: number
  resident: number
  hits: number
  misses: number
  evictions: number
  rejected?: number
  bytes_read: number
  read_ns: number
}

/** The routing profile: kept in a file by the daemon, counted live by the engine. */
export interface RoutingProfileState {
  enabled: boolean
  saved: { steps: number; halflife: number; n_layer: number; n_expert: number; modified: number | null } | null
  live_steps: number | null
}

export interface Stats {
  requests: number
  prompt_tokens: number
  completion_tokens: number
  prefill_tps: number
  decode_tps: number
  last_prefill_tps: number
  last_decode_tps: number
  disk_tier_bytes: number
  disk_tier_resident: number
  expert_cache?: ExpertCache
  ram_tier: RamTier | null
}

/** Is the RAM tier staying in RAM: OS-level backstop plus driver features. */
export interface RamTier {
  bytes: number
  resident: number
  swapped: number
  held: boolean
  held_by_os: boolean
  mechanisms: { layer: string; name: string; ok: boolean; detail: string }[]
  environment: string
  fixes: string[]
}

/** One model's pending placement: an intent, or null for automatic. */
export interface Edit {
  model: string
  intent: Intent | null
}

export interface DeviceCheck {
  /** CUDA0, ... or RAM */
  name: string
  total: number
  free: number
  reclaimed: number
  available: number
  need: number
  by_model: Record<string, number>
  /** the CUDA context within each model's by_model figure */
  runtime: Record<string, number>
  fits: boolean
}

export interface CheckResult {
  fits: boolean
  problems: string[]
  /** fits, but may run short later */
  warnings: string[]
  devices: DeviceCheck[]
  models: Record<string, { planned: Record<string, Record<string, number>>; need: Record<string, number> | null; error: string | null }>
}

export interface ApplyResult {
  applied: boolean
  check: CheckResult
  results: { model: string; ok: boolean; error?: string; misplaced?: number; warnings?: string[]; restored?: boolean }[]
}

/** One thing `/api/aie/verify` found about a file (aie_store::Finding). */
export interface Finding {
  problem: 'missing' | 'damaged' | 'extra'
  file: string
  detail: string
  repaired: boolean
  /** of a missing or damaged file; 0 for other findings */
  size: number
  /** bytes a repair has to download for it */
  download: number
  /** why it can't be downloaded, when it would have to be */
  unavailable?: string
  /** why a repair didn't work */
  error?: string
}

/** What checking one installed model in one store found. */
export interface VerifyReport {
  model: string
  store: string
  quick: boolean
  /** false when it couldn't be compared with its repo, so files may be missing that aren't listed */
  complete: boolean
  findings: Finding[]
  notes: string[]
}

/** One model of a preset. Without `intent`: its saved placement, else automatic (always so with `automatic`), at `n_ctx` if given. */
export interface PresetModel {
  model: string
  intent?: Intent | null
  n_ctx?: number | null
  automatic?: boolean
}

export interface Preset {
  name: string
  /** switch to it when a request needs one of its models */
  on_request: boolean
  models: PresetModel[]
}

/** What a switch did; `preset` is null for a deactivation. */
export interface SwitchResult {
  preset: string | null
  kept: string[]
  loaded: string[]
  unloaded: string[]
  failed: { model: string; error: string }[]
}

export interface Presets {
  active: string | null
  /** the preset being switched to */
  switching: string | null
  last: SwitchResult | null
  presets: Preset[]
}

export class ApiError extends Error {}

const KEY = 'aie-api-key'

/** The server's API key for this browser, if one was entered. */
function authHeaders(): Record<string, string> {
  const k = localStorage.getItem(KEY)
  return k ? { authorization: `Bearer ${k}` } : {}
}

/**
 * Fetch with the stored API key. On a 401 (the server has keys set and
 * this browser has none, or a stale one), ask for the key once and try
 * again; the key is kept only if the server accepts it.
 */
async function send(path: string, init: RequestInit): Promise<Response> {
  const go = (extra: Record<string, string>) =>
    fetch(path, { ...init, headers: { ...(init.headers as Record<string, string>), ...extra } })
  const r = await go(authHeaders())
  if (r.status !== 401) return r
  // the stored key (if any) was refused: forget it
  localStorage.removeItem(KEY)
  const k = window.prompt('This server needs an API key for this action. Enter it:')?.trim()
  if (!k) return r
  const again = await go({ authorization: `Bearer ${k}` })
  // keep the key only once the server has taken it
  if (again.status !== 401) localStorage.setItem(KEY, k)
  return again
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const r = await send(path, {
    method,
    headers: body === undefined ? {} : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const text = await r.text()
  let v
  try {
    v = text ? JSON.parse(text) : null
  } catch (e) {
    if (r.ok) throw e
    v = { error: text } // a refusal in plain text
  }
  if (!r.ok) {
    const msg = v?.error?.message ?? v?.error ?? `HTTP ${r.status}`
    throw new ApiError(String(msg))
  }
  return v as T
}

export const api = {
  tags: () => call<{ models: ModelTag[] }>('GET', '/api/tags').then((v) => v.models),
  ps: () => call<{ models: Running[] }>('GET', '/api/ps').then((v) => v.models),
  machine: () => call<Machine>('GET', '/api/aie/machine'),
  placement: (model: string) => call<Placement>('GET', `/api/aie/placement?model=${encodeURIComponent(model)}`),
  /** Check pending edits together without changing anything (a dry run per model). */
  check: (edits: Edit[]) => call<CheckResult>('POST', '/api/aie/placement/check', { edits }),
  /** Save, reload and verify every edited model, if the edits fit together. */
  apply: (edits: Edit[]) => call<ApplyResult>('POST', '/api/aie/placement/apply', { edits }),
  savePlacement: (model: string, intent: Intent | null, reload: boolean) =>
    call<{ saved: boolean; unloaded: boolean }>('PUT', '/api/aie/placement', { model, intent, reload }),
  /** Load a model (an empty chat loads it, as in ollama). */
  load: (model: string) => call<unknown>('POST', '/api/chat', { model, messages: [] }),
  unload: (model: string) => call<unknown>('POST', '/api/chat', { model, messages: [], keep_alive: 0 }),
  remove: (model: string) => call<unknown>('DELETE', '/api/delete', { model }),

  /** The presets, or null from a daemon that has none (404). */
  async presets(): Promise<Presets | null> {
    const r = await send('/api/aie/presets', { method: 'GET' })
    if (r.status === 404) return null
    if (!r.ok) {
      const v = await r.json().catch(() => null)
      throw new ApiError(String(v?.error?.message ?? v?.error ?? `HTTP ${r.status}`))
    }
    return r.json()
  },
  putPreset: (preset: Preset) => call<Preset>('PUT', '/api/aie/presets', preset),
  savePresetFromLoaded: (name: string, on_request: boolean) => call<Preset>('PUT', '/api/aie/presets', { name, on_request, from_loaded: true }),
  deletePreset: (name: string) => call<unknown>('DELETE', '/api/aie/presets', { name }),
  /** Switch to a preset (null deactivates); answers once the switch is over. */
  activatePreset: (name: string | null) => call<SwitchResult>('POST', '/api/aie/presets/activate', { name }),

  /** Pull with progress; resolves when done, rejects on error. */
  async pull(model: string, progress: Progress) {
    await stream('/api/pull', { model, stream: true }, progress)
  },

  /**
   * Check an installed model's files, and with `repair` download what is
   * missing or damaged. Resolves with one report per store that has it.
   */
  async verify(model: string, repair: boolean, progress: Progress): Promise<VerifyReport[]> {
    const last = await stream('/api/aie/verify', { model, repair }, progress)
    if (last?.status !== 'success' || !last.reports) throw new ApiError('the connection ended before the report')
    return last.reports
  },
}

type Progress = (status: string, done?: number, total?: number) => void

interface StreamLine {
  status: string
  completed?: number
  total?: number
  error?: string
  reports?: VerifyReport[]
}

/** POST to an endpoint that streams NDJSON progress; resolves with the last line. */
async function stream(path: string, body: unknown, progress: Progress): Promise<StreamLine | undefined> {
  const r = await send(path, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) })
  if (!r.ok || !r.body) {
    const v = await r.json().catch(() => null)
    throw new ApiError(String(v?.error?.message ?? v?.error ?? `HTTP ${r.status}`))
  }
  const reader = r.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  let last: StreamLine | undefined
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let i
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i)
      buf = buf.slice(i + 1)
      if (!line.trim()) continue
      const v: StreamLine = JSON.parse(line)
      if (v.error) throw new ApiError(v.error)
      last = v
      progress(v.status, v.completed, v.total)
    }
  }
  return last
}

/** Nodes that can host a model (those with CPUs); several means the socket choice matters. */
export function sockets(numa: Machine['numa']): Machine['numa'] {
  return numa.filter((n) => n.cpus.trim() !== '')
}

export function bytes(b: number): string {
  if (b >= 1 << 30) return `${(b / (1 << 30)).toFixed(1)} GiB`
  if (b >= 1 << 20) return `${(b / (1 << 20)).toFixed(0)} MiB`
  return `${(b / 1024).toFixed(0)} KiB`
}

export function tierKey(t: Tier): string {
  return typeof t === 'object' ? `gpu${t.Gpu}` : t.toLowerCase()
}

export function tierLabel(key: string): string {
  if (key.startsWith('gpu')) return `GPU ${key.slice(3)}`
  return key === 'ram' ? 'RAM' : key === 'disk' ? 'Disk' : key
}

export function tierFromKey(key: string): Tier {
  if (key.startsWith('gpu')) return { Gpu: Number(key.slice(3)) }
  return key === 'ram' ? 'Ram' : 'Disk'
}

/** One kind of tensor in a model's "other" group. */
export interface OtherPart {
  /** `blk.*.name.weight` for one in every layer */
  name: string
  tensors: number
  bytes: number
  /** inside layers, so it goes where the core layers go; else it stays in the model file */
  in_layers: boolean
}
