// Turns what the daemon reports (machine, per-model placement) into what the
// placement view draws: one panel per socket holding that socket's CPU, RAM,
// GPUs and disks, and one chip per (model, subsystem) piece placed on a box.
// Pure functions, so the real UI and the demo page share them.

import { sockets, type ExpertCache, type ExpertTiers, type RoutingProfileState, type Machine, type Measured, type Usage, type UsageParts, type MachineModel, type ModelTag, type OtherPart, type Placement } from './api.ts'
import type { Role } from './pending'

export const GiB = 1 << 30
export const MiB = 1 << 20

/** Model colours, as in the mockup: A blue, B orange, C purple, D lime. */
export const PALETTE = ['#5b9cff', '#f2a43a', '#b88cff', '#c8dd4a', '#ff6b6b', '#4fd1c5', '#57c785', '#ff8fb3']
export const letter = (i: number) => String.fromCharCode(65 + (i % 26))

export type BoxKind = 'cpu' | 'ram' | 'gpu' | 'disk'

export interface HwBox {
  key: string
  kind: BoxKind
  title: string
  /** small text on the right of the title */
  detail?: string
  total: number
  /** the socket it hangs off; null = unknown (multi-socket machines only) */
  node: number | null
  cpus?: number
  cpulist?: string
  path?: string
  /** what the device reports in use, all processes */
  deviceUsed?: number
  /** of that, what none of the loaded models holds (other programs, the driver) */
  others?: number
  /** the device's figure (RAM: a model's figure) is an estimate */
  estimated?: boolean
}

export interface Panel {
  key: string
  title: string
  tag: string
  /** null = the "Not attached to a socket" area */
  node: number | null
  boxes: HwBox[]
}

/** What a chip is: weights of a subsystem, KV cache, compute scratch, the rest of the process's memory, or "this model's threads run here". */
export type ChipKind = 'weights' | 'kv' | 'scratch' | 'overhead' | 'runs'

export const ESTIMATE = "Estimate: the driver didn't say"
const OVERHEAD = 'CUDA context, allocator and other memory the process holds beyond weights, KV cache and scratch.'

export interface Chip {
  id: string
  model: string
  /** the subsystem id this piece belongs to (for the white selection outline) */
  sub: string
  label: string
  bytes: number
  /** the whole subsystem, when this is one piece of a split */
  whole?: number
  piece: boolean
  box: string
  kind: ChipKind
  /** extra tooltip text */
  title?: string
  /** verify found weights of this piece somewhere other than planned (says where) */
  problem?: string
  /** the RAM tier's state, on the RAM-tier chips */
  badge?: { label: string; ok: boolean }
  /** a pending edit, not applied yet */
  pending?: boolean
  /** the figure is an estimate, not measured */
  estimated?: boolean
  /** which part of an intent this piece is, when it can be moved */
  edit?: Role
}

export interface SubDest {
  box: string
  bytes: number
}

export interface SubView {
  id: string
  label: string
  /** short label for chips */
  short: string
  desc: string
  bytes: number
  role: 'core' | 'bulk' | 'other' | 'kv'
  dests: SubDest[]
  split: boolean
  /** anatomy subsystems merged into this one */
  members: string[]
  order?: number
  /** the part of an intent that places it, if the user can place it */
  edit?: Role
  /** "other": the tensors it holds, so the row can say what they are */
  contents?: OtherPart[]
}

export interface ModelView {
  name: string
  letter: string
  color: string
  title: string
  desc: string
  /** bytes of the model file */
  size: number
  /** what the loaded model holds now, all copies; absent when not loaded or the daemon doesn't say */
  using?: { gpu: number; ram: number; gpuEstimated: boolean; ramEstimated: boolean; copies: number }
  loaded: boolean
  /** has pending edits */
  pending: boolean
  /** the disk box its model file is on: where its disk tier can be */
  storeBox: string | null
  moe: boolean
  subs: SubView[]
  /** verified placement: every weight where planned, N misplaced, measured (automatic placement, nothing planned to check against), or not loaded */
  status: { kind: 'verified' | 'misplaced' | 'measured' | 'not loaded'; text: string }
  /** requests and speed, when loaded */
  statsLine: string | null
  /** shown on the card only when the RAM tier is not held by the OS */
  fixes: string[]
  /** load warnings and host socket problems, only when there are any */
  warnings: string[]
  /** candle models with routed experts: the experts of each layer by tier (as loaded, or as saved when not loaded) */
  experts: ExpertTiers | null
  /** candle: the hot-expert cache, live (only when it has a budget or has read anything) */
  expertCache: (ExpertCache & { hitRate: number | null }) | null
  routingProfile: RoutingProfileState | null
}

/** Hits over lookups, or null before the first lookup. */
export const hitRate = (c: Pick<ExpertCache, 'hits' | 'misses'>): number | null => (c.hits + c.misses > 0 ? c.hits / (c.hits + c.misses) : null)

export interface View {
  panels: Panel[]
  models: ModelView[]
  chips: Record<string, Chip[]>
  boxes: Record<string, HwBox>
  summary: string
  /** "GPU 1", "RAM 0", "Disk 2" for a box key */
  name(box: string): string
  /** exact RAM-box numbers: model -> node -> bytes */
  ram: Record<string, Record<number, RamPieces>>
}

export interface RamPieces {
  weights: number
  kv: number
  scratch: number
  other: number
}

/** How the subsystems the backend knows are grouped and described. */
export interface CatalogEntry {
  id: string
  label: string
  short?: string
  desc: string
  role: SubView['role']
  /** position in the model's list (default: by role, then size) */
  order?: number
  /** the part of an intent that places it, if the user can place it */
  edit?: Role
}
/** The catalog entry for an anatomy subsystem label ('kv' asks for the KV cache entry) of a model. */
export type Catalog = (label: string, model: string) => CatalogEntry

export const KV: CatalogEntry = {
  id: 'kv',
  label: 'KV cache',
  desc: 'Working memory for the conversation. Grows with context length.',
  role: 'kv',
}

const CORE: CatalogEntry = {
  id: 'core',
  label: 'Core layers',
  desc: 'The always-on path: attention (or its recurrent stand-in), norms, router, shared experts and the wiring between blocks. Every token passes through it, so it wants the fastest memory.',
  role: 'core',
  edit: 'layers',
}

/** The backend's subsystems (aie_anatomy) grouped like the mockup's. */
export const anatomyCatalog: Catalog = (label) => {
  switch (label) {
    case 'kv':
      return KV
    case 'attention':
    case 'layer wiring':
    case 'norms':
    case 'router':
    case 'shared experts':
      return CORE
    case 'routed experts':
      return {
        id: 'bulk',
        label: 'Expert bank',
        short: 'Experts',
        desc: 'Thousands of specialists; only a handful fire per token. Keep the busy ones on a GPU and the rest somewhere cheaper.',
        role: 'bulk',
        edit: 'bulk',
      }
    case 'dense ffn':
      return {
        id: 'bulk',
        label: 'Feed-forward',
        desc: 'The dense feed-forward blocks, the biggest part of every layer. Split them by share between GPUs, RAM and disk.',
        role: 'bulk',
        edit: 'bulk',
      }
    case 'embeddings':
      return { id: 'embeddings', label: 'Embeddings', desc: 'Turns tokens into vectors: a lookup, never computed.', role: 'other', edit: 'embeddings' }
    case 'output head':
      return { id: 'head', label: 'Output head', desc: 'Final norm and the projection to the vocabulary.', role: 'other', edit: 'output' }
    case 'other':
      return {
        id: 'other',
        label: 'Other',
        desc: "Tensors that fit none of the groups above. The ones inside a layer go wherever the core layers go (move the core layers to move them); any outside a layer stay in the model file.",
        role: 'other',
      }
    default:
      return { id: label, label: label.charAt(0).toUpperCase() + label.slice(1), desc: '', role: 'other' }
  }
}

export function parseCpulist(s: string): number {
  let n = 0
  for (const part of s.trim().split(',').filter(Boolean)) {
    const [a, b] = part.split('-').map((x) => Number(x))
    n += b === undefined ? 1 : Math.max(0, b - a + 1)
  }
  return n
}

export function gib(b: number, digits = 1): string {
  return (b / GiB).toFixed(digits)
}

/** Adaptive units everywhere: GiB with one decimal from 1 GiB, whole MiB below, KiB below 1 MiB. */
export function size(b: number): string {
  if (b >= GiB) return `${gib(b)} GiB`
  if (b >= MiB) return `${Math.round(b / MiB)} MiB`
  return `${Math.round(b / 1024)} KiB`
}

/** [`size`] without the unit when it is GiB (the box or card says GiB already, as in the mockup). */
export function short(b: number): string {
  return b >= GiB ? gib(b) : size(b)
}

/** Binary sizes up to TiB, for disk boxes (one unit family: GiB, TiB). */
export function bigsize(b: number): string {
  return b >= 2 ** 40 ? `${(b / 2 ** 40).toFixed(1)} TiB` : size(b)
}

/** "used / total" in one unit family, the unit written once when it is the same. */
export function pair(used: number, total: number): string {
  const trim = (x: string) => x.replace(/\.0 /, ' ')
  const t = trim(bigsize(total))
  const unit = t.split(' ')[1]
  if (used === 0) return `0 / ${t}`
  const u = bigsize(used)
  return u.split(' ')[1] === unit ? `${u.split(' ')[0]} / ${t}` : `${u} / ${t}`
}

/** Decimal capacity, as drives and the mockup's header give it ("4 TB"). */
export function capacity(b: number): string {
  if (b >= 1e12) return `${+(b / 1e12).toFixed(1)} TB`
  if (b >= 1e9) return `${+(b / 1e9).toFixed(0)} GB`
  return `${+(b / 1e6).toFixed(0)} MB`
}

/** Memory boxes by the binary size the machine reports ("64 GiB"). */
export function binCapacity(b: number): string {
  return b >= GiB ? `${+(b / GiB).toFixed(b >= 10 * GiB ? 0 : 1)} GiB` : `${(b / MiB).toFixed(0)} MiB`
}

/** The amount on a chip: "5.0" (GiB), "154 MiB", or "20 of 50" for a piece of a split. */
export function amount(c: Pick<Chip, 'bytes' | 'whole' | 'piece'>): string {
  const trim = (v: string) => (v.endsWith('.0') ? v.slice(0, -2) : v)
  if (c.piece && c.whole) {
    if (c.whole >= GiB) return `${c.bytes >= GiB ? trim(gib(c.bytes)) : size(c.bytes)} of ${trim(gib(c.whole))}${c.bytes >= GiB ? '' : ' GiB'}`
    // both in MiB: say the unit once
    if (c.bytes >= MiB && c.whole >= MiB) return `${Math.round(c.bytes / MiB)} of ${size(c.whole)}`
    return `${size(c.bytes)} of ${size(c.whole)}`
  }
  return short(c.bytes)
}

/** Box height: one step per doubling of capacity. */
export const BASE_GIB = 16
export const STEP_PX = 40
export function boxHeight(total: number): number {
  return 130 + STEP_PX * Math.max(0, Math.log2(Math.max(total, 1) / (BASE_GIB * GiB)))
}

/** A model's pending placement, as a check (or a local estimate) says it would be. */
export interface PendingPlan {
  /** subsystem label -> tier key -> bytes */
  planned: Record<string, Record<string, number>>
  /** KV cache and scratch per tier key (gpuN, ram) */
  extra: Record<string, number>
  hostNode?: number | null
  /** subsystem label -> tier keys whose bytes differ from what is placed now: those chips are the pending ones */
  changed: Record<string, string[]>
}

export interface ViewInput {
  machine: Machine
  tags: ModelTag[]
  placements: Record<string, Placement | undefined>
  catalog?: Catalog
  /** models with pending edits: what they would look like */
  pending?: Record<string, PendingPlan | undefined>
}

function addMaps(into: Record<string, number>, from: Record<string, number> | undefined) {
  for (const [k, v] of Object.entries(from ?? {})) into[k] = (into[k] ?? 0) + v
}

function addParts<T extends UsageParts>(a: T, b: T): T {
  const source = a.source === 'estimated' || b.source === 'estimated' ? 'estimated' : 'measured'
  return { ...a, source, bytes: a.bytes + b.bytes, weights: a.weights + b.weights, context: a.context + b.context, compute: a.compute + b.compute, other: a.other + b.other }
}

/** Several copies' usage as one; undefined unless every copy says. */
function sumUsage(copies: MachineModel[]): Usage | undefined {
  const all = copies.flatMap((c) => (c.usage ? [c.usage] : []))
  if (!all.length || all.length < copies.length) return undefined
  return all.reduce((a, b) => {
    const devices = a.devices.map((d) => ({ ...d }))
    for (const d of b.devices) {
      const i = devices.findIndex((x) => x.name === d.name)
      if (i < 0) devices.push(d)
      else devices[i] = addParts(devices[i], d)
    }
    const source = a.source === 'estimated' || b.source === 'estimated' ? 'estimated' : 'measured'
    return { gpu: a.gpu + b.gpu, ram: a.ram + b.ram, source, devices, host: addParts(a.host, b.host) }
  })
}

/** The daemon reports one entry per loaded copy: add them up, since what is shown is what the model holds in all. */
function mergeCopies(copies: MachineModel[]): MachineModel | undefined {
  if (copies.length < 2) return copies[0]
  const planned: Record<string, Record<string, number>> = {}
  for (const c of copies) for (const [label, tiers] of Object.entries(c.planned ?? {})) addMaps((planned[label] ??= {}), tiers)
  const hosts = copies.flatMap((c) => (c.host ? [c.host] : []))
  const sumHost = (key: 'ram_tier_by_node' | 'kv_cache_by_node' | 'compute_by_node') => {
    const out: Record<string, number> = {}
    for (const h of hosts) addMaps(out, h[key])
    return out
  }
  const host = hosts.length
    ? {
        ...hosts[0],
        ram_tier_by_node: sumHost('ram_tier_by_node'),
        kv_cache_by_node: sumHost('kv_cache_by_node'),
        compute_by_node: sumHost('compute_by_node'),
        ram_tier_exact: hosts.every((h) => h.ram_tier_exact !== false),
        problems: hosts.flatMap((h) => h.problems),
      }
    : null
  const rows: Measured[] = copies.flatMap((c) => c.memory ?? [])
  const hostRows = rows.filter((r) => r.kind === 'host')
  const memory = [...rows.filter((r) => r.kind !== 'host'), ...(hostRows.length ? [{ ...hostRows[0], compute: hostRows.reduce((s, r) => s + r.compute, 0) }] : [])]
  return { ...copies[0], planned, memory, host, usage: sumUsage(copies) }
}

/**
 * Makes one model's chips of one kind add up to `target`, sharing it out in
 * proportion; adds a chip when there is none. Weights well above what the
 * chips hold (buffers of weights no subsystem accounts for) get their own.
 */
function fitChips(chips: Chip[], model: string, box: string, kind: 'weights' | 'kv' | 'scratch' | 'overhead', target: number, hostSide: (box: string) => boolean) {
  const of = chips.filter((c) => c.kind === kind && (c.box === box || (hostSide(box) && hostSide(c.box))))
  const have = of.reduce((s, c) => s + c.bytes, 0)
  const extra = (label: string, bytes: number) => {
    if (bytes >= MiB) chips.push({ id: `${model}/${label}/${box}`, model, sub: kind === 'kv' || kind === 'scratch' ? kind : '', label, bytes, piece: false, box, kind })
  }
  const label = { weights: 'Weight buffers', kv: 'KV cache', scratch: 'Compute scratch', overhead: 'Runtime' }[kind]
  if (have <= 0) return extra(label, target)
  if (kind === 'weights' && target - have >= Math.max(64 * MiB, 0.1 * have)) return extra(label, target - have)
  let left = target
  of.forEach((c, i) => {
    c.bytes = i === of.length - 1 ? left : Math.round((target * c.bytes) / have)
    left -= c.bytes
  })
}

/** Chips of a pending plan, with what didn't move taken from what is measured now. */
function keepMeasured(planned: Chip[], now: Chip[], pend: PendingPlan, members: Map<string, string[]>, ramBox: string): Chip[] {
  const tierOf = (box: string) => (box.startsWith('gpu') ? box : box.startsWith('ram') ? 'ram' : 'disk')
  const moved = (sub: string, box: string) => (members.get(sub) ?? []).some((l) => pend.changed[l]?.includes(tierOf(box)))
  const here = (c: Chip): Chip => (c.box.startsWith('ram') && pend.hostNode != null ? { ...c, box: ramBox, id: `${c.id}>${ramBox}` } : c)
  const unmoved = now.filter((c) => c.kind === 'weights' && members.has(c.sub) && !moved(c.sub, c.box) && planned.some((p) => p.sub === c.sub && tierOf(p.box) === tierOf(c.box)))
  const out = [...planned.filter((p) => !(p.kind === 'weights' && unmoved.some((c) => c.sub === p.sub && tierOf(c.box) === tierOf(p.box)))), ...unmoved.map(here)]
  // the plan has no runtime figure (nor buffers beyond the subsystems): keep
  // the current ones, unless everything else moves off that GPU
  const extras = now.filter((c) => c.kind === 'overhead' || (c.kind === 'weights' && !members.has(c.sub)))
  const piece = (c: Chip) => !extras.includes(c) && c.kind !== 'runs'
  const left = (box: string) => box.startsWith('gpu') && now.some((c) => c.box === box && piece(c)) && !out.some((c) => c.box === box && piece(c))
  return [...out, ...extras.filter((c) => !left(c.box)).map(here)]
}

/** Temperature words for the pieces of a split expert bank: busy on the GPU, rest in RAM, cold on disk. */
function pieceWord(role: SubView['role'], moe: boolean, tier: string, n: number, bytes: number, whole: number): string {
  if (role === 'bulk' && moe) return tier.startsWith('gpu') ? 'hot' : tier === 'ram' ? 'warm' : 'cold'
  return n === 2 && Math.abs(bytes / Math.max(whole, 1) - 0.5) < 0.1 ? 'half' : 'part'
}

export function buildView(input: ViewInput): View {
  const { machine, tags, placements } = input
  // what is measured now: what didn't move in a pending plan stays at that
  const current = Object.values(input.pending ?? {}).some(Boolean) ? buildView({ ...input, pending: undefined }) : null
  const catalog = input.catalog ?? anatomyCatalog

  // ---- hardware -------------------------------------------------------
  let socks = sockets(machine.numa)
  if (!socks.length) {
    const n0 = machine.numa[0]
    socks = [n0 ?? { node: 0, total: machine.ram.total, free: machine.ram.available, cpus: '' }]
  }
  const multi = socks.length > 1
  const nodeOf = (n: number | null | undefined): number | null => {
    if (n !== null && n !== undefined && n >= 0 && socks.some((s) => s.node === n)) return n
    return multi ? null : socks[0].node
  }

  const boxes: Record<string, HwBox> = {}
  const panels: Panel[] = socks.map((s) => ({
    key: `socket${s.node}`,
    title: `Socket ${s.node}`,
    tag: `NUMA node ${s.node}`,
    node: s.node,
    boxes: [],
  }))
  const unattached: Panel = { key: 'unattached', title: 'Not attached to a socket', tag: 'NUMA node unknown', node: null, boxes: [] }
  const panelFor = (node: number | null) => (node === null ? unattached : panels.find((p) => p.node === node)!)
  const add = (b: HwBox) => {
    boxes[b.key] = b
    panelFor(b.node).boxes.push(b)
  }

  for (const s of socks) {
    const ncpu = parseCpulist(s.cpus)
    add({ key: `cpu${s.node}`, kind: 'cpu', title: `CPU ${s.node}`, detail: ncpu ? `${ncpu} CPUs` : '', total: 0, node: s.node, cpus: ncpu, cpulist: s.cpus })
    add({ key: `ram${s.node}`, kind: 'ram', title: multi ? `RAM ${s.node}` : 'RAM', total: multi ? s.total : machine.ram.total || s.total, node: s.node })
  }
  let g = 0
  machine.devices.forEach((d) => {
    if (!d.gpu) return
    add({ key: `gpu${g}`, kind: 'gpu', title: `GPU ${g}`, detail: d.description, total: d.total, node: nodeOf(d.numa_node), deviceUsed: d.used ?? d.total - d.free, others: d.used_by_others, estimated: d.source === 'estimated' })
    g++
  })
  const disks = machine.disks?.length ? machine.disks : machine.disk ? [machine.disk] : []
  disks.forEach((d, i) =>
    add({ key: `disk${i}`, kind: 'disk', title: d.name ?? (disks.length > 1 ? `Disk ${i}` : 'Disk'), detail: '', path: d.path, total: d.total, node: nodeOf(d.numa_node), deviceUsed: d.total - d.free }),
  )
  // cpu, ram, then gpus, then disks, in that order within a panel
  const order: Record<BoxKind, number> = { cpu: 0, ram: 1, gpu: 2, disk: 3 }
  for (const p of [...panels, unattached]) p.boxes.sort((a, b) => order[a.kind] - order[b.kind])
  const allPanels = unattached.boxes.length ? [...panels, unattached] : panels

  const gpuTotal = Object.values(boxes).filter((b) => b.kind === 'gpu')
  const diskGroups = new Map<number, number>()
  disks.forEach((d) => diskGroups.set(d.total, (diskGroups.get(d.total) ?? 0) + 1))
  const noun = disks.length && disks.every((d) => d.name?.startsWith('NVMe')) ? 'NVMe' : disks.length === 1 ? 'disk' : 'disks'
  const diskText = disks.length
    ? [...diskGroups].map(([t, n]) => `${n} × ${capacity(t)}`).join(' + ') + ` ${noun}`
    : ''
  const ramTotal = Object.values(boxes)
    .filter((b) => b.kind === 'ram')
    .reduce((s, b) => s + b.total, 0)
  const summary = [
    `${socks.length} socket${socks.length === 1 ? '' : 's'}`,
    gpuTotal.length ? `${gpuTotal.length} GPU${gpuTotal.length === 1 ? '' : 's'} (${binCapacity(gpuTotal.reduce((s, b) => s + b.total, 0))})` : 'no GPUs',
    `${binCapacity(ramTotal)} RAM`,
    diskText,
  ]
    .filter(Boolean)
    .join(' · ')

  const name = (box: string) => {
    const b = boxes[box]
    return b ? b.title : box
  }

  // ---- models and their pieces ---------------------------------------
  const chips: Record<string, Chip[]> = {}
  const ramExact: View['ram'] = {}
  const put = (c: Chip) => (chips[c.box] ??= []).push(c)
  const models: ModelView[] = []

  tags.forEach((tag, mi) => {
    const p = placements[tag.name]
    const copies = machine.models.filter((m) => m.model === tag.name)
    const mm = mergeCopies(copies)
    const pend = input.pending?.[tag.name]
    // a plan is for one copy
    const n = Math.max(1, copies.length)
    const planned = pend
      ? Object.fromEntries(Object.entries(pend.planned).map(([l, t]) => [l, Object.fromEntries(Object.entries(t).map(([k, b]) => [k, b * n]))]))
      : (mm?.planned ?? p?.loaded?.planned ?? p?.intended)
    const usage = mm?.usage ?? undefined
    const moe = !!p?.anatomy.moe
    const host = mm?.host ?? p?.loaded?.host ?? null
    const hostNode = pend?.hostNode !== undefined && pend.hostNode !== null && socks.some((s) => s.node === pend.hostNode) ? pend.hostNode : host && socks.some((s) => s.node === host.node) ? host.node : socks[0].node

    // which box a tier key means for this model
    const diskIndex = Math.max(0, disks.findIndex((d) => d.path === (mm?.store ?? disks[0]?.path)))
    const boxOf = (t: string): string => (t === 'ram' ? `ram${hostNode}` : t === 'disk' ? `disk${diskIndex}` : t)

    // subsystems, merged as the catalog says
    const merged = new Map<string, SubView>()
    const sizes = p?.anatomy.subsystems ?? {}
    const labels = new Set([...Object.keys(sizes), ...Object.keys(planned ?? {})])
    for (const label of labels) {
      const e = catalog(label, tag.name)
      let sv = merged.get(e.id)
      if (!sv) {
        sv = { id: e.id, label: e.label, short: e.short ?? e.label, desc: e.desc, bytes: 0, role: e.role, dests: [], split: false, members: [], order: e.order, edit: e.edit }
        merged.set(e.id, sv)
      }
      sv.bytes += sizes[label] ?? Object.values(planned?.[label] ?? {}).reduce((a, b) => a + b, 0) / n
      sv.members.push(label)
      if (label === 'other' && p?.anatomy.other_parts?.length) sv.contents = p.anatomy.other_parts
      for (const [t, b] of Object.entries(planned?.[label] ?? {})) {
        if (b <= 0) continue
        const box = boxOf(t)
        const d = sv.dests.find((x) => x.box === box)
        if (d) d.bytes += b
        else sv.dests.push({ box, bytes: b })
      }
    }

    // The RAM tier's weights as the worker measured them: per node, they
    // replace the planned bytes of the RAM-tier subsystems (same total,
    // shared out in proportion), so chips, bar and table are one number.
    const measuredTier = Object.entries(pend ? {} : (host?.ram_tier_by_node ?? {}))
      .map(([n, b]) => [Number(n), b] as const)
      .filter(([, b]) => b > 0)
    const tierSubs = [...merged.values()].filter((s) => s.dests.some((d) => d.box === `ram${hostNode}`))
    const plannedRam = tierSubs.reduce((s, sv) => s + (sv.dests.find((d) => d.box === `ram${hostNode}`)?.bytes ?? 0), 0)
    const measuredTotal = measuredTier.reduce((s, [, b]) => s + b, 0)
    if (measuredTotal > 0 && plannedRam > 0) {
      for (const sv of tierSubs) {
        const d = sv.dests.find((x) => x.box === `ram${hostNode}`)!
        const share = d.bytes / plannedRam
        sv.dests = sv.dests.filter((x) => x !== d)
        let left = Math.round(measuredTotal * share)
        measuredTier.forEach(([n, b], i) => {
          const v = i === measuredTier.length - 1 ? left : Math.round(b * share)
          left -= v
          if (v > 0) sv.dests.push({ box: `ram${n}`, bytes: v })
        })
      }
    }

    const addDest = (list: SubDest[], box: string, bytes: number) => {
      const d = list.find((x) => x.box === box)
      if (d) d.bytes += bytes
      else list.push({ box, bytes })
    }
    // KV cache and compute scratch, from the live breakdown (devices) and the host report (RAM)
    const kvDests: SubDest[] = []
    const scratch: SubDest[] = []
    if (pend) {
      // a pending plan: what the dry run says the KV cache and scratch add up to, per device
      for (const [t, b] of Object.entries(pend.extra)) if (b > 0) kvDests.push({ box: t === 'ram' ? `ram${hostNode}` : t, bytes: b })
    } else {
      for (const r of mm?.memory ?? p?.loaded?.measured ?? []) {
        if (r.kind === 'device') {
          const m = /(\d+)$/.exec(r.name)
          const box = m ? `gpu${m[1]}` : ''
          if (!boxes[box]) continue
          if (r.context > 0) addDest(kvDests, box, r.context)
          if (r.compute > 0) addDest(scratch, box, r.compute)
        }
      }
      // a stray page or two on another socket isn't a piece worth drawing
      for (const [n, b] of Object.entries(host?.kv_cache_by_node ?? {})) if (b >= MiB) kvDests.push({ box: `ram${n}`, bytes: b })
      for (const [n, b] of Object.entries(host?.compute_by_node ?? {})) if (b >= MiB) scratch.push({ box: `ram${n}`, bytes: b })
    }
    if (kvDests.length) {
      const k = catalog('kv', tag.name)
      merged.set('kv', { id: k.id, label: k.label, short: pend ? 'KV + scratch' : (k.short ?? k.label), desc: k.desc, role: 'kv', order: k.order, bytes: kvDests.reduce((s, d) => s + d.bytes, 0), dests: kvDests, split: false, members: [] })
    }

    const subs = [...merged.values()].sort((a, b) => {
      const o = { core: 0, bulk: 1, other: 2, kv: 3 }
      if (a.order !== undefined || b.order !== undefined) return (a.order ?? 99) - (b.order ?? 99)
      return o[a.role] - o[b.role] || b.bytes - a.bytes
    })
    for (const sv of subs) sv.split = sv.dests.length > 1

    // chips: one per (subsystem, box) piece, for models that are loaded
    const loaded = !!mm || !!p?.loaded || !!pend
    const ld = p?.loaded ?? null
    const st = ld?.stats ?? null
    const rt = st?.ram_tier && st.ram_tier.bytes > 0 ? st.ram_tier : null
    const candle = p?.intent?.backend === 'candle'
    const ec = st?.expert_cache ?? null
    // weights verify found elsewhere than planned, by (subsystem id, box)
    const bad = new Map<string, string[]>()
    for (const m of ld?.misplaced_detail ?? []) {
      const k = `${catalog(m.subsystem, tag.name).id}/${boxOf(m.planned)}`
      bad.set(k, [...(bad.get(k) ?? []), `${m.tensors} weight${m.tensors === 1 ? '' : 's'} (${size(m.bytes)}) planned here ${m.tensors === 1 ? 'is' : 'are'} in ${m.actual}`])
    }
    // this model's chips, put on the boxes once they add up to what is measured
    let own: Chip[] = []
    const keep = (c: Chip) => own.push(c)
    const hostRow = (mm?.memory ?? ld?.measured ?? []).find((r) => r.kind === 'host')
    if (loaded) {
      for (const sv of subs) {
        sv.dests.forEach((d) => {
          const word = sv.split ? pieceWord(sv.role, moe, d.box.startsWith('gpu') ? d.box : d.box.startsWith('ram') ? 'ram' : 'disk', sv.dests.length, d.bytes, sv.bytes) : ''
          const label = sv.split ? (sv.role === 'bulk' && moe ? `${sv.short} · ${word}` : `${sv.short}, ${word}`) : sv.short
          keep({
            id: `${tag.name}/${sv.id}/${d.box}`,
            model: tag.name,
            sub: sv.id,
            label,
            bytes: d.bytes,
            whole: sv.split ? sv.bytes : undefined,
            piece: sv.split,
            box: d.box,
            kind: sv.role === 'kv' ? 'kv' : 'weights',
            pending: !!pend && (sv.role === 'kv' ? Object.values(pend.changed).some((t) => t.includes(d.box.startsWith('gpu') ? d.box : 'ram')) : sv.members.some((l) => pend.changed[l]?.includes(d.box.startsWith('gpu') ? d.box : d.box.startsWith('ram') ? 'ram' : 'disk'))),
            edit: sv.role === 'kv' ? undefined : sv.edit,
            title: [
              sv.members.length > 1 ? `${sv.label}: ${sv.members.join(', ')}` : '',
              sv.role === 'kv' ? 'The KV cache follows the layers: move the layers to move it.' : '',
              pend ? 'Pending: not applied yet' : '',
              // the RAM tier: held or not, how, and how its size was found
              ...(rt && d.box.startsWith('ram') && sv.role !== 'kv'
                ? [
                    `RAM tier: ${rt.held ? (rt.held_by_os ? 'held' : 'held only by the GPU driver, no OS backstop') : 'not held, may be swapped out'}`,
                    ...rt.mechanisms.map((x) => `${x.ok ? '✓' : '·'} ${x.name}${x.layer !== 'os' ? ` (${x.layer})` : ''}`),
                    ...(host?.ram_tier_exact === false ? ['Size estimated from a sample of its pages.'] : []),
                  ]
                : []),
              // the disk tier: in the model file, the kernel's page cache
              ...(d.box.startsWith('disk') && sv.role !== 'kv' && st && st.disk_tier_bytes > 0
                ? [`In the model file; ${size(st.disk_tier_resident)} of the model's ${size(st.disk_tier_bytes)} disk tier is in RAM now, in the kernel's page cache: it may be dropped and read again.`]
                : []),
            ]
              .filter(Boolean)
              .join('\n') || undefined,
            problem: bad.get(`${sv.id}/${d.box}`)?.join('; '),
            badge:
              !pend && rt && d.box.startsWith('ram') && sv.role !== 'kv'
                ? { label: rt.held_by_os ? 'held' : rt.held ? 'driver only' : 'not held', ok: rt.held_by_os }
                : undefined,
          })
        })
      }
      for (const d of scratch) {
        keep({ id: `${tag.name}/scratch/${d.box}`, model: tag.name, sub: 'scratch', label: 'Compute scratch', bytes: d.bytes, piece: false, box: d.box, kind: 'scratch', pending: false, title: d.box.startsWith('ram') && hostRow && hostRow.compute > d.bytes ? `llama.cpp reserves ${size(hostRow.compute)} on the host; ${size(d.bytes)} of it is in RAM so far. Pages are counted once first used, so this grows after the first requests.` : 'Temporary working memory for computing a batch' })
      }
      // "runs" chips: the model's threads run on its socket
      const runNode = pend?.hostNode != null && socks.some((s) => s.node === pend.hostNode) ? pend.hostNode : host && socks.some((s) => s.node === host.node) ? host.node : null
      if (runNode !== null) {
        const here = subs.filter((s) => s.role !== 'kv' && s.dests.some((d) => d.box === `ram${runNode}`))
        const parts = subs.filter((s) => s.role !== 'kv')
        const short = tag.name.replace(/^.*\//, '').split(/[-:]/)[0]
        const label = here.length
          ? here.length === parts.length && here.length > 1
            ? `${short}, ${here.length === 2 ? 'both' : 'all'} parts`
            : here.map((s) => (s.split ? chipLabel(s, moe, `ram${runNode}`) : s.short)).join(' + ')
          : 'Host side'
        keep({ id: `${tag.name}/runs`, model: tag.name, sub: here.length === 1 ? here[0].id : '', label, bytes: 0, piece: false, box: `cpu${runNode}`, kind: 'runs', pending: false })
      }
    }

    const hostSide = (box: string) => box.startsWith('ram')
    if (usage && !pend) {
      for (const d of usage.devices) {
        const index = /(\d+)$/.exec(d.name)
        const box = index ? `gpu${index[1]}` : ''
        if (!boxes[box]) continue
        fitChips(own, tag.name, box, 'weights', d.weights, hostSide)
        fitChips(own, tag.name, box, 'kv', d.context, hostSide)
        fitChips(own, tag.name, box, 'scratch', d.compute, hostSide)
        fitChips(own, tag.name, box, 'overhead', d.other, hostSide)
        for (const c of own) if (c.box === box && c.kind === 'overhead') Object.assign(c, { estimated: d.source === 'estimated', title: [OVERHEAD, d.source === 'estimated' ? ESTIMATE : ''].filter(Boolean).join('\n') })
      }
      // the host figures are not told apart by node: fit all RAM boxes together
      const h = usage.host
      const ramBox = `ram${hostNode}`
      fitChips(own, tag.name, ramBox, 'weights', h.weights, hostSide)
      fitChips(own, tag.name, ramBox, 'kv', h.context, hostSide)
      fitChips(own, tag.name, ramBox, 'scratch', h.compute, hostSide)
      fitChips(own, tag.name, ramBox, 'overhead', h.other, hostSide)
      for (const c of own)
        if (hostSide(c.box) && c.kind === 'overhead')
          Object.assign(c, { estimated: h.source === 'estimated', title: ['Allocator, runtime and other memory the process holds beyond weights, KV cache and scratch.', h.source === 'estimated' ? "Estimate: the system didn't say" : ''].filter(Boolean).join('\n') })
      // empty pieces of the working memory aren't worth a chip; empty weights stay, to be moved
      own = own.filter((c) => c.bytes > 0 || c.kind === 'weights' || c.kind === 'runs')
      // the card's KV cache row says the same as the chips
      const kv = subs.find((s) => s.role === 'kv')
      if (kv) {
        kv.dests = own.filter((c) => c.kind === 'kv').map((c) => ({ box: c.box, bytes: c.bytes }))
        kv.bytes = kv.dests.reduce((s, d) => s + d.bytes, 0)
        kv.split = kv.dests.length > 1
      }
    }
    if (pend && current) {
      const members = new Map(subs.filter((s) => s.role !== 'kv').map((s) => [s.id, s.members]))
      const now = Object.values(current.chips).flat().filter((c) => c.model === tag.name)
      if (now.length && usage) own = keepMeasured(own, now, pend, members, `ram${hostNode}`)
    }
    // "X of Y": Y is what the pieces add up to (all copies, as measured)
    if (usage || copies.length > 1) for (const c of own) if (c.piece) c.whole = own.filter((x) => x.sub === c.sub && x.kind === c.kind).reduce((s, x) => s + x.bytes, 0)
    own.forEach(put)

    // exact RAM-box numbers per node, for the bar
    if (usage || pend) {
      const key = { weights: 'weights', kv: 'kv', scratch: 'scratch', overhead: 'other' } as const
      for (const c of own) {
        if (!hostSide(c.box) || c.kind === 'runs' || c.bytes <= 0) continue
        const at = ((ramExact[tag.name] ??= {})[Number(c.box.slice(3))] ??= { weights: 0, kv: 0, scratch: 0, other: 0 })
        at[key[c.kind]] += c.bytes
      }
    } else if (loaded && host) {
      const nodes = new Set([...Object.keys(host.ram_tier_by_node ?? {}), ...Object.keys(host.kv_cache_by_node ?? {}), ...Object.keys(host.compute_by_node ?? {})])
      for (const n of nodes) {
        ;(ramExact[tag.name] ??= {})[Number(n)] = {
          weights: host.ram_tier_by_node?.[n] ?? 0,
          kv: (host.kv_cache_by_node?.[n] ?? 0) >= MiB ? host.kv_cache_by_node![n] : 0,
          scratch: (host.compute_by_node?.[n] ?? 0) >= MiB ? host.compute_by_node![n] : 0,
          other: 0,
        }
      }
    }
    if (usage?.host.source === 'estimated') for (const c of own) if (hostSide(c.box) && boxes[c.box]) boxes[c.box].estimated = true

    const desc = tag.details.summary ?? [
      tag.details.family,
      moe ? 'sparse experts' : p ? 'dense' : '',
      tag.details.quantization_level,
    ]
      .filter(Boolean)
      .join(' · ')
    models.push({
      name: tag.name,
      letter: letter(mi),
      color: PALETTE[mi % PALETTE.length],
      title: tag.name.replace(/^hf\.co\//, ''),
      desc,
      size: p?.anatomy.bytes ?? tag.size,
      using: usage && {
        gpu: usage.gpu,
        ram: usage.ram,
        gpuEstimated: usage.devices.some((d) => d.source === 'estimated'),
        ramEstimated: usage.host.source === 'estimated',
        copies: copies.length,
      },
      loaded,
      pending: !!pend,
      storeBox: disks.length ? `disk${diskIndex}` : null,
      moe,
      subs,
      status: !ld
        ? { kind: 'not loaded', text: 'not loaded' }
        : ld.plan_measured
          ? { kind: 'measured', text: ld.unmeasured ? `measured, ${ld.unmeasured} predicted` : 'measured' }
          : ld.misplaced === 0
            ? { kind: 'verified', text: 'verified' }
            : { kind: 'misplaced', text: `${ld.misplaced} misplaced` },
      statsLine: st ? `${st.requests} request${st.requests === 1 ? '' : 's'}${st.requests > 0 ? ` · prompt ${st.prefill_tps.toFixed(0)} tok/s · generation ${st.decode_tps.toFixed(1)} tok/s` : ''}` : null,
      fixes: rt && !rt.held_by_os ? rt.fixes : [],
      warnings: [...new Set([...(host?.problems ?? []), ...(ld?.warnings ?? [])])],
      experts: moe && candle ? ((ld ? ld.expert_tiers : p?.intended_expert_tiers) ?? null) : null,
      expertCache: candle && ec && (ec.budget > 0 || ec.bytes_read > 0) ? { ...ec, hitRate: hitRate(ec) } : null,
      routingProfile: candle ? (ld?.routing_profile ?? null) : null,
    })
  })

  return { panels: allPanels, models, chips, boxes, summary, name, ram: ramExact }
}

function chipLabel(s: SubView, moe: boolean, box: string): string {
  const d = s.dests.find((x) => x.box === box)
  const word = pieceWord(s.role, moe, 'ram', s.dests.length, d?.bytes ?? 0, s.bytes)
  return s.role === 'bulk' && moe ? `${s.short} · ${word}` : `${s.short}, ${word}`
}
