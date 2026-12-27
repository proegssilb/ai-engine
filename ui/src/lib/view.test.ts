// Run with: node --experimental-strip-types --test src/lib/view.test.ts
import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { Machine, MachineModel, Placement, Usage } from './api.ts'
import { amount, buildView, type PendingPlan, type View } from './view.ts'

const M = 1 << 20

const usage = (other = 500, source: 'measured' | 'estimated' = 'measured'): Usage => ({
  gpu: (4000 + 1000 + 200 + other) * M,
  ram: 900 * M,
  source,
  devices: [{ name: 'CUDA0', source, bytes: (4000 + 1000 + 200 + other) * M, weights: 4000 * M, context: 1000 * M, compute: 200 * M, other: other * M }],
  host: { source: 'measured', bytes: 900 * M, weights: 0, context: 0, compute: 100 * M, other: 800 * M },
})

// the rows are what was reserved: a bit more than is measured
const copy = (u?: Usage): MachineModel => ({
  model: 'm',
  usage: u,
  planned: { attention: { gpu0: 4000 * M } },
  bytes_by_tier: {},
  memory: [{ name: 'CUDA0', kind: 'device', total: 0, free: 0, model: 4000 * M, context: 1100 * M, compute: 200 * M }],
  misplaced: 0,
  store: null,
  host: null,
})

const machine = (models: MachineModel[]): Machine => ({
  devices: [{ name: 'CUDA0', description: 'GPU', total: 32768 * M, free: 2764 * M, used: 30004 * M, used_by_others: 700 * M, gpu: true }],
  ram: { total: 65536 * M, available: 32768 * M },
  numa: [{ node: 0, total: 65536 * M, free: 32768 * M, cpus: '0-7' }],
  disk: { path: '/s', total: 1e12, free: 5e11 },
  disks: [],
  cuda_build: true,
  memory: null,
  models,
})

const placement: Placement = {
  model: 'm',
  anatomy: { architecture: 'x', supported: true, layers: 1, moe: null, kv: null, recurrent: null, bytes: 4000 * M, subsystems: { attention: 4000 * M } },
  intent: null,
  loaded: null,
}

const build = (models: MachineModel[], pending?: Record<string, PendingPlan>) =>
  buildView({ machine: machine(models), tags: [{ name: 'm', size: 4000 * M, modified_at: '', details: {} }], placements: { m: placement }, pending })

const on = (v: View, box: string) => (v.chips[box] ?? []).filter((c) => c.kind !== 'runs')
const sum = (v: View, box: string) => on(v, box).reduce((s, c) => s + c.bytes, 0)
const of = (v: View, box: string, kind: string) => on(v, box).find((c) => c.kind === kind)?.bytes

test("a model's chips add up to what was measured", () => {
  const v = build([copy(usage())])
  assert.equal(sum(v, 'gpu0'), 5700 * M)
  assert.equal(of(v, 'gpu0', 'kv'), 1000 * M)
  assert.equal(of(v, 'gpu0', 'overhead'), 500 * M)
  assert.equal(sum(v, 'ram0'), 900 * M)
  assert.deepEqual(v.ram.m[0], { weights: 0, kv: 0, scratch: 100 * M, other: 800 * M })
  assert.equal(v.boxes.gpu0.deviceUsed, 30004 * M)
  assert.equal(v.boxes.gpu0.others, 700 * M)
})

test('copies of a model are summed', () => {
  const v = build([copy(usage()), copy(usage())])
  assert.equal(sum(v, 'gpu0'), 11400 * M)
  assert.equal(of(v, 'gpu0', 'weights'), 8000 * M)
  assert.equal(on(v, 'gpu0').length, 4)
  assert.equal(sum(v, 'ram0'), 1800 * M)
  assert.deepEqual(v.models[0].using, { gpu: 11400 * M, ram: 1800 * M, gpuEstimated: false, ramEstimated: false, copies: 2 })
})

test('estimates are marked', () => {
  const v = build([copy(usage(400, 'estimated'))])
  assert.equal(on(v, 'gpu0').find((c) => c.kind === 'overhead')?.estimated, true)
  assert.equal(v.models[0].using?.gpuEstimated, true)
  assert.equal(v.models[0].using?.ramEstimated, false)
})

test('an older daemon without usage is drawn from the rows, as before', () => {
  const m = machine([copy()])
  delete m.devices[0].used
  const v = buildView({ machine: m, tags: [{ name: 'm', size: 1, modified_at: '', details: {} }], placements: { m: placement } })
  assert.equal(sum(v, 'gpu0'), 5300 * M)
  assert.equal(of(v, 'gpu0', 'overhead'), undefined)
  assert.equal(v.models[0].using, undefined)
  assert.equal(v.boxes.gpu0.deviceUsed, (32768 - 2764) * M)
})

const still: PendingPlan = { planned: { attention: { gpu0: 4000 * M } }, changed: {} }
const totals = (v: View) => Object.fromEntries(Object.keys(v.boxes).map((k) => [k, sum(v, k)]))

test('a pending plan that moves nothing changes nothing', () => {
  for (const copies of [1, 2]) {
    const models = Array.from({ length: copies }, () => copy(usage()))
    assert.deepEqual(totals(build(models, { m: still })), totals(build(models)))
  }
})

test('copies on two GPUs each stay on their own', () => {
  const second = copy(usage())
  second.planned = { attention: { gpu1: 4000 * M } }
  second.memory![0].name = 'CUDA1'
  second.usage!.devices[0].name = 'CUDA1'
  const mach = machine([copy(usage()), second])
  mach.devices.push({ ...mach.devices[0], name: 'CUDA1' })
  const run = (pending?: Record<string, PendingPlan>) =>
    buildView({ machine: mach, tags: [{ name: 'm', size: 4000 * M, modified_at: '', details: {} }], placements: { m: placement }, pending })
  const now = run()
  assert.equal(sum(now, 'gpu0'), 5700 * M)
  assert.equal(sum(now, 'gpu1'), 5700 * M)
  assert.deepEqual(totals(run({ m: still })), totals(now))
  // a moved plan lands on each copy's GPUs as the intent numbers them
  const moved = run({ m: { ...still, changed: { attention: ['gpu0'] }, copyGpus: [[0], [1]] } })
  assert.equal(of(moved, 'gpu0', 'weights'), 4000 * M)
  assert.equal(of(moved, 'gpu1', 'weights'), 4000 * M)
})

test("copies on two sockets put their host memory on their own", () => {
  const on = (node: number) => {
    const c = copy(usage())
    c.host = { node, ram_tier_by_node: {}, kv_cache_by_node: {}, compute_by_node: { [node]: 100 * M }, problems: [] } as unknown as MachineModel['host']
    return c
  }
  const mach = machine([on(0), on(1)])
  mach.numa.push({ node: 1, total: 65536 * M, free: 32768 * M, cpus: '8-15' })
  const run = (pending?: Record<string, PendingPlan>) =>
    buildView({ machine: mach, tags: [{ name: 'm', size: 4000 * M, modified_at: '', details: {} }], placements: { m: placement }, pending })
  const now = run()
  for (const box of ['ram0', 'ram1']) {
    assert.equal(sum(now, box), 900 * M)
    assert.equal(of(now, box, 'overhead'), 800 * M)
  }
  assert.equal(now.chips.cpu1.length, 1)
  assert.deepEqual(totals(run({ m: still })), totals(now))
})

test('the runtime figure leaves a GPU the model moves off', () => {
  const v = build([copy(usage())], { m: { planned: { attention: { ram: 4000 * M } }, extra: {}, changed: { attention: ['gpu0', 'ram'] } } })
  assert.equal(sum(v, 'gpu0'), 0)
  assert.equal(of(v, 'ram0', 'overhead'), 800 * M)
})

test('a part the engine can only guess at is named in the rest', () => {
  const u = usage(700)
  Object.assign(u.devices[0], { bytes: 5700 * M, compute: 0, in_other: ['compute'] })
  const chip = on(build([copy(u)]), 'gpu0').find((c) => c.kind === 'overhead')
  assert.equal(chip?.label, 'Scratch + runtime')
  assert.match(chip?.title ?? '', /compute scratch/)
  assert.equal(chip?.bytes, 700 * M)
})

test('an amount always has its unit', () => {
  const g = 2 ** 30
  assert.equal(amount({ bytes: 1.8 * g }), '1.8 GiB')
  assert.equal(amount({ bytes: 20 * g, whole: 50 * g, piece: true }), '20 of 50 GiB')
  assert.equal(amount({ bytes: 2 ** 20, whole: 2 * g, piece: true }), '1 MiB of 2 GiB')
})
