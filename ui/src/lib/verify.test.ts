// Run with: node --experimental-strip-types --test src/lib/verify.test.ts
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { api, type Finding, type VerifyReport } from './api.ts'
import { verdict } from './verify.ts'

const MiB = 1 << 20

const finding = (f: Partial<Finding>): Finding => ({ problem: 'missing', file: 'mmproj-F16.gguf', detail: '', repaired: false, size: 858 * MiB, download: 858 * MiB, ...f })
const report = (findings: Finding[], r: Partial<VerifyReport> = {}): VerifyReport => ({ model: 'm', store: '/s', quick: false, complete: true, findings, notes: [], ...r })

test('a missing file is offered for download with its size', () => {
  const v = verdict([report([finding({})])])
  assert.equal(v.ok, false)
  assert.equal(v.repair, 'Re-download missing files (858 MiB)')
  assert.equal(v.summary, 'Total to download: 858 MiB')
})

test('the total is over missing and damaged files in every store', () => {
  const v = verdict([report([finding({})]), report([finding({ problem: 'damaged', download: 2 * MiB })], { store: '/t' })])
  assert.equal(v.repair, 'Re-download missing and damaged files (860 MiB)')
})

test('nothing is offered for a model that is fine, or has only extra files', () => {
  assert.equal(verdict([report([])]).repair, null)
  const v = verdict([report([finding({ problem: 'extra', size: 0, download: 0 })])])
  assert.equal(v.ok, true)
  assert.equal(v.repair, null)
  assert.match(v.summary, /Extra files are left/)
})

test('a file that cannot be downloaded says why', () => {
  const v = verdict([report([finding({ download: 0, unavailable: 'commit x is no longer on the Hub' })], { complete: false })])
  assert.equal(v.repair, null)
  assert.equal(v.summary, 'Nothing can be downloaded.')
  assert.deepEqual(v.unavailable, [{ why: 'commit x is no longer on the Hub', files: ['mmproj-F16.gguf'] }])
})

test('an incomplete check is not called OK', () => {
  const v = verdict([report([], { complete: false })])
  assert.equal(v.ok, false)
  assert.equal(v.repair, null)
})

test('a broken link is repairable without a download', () => {
  assert.equal(verdict([report([finding({ size: 0, download: 0 })])]).repair, 'Repair files (nothing to download)')
})

test('after a repair the report is OK', () => {
  const v = verdict([report([finding({ repaired: true })])])
  assert.equal(v.repair, null)
  assert.equal(v.summary, 'Repaired. All files are OK.')
})

/** Stand in for the daemon and the browser; returns the requests made. */
function fake(answer: (auth: string | undefined) => Response, key?: string) {
  const seen: { auth?: string; body: unknown }[] = []
  const stored = new Map<string, string>()
  Object.assign(globalThis, {
    localStorage: { getItem: (k: string) => stored.get(k) ?? null, setItem: (k: string, v: string) => stored.set(k, v), removeItem: (k: string) => stored.delete(k) },
    window: { prompt: () => key ?? null },
    fetch: async (_: string, init: RequestInit) => {
      const auth = (init.headers as Record<string, string>).authorization
      seen.push({ auth, body: JSON.parse(init.body as string) })
      return answer(auth)
    },
  })
  return seen
}
const ndjson = (...lines: unknown[]) => new Response(lines.map((l) => JSON.stringify(l) + '\n').join(''))

test('verify reports progress and returns the reports, asking for a key on 401', async () => {
  const reports = [report([])]
  const seen = fake(
    (auth) => (auth === 'Bearer k' ? ndjson({ status: 'checking a.gguf', completed: 1, total: 2 }, { status: 'success', reports }) : new Response('{}', { status: 401 })),
    'k',
  )
  const statuses: string[] = []
  assert.deepEqual(await api.verify('m', false, (s) => statuses.push(s)), reports)
  assert.deepEqual(statuses, ['checking a.gguf', 'success'])
  assert.deepEqual(seen.map((s) => s.auth), [undefined, 'Bearer k'])
  assert.deepEqual(seen[1].body, { model: 'm', repair: false })
})

test('verify fails on an error line, and on a stream that stops early', async () => {
  fake(() => ndjson({ error: "m isn't installed" }))
  await assert.rejects(api.verify('m', false, () => {}), /isn't installed/)
  fake(() => ndjson({ status: 'checking a.gguf' }))
  await assert.rejects(api.verify('m', false, () => {}), /before the report/)
})
