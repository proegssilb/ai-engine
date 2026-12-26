// What a verify report means for the person looking at it: what to show and
// whether there is anything to download.

import { bytes, type Finding, type VerifyReport } from './api.ts'

export interface Verdict {
  /** nothing missing or damaged is left, and everything could be compared */
  ok: boolean
  /** bytes a repair would download, over all stores */
  download: number
  /** the repair button's label; null when a repair would do nothing */
  repair: string | null
  /** one line under the report: the result, or why nothing can be downloaded */
  summary: string
  /** files a repair can't download, grouped by why */
  unavailable: { why: string; files: string[] }[]
}

/** Still wrong: missing or damaged (or a bad link) and not repaired. Extra files are only reported. */
const wrong = (f: Finding) => !f.repaired && f.problem !== 'extra'

export function verdict(reports: VerifyReport[]): Verdict {
  const all = reports.flatMap((r) => r.findings)
  const left = all.filter(wrong)
  const complete = reports.length > 0 && reports.every((r) => r.complete)
  const ok = complete && !left.length
  const fixable = left.filter((f) => !f.unavailable)
  const download = fixable.reduce((s, f) => s + f.download, 0)

  const unavailable: Verdict['unavailable'] = []
  for (const f of left) {
    if (!f.unavailable) continue
    const u = unavailable.find((u) => u.why === f.unavailable)
    if (u) u.files.push(f.file)
    else unavailable.push({ why: f.unavailable, files: [f.file] })
  }

  let repair: string | null = null
  if (download > 0) {
    const kinds = ['missing', 'damaged'].filter((k) => fixable.some((f) => f.download > 0 && f.problem === k))
    repair = `Re-download ${kinds.join(' and ')} files (${bytes(download)})`
  } else if (fixable.length) repair = 'Repair files (nothing to download)'

  let summary: string
  if (ok) {
    summary = all.some((f) => f.repaired) ? 'Repaired. All files are OK.' : 'All files are OK.'
    if (reports.some((r) => r.quick)) summary += ' Sizes only were checked.'
    if (all.some((f) => f.problem === 'extra')) summary += ' Extra files are left as they are.'
  } else if (download > 0) summary = `Total to download: ${bytes(download)}`
  else if (fixable.length) summary = 'The files needed are already on disk.'
  else if (left.length) summary = 'Nothing can be downloaded.'
  else summary = 'The files could not all be checked, so there is nothing to download.'

  return { ok, download, repair, summary, unavailable }
}

/**
 * The two lines of a running verify: what is happening, and to which file
 * (its name without folders). The daemon's status is "checking PATH" or
 * "downloading PATH"; anything else is shown as it is. A repair checks
 * everything before it downloads, so `before` says what that check leads to,
 * until the first download.
 */
export function progressLabel(status: string, before: 'download' | 'repair' | null): { phase: string; file: string; path: string } {
  const m = /^(checking|downloading) (.+)$/.exec(status)
  if (!m) return { phase: `${status}…`, file: '', path: '' }
  const [, doing, path] = m
  const phase = doing === 'downloading' ? 'Downloading…' : before === 'download' ? 'Checking files before downloading…' : before === 'repair' ? 'Checking files before repairing…' : 'Checking files…'
  return { phase, file: path.slice(path.lastIndexOf('/') + 1), path }
}

/** The line under a finding. Once repaired, the reason it was wrong no longer holds. */
export function findingDetail(f: Finding): string {
  if (!f.repaired) return f.detail
  // nothing to download: a link or the manifest was put right from what is on disk
  if (!f.download) return 'fixed, nothing to download'
  return f.problem === 'damaged' ? 're-downloaded' : 'downloaded'
}
