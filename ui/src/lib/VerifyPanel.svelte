<script lang="ts">
  // "Verify files" for one installed model: a report-only check with progress,
  // then what is wrong, and a button to download it only when that would help.
  import { api, bytes, type VerifyReport } from './api'
  import { findingDetail, progressLabel, verdict } from './verify'

  let { model, loaded, onrepaired }: { model: string; loaded: boolean; onrepaired: () => void } = $props()

  let running = $state<null | { status: string; before: 'download' | 'repair' | null; done?: number; total?: number }>(null)
  let reports = $state<VerifyReport[] | null>(null)
  let error = $state('')

  const result = $derived(reports ? verdict(reports) : null)
  const repaired = $derived(!!reports?.some((r) => r.findings.some((f) => f.repaired)))

  async function run(repair: boolean) {
    // what a repair's first pass, a check, leads to; read before the report is cleared
    let before: 'download' | 'repair' | null = repair ? (result?.download ? 'download' : 'repair') : null
    running = { status: 'waiting to start', before }
    reports = null
    error = ''
    try {
      reports = await api.verify(model, repair, (status, done, total) => {
        if (status.startsWith('downloading ')) before = null
        if (status !== 'success') running = { status, before, done, total }
      })
      if (repair) onrepaired()
    } catch (e) {
      error = String(e instanceof Error ? e.message : e)
    } finally {
      running = null
    }
  }

  function close() {
    reports = null
    error = ''
  }
</script>

<div class="verify" aria-live="polite">
  {#if running}
    {@const label = progressLabel(running.status, running.before)}
    <div>{label.phase}</div>
    {#if label.file}
      <div class="progress muted">
        <span class="name" title={label.path}>{label.file}</span>
        {#if running.total}<span class="amount">{((100 * (running.done ?? 0)) / running.total).toFixed(1)}% of {bytes(running.total)}</span>{/if}
      </div>
    {/if}
    {#if running.total}
      <div class="bar"><span style="width: {(100 * (running.done ?? 0)) / running.total}%"></span></div>
    {/if}
  {:else if error}
    <div class="error">Verify failed: {error}</div>
    <div class="buttons"><button onclick={() => run(false)}>Check again</button><button onclick={close}>Close</button></div>
  {:else if reports && result}
    {#each reports as r (r.store)}
      {#if reports.length > 1}<div class="muted path">{r.store}</div>{/if}
      {#each r.notes as n (n)}<div class="muted">{n}</div>{/each}
      {#if r.findings.length}
        <ul>
          {#each r.findings as f, i (i)}
            <li>
              <div class="finding">
                <span class="kind" class:bad={!f.repaired && f.problem !== 'extra'} class:ok={f.repaired}>{f.repaired ? 'repaired' : f.problem}</span>
                <code>{f.file}</code>
                {#if f.size}<span class="mono size">{bytes(f.size)}</span>{/if}
              </div>
              <div class="muted">{findingDetail(f)}</div>
              {#if f.error}<div class="error">Not repaired: {f.error}</div>{/if}
            </li>
          {/each}
        </ul>
      {/if}
    {/each}
    {#each result.unavailable as u (u.why)}
      <div class="error">Can't download {u.files.join(', ')}: {u.why}</div>
    {/each}
    <div class="summary" class:ok={result.ok}>{result.summary}</div>
    {#if repaired && loaded}<div class="muted">A loaded copy that is busy uses the repaired files after it is next loaded.</div>{/if}
    <div class="buttons">
      {#if result.repair}<button class="primary" onclick={() => run(true)}>{result.repair}</button>{/if}
      <button onclick={() => run(false)}>Check again</button>
      <button onclick={close}>Close</button>
    </div>
  {:else}
    <button class="start" onclick={() => run(false)} title="Check this model's files. Nothing is changed or downloaded.">Verify files</button>
  {/if}
</div>

<style>
  .verify {
    font-size: 12.5px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    padding: 0 4px;
  }
  .verify:has(ul),
  .verify:has(.buttons),
  .verify:has(.bar) {
    background: var(--panel-2);
    border-radius: 7px;
    padding: 6px 8px;
  }
  button {
    padding: 3px 9px;
    font-size: 12.5px;
  }
  .start {
    align-self: flex-start;
  }
  .buttons {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .progress {
    display: flex;
    gap: 8px;
  }
  .name {
    min-width: 0;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
  }
  .amount {
    margin-left: auto;
    white-space: nowrap;
  }
  .bar > span {
    background: var(--accent);
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .finding {
    display: flex;
    gap: 6px;
    align-items: baseline;
  }
  .kind {
    font-weight: 600;
    color: var(--muted);
  }
  .kind.bad {
    color: var(--bad);
  }
  .kind.ok {
    color: var(--ok);
  }
  code,
  .path {
    overflow-wrap: anywhere;
    min-width: 0;
  }
  .size {
    margin-left: auto;
    white-space: nowrap;
  }
  .summary {
    font-weight: 600;
  }
  .error {
    overflow-wrap: anywhere;
  }
</style>
