<script lang="ts">
  // One model as in the mockup: letter badge, name, a line about it, its total,
  // and its subsystems each with where it goes. A split subsystem (the expert
  // bank) opens into a bar with a segment per tier: this is where placement is
  // edited, by size or share per tier (D6).
  import ExpertStrip from './ExpertStrip.svelte'
  import SplitBar from './SplitBar.svelte'
  import VerifyPanel from './VerifyPanel.svelte'
  import { dnd } from './dnd.svelte'
  import type { Role, Target } from './pending'
  import { tierOfBox, type ModelEdit } from './edit.svelte'
  import { short, size, type ModelView, type SubView, type View } from './view'

  let {
    mv,
    view,
    gpus,
    selected,
    edit,
    running,
    openEdit = false,
    installed = false,
    onrepaired,
    sockets,
    busy,
    onselect,
    onunload,
    ondiscard,
    onputall,
    onmove,
  }: {
    mv: ModelView
    view: View
    gpus: number
    selected: { model: string; sub: string | null } | null
    edit: ModelEdit
    running: boolean
    openEdit?: boolean
    /** in a store, so its files can be verified */
    installed?: boolean
    onrepaired: () => void
    /** NUMA nodes that can host a model; the socket choice only shows with several */
    sockets: number[]
    busy: string
    onselect: (model: string, sub: string | null) => void
    onunload: () => void
    ondiscard: () => void
    /** the "Put all on" menu: the whole model on one tier */
    onputall: (model: string, target: Target) => void
    /** a single piece (embeddings, output head) to a box */
    onmove: (model: string, role: Role, fromBox: string | null, toBox: string) => void
  } = $props()

  const isSel = $derived(selected?.model === mv.name)
  const engineName = { candle: 'candle', llama: 'llama.cpp' }

  // "GPU 2 + 3", "RAM 0", "NVMe 0 + RAM 0"
  function where(s: SubView): string {
    if (!s.dests.length) return mv.loaded ? '' : 'not loaded'
    const names = s.dests.map((d) => view.name(d.box))
    const gpu = names.filter((n) => n.startsWith('GPU '))
    const rest = names.filter((n) => !n.startsWith('GPU '))
    const parts = [...(gpu.length ? [`GPU ${gpu.map((n) => n.slice(4)).join(' + ')}`] : []), ...rest]
    return parts.join(' + ')
  }

  const gpuKeys = $derived(Array.from({ length: gpus }, (_, i) => `gpu${i}`))
  const ramBoxes = $derived(Object.keys(view.boxes).filter((k) => view.boxes[k].kind === 'ram'))
  /** free memory per GPU: how "All GPUs" shares the layers out */
  const gpuFree = $derived(gpuKeys.map((k) => Math.max(1, (view.boxes[k]?.total ?? 1) - (view.boxes[k]?.deviceUsed ?? 0))))
  const placeOptions = $derived([...gpuKeys, ...ramBoxes, ...(mv.storeBox ? [mv.storeBox] : [])])
  const tiersFor = (s: SubView) => (s.role === 'core' ? [...gpuKeys, 'ram'] : [...gpuKeys, 'ram', 'disk'])
  // the display name of a tier key on this machine: RAM on the socket the model's host side is on
  const ramBox = $derived(Object.keys(view.boxes).find((k) => view.boxes[k].kind === 'ram' && (view.chips[k] ?? []).some((c) => c.model === mv.name)) ?? Object.keys(view.boxes).find((k) => view.boxes[k].kind === 'ram') ?? 'ram0')
  const diskBox = $derived(Object.keys(view.boxes).find((k) => view.boxes[k].kind === 'disk') ?? 'disk0')
  const tierName = (t: string) => (t === 'ram' ? view.name(ramBox) : t === 'disk' ? view.name(diskBox) : view.name(t))
  const word = (s: SubView) => (t: string) => (s.role === 'bulk' && mv.moe ? (t.startsWith('gpu') ? 'hot' : t === 'ram' ? 'warm' : 'cold') : '')
  // a speech model can't be split: it moves whole, by "Put all on" or by dragging
  const editable = (s: SubView) => !mv.speech && (s.role === 'core' || s.role === 'bulk')

  function touched() {
    edit.mode = 'custom'
    edit.dirty = true
  }
</script>

<div class="card" class:sel={isSel} style="--c: {mv.color}">
  <button class="head" onclick={() => onselect(mv.name, null)}>
    <span
      class="badge"
      role="img"
      aria-label="Drag onto a box to put the whole model there"
      title="Drag onto a GPU or a RAM box to put the whole model there"
      draggable="true"
      ondragstart={(e) => {
        e.dataTransfer?.setData('text/plain', mv.title)
        dnd.active = { subject: 'model', model: mv.name, sub: '', fromBox: null }
      }}
      ondragend={() => (dnd.active = null)}>{mv.letter}</span>
    <span class="who">
      <span class="name">{mv.title}</span>
      <span class="sub-line">{mv.desc}{#if running}<span class="ok" title="loaded"> ●</span>{/if}</span>
    </span>
    <span class="total mono" title="Size of the model file">{size(mv.size)}</span>
  </button>
  <div class="status">
    <span class="mark {mv.status.kind}" title={mv.status.kind === 'verified' ? 'Every weight verified where planned' : mv.status.kind === 'misplaced' ? 'Some weights are not where planned; the chips say which' : mv.status.kind === 'measured' ? 'Automatic placement: shown where the load check found each weight (any it could not locate are where the engine predicted)' : 'Not loaded'}>{mv.status.kind === 'verified' ? '✓ ' : mv.status.kind === 'misplaced' ? '! ' : ''}{mv.status.text}</span>
    {#if mv.statsLine}<span class="muted mono">{mv.statsLine}</span>{/if}
  </div>
  <div class="status muted">Engine: {mv.engine ? engineName[mv.engine] : 'automatic, chosen at load'}{mv.engineReason ? ` · ${mv.engineReason}` : ''}</div>
  {#if mv.using}
    {@const u = mv.using}
    <div class="using" title={['Memory the loaded model holds right now, not the size of its file.', u.copies > 1 ? `All ${u.copies} copies together.` : '', u.gpuEstimated || u.ramEstimated ? "~ marks an estimate: the driver or system didn't say." : ''].filter(Boolean).join('\n')}>
      Using {#if u.gpu > 0}<b>{u.gpuEstimated ? '~' : ''}{size(u.gpu)}</b> GPU{' · '}{/if}<b>{u.ramEstimated ? '~' : ''}{size(u.ram)}</b> RAM
    </div>
  {/if}
  {#if installed}<VerifyPanel model={mv.name} loaded={mv.loaded} {onrepaired} />{/if}
  {#each mv.warnings as w (w)}<div class="warn bad">{w}</div>{/each}
  {#if mv.fixes.length}
    <div class="warn amber">
      The RAM tier is not held by the OS and may be swapped out. To fix:
      <ul>{#each mv.fixes as f (f)}<li>{#each f.split('`') as part, i (i)}{#if i % 2}<code>{part}</code>{:else}{part}{/if}{/each}</li>{/each}</ul>
    </div>
  {/if}
  {#if isSel}
    <details class="controls" open={openEdit || edit.dirty}>
      <summary>Placement: {edit.mode === 'auto' ? 'automatic' : mv.speech ? 'chosen' : 'custom split'}{mv.speech ? '' : ` · context ${edit.nCtx}`}</summary>
      <div class="modes">
        <label><input type="radio" bind:group={edit.mode} value="auto" onchange={() => (edit.dirty = true)} /> Automatic</label>
        <label><input type="radio" bind:group={edit.mode} value="custom" onchange={() => (edit.dirty = true)} /> {mv.speech ? 'RAM or one GPU' : 'Custom split'}</label>
      </div>
      <div class="row">
        {#if !mv.speech}<label>Context <input type="number" min="512" step="512" bind:value={edit.nCtx} oninput={touched} /> tokens</label>{/if}
        {#if !mv.speech && edit.mode === 'custom'}
          <label>Engine
            <select bind:value={edit.backend} onchange={touched}>
              <option value={undefined}>Automatic</option>
              <option value="candle">candle</option>
              <option value="llama">llama.cpp</option>
            </select>
          </label>
        {/if}
        {#if mv.moe && (edit.backend ?? mv.engine ?? 'candle') === 'candle'}
          <label title="Host RAM the engine keeps recently used disk experts in. Cold experts are read from the model file when the router picks them.">Hot-expert cache <input type="number" min="0" step="0.5" bind:value={edit.ramCacheGiB} oninput={touched} /> GiB in RAM</label>
        {:else if mv.moe}
          <label>Expert cache <input type="number" min="0" step="0.5" bind:value={edit.cacheGiB} oninput={touched} /> GiB</label>
        {/if}
      </div>
      {#if sockets.length > 1}
        <label class="row">Host socket
          <select bind:value={edit.hostNode} onchange={touched}>
            <option value={null}>Automatic: next to its GPU</option>
            {#each sockets as n (n)}<option value={n}>Socket {n}</option>{/each}
          </select>
        </label>
      {/if}
      <label class="row">Put all on
        <select
          aria-label="Put the whole model on"
          onchange={(e) => {
            const v = e.currentTarget.value
            e.currentTarget.value = ''
            if (v === 'gpus') onputall(mv.name, { kind: 'gpus', weights: gpuFree })
            else if (v.startsWith('gpu')) onputall(mv.name, { kind: 'gpu', index: Number(v.slice(3)) })
            else if (v.startsWith('ram')) onputall(mv.name, { kind: 'ram', node: Number(v.slice(3)) })
          }}
        >
          <option value="">choose…</option>
          {#each gpuKeys as k (k)}<option value={k}>{view.name(k)}</option>{/each}
          {#if gpus > 1 && !mv.speech}<option value="gpus">All GPUs</option>{/if}
          {#each ramBoxes as k (k)}<option value={k}>{view.name(k)}</option>{/each}
        </select>
      </label>
      <div class="row">
        {#if mv.loaded}<button onclick={onunload} disabled={!!busy}>Unload</button>{/if}
        {#if edit.dirty}<button onclick={ondiscard} disabled={!!busy}>Discard edits</button>{/if}
      </div>
    </details>
  {/if}
  {#each mv.subs as s (s.id)}
    {@const sel = selected?.model === mv.name && selected.sub === s.id}
    <div class="sub" class:sel>
      <button class="row" onclick={() => onselect(mv.name, s.id)}>
        <span class="nm">{s.label}</span>
        <span class="amt mono">{#if sel && s.split}{size(s.bytes) + " · split in " + s.dests.length}{:else}{short(s.bytes)}{#if where(s)}{" → " + where(s)}{/if}{/if}</span>
      </button>
      {#if isSel && s.desc}<p class="desc">{s.desc}</p>{/if}
      {#if isSel && s.contents?.length}
        <details class="contents">
          <summary>What's in it ({s.contents.length})</summary>
          <ul>
            {#each s.contents as c (c.name)}
              <li><code>{c.name}</code> <span class="mono">{size(c.bytes)}</span>{#if c.tensors > 1}<span class="muted"> · {c.tensors} tensors</span>{/if}{#if !c.in_layers}<span class="muted"> · stays in the model file</span>{/if}</li>
            {/each}
          </ul>
        </details>
      {/if}
      {#if isSel && (s.edit === 'embeddings' || s.edit === 'output') && s.dests.length}
        {@const role = s.edit}
        <label class="where">Goes to
          <select
            value={s.dests[0].box}
            onchange={(e) => onmove(mv.name, role, s.dests[0].box, e.currentTarget.value)}
            aria-label="{s.label} destination"
          >
            {#each placeOptions as k (k)}<option value={k}>{view.name(k)}</option>{/each}
          </select>
        </label>
      {/if}
      {#if s.role === 'bulk' && mv.experts && (isSel || sel)}
        <ExpertStrip {mv} experts={mv.experts} cache={mv.expertCache} profile={mv.routingProfile} />
      {/if}
      {#if sel && editable(s)}
        {#if s.role === 'core'}
          <SplitBar tiers={tiersFor(s)} total={s.bytes} bind:pct={edit.layerPct} color={mv.color} name={tierName} word={word(s)} onedit={touched} {openEdit} />
        {:else}
          <SplitBar tiers={tiersFor(s)} total={s.bytes} bind:pct={edit.bulkPct} color={mv.color} name={tierName} word={word(s)} onedit={touched} {openEdit} />
        {/if}
        <p class="hint">Drag a divider to rebalance.</p>
      {/if}
    </div>
  {/each}
  {#if !mv.subs.length}<div class="muted small">No anatomy yet.</div>{/if}
</div>

<style>
  .warn code {
    font-family: var(--mono, ui-monospace, monospace);
    font-size: 0.92em;
    overflow-wrap: anywhere;
  }
  .card {
    border: 1.5px solid color-mix(in srgb, var(--c) 70%, transparent);
    border-radius: 12px;
    padding: 8px;
    background: color-mix(in srgb, var(--c) 6%, var(--panel));
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .card.sel {
    border-color: var(--c);
    box-shadow: 0 0 0 1px var(--c);
  }
  .head {
    display: flex;
    gap: 10px;
    align-items: center;
    text-align: left;
    background: none;
    border: none;
    padding: 2px 2px 4px;
    width: 100%;
  }
  .badge {
    width: 26px;
    height: 26px;
    border-radius: 7px;
    background: var(--c);
    color: #10131a;
    font-weight: 700;
    display: grid;
    place-items: center;
    flex: none;
  }
  .who {
    display: flex;
    flex-direction: column;
    min-width: 0;
    flex: 1;
  }
  .name {
    font-weight: 600;
    font-size: 15px;
    overflow-wrap: anywhere;
  }
  .sub-line {
    color: var(--muted);
    font-size: 12.5px;
  }
  .total {
    color: var(--muted);
    align-self: flex-start;
  }
  .using {
    padding: 0 4px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .using b {
    color: var(--text);
    font-weight: 600;
  }
  .sub {
    background: var(--panel-2);
    border-radius: 7px;
    padding: 4px 8px;
    border: 1.5px solid transparent;
  }
  .sub.sel {
    border-color: #fff;
    background: color-mix(in srgb, var(--c) 14%, var(--panel-2));
  }
  .row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    background: none;
    border: none;
    padding: 0;
    width: 100%;
    text-align: left;
    font-size: 13.5px;
  }
  .row:hover:not(:disabled) {
    border: none;
  }
  .nm {
    font-weight: 500;
    min-width: 0;
  }
  .amt {
    color: var(--muted);
    text-align: right;
    white-space: nowrap;
    flex: none;
  }
  .contents {
    font-size: 12.5px;
    color: var(--muted);
    margin: 2px 0 0;
  }
  .contents ul {
    margin: 2px 0 0;
    padding-left: 16px;
  }
  .contents code {
    font-family: var(--mono, ui-monospace, monospace);
    overflow-wrap: anywhere;
  }
  .desc {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 12.5px;
    line-height: 1.25;
  }
  .where {
    display: flex;
    gap: 6px;
    align-items: center;
    margin-top: 4px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .where select {
    padding: 2px 4px;
    font-size: 12.5px;
  }
  .badge {
    cursor: grab;
  }
  .hint {
    margin: 8px 0 0;
    color: var(--muted);
    font-size: 12.5px;
  }
  .small {
    font-size: 12px;
  }
  .status {
    display: flex;
    flex-wrap: wrap;
    gap: 2px 10px;
    padding: 0 4px;
    font-size: 12px;
  }
  .mark.verified {
    color: var(--ok);
  }
  .mark.measured {
    color: var(--muted);
  }
  .mark.misplaced {
    color: var(--bad);
    font-weight: 600;
  }
  .mark.not {
    color: var(--muted);
  }
  .mark {
    white-space: nowrap;
  }
  .warn {
    font-size: 12.5px;
    border: 1px solid;
    border-radius: 7px;
    padding: 5px 8px;
    line-height: 1.3;
  }
  .warn.bad {
    color: var(--bad);
    border-color: var(--bad);
  }
  .warn.amber {
    color: #f2c14a;
    border-color: #f2c14a;
  }
  .warn ul {
    margin: 4px 0 0;
    padding-left: 16px;
  }
  .controls {
    background: var(--panel-2);
    border-radius: 7px;
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    font-size: 12.5px;
  }
  .controls > :not(summary) {
    margin-top: 6px;
  }
  .controls summary {
    cursor: pointer;
    color: var(--muted);
  }
  .controls .modes,
  .controls .row {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 14px;
    align-items: center;
  }
  .controls input[type='number'] {
    width: 74px;
    padding: 3px 5px;
  }
  .controls select {
    padding: 3px 5px;
    max-width: 100%;
  }
</style>
