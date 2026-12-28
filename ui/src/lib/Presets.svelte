<script lang="ts">
  // Named sets of models with their placement: switch between them, or save
  // what is loaded as one. Model and preset names are untrusted text.
  import { api, type Preset, type Presets } from './api'
  import { placementSummary, validPresetName } from './presets'

  let {
    data,
    loaded,
    demo = false,
    onchanged,
  }: {
    data: Presets
    /** the models loaded now */
    loaded: string[]
    demo?: boolean
    onchanged: () => Promise<unknown>
  } = $props()

  let name = $state('')
  /** the name waiting for "replace it?" / "delete it?" */
  let replacing = $state<string | null>(null)
  let deleting = $state<string | null>(null)
  /** our own switch under way: its target (null: deactivating); undefined: none */
  let asked = $state<string | null | undefined>(undefined)
  let writing = $state(false)
  let error = $state('')

  const trimmed = $derived(name.trim())
  const target = $derived(data.switching ?? asked ?? null)
  const switching = $derived(data.switching !== null || asked !== undefined)
  const canSave = $derived(loaded.length > 0 && validPresetName(trimmed) && !writing)
  const short = (m: string) => m.replace(/^hf\.co\//, '')

  /** run one write, show its error, then read the state again */
  async function run(what: () => Promise<unknown>): Promise<boolean> {
    error = ''
    if (demo) {
      error = 'This is the demo page: nothing is changed.'
      return false
    }
    try {
      await what()
      return true
    } catch (e) {
      error = String(e instanceof Error ? e.message : e)
      return false
    } finally {
      await onchanged()
    }
  }

  async function activate(to: string | null) {
    asked = to
    deleting = null
    await run(() => api.activatePreset(to))
    asked = undefined
  }

  async function write(what: () => Promise<unknown>) {
    writing = true
    const ok = await run(what)
    writing = false
    return ok
  }

  async function save(replace: boolean) {
    if (!canSave) return
    const n = trimmed
    const old = data.presets.find((p) => p.name === n)
    if (old && !replace) {
      replacing = n
      return
    }
    replacing = null
    if (await write(() => api.savePresetFromLoaded(n, old?.on_request ?? false))) name = ''
  }

  async function setOnRequest(p: Preset, box: HTMLInputElement) {
    await write(() => api.putPreset({ name: p.name, on_request: box.checked, models: p.models }))
    box.checked = data.presets.find((x) => x.name === p.name)?.on_request ?? false
  }

  async function remove(n: string) {
    deleting = null
    await write(() => api.deletePreset(n))
  }

  /** move focus into a confirmation when it appears */
  const focus = (el: HTMLElement) => el.focus()
</script>

<section class="presets" aria-labelledby="presets-title">
  <h2 id="presets-title">Presets</h2>

  <div aria-live="polite" class="messages">
    {#if switching}
      <div class="muted">{target === null ? 'Deactivating…' : `Switching to ${target}…`}</div>
    {/if}
    {#if error}<div class="error">{error}</div>{/if}
    {#if data.last}
      {@const r = data.last}
      <div class="result">
        <div class={r.failed.length ? 'error' : 'ok'}>
          Last switch: {r.preset === null ? 'deactivated' : r.preset}{r.failed.length ? `, ${r.failed.length} model${r.failed.length === 1 ? '' : 's'} failed to load` : ''}
        </div>
        {#each r.failed as f (f.model)}
          <div class="error" title={f.model}>{short(f.model)}: {f.error}</div>
        {/each}
        {#each [['Loaded', r.loaded], ['Kept', r.kept], ['Unloaded', r.unloaded]] as const as [label, list] (label)}
          {#if list.length}<div class="muted">{label}: {list.map(short).join(', ')}</div>{/if}
        {/each}
      </div>
    {/if}
  </div>

  {#if data.presets.length}
    <ul class="list">
      {#each data.presets as p (p.name)}
        {@const active = data.active === p.name}
        {@const next = switching && target === p.name}
        <li class="preset" class:active class:next aria-label={p.name}>
          <div class="head">
            <h3>{p.name}</h3>
            {#if next}<span class="tag switching">Switching…</span>{:else if active}<span class="tag on">✓ Active</span>{/if}
          </div>
          <ul class="models">
            {#each p.models as m (m.model)}
              <li>
                <span class="model" title={m.model}>{short(m.model)}</span>
                <span class="muted">{placementSummary(m)}</span>
              </li>
            {/each}
          </ul>
          <label class="on-request">
            <input type="checkbox" checked={p.on_request} disabled={writing} onchange={(e) => setOnRequest(p, e.currentTarget)} />
            <span>Switch to this preset when a request needs one of its models</span>
          </label>
          {#if deleting === p.name && !active && !next}
            <div class="confirm" role="group" aria-label="Confirm deleting {p.name}">
              <span>Delete this preset?</span>
              <button class="danger" onclick={() => remove(p.name)} disabled={writing}>Delete</button>
              <button onclick={() => (deleting = null)} {@attach focus}>Cancel</button>
            </div>
          {:else}
            <div class="buttons">
              {#if active}
                <button onclick={() => activate(null)} disabled={switching} aria-label="Deactivate {p.name}">Deactivate</button>
              {:else}
                <button onclick={() => activate(p.name)} disabled={switching} aria-label="Activate {p.name}">Activate</button>
                <button class="delete" onclick={() => (deleting = p.name)} disabled={next || writing} aria-label="Delete {p.name}">Delete</button>
              {/if}
            </div>
          {/if}
        </li>
      {/each}
    </ul>
  {:else}
    <div class="muted">No presets yet. Load the models you want, then save them.</div>
  {/if}

  <form
    onsubmit={(e) => {
      e.preventDefault()
      save(false)
    }}
  >
    <label for="preset-name">Save loaded models as a preset</label>
    <div class="save">
      <input
        id="preset-name"
        placeholder="Preset name"
        maxlength="64"
        autocomplete="off"
        spellcheck="false"
        bind:value={name}
        oninput={() => (replacing = null)}
        aria-invalid={!!trimmed && !validPresetName(trimmed)}
        aria-describedby="preset-hint"
      />
      <button type="submit" disabled={!canSave}>Save</button>
    </div>
    <div id="preset-hint" class="muted hint">
      {#if trimmed && !validPresetName(trimmed)}
        <span class="error">Use letters, digits, dot, dash or underscore, not starting with a dot.</span>
      {:else if !loaded.length}
        Nothing is loaded.
      {/if}
    </div>
    {#if replacing !== null && replacing === trimmed}
      <div class="confirm" role="group" aria-label="Confirm replacing {replacing}">
        <span>A preset named {replacing} exists. Replace it?{data.active === replacing ? ' The change takes effect when it is activated again.' : ''}</span>
        <button type="button" class="danger" onclick={() => save(true)} disabled={!canSave}>Replace</button>
        <button type="button" onclick={() => (replacing = null)} {@attach focus}>Cancel</button>
      </div>
    {/if}
  </form>
</section>

<style>
  .presets,
  .messages,
  .result,
  .list,
  form {
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  .presets {
    font-size: 12.5px;
    overflow-wrap: anywhere;
    flex: none;
  }
  ul {
    list-style: none;
    margin: 0;
    padding: 0;
  }
  .result,
  .preset {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 8px 10px;
  }
  .preset {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .preset.active {
    border-color: var(--ok);
  }
  .preset.next {
    border-color: var(--accent);
    border-style: dashed;
  }
  .head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }
  h3 {
    min-width: 0;
  }
  .tag {
    font-weight: 600;
    white-space: nowrap;
  }
  .tag.on {
    color: var(--ok);
  }
  .tag.switching {
    color: var(--accent);
  }
  .models li {
    display: flex;
    flex-direction: column;
  }
  .models li + li {
    margin-top: 3px;
  }
  .model {
    font-weight: 500;
  }
  .on-request {
    display: flex;
    gap: 6px;
    align-items: flex-start;
    color: var(--muted);
  }
  .on-request input {
    margin: 1px 0 0;
  }
  .buttons,
  .confirm,
  .save {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .confirm > span {
    flex: 1 1 100%;
  }
  button {
    padding: 3px 9px;
    font-size: 12.5px;
  }
  .delete {
    margin-left: auto;
  }
  .danger {
    color: var(--bad);
    border-color: var(--bad);
  }
  .save input {
    flex: 1;
    min-width: 0;
  }
  .save button {
    padding: 6px 12px;
  }
  .hint:empty {
    display: none;
  }
</style>
