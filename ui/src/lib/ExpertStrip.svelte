<script lang="ts">
  // The experts of a candle MoE model, layer by layer: one column per layer,
  // stacked by where the layer's experts are (GPUs, RAM, disk), then the
  // numbers behind it: the hot-expert cache (owned memory, so exact) and the
  // routing profile that picks which experts are resident.
  import type { ExpertCache, ExpertTiers, RoutingProfileState } from './api'
  import { tierLabel } from './api'
  import { size, type ModelView } from './view'

  let { mv, experts, cache, profile }: { mv: ModelView; experts: ExpertTiers; cache: (ExpertCache & { hitRate: number | null }) | null; profile: RoutingProfileState | null } = $props()

  const count = (by: Record<string, number>, kind: 'gpu' | 'ram' | 'disk') =>
    Object.entries(by).reduce((s, [k, n]) => s + (k.startsWith(kind) ? n : 0), 0)
  const sum = $derived({ gpu: count(experts.total, 'gpu'), ram: count(experts.total, 'ram'), disk: count(experts.total, 'disk') })
  const cold = $derived(sum.disk)
  const resident = $derived(sum.gpu + sum.ram)

  const tip = (l: ExpertTiers['layers'][number]) =>
    `Layer ${l.layer}: ` + Object.entries(l.by_tier).map(([k, n]) => `${n} on ${tierLabel(k)}`).join(', ')
  const pctOf = (n: number, total: number) => `${(100 * n) / Math.max(total, 1)}%`
  const rate = (r: number | null) => (r === null ? 'no lookups yet' : `${(100 * r).toFixed(r > 0.995 || r < 0.005 ? 1 : 0)}% hit rate`)
  const ms = (ns: number) => (ns >= 1e9 ? `${(ns / 1e9).toFixed(1)} s` : `${Math.round(ns / 1e6)} ms`)
</script>

<div class="experts" style="--c: {mv.color}" data-testid="expert-strip">
  <div class="strip" role="img" aria-label="Experts per layer by tier">
    {#each experts.layers as l (l.layer)}
      {@const n = Math.max(l.experts, 1)}
      <span class="col" title={tip(l)}>
        <i class="cold" style="height: {pctOf(count(l.by_tier, 'disk'), n)}"></i>
        <i class="ram" style="height: {pctOf(count(l.by_tier, 'ram'), n)}"></i>
        <i class="gpu" style="height: {pctOf(count(l.by_tier, 'gpu'), n)}"></i>
      </span>
    {/each}
  </div>
  <div class="legend muted">
    <span class="k"><i class="sw gpu"></i>GPU {sum.gpu}</span>
    <span class="k"><i class="sw ram"></i>RAM {sum.ram}</span>
    <span class="k"><i class="sw cold"></i>disk {sum.disk}</span>
    <span title="Experts of all layers; resident ones are on a GPU or in RAM, cold ones are read from the model file when the router picks them">{resident} resident · {cold} cold</span>
  </div>
  {#if cache}
    <div class="stats mono" title="The hot-expert cache is memory the engine owns (not the kernel's page cache): cold experts it reads are kept here until it needs the room.">
      cache {size(cache.resident)}{#if cache.budget > 0}{' of ' + size(cache.budget)}{/if} · {rate(cache.hitRate)} · read {size(cache.bytes_read)} in {ms(cache.read_ns)}
      {#if cache.evictions > 0}{' · ' + cache.evictions + ' evicted'}{/if}{#if cache.rejected}{' · ' + cache.rejected + ' not kept'}{/if}
    </div>
  {/if}
  {#if profile}
    <div class="stats mono" title="Which experts the router picks most, kept per model; the next load puts the busiest ones in RAM or on a GPU.">
      {#if !profile.enabled}routing profile off: lowest expert numbers are resident
      {:else}routing profile: {profile.live_steps ?? 0} steps counted{#if profile.saved}, saved {profile.saved.steps}{:else}, none saved yet{/if}{/if}
    </div>
  {/if}
</div>

<style>
  .strip {
    display: flex;
    gap: 1px;
    height: 30px;
    margin-top: 4px;
  }
  .col {
    flex: 1 1 0;
    min-width: 2px;
    max-width: 14px;
    display: flex;
    flex-direction: column;
    background: var(--bg);
    border-radius: 1px;
    overflow: hidden;
  }
  .col i {
    display: block;
    width: 100%;
    flex: none;
  }
  .gpu {
    background: var(--c);
  }
  .ram {
    background: color-mix(in srgb, var(--c) 50%, var(--panel));
  }
  .cold {
    background: repeating-linear-gradient(135deg, var(--c) 0 1px, transparent 1px 3px);
    opacity: 0.55;
  }
  .legend {
    display: flex;
    flex-wrap: wrap;
    gap: 2px 10px;
    margin-top: 4px;
    font-size: 11px;
  }
  .k {
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }
  .sw {
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 2px;
  }
  .stats {
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
  }
</style>
