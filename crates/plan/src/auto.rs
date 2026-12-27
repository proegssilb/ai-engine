//! Placement for the candle engine when the user saved none.
//!
//! llama.cpp fits a model to the machine by itself; candle does not, so
//! [`candle_layout`] does it here: it proposes intents from the fastest to
//! the slowest and returns the first the caller says fits. Nothing here
//! measures memory; the caller's check is the only authority.

use crate::{Amount, Backend, Intent, Share, Tier};
use aie_anatomy::{Anatomy, Subsystem};

/// What to lay a model out for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    /// Free bytes on each GPU, by index. Picks the GPUs and the split.
    pub gpu_free: Vec<u64>,
    /// Free bytes of RAM. Not used to choose: whether RAM suffices is for
    /// the fit check to say.
    pub ram_free: u64,
    pub n_ctx: u64,
    /// Token positions of KV cache the user asked for, shared by the
    /// requests of a batch. `None`: no one asked, and the layout may shrink
    /// the pool ([`pool_sizes`]).
    pub kv_tokens: Option<u64>,
}

/// A layout that fits.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    /// Backend [`Backend::Candle`], ready for [`crate::plan()`] and
    /// [`crate::candle::compile`] as it is.
    pub intent: Intent,
    /// The KV pool it was checked with, in token positions.
    pub kv_tokens: u64,
}

/// The KV pool sizes to try for a context of `n_ctx` tokens, the biggest
/// first: `fixed` alone if the user asked for one, else room for 4, 2 and 1
/// whole contexts (4 is the default batch size). The batch size stays as it
/// is: requests share the pool, and wait for room when it is full. A request
/// never needs more than one context, so the smallest pool serves any.
pub fn pool_sizes(n_ctx: u64, fixed: Option<u64>) -> Vec<u64> {
    match fixed {
        Some(t) => vec![t],
        None => [4, 2, 1].map(|k| n_ctx.saturating_mul(k)).to_vec(),
    }
}

/// The first layout `fits` accepts for `a`, or `None` if it accepts none (or
/// the model has no layers). `fits(intent, kv_tokens)` says whether the
/// intent fits the machine with a KV pool of that many token positions.
///
/// In order:
/// 1. everything on the GPU with the most free memory;
/// 2. the layers split over all GPUs, in proportion to their free memory;
/// 3. for MoE: all layers on GPUs, with the experts of as many of them as
///    fit, and the other experts (with their routers) in RAM;
/// 4. the last layers, as many as fit, on GPUs and the rest in RAM;
/// 5. everything in RAM.
///
/// Each step is tried at every pool size of [`pool_sizes`], biggest first,
/// before the next step: a smaller pool before another GPU, and before any
/// of the model moves to RAM, because a model in GPU memory serving one
/// request at a time is far faster than one that is partly in RAM serving
/// several.
///
/// Step 4 uses the last layers, not the first, because a plan orders layers
/// RAM first and then GPUs, and the output head goes with the last layer:
/// the hidden state crosses to the GPU once per step, and the large output
/// projection runs there.
///
/// Steps 3 and 4 try all GPUs and then only the one with the most free
/// memory, which helps when another GPU is too full to be worth its fixed
/// costs. Layer counts are found by binary search, which assumes that a
/// layout with more on the GPUs never fits where one with less does not;
/// `fits` has accepted whatever is returned. It is called at most
/// `9 + 12 * (2 + log2(layers))` times.
///
/// Disk is never chosen: it has to be asked for.
pub fn candle_layout(
    a: &Anatomy,
    want: &Want,
    fits: impl Fn(&Intent, u64) -> bool,
) -> Option<Choice> {
    let n = a.layers as usize;
    if n == 0 {
        return None;
    }
    let model = Model {
        layers: n,
        expert_layers: expert_layers(a),
        n_ctx: want.n_ctx,
    };
    // GPUs with anything free, by index
    let all: Vec<Gpu> = (0u32..)
        .zip(&want.gpu_free)
        .filter(|&(_, &free)| free > 0)
        .map(|(index, &free)| Gpu { index, free })
        .collect();
    // the most free; the lowest index of equals
    let best = all.iter().rev().max_by_key(|g| g.free).copied();
    let mut sets: Vec<Vec<Gpu>> = Vec::new();
    if all.len() > 1 {
        sets.push(all.clone());
    }
    sets.extend(best.map(|g| vec![g]));
    let pools = pool_sizes(want.n_ctx, want.kv_tokens);
    let attempt = |intent: Intent, kv_tokens: u64| {
        fits(&intent, kv_tokens).then_some(Choice { intent, kv_tokens })
    };

    // 1 and 2: the whole model on GPUs
    let split = (all.len() > 1).then_some(all.as_slice());
    let one = best.as_ref().map(std::slice::from_ref);
    for set in one.into_iter().chain(split) {
        for &pool in &pools {
            if let Some(c) = attempt(model.intent(set, n, None), pool) {
                return Some(c);
            }
        }
    }
    // 3: experts partly in RAM. All of them on the GPUs was step 1 or 2.
    let e = model.expert_layers.len();
    if e > 0 {
        for &pool in &pools {
            for set in &sets {
                let found = largest(0, e - 1, |k| attempt(model.intent(set, n, Some(k)), pool));
                if found.is_some() {
                    return found;
                }
            }
        }
    }
    // 4: some layers in RAM
    for &pool in &pools {
        for set in &sets {
            let found = largest(1, n - 1, |m| attempt(model.intent(set, m, None), pool));
            if found.is_some() {
                return found;
            }
        }
    }
    // 5
    pools
        .iter()
        .find_map(|&pool| attempt(model.intent(&[], 0, None), pool))
}

/// What `at` gives for the largest number in `lo..=hi` it gives anything
/// for, assuming it does for all numbers up to some point. `None` if it
/// gives nothing for `lo`.
fn largest<T>(lo: usize, hi: usize, at: impl Fn(usize) -> Option<T>) -> Option<T> {
    if lo > hi {
        return None;
    }
    let mut found = at(lo)?;
    let (mut lo, mut hi) = (lo, hi);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match at(mid) {
            Some(t) => {
                found = t;
                lo = mid;
            }
            None => hi = mid - 1,
        }
    }
    Some(found)
}

/// The layers that have routed experts, ascending.
fn expert_layers(a: &Anatomy) -> Vec<usize> {
    let mut v: Vec<usize> = a
        .parts_of(Subsystem::RoutedExperts)
        .filter(|p| p.bytes > 0)
        .filter_map(|p| p.layer.map(|l| l as usize))
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

#[derive(Clone, Copy)]
struct Gpu {
    index: u32,
    free: u64,
}

struct Model {
    layers: usize,
    expert_layers: Vec<usize>,
    n_ctx: u64,
}

impl Model {
    /// The last `on_gpu` layers split over `gpus`, the others in RAM. With
    /// `experts`, only that many layers have their experts on the GPUs (each
    /// on its layer's GPU) and the other experts are in RAM; without, the
    /// experts stay with their layers.
    fn intent(&self, gpus: &[Gpu], on_gpu: usize, experts: Option<usize>) -> Intent {
        let n = self.layers;
        let on_gpu = if gpus.is_empty() { 0 } else { on_gpu };
        let free: Vec<u64> = gpus.iter().map(|g| g.free).collect();
        let counts = apportion(on_gpu, &free, &vec![n; gpus.len()]);
        // a share of `count` out of `of` layers comes out as exactly that
        let share = |tier, count: usize, of: usize| {
            Share::new(tier, Amount::Fraction(count as f64 / of as f64))
        };

        let mut i = Intent::all_on(Tier::Ram, self.n_ctx);
        i.backend = Backend::Candle;
        i.layers.clear();
        if on_gpu < n {
            i.layers.push(share(Tier::Ram, n - on_gpu, n));
        }
        for (g, &c) in gpus.iter().zip(&counts) {
            if c > 0 {
                i.layers.push(share(Tier::Gpu(g.index), c, n));
            }
        }
        // so that rounding can never leave a layer over
        if let Some(last) = i.layers.last_mut() {
            last.amount = Amount::Rest;
        }
        i.embeddings = Some(Tier::Ram);
        i.output = i.layers.last().map(|s| s.tier);

        if let Some(k) = experts {
            // expert layers homed on each GPU: GPU layers are the last ones,
            // one block per GPU in index order
            let mut start = n - on_gpu;
            let homed: Vec<usize> = counts
                .iter()
                .map(|&c| {
                    let range = start..start + c;
                    start += c;
                    self.expert_layers
                        .iter()
                        .filter(|l| range.contains(l))
                        .count()
                })
                .collect();
            let weights: Vec<u64> = homed.iter().map(|&h| h as u64).collect();
            let total = self.expert_layers.len();
            let mut shares: Vec<Share> = gpus
                .iter()
                .zip(apportion(k, &weights, &homed))
                .filter(|&(_, c)| c > 0)
                .map(|(g, c)| share(Tier::Gpu(g.index), c, total))
                .collect();
            shares.push(Share::all(Tier::Ram));
            // the engine runs a router where its experts are
            i.subsystems.insert(Subsystem::Router, shares.clone());
            i.subsystems.insert(Subsystem::RoutedExperts, shares);
        }
        i
    }
}

/// Hand out `total` items in proportion to `weights`, at most `caps[i]` to
/// `i` (D'Hondt: one at a time, so a larger total never takes from anyone).
/// Ties go to the lower index.
fn apportion(total: usize, weights: &[u64], caps: &[usize]) -> Vec<usize> {
    let mut got = vec![0usize; weights.len()];
    for _ in 0..total {
        let mut next: Option<usize> = None;
        for i in 0..weights.len() {
            // weights[i] / (got[i] + 1) > weights[j] / (got[j] + 1)
            let beats = |j: usize| {
                u128::from(weights[i]) * (got[j] as u128 + 1)
                    > u128::from(weights[j]) * (got[i] as u128 + 1)
            };
            if got[i] < caps[i] && next.is_none_or(beats) {
                next = Some(i);
            }
        }
        match next {
            Some(i) => got[i] += 1,
            None => break,
        }
    }
    got
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candle::{Map, compile};
    use crate::{Plan, plan};
    use std::cell::Cell;
    use std::collections::BTreeMap;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const CTX: u64 = 4096;
    /// Fixed costs of using a GPU.
    const CONTEXT: u64 = 500 * MIB;
    const SCRATCH: u64 = 100 * MIB;

    fn model(name: &str) -> Anatomy {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name);
        Anatomy::from_gguf(&aie_gguf::Gguf::open_header(p).unwrap()).unwrap()
    }

    fn moe() -> Anatomy {
        model("qwen3-30b-a3b-q4_k_m.header.gguf")
    }

    fn dense() -> Anatomy {
        model("qwen3-8b-q4_k_m.header.gguf")
    }

    fn planned(a: &Anatomy, i: &Intent, gpus: usize) -> (Plan, Map) {
        let p = plan(a, i, gpus as u32).unwrap();
        let m = compile(a, &p, gpus as u32).unwrap();
        (p, m)
    }

    /// Bytes each device needs: weights, the KV pool, and on a GPU in use
    /// the fixed costs.
    fn need(a: &Anatomy, i: &Intent, pool: u64, gpus: usize) -> BTreeMap<Tier, u64> {
        let (p, _) = planned(a, i, gpus);
        let mut need = p.bytes_by_tier(a);
        assert!(!need.contains_key(&Tier::Disk) || need[&Tier::Disk] < MIB);
        need.remove(&Tier::Disk);
        for (l, &home) in p.layer_home.iter().enumerate() {
            *need.entry(home).or_insert(0) += a.kv_bytes(l as u32, pool, 2);
        }
        for (t, b) in &mut need {
            if matches!(t, Tier::Gpu(_)) {
                *b += CONTEXT + SCRATCH;
            }
        }
        need
    }

    fn fake(a: &Anatomy, w: &Want, i: &Intent, pool: u64) -> bool {
        need(a, i, pool, w.gpu_free.len())
            .into_iter()
            .all(|(t, b)| match t {
                Tier::Gpu(g) => b <= w.gpu_free[g as usize],
                _ => b <= w.ram_free,
            })
    }

    /// `contexts`: `None` for no explicit pool, else one of that many.
    fn want(gpu_free: &[u64], ram_free: u64, contexts: Option<u64>) -> Want {
        Want {
            gpu_free: gpu_free.to_vec(),
            ram_free,
            n_ctx: CTX,
            kv_tokens: contexts.map(|k| k * CTX),
        }
    }

    fn layout(a: &Anatomy, w: &Want) -> Option<Choice> {
        let calls = Cell::new(0u32);
        let c = candle_layout(a, w, |i, pool| {
            calls.set(calls.get() + 1);
            fake(a, w, i, pool)
        });
        let bound = 9 + 12 * (2 + a.layers.ilog2());
        assert!(calls.get() <= bound, "{} calls", calls.get());
        if let Some(c) = &c {
            assert!(fake(a, w, &c.intent, c.kv_tokens));
            assert_eq!(c.intent.backend, Backend::Candle);
            assert_eq!(c.intent.n_ctx, CTX);
            // the output head is with the last layer
            let (p, m) = planned(a, &c.intent, w.gpu_free.len());
            assert_eq!(m.output, *p.layer_home.last().unwrap());
            assert_eq!(m.embeddings, Tier::Ram);
        }
        c
    }

    /// Which of the five steps a layout is (1 to 5).
    fn step(a: &Anatomy, c: &Choice, gpus: usize) -> u32 {
        let (p, m) = planned(a, &c.intent, gpus);
        let homes = p.layer_counts();
        if m.gpus().is_empty() {
            5
        } else if homes.contains_key(&Tier::Ram) {
            4
        } else if !c.intent.subsystems.is_empty() {
            3
        } else if homes.len() > 1 {
            2
        } else {
            1
        }
    }

    #[test]
    fn everything_on_the_gpu_with_the_most_free() {
        for a in [moe(), dense()] {
            let w = want(&[30 * GIB, 31 * GIB], 40 * GIB, None);
            let c = layout(&a, &w).unwrap();
            assert_eq!((step(&a, &c, 2), c.kv_tokens), (1, 4 * CTX));
            assert_eq!(c.intent.output, Some(Tier::Gpu(1)));
            // equals: the first
            let c = layout(&a, &want(&[30 * GIB, 30 * GIB], GIB, None)).unwrap();
            assert_eq!(c.intent.output, Some(Tier::Gpu(0)));
        }
    }

    #[test]
    fn split_over_unequal_gpus_in_proportion() {
        let a = moe();
        let w = want(&[16 * GIB, 8 * GIB], 40 * GIB, Some(1));
        let c = layout(&a, &w).unwrap();
        assert_eq!(step(&a, &c, 2), 2);
        let (p, _) = planned(&a, &c.intent, 2);
        let n = p.layer_counts();
        assert_eq!((n[&Tier::Gpu(0)], n[&Tier::Gpu(1)]), (32, 16));
    }

    #[test]
    fn a_smaller_pool_before_another_gpu_or_ram() {
        let a = dense();
        let one = layout(&a, &want(&[64 * GIB], GIB, Some(1))).unwrap().intent;
        let need = |contexts: u64| need(&a, &one, contexts * CTX, 1)[&Tier::Gpu(0)];
        for (free, contexts) in [(need(4), 4), (need(4) - 1, 2), (need(2) - 1, 1)] {
            // a second GPU that could take half of it is left alone
            for gpus in [vec![free], vec![free, free / 2]] {
                let w = want(&gpus, 40 * GIB, None);
                let c = layout(&a, &w).unwrap();
                assert_eq!(
                    (step(&a, &c, gpus.len()), c.kv_tokens),
                    (1, contexts * CTX),
                    "{gpus:?}"
                );
            }
        }
        // not even one context: some of it goes to RAM
        let w = want(&[need(1) - 1], 40 * GIB, None);
        assert_eq!(step(&a, &layout(&a, &w).unwrap(), 1), 4);
    }

    #[test]
    fn an_explicit_pool_is_never_shrunk() {
        let a = dense();
        let one = layout(&a, &want(&[64 * GIB], GIB, Some(1))).unwrap().intent;
        let free = need(&a, &one, CTX, 1)[&Tier::Gpu(0)];
        let w = want(&[free], 40 * GIB, Some(4));
        let c = layout(&a, &w).unwrap();
        assert_eq!((step(&a, &c, 1), c.kv_tokens), (4, 4 * CTX));
        assert_eq!(pool_sizes(100, Some(123)), [123]);
        assert_eq!(pool_sizes(100, None), [400, 200, 100]);
    }

    #[test]
    fn experts_partly_in_ram_as_many_on_the_gpus_as_fit() {
        let a = moe();
        for gpus in [vec![12 * GIB], vec![8 * GIB, 5 * GIB], vec![4 * GIB; 3]] {
            let w = want(&gpus, 40 * GIB, Some(2));
            let c = layout(&a, &w).unwrap();
            assert_eq!(
                (step(&a, &c, gpus.len()), c.kv_tokens),
                (3, 2 * CTX),
                "{gpus:?}"
            );
            let (p, m) = planned(&a, &c.intent, gpus.len());
            // whole layers, each on its own GPU
            assert!(p.expert_tiers.is_empty(), "{:?}", p.expert_tiers);
            let mut on_gpu = 0;
            for (l, home) in p.layer_home.iter().enumerate() {
                let t = m.tensors[&format!("blk.{l}.ffn_up_exps.weight")];
                assert!(t == *home || t == Tier::Ram);
                assert_eq!(m.tensors[&format!("blk.{l}.ffn_gate_inp.weight")], t);
                on_gpu += u32::from(t == *home);
            }
            assert!(on_gpu > 0 && on_gpu < a.layers);
        }
    }

    #[test]
    fn a_dense_model_puts_its_last_layers_on_the_gpus() {
        let a = dense();
        for gpus in [vec![3 * GIB], vec![2 * GIB, 2 * GIB]] {
            let w = want(&gpus, 40 * GIB, Some(1));
            let c = layout(&a, &w).unwrap();
            assert_eq!(step(&a, &c, gpus.len()), 4);
            let (p, _) = planned(&a, &c.intent, gpus.len());
            assert_eq!(p.layer_home[0], Tier::Ram);
            assert!(matches!(c.intent.output, Some(Tier::Gpu(_))));
        }
    }

    #[test]
    fn moe_layers_that_do_not_fit_without_their_experts_leave_ram_the_rest() {
        let a = moe();
        // one byte short of holding every layer without its experts
        let model = Model {
            layers: a.layers as usize,
            expert_layers: expert_layers(&a),
            n_ctx: CTX,
        };
        let one = [Gpu { index: 0, free: 1 }];
        let bare = model.intent(&one, model.layers, Some(0));
        let free = need(&a, &bare, CTX, 1)[&Tier::Gpu(0)] - 1;
        let w = want(&[free], 40 * GIB, Some(1));
        let c = layout(&a, &w).unwrap();
        assert_eq!(step(&a, &c, 1), 4);
    }

    #[test]
    fn a_full_gpu_is_left_alone() {
        let a = dense();
        // too little on GPU 1 even for its context
        let w = want(&[3 * GIB, CONTEXT / 2], 40 * GIB, Some(1));
        let c = layout(&a, &w).unwrap();
        assert_eq!(step(&a, &c, 2), 4);
        assert_eq!(planned(&a, &c.intent, 2).1.gpus(), [0]);
    }

    #[test]
    fn without_a_gpu_everything_is_in_ram() {
        for a in [moe(), dense()] {
            for gpus in [vec![], vec![0, 0]] {
                let w = want(&gpus, 40 * GIB, None);
                let c = layout(&a, &w).unwrap();
                assert_eq!((step(&a, &c, gpus.len()), c.kv_tokens), (5, 4 * CTX));
            }
        }
        // and with a GPU too small for anything
        let w = want(&[MIB], 40 * GIB, None);
        assert_eq!(step(&dense(), &layout(&dense(), &w).unwrap(), 1), 5);
    }

    #[test]
    fn nothing_fits() {
        for a in [moe(), dense()] {
            assert_eq!(layout(&a, &want(&[GIB, GIB], GIB, None)), None);
            assert_eq!(layout(&a, &want(&[], 0, Some(1))), None);
        }
    }

    #[test]
    fn every_layout_of_a_small_model_compiles() {
        for is_moe in [false, true] {
            let a = crate::candle::tests::anatomy(5, is_moe, false);
            // accept only the nth candidate, so every kind is built
            for gpus in [0, 1, 3] {
                let w = want(&vec![GIB; gpus], GIB, None);
                for nth in 0..40 {
                    let calls = Cell::new(0);
                    candle_layout(&a, &w, |i, _| {
                        planned(&a, i, gpus);
                        calls.set(calls.get() + 1);
                        calls.get() > nth
                    });
                }
            }
        }
    }

    #[test]
    fn more_free_memory_never_yields_a_worse_step() {
        let gpu = [0, 1, 3, 5, 8, 12, 16, 20, 24, 32].map(|g: u64| g * GIB);
        let ram = [0, 4 * GIB, 8 * GIB, 16 * GIB, 24 * GIB, 48 * GIB];
        for a in [moe(), dense()] {
            // lower is better: the order the candidates are tried in
            let rank = |g: &[u64], ram: u64| {
                let w = want(g, ram, None);
                layout(&a, &w).map_or(99, |c| {
                    let smaller = match c.kv_tokens / CTX {
                        4 => 0,
                        2 => 1,
                        _ => 2,
                    };
                    step(&a, &c, g.len()) * 3 + smaller
                })
            };
            // one GPU, and two equal ones
            for copies in [1, 2] {
                for (k, &r) in ram.iter().enumerate() {
                    let mut last = 99;
                    for &g in &gpu {
                        let now = rank(&vec![g; copies], r);
                        assert!(now <= last, "{copies}x{g} RAM {r}: {now} after {last}");
                        last = now;
                        if k > 0 {
                            assert!(now <= rank(&vec![g; copies], ram[k - 1]));
                        }
                    }
                }
            }
            // unequal GPUs, one of them growing
            for &g1 in &gpu {
                let mut last = 99;
                for &g0 in &gpu {
                    let now = rank(&[g0, g1], 24 * GIB);
                    assert!(now <= last, "{g0}+{g1}: {now} after {last}");
                    last = now;
                }
            }
        }
    }

    #[test]
    fn apportioning_is_proportional_and_only_adds() {
        assert_eq!(apportion(48, &[16, 8], &[99, 99]), [32, 16]);
        assert_eq!(apportion(5, &[1, 1], &[1, 9]), [1, 4]);
        assert_eq!(apportion(3, &[0, 0], &[0, 0]), [0, 0]);
        let mut last = vec![0; 3];
        for total in 0..60 {
            let now = apportion(total, &[31, 17, 5], &[60; 3]);
            assert!(now.iter().zip(&last).all(|(a, b)| a >= b));
            assert_eq!(now.iter().sum::<usize>(), total);
            last = now;
        }
    }
}
