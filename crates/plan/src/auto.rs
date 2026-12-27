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
    /// The batch size wanted.
    pub max_batch: u32,
}

/// A layout that fits.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    /// Backend [`Backend::Candle`], ready for [`crate::plan()`] and
    /// [`crate::candle::compile`] as it is.
    pub intent: Intent,
    /// The batch size it was checked with: the wanted one, or 1.
    pub max_batch: u32,
}

/// The first layout `fits` accepts for `a`, or `None` if it accepts none (or
/// the model has no layers). `fits(intent, max_batch)` says whether the
/// intent fits the machine when serving that many sequences at once.
///
/// In order:
/// 1. everything on the GPU with the most free memory;
/// 2. the layers split over all GPUs, in proportion to their free memory;
/// 3. for MoE: all layers on GPUs, with the experts of as many of them as
///    fit, and the other experts (with their routers) in RAM;
/// 4. the last layers, as many as fit, on GPUs and the rest in RAM;
/// 5. everything in RAM.
///
/// Each step is tried at the wanted batch size before batch size 1, except
/// that 1 and 2 go together: both batch sizes are tried with the whole model
/// on GPUs before any of it moves to RAM, because a model in GPU memory
/// serving one request at a time is far faster than one that is partly in
/// RAM serving several. From step 3 on, part of the model is in RAM either
/// way, so keeping the batch size comes first.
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
/// `6 + 8 * (2 + log2(layers))` times.
///
/// Disk is never chosen: it has to be asked for.
pub fn candle_layout(
    a: &Anatomy,
    want: &Want,
    fits: impl Fn(&Intent, u32) -> bool,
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
    let wanted = want.max_batch.max(1);
    let mut batches = vec![wanted];
    if wanted > 1 {
        batches.push(1);
    }
    let attempt = |intent: Intent, max_batch: u32| {
        fits(&intent, max_batch).then_some(Choice { intent, max_batch })
    };

    // 1 and 2: the whole model on GPUs
    for &batch in &batches {
        if let Some(g) = best
            && let Some(c) = attempt(model.intent(&[g], n, None), batch)
        {
            return Some(c);
        }
        if all.len() > 1
            && let Some(c) = attempt(model.intent(&all, n, None), batch)
        {
            return Some(c);
        }
    }
    // 3: experts partly in RAM. All of them on the GPUs was step 1 or 2.
    let e = model.expert_layers.len();
    if e > 0 {
        for &batch in &batches {
            for set in &sets {
                let found = largest(0, e - 1, |k| attempt(model.intent(set, n, Some(k)), batch));
                if found.is_some() {
                    return found;
                }
            }
        }
    }
    // 4: some layers in RAM
    for &batch in &batches {
        for set in &sets {
            let found = largest(1, n - 1, |m| attempt(model.intent(set, m, None), batch));
            if found.is_some() {
                return found;
            }
        }
    }
    // 5
    batches
        .iter()
        .find_map(|&batch| attempt(model.intent(&[], 0, None), batch))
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
    /// Fixed cost of using a GPU, and per sequence of a batch.
    const CONTEXT: u64 = 500 * MIB;
    const PER_SEQUENCE: u64 = 100 * MIB;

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

    /// Bytes each device needs: weights, KV cache per sequence, and on a GPU
    /// in use the fixed costs.
    fn need(a: &Anatomy, i: &Intent, batch: u32, gpus: usize) -> BTreeMap<Tier, u64> {
        let (p, _) = planned(a, i, gpus);
        let mut need = p.bytes_by_tier(a);
        assert!(!need.contains_key(&Tier::Disk) || need[&Tier::Disk] < MIB);
        need.remove(&Tier::Disk);
        for (l, &home) in p.layer_home.iter().enumerate() {
            *need.entry(home).or_insert(0) += a.kv_bytes(l as u32, p.n_ctx, 2) * u64::from(batch);
        }
        for (t, b) in &mut need {
            if matches!(t, Tier::Gpu(_)) {
                *b += CONTEXT + PER_SEQUENCE * u64::from(batch);
            }
        }
        need
    }

    fn fake(a: &Anatomy, w: &Want, i: &Intent, batch: u32) -> bool {
        need(a, i, batch, w.gpu_free.len())
            .into_iter()
            .all(|(t, b)| match t {
                Tier::Gpu(g) => b <= w.gpu_free[g as usize],
                _ => b <= w.ram_free,
            })
    }

    fn want(gpu_free: &[u64], ram_free: u64, max_batch: u32) -> Want {
        Want {
            gpu_free: gpu_free.to_vec(),
            ram_free,
            n_ctx: CTX,
            max_batch,
        }
    }

    fn layout(a: &Anatomy, w: &Want) -> Option<Choice> {
        let calls = Cell::new(0u32);
        let c = candle_layout(a, w, |i, b| {
            calls.set(calls.get() + 1);
            fake(a, w, i, b)
        });
        let bound = 6 + 8 * (2 + a.layers.ilog2());
        assert!(calls.get() <= bound, "{} calls", calls.get());
        if let Some(c) = &c {
            assert!(fake(a, w, &c.intent, c.max_batch));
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
            let w = want(&[30 * GIB, 31 * GIB], 40 * GIB, 4);
            let c = layout(&a, &w).unwrap();
            assert_eq!((step(&a, &c, 2), c.max_batch), (1, 4));
            assert_eq!(c.intent.output, Some(Tier::Gpu(1)));
            // equals: the first
            let c = layout(&a, &want(&[30 * GIB, 30 * GIB], GIB, 4)).unwrap();
            assert_eq!(c.intent.output, Some(Tier::Gpu(0)));
        }
    }

    #[test]
    fn split_over_unequal_gpus_in_proportion() {
        let a = moe();
        let w = want(&[16 * GIB, 8 * GIB], 40 * GIB, 1);
        let c = layout(&a, &w).unwrap();
        assert_eq!(step(&a, &c, 2), 2);
        let (p, _) = planned(&a, &c.intent, 2);
        let n = p.layer_counts();
        assert_eq!((n[&Tier::Gpu(0)], n[&Tier::Gpu(1)]), (32, 16));
    }

    #[test]
    fn a_smaller_batch_before_any_of_the_model_leaves_the_gpu() {
        let a = dense();
        let all_gpu = want(&[64 * GIB], GIB, 1);
        let one = layout(&a, &all_gpu).unwrap().intent;
        let free = need(&a, &one, 1, 1)[&Tier::Gpu(0)];
        let c = layout(&a, &want(&[free], 40 * GIB, 8)).unwrap();
        assert_eq!((step(&a, &c, 1), c.max_batch), (1, 1));
    }

    #[test]
    fn experts_partly_in_ram_as_many_on_the_gpus_as_fit() {
        let a = moe();
        for gpus in [vec![12 * GIB], vec![8 * GIB, 5 * GIB], vec![4 * GIB; 3]] {
            let w = want(&gpus, 40 * GIB, 2);
            let c = layout(&a, &w).unwrap();
            assert_eq!((step(&a, &c, gpus.len()), c.max_batch), (3, 2), "{gpus:?}");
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
            let w = want(&gpus, 40 * GIB, 1);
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
        let free = need(&a, &bare, 1, 1)[&Tier::Gpu(0)] - 1;
        let w = want(&[free], 40 * GIB, 1);
        let c = layout(&a, &w).unwrap();
        assert_eq!(step(&a, &c, 1), 4);
    }

    #[test]
    fn a_full_gpu_is_left_alone() {
        let a = dense();
        // too little on GPU 1 even for its context
        let w = want(&[3 * GIB, CONTEXT / 2], 40 * GIB, 1);
        let c = layout(&a, &w).unwrap();
        assert_eq!(step(&a, &c, 2), 4);
        assert_eq!(planned(&a, &c.intent, 2).1.gpus(), [0]);
    }

    #[test]
    fn without_a_gpu_everything_is_in_ram() {
        for a in [moe(), dense()] {
            for gpus in [vec![], vec![0, 0]] {
                let w = want(&gpus, 40 * GIB, 4);
                let c = layout(&a, &w).unwrap();
                assert_eq!((step(&a, &c, gpus.len()), c.max_batch), (5, 4));
            }
        }
        // and with a GPU too small for anything
        let w = want(&[MIB], 40 * GIB, 4);
        assert_eq!(step(&dense(), &layout(&dense(), &w).unwrap(), 1), 5);
    }

    #[test]
    fn nothing_fits() {
        for a in [moe(), dense()] {
            assert_eq!(layout(&a, &want(&[GIB, GIB], GIB, 4)), None);
            assert_eq!(layout(&a, &want(&[], 0, 1)), None);
        }
    }

    #[test]
    fn every_layout_of_a_small_model_compiles() {
        for is_moe in [false, true] {
            let a = crate::candle::tests::anatomy(5, is_moe, false);
            // accept only the nth candidate, so every kind is built
            for gpus in [0, 1, 3] {
                let w = want(&vec![GIB; gpus], GIB, 2);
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
            // lower is better: the order the candidates are tried in, where
            // both batch sizes of steps 1 and 2 come before step 3
            let rank = |g: &[u64], ram: u64| {
                let w = want(g, ram, 4);
                layout(&a, &w).map_or(99, |c| {
                    let step = step(&a, &c, g.len());
                    let small = u32::from(c.max_batch == 1);
                    if step <= 2 {
                        small * 2 + step
                    } else {
                        step * 2 + small
                    }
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
