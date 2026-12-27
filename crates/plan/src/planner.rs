use crate::candle::Hints;
use crate::{Amount, Backend, Intent, Plan, Share, Tier};
use aie_anatomy::{Anatomy, Subsystem};
use std::collections::BTreeMap;
use std::fmt;

/// Why an intent can't be planned.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanError {
    /// The intent's backend is still [`Backend::Auto`]: the engines plan
    /// differently, so it has to be settled first ([`Intent::resolved`]).
    UnresolvedBackend,
    NoLayerShares,
    /// Layers (attention + KV cache) must live on a GPU or in RAM.
    LayersOnDisk,
    NoSuchGpu {
        index: u32,
        gpus: u32,
    },
    BadFraction(f64),
    MoreThanOneRest(String),
    /// The shares claim more than the whole.
    OverCommitted {
        what: String,
    },
    /// The shares leave part of the subsystem unplaced and none is `Rest`.
    Uncovered {
        what: String,
        placed: u64,
        total: u64,
    },
    /// Embeddings and the output head have their own fields in [`Intent`].
    NotPerLayer(Subsystem),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::UnresolvedBackend => write!(
                f,
                "the backend is \"auto\" and has not been resolved to llama or candle"
            ),
            PlanError::NoLayerShares => write!(f, "no placement given for the layers"),
            PlanError::LayersOnDisk => write!(
                f,
                "layers (attention and KV cache) must be on a GPU or in RAM"
            ),
            PlanError::NoSuchGpu { index, gpus } => {
                write!(f, "GPU {index} doesn't exist (this machine has {gpus})")
            }
            PlanError::BadFraction(x) => write!(f, "share {x} is not between 0 and 1"),
            PlanError::MoreThanOneRest(w) => write!(f, "{w}: only one share can take the rest"),
            PlanError::OverCommitted { what } => {
                write!(f, "{what}: shares add up to more than 100%")
            }
            PlanError::Uncovered {
                what,
                placed,
                total,
            } => {
                write!(
                    f,
                    "{what}: shares place {placed} of {total} and none takes the rest"
                )
            }
            PlanError::NotPerLayer(s) => {
                write!(f, "{s} isn't per-layer; use the embeddings/output fields")
            }
        }
    }
}

impl std::error::Error for PlanError {}

/// Turn an intent into a concrete plan for a model on a machine with `gpus` GPUs.
/// The intent's backend must be resolved ([`Intent::resolved`]).
pub fn plan(a: &Anatomy, intent: &Intent, gpus: u32) -> Result<Plan, PlanError> {
    plan_with_hints(a, intent, gpus, &Hints::default())
}

/// [`plan`], told how the model has been used: when the candle engine keeps
/// only some of the routed experts in RAM, they are the most used ones
/// (phase 4d) rather than the lowest numbers. Hints change which experts,
/// never how many or how many bytes.
pub fn plan_with_hints(
    a: &Anatomy,
    intent: &Intent,
    gpus: u32,
    hints: &Hints,
) -> Result<Plan, PlanError> {
    if intent.backend == Backend::Auto {
        return Err(PlanError::UnresolvedBackend);
    }
    let check_tier = |t: Tier| match t {
        Tier::Gpu(i) if i >= gpus => Err(PlanError::NoSuchGpu { index: i, gpus }),
        _ => Ok(()),
    };
    for s in intent
        .layers
        .iter()
        .chain(intent.subsystems.values().flatten())
    {
        check_tier(s.tier)?;
        if let Amount::Fraction(x) = s.amount
            && !(0.0..=1.0).contains(&x)
        {
            return Err(PlanError::BadFraction(x));
        }
    }
    for t in [intent.embeddings, intent.output].into_iter().flatten() {
        check_tier(t)?;
    }

    let layer_home = homes(a, intent)?;

    // Per-layer subsystems with their own shares.
    let mut sub_tier: BTreeMap<Subsystem, Vec<Option<Tier>>> = BTreeMap::new();
    for (&s, shares) in &intent.subsystems {
        if matches!(s, Subsystem::Embeddings | Subsystem::OutputHead) {
            return Err(PlanError::NotPerLayer(s));
        }
        let sizes = a.layer_bytes(s);
        sub_tier.insert(s, assign(&sizes, shares, &layer_home, s.label())?);
    }

    // Routed experts of the candle engine may be split inside a layer.
    let mut expert_tiers: BTreeMap<u32, Vec<Tier>> = BTreeMap::new();
    if intent.backend == Backend::Candle
        && let (Some(shares), Some(moe)) = (intent.subsystems.get(&Subsystem::RoutedExperts), a.moe)
    {
        let whole = sub_tier.get_mut(&Subsystem::RoutedExperts);
        if let Some(whole) = whole {
            expert_tiers =
                split_experts(a, shares, moe.experts as usize, whole, &layer_home, hints)?;
            // A router goes where its layer's experts go (RAM for a layer
            // split per expert, or whose experts are on disk).
            if let (Some(experts), true) = (
                sub_tier.get(&Subsystem::RoutedExperts).cloned(),
                sub_tier.contains_key(&Subsystem::Router),
            ) && let Some(router) = sub_tier.get_mut(&Subsystem::Router)
            {
                for (r, e) in router.iter_mut().zip(experts) {
                    if let Some(t) = e {
                        *r = Some(if t == Tier::Disk { Tier::Ram } else { t });
                    }
                }
            }
        }
    }

    // llama.cpp puts the output layer after the last offloaded layer: the last
    // GPU that has layers, or the CPU (the mapped file) if none does.
    let last_gpu = layer_home
        .iter()
        .filter_map(|t| matches!(t, Tier::Gpu(_)).then_some(*t))
        .max();
    let output_default = last_gpu.unwrap_or(Tier::Disk);

    let mut tensors = BTreeMap::new();
    for p in &a.parts {
        let tier = match (p.layer, p.subsystem) {
            (Some(l), s) => sub_tier
                .get(&s)
                .and_then(|v| v[l as usize])
                .unwrap_or(layer_home[l as usize]),
            (None, Subsystem::Embeddings) => intent.embeddings.unwrap_or(Tier::Disk),
            (None, Subsystem::OutputHead) => intent.output.unwrap_or(output_default),
            (None, _) => Tier::Disk,
        };
        tensors.insert(p.name.clone(), tier);
    }

    Ok(Plan {
        layer_home,
        tensors,
        n_ctx: intent.n_ctx,
        expert_cache_bytes: intent.expert_cache_bytes,
        expert_ram_cache_bytes: intent.expert_ram_cache_bytes,
        allow_repack: intent.allow_repack,
        host_node: intent.host_node,
        expert_tiers,
    })
}

/// Layer homes from the layer shares. llama.cpp can only express "the first
/// k layers on the CPU, then a contiguous block per GPU in index order", so
/// shares become counts laid out in that order.
fn homes(a: &Anatomy, intent: &Intent) -> Result<Vec<Tier>, PlanError> {
    if intent.layers.is_empty() {
        return Err(PlanError::NoLayerShares);
    }
    if intent.layers.iter().any(|s| s.tier == Tier::Disk) {
        return Err(PlanError::LayersOnDisk);
    }
    let n = a.layers as usize;
    // Average bytes of what follows a layer home, to turn Bytes into a count.
    let own: Vec<Subsystem> = intent.subsystems.keys().copied().collect();
    let home_bytes: u64 = a
        .parts
        .iter()
        .filter(|p| p.layer.is_some() && !own.contains(&p.subsystem))
        .map(|p| p.bytes)
        .sum();
    let avg = (home_bytes / a.layers.max(1) as u64).max(1);

    let mut counts: Vec<(Tier, usize, bool)> = Vec::new(); // tier, count, is_rest
    let mut fixed = 0usize;
    for s in &intent.layers {
        let c = match s.amount {
            Amount::Fraction(x) => (x * n as f64).round() as usize,
            Amount::Bytes(b) => ((b as f64) / (avg as f64)).round() as usize,
            Amount::Rest => 0,
        };
        fixed = fixed.saturating_add(c);
        counts.push((s.tier, c, s.amount == Amount::Rest));
    }
    let rests = counts.iter().filter(|c| c.2).count();
    if rests > 1 {
        return Err(PlanError::MoreThanOneRest("layers".into()));
    }
    if fixed > n {
        // Rounding of fractions that sum to 1 can overshoot by a layer per share.
        if rests == 0 && fixed - n <= counts.len() {
            trim(&mut counts, fixed - n);
        } else {
            return Err(PlanError::OverCommitted {
                what: "layers".into(),
            });
        }
    } else if rests == 1 {
        let r = counts.iter_mut().find(|c| c.2).unwrap();
        r.1 = n - fixed;
    } else if fixed < n {
        if n - fixed <= counts.len() {
            // rounding slack goes to the biggest share
            counts.iter_mut().max_by_key(|c| c.1).unwrap().1 += n - fixed;
        } else {
            return Err(PlanError::Uncovered {
                what: "layers".into(),
                placed: fixed as u64,
                total: n as u64,
            });
        }
    }

    // Merge duplicate tiers, then lay out: RAM first, then GPUs by index.
    let mut by_tier: BTreeMap<Tier, usize> = BTreeMap::new();
    for (t, c, _) in counts {
        *by_tier.entry(t).or_insert(0) += c;
    }
    let mut order: Vec<(Tier, usize)> = by_tier.into_iter().collect();
    order.sort_by_key(|(t, _)| match t {
        Tier::Ram => (0, 0),
        Tier::Gpu(i) => (1, *i),
        Tier::Disk => (2, 0),
    });
    let mut out = Vec::with_capacity(n);
    for (t, c) in order {
        out.extend(std::iter::repeat_n(t, c));
    }
    debug_assert_eq!(out.len(), n);
    Ok(out)
}

fn trim(counts: &mut [(Tier, usize, bool)], mut excess: usize) {
    while excess > 0 {
        let c = counts.iter_mut().max_by_key(|c| c.1).unwrap();
        c.1 -= 1;
        excess -= 1;
    }
}

/// Assign each layer's part of a subsystem to a tier. `sizes[l]` is the
/// subsystem's bytes in layer l (0 = layer has none). GPUs are filled first,
/// preferring layers homed on that GPU so no cross-device hop is added, then
/// RAM, then disk; a `Rest` share takes what's left.
fn assign(
    sizes: &[u64],
    shares: &[Share],
    home: &[Tier],
    what: &str,
) -> Result<Vec<Option<Tier>>, PlanError> {
    let total: u64 = sizes.iter().sum();
    let mut out: Vec<Option<Tier>> = vec![None; sizes.len()];
    if total == 0 {
        return Ok(out);
    }
    let rests: Vec<&Share> = shares.iter().filter(|s| s.amount == Amount::Rest).collect();
    if rests.len() > 1 {
        return Err(PlanError::MoreThanOneRest(what.into()));
    }
    let target = |s: &Share| match s.amount {
        Amount::Fraction(x) => (x * total as f64) as u64,
        Amount::Bytes(b) => b,
        Amount::Rest => 0,
    };
    let claimed = shares
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(target(s)));
    if claimed > total.saturating_add(total / 1000) {
        return Err(PlanError::OverCommitted { what: what.into() });
    }

    let mut fixed: Vec<&Share> = shares.iter().filter(|s| s.amount != Amount::Rest).collect();
    fixed.sort_by_key(|s| match s.tier {
        Tier::Gpu(i) => (0, i),
        Tier::Ram => (1, 0),
        Tier::Disk => (2, 0),
    });
    let mut got: Vec<u64> = vec![0; fixed.len()];
    for (k, s) in fixed.iter().enumerate() {
        let want = target(s);
        let mut cand: Vec<usize> = (0..sizes.len())
            .filter(|&l| sizes[l] > 0 && out[l].is_none())
            .collect();
        cand.sort_by_key(|&l| (home[l] != s.tier, l));
        for l in cand {
            // take a layer if that brings us closer to the target
            if got[k] + sizes[l] / 2 > want {
                continue;
            }
            out[l] = Some(s.tier);
            got[k] += sizes[l];
        }
    }

    let left: Vec<usize> = (0..sizes.len())
        .filter(|&l| sizes[l] > 0 && out[l].is_none())
        .collect();
    if let Some(r) = rests.first() {
        for l in left {
            out[l] = Some(r.tier);
        }
    } else if !left.is_empty() {
        let left_bytes: u64 = left.iter().map(|&l| sizes[l]).sum();
        // Fractions meant to cover everything leave rounding crumbs; anything
        // more than a layer's worth per share is a real gap.
        let slack = sizes.iter().max().copied().unwrap_or(0) * fixed.len() as u64;
        if left_bytes > slack || fixed.is_empty() {
            return Err(PlanError::Uncovered {
                what: what.into(),
                placed: total - left_bytes,
                total,
            });
        }
        for l in left {
            // most under-filled share takes it
            let k = (0..fixed.len())
                .max_by_key(|&k| target(fixed[k]) as i128 - got[k] as i128)
                .unwrap();
            out[l] = Some(fixed[k].tier);
            got[k] += sizes[l];
        }
    }
    Ok(out)
}

/// Split the routed experts between GPUs, RAM and disk one expert at a time, when
/// the whole-layer result of [`assign`] (`whole`, one tier per layer) is not
/// exact: shares become counts of experts (`Fraction` of all the experts,
/// `Bytes` over the average expert), laid out in layer order, RAM first, the
/// lowest expert numbers first (a rule that keeps tests exact). With `hints`,
/// RAM goes to the experts used most, over all layers: a layer whose experts
/// are all hot ends up whole in RAM, one with none whole on disk, and ties go
/// to the lower layer and expert number (so empty hints give the first
/// rule). GPUs come before RAM in that order, so the hottest experts go to
/// the GPUs (phase 4e: a GPU expert is copied into its GPU's compact stack,
/// whatever the layer's home is). Returns the layers that come out mixed,
/// and puts every other layer's tier into `whole`; a mixed layer's stacks
/// are RAM in `whole` (the resident experts' tier). A layer whose experts
/// are all on one GPU stays whole only when that GPU is the layer's home
/// (`home`); otherwise it is "mixed" with every expert on that GPU.
///
/// Without hints, each GPU's experts come from the layers homed on it first,
/// so no hop between devices is added where one can be avoided.
///
/// When the layers already hold the counts asked for (and a GPU layer is on
/// its own GPU), nothing changes.
fn split_experts(
    a: &Anatomy,
    shares: &[Share],
    n_experts: usize,
    whole: &mut [Option<Tier>],
    home: &[Tier],
    hints: &Hints,
) -> Result<BTreeMap<u32, Vec<Tier>>, PlanError> {
    let what = Subsystem::RoutedExperts.label();
    if n_experts == 0 {
        return Ok(BTreeMap::new());
    }
    let layers: Vec<usize> = (0..whole.len()).filter(|&l| whole[l].is_some()).collect();
    let total = layers.len() * n_experts;
    let total_bytes: u64 = a.layer_bytes(Subsystem::RoutedExperts).iter().sum();
    if total == 0 || total_bytes == 0 {
        return Ok(BTreeMap::new());
    }
    let avg = (total_bytes as f64 / total as f64).max(1.0);
    // float-to-int casts saturate; clamping to the total keeps sums sane
    let count = |s: &Share| {
        match s.amount {
            Amount::Fraction(x) => (x * total as f64).round() as usize,
            Amount::Bytes(b) => (b as f64 / avg).round() as usize,
            Amount::Rest => 0,
        }
        .min(total)
    };
    // one count per tier: GPUs by index, then RAM, then disk
    let mut want: BTreeMap<(u8, u32), (Tier, usize)> = BTreeMap::new();
    let rank = |t: Tier| match t {
        Tier::Gpu(i) => (0, i),
        Tier::Ram => (1, 0),
        Tier::Disk => (2, 0),
    };
    let mut rest = None;
    for s in shares {
        let e = want.entry(rank(s.tier)).or_insert((s.tier, 0));
        if s.amount == Amount::Rest {
            rest = Some(s.tier);
        }
        e.1 = e.1.saturating_add(count(s)).min(total);
    }
    let fixed: usize = want.values().fold(0usize, |acc, v| acc.saturating_add(v.1));
    if fixed > total + shares.len() {
        return Err(PlanError::OverCommitted { what: what.into() });
    }
    let left = total.saturating_sub(fixed);
    match rest {
        Some(t) => want.get_mut(&rank(t)).unwrap().1 += left,
        // rounding crumbs of fractions meant to cover everything
        None if left > 0 && left <= shares.len() => {
            let big = want.values_mut().max_by_key(|v| v.1).unwrap();
            big.1 += left;
        }
        None if left > 0 => {
            return Err(PlanError::Uncovered {
                what: what.into(),
                placed: fixed as u64,
                total: total as u64,
            });
        }
        None => {}
    }
    // does the whole-layer result already have these counts?
    let have = |t: Tier| whole.iter().flatten().filter(|x| **x == t).count() * n_experts;
    // a GPU layer must be homed on its GPU to run as a whole
    let gpu_at_home = whole
        .iter()
        .enumerate()
        .all(|(l, t)| !matches!(t, Some(Tier::Gpu(_))) || *t == home.get(l).copied());
    if hints.is_empty() && gpu_at_home && want.values().all(|(t, c)| have(*t) == *c) {
        return Ok(BTreeMap::new());
    }
    // lay the experts out: GPUs, RAM, then disk, through the layers in order
    let mut slots: Vec<Tier> = Vec::with_capacity(total);
    for (t, c) in want.values() {
        slots.extend(std::iter::repeat_n(*t, *c));
    }
    slots.truncate(total);
    slots.resize(total, Tier::Disk);
    // `slots` are in priority order: the first go to the most used experts
    // (with no hints, the first in layer order)
    let mut order: Vec<usize> = (0..total).collect();
    let mut by_expert: Vec<Option<Tier>> = vec![None; total];
    if hints.is_empty() {
        // first, every GPU takes experts of its own layers
        for &(t, c) in want.values() {
            if !matches!(t, Tier::Gpu(_)) {
                continue;
            }
            let own = (0..total).filter(|&i| home.get(layers[i / n_experts]) == Some(&t));
            for i in own.take(c) {
                by_expert[i] = Some(t);
            }
        }
        for t in by_expert.iter().flatten() {
            if let Some(k) = slots.iter().position(|s| s == t) {
                slots.remove(k);
            }
        }
        order.retain(|&i| by_expert[i].is_none());
    } else {
        let used = |i: usize| hints.use_of(layers[i / n_experts], i % n_experts);
        order.sort_by(|&x, &y| used(y).total_cmp(&used(x)));
    }
    for (slot, &i) in slots.iter().zip(&order) {
        by_expert[i] = Some(*slot);
    }
    let by_expert: Vec<Tier> = by_expert
        .into_iter()
        .map(|t| t.unwrap_or(Tier::Disk))
        .collect();
    let mut mixed = BTreeMap::new();
    for (k, &l) in layers.iter().enumerate() {
        let tiers = &by_expert[k * n_experts..(k + 1) * n_experts];
        let first = tiers[0];
        let at_home = !matches!(first, Tier::Gpu(_)) || home.get(l) == Some(&first);
        if at_home && tiers.iter().all(|t| *t == first) {
            whole[l] = Some(first);
        } else {
            whole[l] = Some(Tier::Ram);
            mixed.insert(l as u32, tiers.to_vec());
        }
    }
    Ok(mixed)
}
