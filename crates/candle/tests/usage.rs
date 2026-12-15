//! Which experts the router picks (phase 4d): the engine counts them, a
//! placement made from the counts keeps the experts the model really uses in
//! RAM, and nothing about which experts are resident changes the logits.
//! Tiny `qwen3moe` models on the CPU.

mod common;

use aie_backend::{Model as _, Token};
use aie_candle::{Devices, LoadOptions, Model, ModelCode, Place, Placement};
use common::{Kind, Remove, Tweak, serial, tiny_with};
use std::path::Path;
use std::sync::Arc;

const PROMPT: &str = "The capital of France is a city that many people visit";

fn make() -> Option<Remove> {
    tiny_with(
        Kind::Qwen3Moe,
        Kind::Qwen3Moe.default_vocab(),
        &Tweak::default(),
    )
    .map(Remove)
}

fn load_with(
    path: &Path,
    placement: Option<Placement>,
    f: impl Fn(&mut LoadOptions),
) -> Arc<Model> {
    let mut opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        placement,
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    f(&mut opts);
    Model::load(path, &opts).expect("tiny model loads")
}

fn load(path: &Path, placement: Option<Placement>) -> Arc<Model> {
    load_with(path, placement, |_| {})
}

/// The prompt, then a few tokens one at a time: what a chat looks like.
fn run(model: &Arc<Model>) -> Vec<Vec<f32>> {
    let prompt = model.tokenize(PROMPT, true).unwrap();
    let mut session = model.new_session(256);
    let mut out = vec![model.forward_logits(&mut session, &prompt).unwrap()];
    for t in [3, 5, 7, 11, 13, 17, 19, 23] {
        out.push(model.forward_logits(&mut session, &[t as Token]).unwrap());
    }
    out
}

/// Per layer, the `n` experts with the highest counts (`most`) or lowest.
fn pick(counts: &[Vec<f32>], n: usize, most: bool) -> Vec<Vec<usize>> {
    counts
        .iter()
        .map(|row| {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            if !most {
                order.reverse();
            }
            order.truncate(n);
            order
        })
        .collect()
}

/// A placement with `resident[layer]` in RAM and every other expert cold.
fn resident_only(counts: &[Vec<f32>], resident: &[Vec<usize>]) -> Placement {
    let mut p = Placement::single(Place::Cpu);
    for (il, row) in counts.iter().enumerate() {
        let cold = (0..row.len())
            .filter(|e| !resident[il].contains(e))
            .collect();
        p.cold_experts.insert(il, cold);
    }
    p
}

#[test]
fn the_engine_counts_the_experts_each_step_picks() {
    let _serial = serial();
    let Some(file) = make() else { return };
    let model = load(&file.0, None);
    let cfg = model.config().clone();
    let u = model.routing_usage().expect("an MoE model counts");
    assert_eq!(u.counts.len(), cfg.n_layer);
    assert!(u.counts.iter().all(|r| r.len() == cfg.n_expert));
    assert_eq!((u.steps, u.counts.iter().flatten().sum::<f32>()), (0, 0.0));
    run(&model);
    let u = model.routing_usage().unwrap();
    // 1 prompt step + 8 tokens, and a step counts each expert it used once:
    // between 1 and n_expert_used... up to all experts for the prompt
    assert_eq!(u.steps, 9);
    for row in &u.counts {
        let total: f32 = row.iter().sum();
        assert!(
            total >= 9.0 * cfg.n_expert_used as f32 && total <= 9.0 * cfg.n_expert as f32,
            "{row:?}"
        );
        assert!(row.iter().all(|c| *c <= 9.0));
    }
    // the placement does not change what the router picks
    let on_disk = {
        let mut p = Placement::single(Place::Cpu);
        for il in 0..cfg.n_layer {
            for n in ["gate", "up", "down"] {
                p.on_disk.insert(format!("blk.{il}.ffn_{n}_exps.weight"));
            }
        }
        load(&file.0, Some(p))
    };
    run(&on_disk);
    assert_eq!(on_disk.routing_usage().unwrap().counts, u.counts);
    // a dense model has nothing to count
    if let Some(dense) = tiny_with(Kind::Qwen3, Kind::Qwen3.default_vocab(), &Tweak::default()) {
        let dense = Remove(dense);
        assert!(load(&dense.0, None).routing_usage().is_none());
    }
}

#[test]
fn counts_decay_with_the_halflife_and_start_from_a_seed() {
    let _serial = serial();
    let Some(file) = make() else { return };
    let plain = load(&file.0, None);
    run(&plain);
    let counts = plain.routing_usage().unwrap().counts;
    // a halflife of 3 steps: the counts are well below the undecayed ones
    let fading = load_with(&file.0, None, |o| o.usage_halflife = 3);
    run(&fading);
    let faded = fading.routing_usage().unwrap();
    assert_eq!(faded.halflife, 3);
    let (a, b): (f32, f32) = (
        counts.iter().flatten().sum(),
        faded.counts.iter().flatten().sum(),
    );
    assert!(b < a, "{b} {a}");
    // a seed is where the counts start (and no steps are counted for it)
    let seeded = load_with(&file.0, None, |o| o.usage_seed = Some(counts.clone()));
    let s = seeded.routing_usage().unwrap();
    assert_eq!((s.counts, s.steps), (counts.clone(), 0));
    // a seed of the wrong shape is ignored, not a crash
    let odd = load_with(&file.0, None, |o| o.usage_seed = Some(vec![vec![1.0; 3]]));
    assert_eq!(
        odd.routing_usage().unwrap().counts,
        vec![vec![0.0; counts[0].len()]; counts.len()]
    );
}

#[test]
fn hot_experts_resident_read_fewer_bytes_with_the_same_logits() {
    let _serial = serial();
    let Some(file) = make() else { return };
    let ram = load(&file.0, None);
    let want = run(&ram);
    let counts = ram.routing_usage().unwrap().counts;
    let half = ram.config().n_expert / 2;
    let hot = resident_only(&counts, &pick(&counts, half, true));
    let cold = resident_only(&counts, &pick(&counts, half, false));
    let (hot, cold) = (load(&file.0, Some(hot)), load(&file.0, Some(cold)));
    // the same run again, as a second session of the same use
    assert_eq!(run(&hot), want, "hot experts resident");
    assert_eq!(run(&cold), want, "cold experts resident");
    let (h, c) = (hot.expert_cache_stats(), cold.expert_cache_stats());
    assert!(h.bytes_read < c.bytes_read, "hot {h:?} vs cold {c:?}");
    // and both are placed the same: the same bytes in RAM and on disk
    assert_eq!(hot.allocated(), cold.allocated());
}

#[test]
fn a_tiny_cache_that_admits_by_use_never_changes_the_logits() {
    let _serial = serial();
    let Some(file) = make() else { return };
    let want = run(&load(&file.0, None));
    let mut p = Placement::single(Place::Cpu);
    let cfg = load(&file.0, None).config().clone();
    for il in 0..cfg.n_layer {
        for n in ["gate", "up", "down"] {
            p.on_disk.insert(format!("blk.{il}.ffn_{n}_exps.weight"));
        }
    }
    let one = {
        let probe = load(&file.0, Some(p.clone()));
        probe.allocated().disk_expert_bytes()
    };
    // room for a few matrices: most reads compete for a place
    for budget in [one, 3 * one, 10 * one] {
        let model = load_with(&file.0, Some(p.clone()), |o| {
            o.expert_ram_cache_bytes = budget
        });
        assert_eq!(run(&model), want, "budget {budget}");
        assert_eq!(run(&model), want, "budget {budget}, again");
        let s = model.expert_cache_stats();
        assert!(s.resident_bytes <= budget, "{s:?}");
    }
}
