//! Hot experts on GPUs (phase 4e): a layer whose experts are split between
//! compact GPU stacks, RAM and disk gives the same logits as all in RAM.
//! There is no GPU in CI: `Devices::all_cpu` makes every `Place::Cuda(n)` the
//! CPU, so the stacks are built, looked up, remapped and summed by the real
//! code, with a plain loop standing in for candle's fused CUDA kernel.

mod common;

use aie_backend::Token;
use aie_candle::{BatchSeq, Devices, LoadOptions, Model, ModelCode, Place, Placement, predict};
use common::{Kind, Remove, Tweak, serial, tiny_with};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const PROMPT: &str = "The capital of France is a city that many people visit";

fn make(split: Option<u32>) -> Option<Remove> {
    let tweak = Tweak {
        split,
        ..Default::default()
    };
    tiny_with(Kind::Qwen3Moe, Kind::Qwen3Moe.default_vocab(), &tweak).map(Remove)
}

fn load(path: &Path, placement: Option<Placement>) -> Result<Arc<Model>, String> {
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        placement,
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    Model::load(path, &opts).map_err(|e| e.to_string())
}

/// What a layer's experts do: the GPU experts (with their devices) and the
/// cold ones; the rest are in RAM.
#[derive(Clone, Default)]
struct Layer {
    gpu: Vec<(usize, usize)>,
    cold: Vec<usize>,
}

fn placement(layers: &[Layer]) -> Placement {
    let mut p = Placement::single(Place::Cpu);
    for (il, l) in layers.iter().enumerate() {
        if !l.gpu.is_empty() {
            let m: BTreeMap<usize, Place> =
                l.gpu.iter().map(|&(e, d)| (e, Place::Cuda(d))).collect();
            p.gpu_experts.insert(il, m);
        }
        if !l.cold.is_empty() {
            p.cold_experts.insert(il, l.cold.iter().copied().collect());
        }
    }
    p
}

fn logits(model: &Arc<Model>) -> Vec<Vec<f32>> {
    use aie_backend::Model as _;
    let prompt = model.tokenize(PROMPT, true).unwrap();
    let mut session = model.new_session(256);
    let mut out = vec![model.forward_logits(&mut session, &prompt).unwrap()];
    for t in [3, 5, 7] {
        out.push(model.forward_logits(&mut session, &[t as Token]).unwrap());
    }
    out
}

/// Three sequences prefill together, then decode together (one joins late).
fn batched(model: &Arc<Model>) -> Vec<Vec<f32>> {
    let v = model.tokenizer().n_vocab();
    let prompt = |n: usize, salt: usize| -> Vec<Token> {
        (0..n)
            .map(|i| ((i * 7 + salt * 13 + 3) % v) as Token)
            .collect()
    };
    let mut pool = model.new_batch_pool(3 * 256).unwrap();
    let mut seqs = [BatchSeq::new(), BatchSeq::new(), BatchSeq::new()];
    let mut all = vec![];
    let mut feeds: Vec<[Option<Vec<Token>>; 3]> =
        vec![[Some(prompt(5, 0)), Some(prompt(40, 1)), None]];
    for r in 0..4i32 {
        feeds.push([
            Some(vec![3 + r]),
            Some(vec![5 + r]),
            (r == 1).then(|| prompt(9, 2)),
        ]);
    }
    for feed in feeds {
        let mut work: Vec<_> = seqs
            .iter_mut()
            .zip(&feed)
            .filter_map(|(s, t)| t.as_ref().map(|t| (s, t.as_slice(), true)))
            .collect();
        for l in model.forward_batch_logits(&mut pool, &mut work).unwrap() {
            all.push(l.expect("logits"));
        }
    }
    all
}

/// Logits that differ only by the order floating-point sums are made in.
fn assert_close(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.len(), w.len(), "{what}");
        let scale = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        for (a, b) in g.iter().zip(w) {
            assert!((a - b).abs() <= 2e-3 * scale, "{what}: {a} vs {b}");
        }
    }
}

#[test]
fn gpu_experts_give_the_logits_of_all_in_ram() {
    let _serial = serial();
    let Some(file) = make(None) else { return };
    let ram = load(&file.0, None).unwrap();
    let cfg = ram.config().clone();
    let (want, want_batched) = (logits(&ram), batched(&ram));
    let n = cfg.n_expert;
    let each = |l: Layer| vec![l; cfg.n_layer];
    let cases: Vec<(&str, Vec<Layer>)> = vec![
        (
            "one on a GPU",
            each(Layer {
                gpu: vec![(0, 0)],
                ..Default::default()
            }),
        ),
        (
            "lower half on a GPU",
            each(Layer {
                gpu: (0..n / 2).map(|e| (e, 0)).collect(),
                ..Default::default()
            }),
        ),
        (
            "all but one on a GPU",
            each(Layer {
                gpu: (1..n).map(|e| (e, 0)).collect(),
                ..Default::default()
            }),
        ),
        (
            "all on a GPU",
            each(Layer {
                gpu: (0..n).map(|e| (e, 0)).collect(),
                ..Default::default()
            }),
        ),
        (
            "split over two GPUs",
            each(Layer {
                gpu: (0..n).step_by(2).map(|e| (e, e % 4 / 2)).collect(),
                ..Default::default()
            }),
        ),
        (
            "two GPUs, RAM and cold",
            each(Layer {
                gpu: vec![(0, 0), (1, 1), (2, 0)],
                cold: (n - 3..n).collect(),
            }),
        ),
        (
            "different in each layer",
            (0..cfg.n_layer)
                .map(|il| Layer {
                    gpu: (0..n)
                        .filter(|e| (e + il) % 3 == 0)
                        .map(|e| (e, il % 2))
                        .collect(),
                    cold: (0..n).filter(|e| (e + il) % 3 == 1).collect(),
                })
                .collect(),
        ),
    ];
    for (what, layers) in &cases {
        let model = load(&file.0, Some(placement(layers))).unwrap();
        assert_close(&logits(&model), &want, what);
        assert_close(&batched(&model), &want_batched, &format!("{what}: batched"));
    }
}

#[test]
fn gpu_experts_are_counted_on_their_device_and_the_dry_run_agrees() {
    let _serial = serial();
    let Some(file) = make(Some(2)) else { return };
    let ram = load(&file.0, None).unwrap();
    let cfg = ram.config().clone();
    let shards = aie_gguf::open_shards(&file.0, true).unwrap();
    let exps: u64 = shards
        .iter()
        .flat_map(|s| &s.gguf.tensors)
        .filter(|t| t.name.contains("_exps."))
        .map(|t| t.size)
        .sum();
    let n = cfg.n_expert;
    let per_expert = exps / (cfg.n_layer * n) as u64;
    let layer = Layer {
        gpu: vec![(0, 0), (1, 1), (2, 1)],
        cold: vec![n - 1],
    };
    let p = placement(&vec![layer; cfg.n_layer]);
    let model = load(&file.0, Some(p.clone())).unwrap();
    let a = model.allocated();
    let layers = cfg.n_layer as u64;
    assert_eq!(a.weights[&Place::Cuda(0)], per_expert * layers);
    assert_eq!(a.weights[&Place::Cuda(1)], per_expert * 2 * layers);
    assert_eq!(a.disk, per_expert * layers);
    // every byte is somewhere: GPU + RAM + disk = the all-RAM model's RAM
    assert_eq!(
        a.weights[&Place::Cuda(0)] + a.weights[&Place::Cuda(1)] + a.weights[&Place::Cpu] + a.disk,
        ram.allocated().weights[&Place::Cpu]
    );
    assert_eq!(&predict(&cfg, &shards, &p), a);
}

#[test]
fn invalid_gpu_expert_placements_are_refused() {
    let _serial = serial();
    let Some(file) = make(None) else { return };
    let cfg = load(&file.0, None).unwrap().config().clone();
    let refused = |layers: Vec<Layer>| {
        load(&file.0, Some(placement(&layers)))
            .err()
            .expect("refused")
    };
    let each = |l: Layer| vec![l; cfg.n_layer];
    // an expert the layer does not have
    let e = refused(each(Layer {
        gpu: vec![(cfg.n_expert, 0)],
        ..Default::default()
    }));
    assert!(e.contains("expert"), "{e}");
    // on a GPU and cold
    let e = refused(each(Layer {
        gpu: vec![(1, 0)],
        cold: vec![1],
    }));
    assert!(e.contains("both on a GPU and cold"), "{e}");
    // a layer that does not exist
    let mut p = Placement::single(Place::Cpu);
    p.gpu_experts
        .insert(cfg.n_layer, [(0, Place::Cuda(0))].into());
    assert!(load(&file.0, Some(p)).is_err());
    // a "GPU" expert on the CPU
    let mut p = Placement::single(Place::Cpu);
    p.gpu_experts.insert(0, [(0, Place::Cpu)].into());
    assert!(load(&file.0, Some(p)).is_err());
}
