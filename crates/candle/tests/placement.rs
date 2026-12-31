//! Split GGUF files, per-tensor placement and memory accounting, on tiny
//! models. No llama.cpp is run (only its test vocabularies are read).
//!
//! There is no GPU in CI. [`Devices::all_cpu`] maps every place, `Cuda(n)`
//! included, to the CPU device, so a model "placed on two GPUs" still runs
//! all the code that moves a hidden state between devices and keeps a table
//! of rotations per device, and its logits must equal the single-device
//! ones bit for bit.

mod common;

use aie_backend::{Model as _, Token};
use aie_candle::{Allocated, Config, Devices, LoadOptions, Model, ModelCode, Place, Placement};
use common::{Kind, Remove, Tweak, serial, tiny_with};
use std::path::Path;
use std::sync::Arc;

const PROMPT: &str = "The capital of France is a city that many people visit";

fn make(kind: Kind, split: Option<u32>) -> Remove {
    let tweak = Tweak {
        split,
        ..Default::default()
    };
    Remove(tiny_with(kind, kind.default_vocab(), &tweak).expect("vocabulary file"))
}

fn options(placement: Option<Placement>, code: Option<ModelCode>) -> LoadOptions {
    LoadOptions {
        model_code: code,
        placement,
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    }
}

fn load(path: &Path, placement: Option<Placement>, code: Option<ModelCode>) -> Arc<Model> {
    Model::load(path, &options(placement, code)).expect("tiny model loads")
}

/// The logits after the prompt and after three more tokens, one by one:
/// the first run fills the cache, the others read it back.
fn logits(model: &Arc<Model>) -> Vec<Vec<f32>> {
    let prompt = model.tokenize(PROMPT, true).unwrap();
    let mut session = model.new_session(256);
    let mut out = vec![model.forward_logits(&mut session, &prompt).unwrap()];
    for t in [3, 5, 7] {
        out.push(model.forward_logits(&mut session, &[t as Token]).unwrap());
    }
    out
}

/// Layers alternate between two "GPUs"; the embeddings stay on the CPU; the
/// output head goes where `out` says (the last layer's home by default).
fn mixed(cfg: &Config, out: Option<Place>) -> Placement {
    let homes: Vec<Place> = (0..cfg.n_layer).map(|i| Place::Cuda(i % 2)).collect();
    let out = out.unwrap_or(homes[cfg.n_layer - 1]);
    let mut p = Placement::single(Place::Cpu);
    p.by_tensor.insert("output_norm.weight".into(), out);
    p.by_tensor.insert("output.weight".into(), out);
    p.layer_home = homes;
    p
}

/// What `mixed` should cost in moves of the hidden state, per forward pass:
/// one for every change of place from the embeddings to the output head,
/// and one more to bring the logits to the CPU unless they are there.
fn expected_moves(p: &Placement) -> usize {
    let mut at = Place::Cpu;
    let mut moves = 0;
    for h in &p.layer_home {
        moves += usize::from(*h != at);
        at = *h;
    }
    let out = p.of("output_norm.weight");
    moves += usize::from(out != at);
    moves + usize::from(out != Place::Cpu)
}

#[test]
fn a_split_model_gives_the_same_logits_as_the_whole_one() {
    let _serial = serial();
    for kind in Kind::ALL {
        let whole = make(kind, None);
        let split = make(kind, Some(3));
        assert!(split.0.to_str().unwrap().ends_with("-00001-of-00003.gguf"));
        let a = load(&whole.0, None, Some(ModelCode::Own));
        let b = load(&split.0, None, Some(ModelCode::Own));
        assert_eq!(logits(&a), logits(&b), "{kind:?}");
        assert_eq!(a.allocated(), b.allocated(), "{kind:?}");
    }
}

#[test]
fn split_files_take_our_own_model_code_and_upstream_cannot_have_them() {
    let _serial = serial();
    let whole = make(Kind::Qwen3, None);
    let split = make(Kind::Qwen3, Some(2));
    assert_eq!(load(&whole.0, None, None).model_code(), ModelCode::Own);
    assert_eq!(load(&split.0, None, None).model_code(), ModelCode::Own);
    let e = Model::load(&split.0, &options(None, Some(ModelCode::Upstream)))
        .err()
        .expect("upstream can't read a split model");
    assert!(e.0.contains("one file on one device"), "{e}");

    // the same goes for a model on several devices
    let cfg = load(&whole.0, None, None).config().clone();
    let e = Model::load(
        &whole.0,
        &options(Some(mixed(&cfg, None)), Some(ModelCode::Upstream)),
    )
    .err()
    .expect("upstream can't use two devices");
    assert!(e.0.contains("several devices"), "{e}");
    let on_two = load(&whole.0, Some(mixed(&cfg, None)), None);
    assert_eq!(on_two.model_code(), ModelCode::Own);
}

#[test]
fn layers_on_different_places_give_the_same_logits_as_one_place() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Llama, Kind::Gemma3, Kind::Gemma3Scaled] {
        let file = make(kind, None);
        let one = load(&file.0, None, Some(ModelCode::Own));
        let want = logits(&one);
        assert_eq!(one.transfers(), 0);
        let cfg = one.config().clone();

        // the output head on the last layer's place, on the first one's,
        // and on the CPU (where the logits need no move)
        for out in [None, Some(Place::Cuda(0)), Some(Place::Cpu)] {
            let placement = mixed(&cfg, out);
            let model = load(&file.0, Some(placement.clone()), None);
            assert_eq!(logits(&model), want, "{kind:?} output on {out:?}");
            // four forward passes ran
            assert_eq!(
                model.transfers(),
                4 * expected_moves(&placement),
                "{kind:?} output on {out:?}"
            );
        }
    }
}

#[test]
fn a_layer_cannot_be_split_across_places() {
    let _serial = serial();
    let file = make(Kind::Qwen3, None);
    let cfg = load(&file.0, None, None).config().clone();
    let mut p = mixed(&cfg, None);
    p.by_tensor
        .insert("blk.1.ffn_down.weight".into(), Place::Cpu);
    let e = Model::load(&file.0, &options(Some(p), None)).err().unwrap();
    assert!(
        e.0.contains("layer 1") && e.0.contains("must all be on its home"),
        "{e}"
    );
}

#[test]
fn experts_on_cpu_layers_are_the_same_whatever_the_place_of_other_layers() {
    let _serial = serial();
    let file = make(Kind::Qwen3Moe, None);
    let one = load(&file.0, None, Some(ModelCode::Own));
    let want = logits(&one);
    let cfg = one.config().clone();
    // With the stand-in devices a "GPU" layer is a CPU device, so its experts
    // run the CPU way: the layer split itself must not change a logit. (The
    // fused CUDA kernel is checked on a machine with a GPU; see
    // scripts/vm-candle-cuda.sh.)
    let model = load(&file.0, Some(mixed(&cfg, None)), None);
    assert_eq!(logits(&model), want);
    // split files on the CPU are the same as whole
    let split = make(Kind::Qwen3Moe, Some(4));
    assert_eq!(logits(&load(&split.0, None, None)), want);
}

/// Every layer homed on a "GPU", the attention there, and the routers and
/// experts of the layers in `hybrid` in RAM. Embeddings and output as in
/// `mixed`, on the CPU.
fn hybrid(cfg: &Config, hybrid: impl Fn(usize) -> bool) -> Placement {
    let mut p = Placement::single(Place::Cpu);
    p.layer_home = vec![Place::Cuda(0); cfg.n_layer];
    for il in (0..cfg.n_layer).filter(|il| hybrid(*il)) {
        for n in [
            "ffn_gate_inp",
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
        ] {
            p.by_tensor
                .insert(format!("blk.{il}.{n}.weight"), Place::Cpu);
        }
    }
    p
}

#[test]
fn experts_in_ram_under_gpu_attention_give_the_same_logits_and_two_moves_per_layer() {
    let _serial = serial();
    let file = make(Kind::Qwen3Moe, None);
    let one = load(&file.0, None, Some(ModelCode::Own));
    let want = logits(&one);
    let cfg = one.config().clone();
    // every layer, then only the odd ones
    for (name, on) in [("all", true), ("odd", false)] {
        let p = hybrid(&cfg, |il| on || il % 2 == 1);
        let model = load(&file.0, Some(p.clone()), None);
        assert_eq!(logits(&model), want, "{name}");
        let n_hybrid = (0..cfg.n_layer).filter(|il| on || il % 2 == 1).count();
        // embeddings on the CPU -> first layer, last layer's output on the
        // GPU -> logits on the CPU (the output head is on the CPU here, so
        // the hidden state moves back to it once): three boundary moves, and
        // two per hybrid layer (input out, result back)
        let boundary = 1 + 1;
        assert_eq!(
            model.transfers(),
            4 * (boundary + 2 * n_hybrid),
            "{name}: {} layers",
            cfg.n_layer
        );
        // the experts and routers are counted in RAM, attention on the GPU
        let w = &model.allocated().weights;
        assert!(w[&Place::Cuda(0)] > 0 && w[&Place::Cpu] > 0, "{w:?}");
        assert_eq!(
            *w,
            expected_weights(&file.0, &p),
            "{name}: loaded vs summed"
        );
        // The dry run agrees when every router is in RAM. With a router on
        // a "GPU" the stand-in still builds the CPU experts, which keep a host
        // copy that a real fused kernel would not, so only `all` can compare.
        if on {
            let shards = aie_gguf::open_shards(&file.0, true).unwrap();
            assert_eq!(*w, aie_candle::predict(&cfg, &shards, &p).weights);
        }
    }
}

#[test]
fn experts_may_not_leave_a_gpu_for_another_gpu_or_part_of_them_stay() {
    let _serial = serial();
    let file = make(Kind::Qwen3Moe, None);
    let cfg = load(&file.0, None, None).config().clone();
    let mut p = hybrid(&cfg, |il| il == 0);
    p.by_tensor
        .insert("blk.0.ffn_up_exps.weight".into(), Place::Cuda(0));
    let e = Model::load(&file.0, &options(Some(p), None)).err().unwrap();
    assert!(e.0.contains("must share a place"), "{e}");
    let mut p = hybrid(&cfg, |_| false);
    for n in [
        "ffn_gate_inp",
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
    ] {
        p.by_tensor
            .insert(format!("blk.0.{n}.weight"), Place::Cuda(1));
    }
    let e = Model::load(&file.0, &options(Some(p), None)).err().unwrap();
    assert!(e.0.contains("only be away from their layer in RAM"), "{e}");
}

#[test]
fn a_cuda_place_without_a_gpu_is_an_error_not_a_crash() {
    let _serial = serial();
    let file = make(Kind::Qwen3, None);
    let cfg = load(&file.0, None, None).config().clone();
    let opts = LoadOptions {
        devices: Devices::new(),
        placement: Some(mixed(&cfg, None)),
        ..LoadOptions::with_threads(2)
    };
    #[cfg(not(feature = "cuda"))]
    assert!(Model::load(&file.0, &opts).is_err());
    #[cfg(feature = "cuda")]
    let _ = opts;
}

/// What the tensors of a tiny model add up to on each place: every tensor
/// costs its size in the file (the tiny models are f32, so norms cost the
/// same), plus the router's host copy and the embeddings again for a tied
/// head on another place.
fn expected_weights(path: &Path, p: &Placement) -> std::collections::BTreeMap<Place, u64> {
    let shards = aie_gguf::open_shards(path, true).unwrap();
    let mut m = std::collections::BTreeMap::new();
    let mut add = |place, bytes| *m.entry(place).or_insert(0u64) += bytes;
    let (mut tied, mut embd) = (true, None);
    for t in shards.iter().flat_map(|s| &s.gguf.tensors) {
        add(p.of(&t.name), t.size);
        if t.name.ends_with("ffn_gate_inp.weight") {
            add(Place::Cpu, t.size);
        }
        tied &= t.name != "output.weight";
        if t.name == "token_embd.weight" {
            embd = Some(t);
        }
    }
    if let Some(t) = embd.filter(|_| tied) {
        let out = p.of("output_norm.weight");
        if matches!(t.ty.name(), Some("f32" | "f16" | "bf16")) {
            // candle multiplies a float matrix as an f32 tensor of its own
            add(out, 4 * t.elements());
        } else if out != p.of("token_embd.weight") {
            add(out, t.size);
        }
    }
    m
}

#[test]
fn accounting_is_the_sum_of_the_tensors_and_the_dry_run_agrees() {
    let _serial = serial();
    for kind in Kind::ALL {
        let file = make(kind, Some(2));
        let one = load(&file.0, None, None);
        let cfg = one.config().clone();
        let mut placements = vec![Placement::single(Place::Cpu)];
        // (the experts' layers run on the CPU only: with the stand-in devices
        // a router "placed" on a GPU still keeps its host copy in RAM, which
        // `predict`, knowing no devices, cannot see)
        if !matches!(kind, Kind::Qwen3Moe | Kind::Flint) {
            placements.push(mixed(&cfg, None));
            placements.push(mixed(&cfg, Some(Place::Cuda(0))));
        }
        for p in placements {
            let model = load(&file.0, Some(p.clone()), None);
            let a: &Allocated = model.allocated();
            assert_eq!(a.weights, expected_weights(&file.0, &p), "{kind:?}");

            // the dry run: header tables only, no weights read
            let shards = aie_gguf::open_shards(&file.0, true).unwrap();
            assert_eq!(&aie_candle::predict(&cfg, &shards, &p), a, "{kind:?}");

            // KV: keys and values of every layer on the layer's place, f32 on
            // the CPU and f16 on a GPU
            let per_layer = (2 * cfg.n_head_kv * cfg.head_dim * 4) as u64;
            let elems = |p: Place| if p == Place::Cpu { 4 } else { 2 };
            assert_eq!(
                a.kv_per_token.values().sum::<u64>(),
                (0..cfg.n_layer)
                    .map(|il| per_layer / 4 * elems(p.home(il)))
                    .sum::<u64>()
            );
            for il in 0..cfg.n_layer {
                assert!(a.kv_per_token.contains_key(&p.home(il)));
            }
            assert_eq!(
                // the pool is whole blocks of 16 tokens
                a.kv_pool_bytes(10).values().sum::<u64>(),
                16 * a.kv_per_token.values().sum::<u64>()
            );
        }
    }
}

#[test]
fn scratch_estimate_grows_with_the_context() {
    let _serial = serial();
    let file = make(Kind::Qwen3, None);
    let cfg = load(&file.0, None, None).config().clone();
    let small = aie_candle::scratch_bytes(&cfg, 128, 512, false);
    let big = aie_candle::scratch_bytes(&cfg, 4096, 512, false);
    assert!(small > 0 && big > small);
}

#[test]
fn an_output_head_left_off_the_map_must_still_be_with_the_output_norm() {
    let _serial = serial();
    let file = make(Kind::Qwen3, None);
    let cfg = load(&file.0, None, None).config().clone();
    let mut p = mixed(&cfg, Some(Place::Cuda(1)));
    // the head falls back to the default place (the CPU), the norm is on CUDA1
    p.by_tensor.remove("output.weight");
    let e = Model::load(&file.0, &options(Some(p), None)).err().unwrap();
    assert!(e.0.contains("output.weight is placed on CPU"), "{e}");
}
