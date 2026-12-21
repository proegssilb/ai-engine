//! The `moe_shared` block (routed experts plus the gated shared expert) of
//! tiny-qwen4, alone, against transformers' goldens: every layer, the prefill
//! and the decode steps, and with the routed experts placed away from their
//! layer (hybrid placement, the GPU stood in for by the CPU).

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::Token;
use aie_candle::{Devices, LoadOptions, Model, Place, Placement};
use common::serial;
use goldens::{Goldens, Tol, compare};
use std::sync::Arc;

/// Measured worst: ~2e-7 (the sums run in a different order than transformers').
const TOL: Tol = Tol::new(1e-5, 1e-4);

fn goldens() -> Goldens {
    Goldens::load(&goldens::dir().join("tiny-qwen4.goldens.safetensors"))
}

fn tokens(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

fn vec(t: &candle_core::Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

/// Check the golden routing is what we implement: softmax over all
/// experts, the best `k` (lowest index first on a tie), weights renormalized
/// to sum to 1. The block's own routing is then pinned by the output match.
fn check_golden_routing(g: &Goldens, prefix: &str, il: usize, n: usize) {
    let logits = g.f32(&format!("{prefix}layer.{il}.moe.router_logits"));
    let w = g.f32(&format!("{prefix}layer.{il}.moe.topk_weights"));
    let idx = g.i64(&format!("{prefix}layer.{il}.moe.topk_idx"));
    let (n_expert, k) = (logits.len() / n, w.len() / n);
    for t in 0..n {
        let l = &logits[t * n_expert..(t + 1) * n_expert];
        let max = l.iter().copied().fold(f32::MIN, f32::max);
        let p: Vec<f32> = l.iter().map(|v| (v - max).exp()).collect();
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        let sum: f32 = order[..k].iter().map(|&e| p[e]).sum();
        for j in 0..k {
            assert_eq!(idx[t * k + j], order[j] as i64, "{prefix}{il} token {t}");
            let want = p[order[j]] / sum;
            assert!((w[t * k + j] - want).abs() < 1e-5, "{prefix}{il} token {t}");
        }
    }
}

/// Run every layer's MoE block on the golden prefill and decode inputs;
/// returns the largest absolute difference seen.
fn run_all_layers(model: &Arc<Model>, g: &Goldens, label: &str) -> f32 {
    let prefill = tokens(g, "input_ids.prefill");
    let decode = tokens(g, "input_ids.decode");
    let mut session = model.block_session(64).unwrap();
    let mut worst = 0f32;
    for (il, kinds) in model.layer_kinds().iter().enumerate() {
        let sub = kinds.iter().position(|k| *k == "moe_shared").unwrap();
        let mut steps: Vec<(String, Vec<Token>)> = vec![("prefill.".into(), prefill.clone())];
        steps.extend(
            decode
                .iter()
                .enumerate()
                .map(|(s, &t)| (format!("decode.{s}."), vec![t])),
        );
        for (prefix, toks) in steps {
            check_golden_routing(g, &prefix, il, toks.len());
            let x = g.rows(&format!("{prefix}layer.{il}.mlp_hc.pre"), 0, toks.len());
            let y = vec(&session.run(il, sub, &x, &toks).unwrap());
            let r = compare(
                &format!("{label} {prefix}layer {il} moe"),
                &y,
                &g.f32(&format!("{prefix}layer.{il}.moe.out")),
                TOL,
            );
            worst = worst.max(r.max_abs);
        }
    }
    eprintln!("{label}: largest abs diff {worst:.3e}");
    worst
}

#[test]
fn every_layers_moe_block_matches_transformers() {
    let _serial = serial();
    let g = goldens();
    let path = goldens::dir().join("tiny-qwen4.gguf");
    let model = Model::load(&path, &LoadOptions::with_threads(2)).unwrap();
    run_all_layers(&model, &g, "tiny-qwen4");
}

/// Layers on a (stand-in) GPU with their routed experts in RAM: the rows go
/// to the experts' place and back, and the answer is the same.
#[test]
fn routed_experts_in_ram_under_a_gpu_layer_match_transformers() {
    let _serial = serial();
    let g = goldens();
    let path = goldens::dir().join("tiny-qwen4.gguf");
    let gpu = Place::Cuda(0);
    let mut p = Placement::single(gpu);
    p.layer_home = vec![gpu; 4];
    p.by_tensor.insert("token_embd.weight".into(), Place::Cpu);
    for il in 0..4 {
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
    let mut opts = LoadOptions::with_threads(2);
    opts.devices = Devices::all_cpu();
    opts.placement = Some(p);
    let model = Model::load(&path, &opts).unwrap();
    let before = model.transfers();
    run_all_layers(&model, &g, "tiny-qwen4 hybrid");
    // each run moved rows to the experts' place and back
    assert!(model.transfers() > before);
}
