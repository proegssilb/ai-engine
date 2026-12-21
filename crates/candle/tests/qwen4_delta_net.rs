//! Qwen4's gated DeltaNet block (milestone 2b) against the goldens: for every
//! DeltaNet layer of tiny-qwen4, the block alone is fed the hyper-connection's
//! mixed input (`attn_hc.pre`) and must give `mixer.out`, for the prefill and
//! then for each decode step on the same session (so the conv history and the
//! recurrent matrix carry over).

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::Token;
use aie_candle::{LoadOptions, Model};
use common::serial;
use goldens::{Goldens, Tol, compare};

/// Both sides are f32; they differ by the order of float additions only.
const TOL: Tol = Tol::new(1e-5, 1e-4);

fn tokens(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

#[test]
fn tiny_qwen4_delta_net_blocks_match_transformers() {
    let _serial = serial();
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2)).unwrap();
    let prefill = tokens(&g, "input_ids.prefill");
    let decode = tokens(&g, "input_ids.decode");
    let mut checked = 0;
    for (layer, kinds) in model.layer_kinds().iter().enumerate() {
        // the block's index among the layer's sublayers (PLE comes first)
        let Some(sub) = kinds.iter().position(|k| *k == "delta_net") else {
            continue;
        };
        let mut session = model.block_session(64).unwrap();
        let mut run = |prefix: &str, toks: &[Token]| {
            let x = g.rows(&format!("{prefix}layer.{layer}.attn_hc.pre"), 0, toks.len());
            let y = session.run(layer, sub, &x, toks).unwrap();
            let ours: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
            compare(
                &format!("tiny-qwen4 {prefix}layer {layer} delta_net"),
                &ours,
                &g.f32(&format!("{prefix}layer.{layer}.mixer.out")),
                TOL,
            );
        };
        run("prefill.", &prefill);
        for (s, &t) in decode.iter().enumerate() {
            run(&format!("decode.{s}."), &[t]);
        }
        checked += 1;
    }
    assert!(checked > 0, "tiny-qwen4 has DeltaNet layers");
}

/// Running the rows in pieces gives the same output as running them at once:
/// the state carried between calls is the whole story of the past. (Two
/// sequences in one batch are handled by calling the same per-sequence math
/// on each one's rows with its own state, which the unit tests in
/// `delta_net.rs` check.)
#[test]
fn delta_net_in_pieces_equals_all_at_once() {
    let _serial = serial();
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2)).unwrap();
    let toks = tokens(&g, "input_ids.prefill");
    let layer = model
        .layer_kinds()
        .iter()
        .position(|k| k.contains(&"delta_net"))
        .unwrap();
    let sub = model.layer_kinds()[layer]
        .iter()
        .position(|k| *k == "delta_net")
        .unwrap();
    let x = g.rows(&format!("prefill.layer.{layer}.attn_hc.pre"), 0, toks.len());
    let all = {
        let mut s = model.block_session(64).unwrap();
        s.run(layer, sub, &x, &toks).unwrap()
    };
    let mut s = model.block_session(64).unwrap();
    let mut pieces = Vec::new();
    for (start, n) in [(0, 1), (1, 7), (8, toks.len() - 8)] {
        let xp = x.narrow(0, start, n).unwrap().contiguous().unwrap();
        pieces.push(s.run(layer, sub, &xp, &toks[start..start + n]).unwrap());
    }
    let pieces = candle_core::Tensor::cat(&pieces, 0).unwrap();
    let flat =
        |t: &candle_core::Tensor| -> Vec<f32> { t.flatten_all().unwrap().to_vec1().unwrap() };
    compare(
        "pieces vs all",
        &flat(&pieces),
        &flat(&all),
        Tol::new(1e-5, 1e-4),
    );
}
