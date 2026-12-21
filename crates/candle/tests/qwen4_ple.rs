//! `qwen4exp` PLE block (milestone 2e) against the goldens of tiny-qwen4:
//! layer 1, alone, fed the golden layer input (the full residual, 4 streams)
//! and the token ids. The prefill holds an end-of-text token (position 20)
//! that cuts the n-gram window; the decode steps continue from the prefill's
//! state (the convolution's history, the previous token ids).

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::Token;
use aie_candle::{BlockSession, LoadOptions, Model};
use common::serial;
use goldens::{Goldens, Tol, compare};

/// f32 throughout on both sides: only summation order differs.
const TOL: Tol = Tol::new(1e-5, 1e-4);

fn tokens(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

fn setup() -> (Goldens, std::sync::Arc<Model>, usize) {
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2)).unwrap();
    let layer = g.config_list("ple_layers")[0] as usize;
    (g, model, layer)
}

fn check(g: &Goldens, session: &mut BlockSession, layer: usize, p: &str, toks: &[Token]) {
    let x = g.rows(&format!("{p}layer.{layer}.in"), 0, toks.len());
    let y = session.run(layer, 0, &x, toks).unwrap();
    let ours: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
    compare(
        &format!("tiny-qwen4 {p}layer {layer} ple.out"),
        &ours,
        &g.f32(&format!("{p}layer.{layer}.ple.out")),
        TOL,
    );
}

#[test]
fn ple_prefill_then_decode_matches_transformers() {
    let _serial = serial();
    let (g, model, layer) = setup();
    let mut session = model.block_session(64).unwrap();
    let prefill = tokens(&g, "input_ids.prefill");
    assert!(prefill.contains(&(g.config("eos_token_id") as Token)));
    check(&g, &mut session, layer, "prefill.", &prefill);
    for (s, &t) in tokens(&g, "input_ids.decode").iter().enumerate() {
        check(&g, &mut session, layer, &format!("decode.{s}."), &[t]);
    }
}

/// A prefill in chunks (one cutting through the end-of-text token's
/// neighbourhood, one of a single token) gives the same rows as one shot:
/// the state carries the window and the convolution across calls.
#[test]
fn ple_chunked_prefill_matches_transformers() {
    let _serial = serial();
    let (g, model, layer) = setup();
    let mut session = model.block_session(64).unwrap();
    let prefill = tokens(&g, "input_ids.prefill");
    let golden = g.f32(&format!("prefill.layer.{layer}.ple.out"));
    let width = golden.len() / prefill.len();
    let mut ours = Vec::new();
    for (a, b) in [(0, 19), (19, 20), (20, 22), (22, prefill.len())] {
        let x = g.rows(&format!("prefill.layer.{layer}.in"), a, b - a);
        let y = session.run(layer, 0, &x, &prefill[a..b]).unwrap();
        ours.extend(y.flatten_all().unwrap().to_vec1::<f32>().unwrap());
    }
    assert_eq!(ours.len(), prefill.len() * width);
    compare("tiny-qwen4 chunked prefill ple.out", &ours, &golden, TOL);
}
