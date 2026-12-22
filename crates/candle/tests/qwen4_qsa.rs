//! Block 2c: the sparse-attention (QSA) layer of tiny-qwen4 (layer 3), run
//! alone on the goldens' hyper-connection output (`attn_hc.pre`, what the
//! mixer reads), against transformers' `mixer.out` and `indexer.topk`.
//!
//! The 44-token prefill is far above the indexer's budget of 8 tokens, so
//! the selection really cuts the context; the decode steps then continue
//! from the cache and the cached indexer keys.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::Token;
use aie_candle::{LoadOptions, Model};
use common::serial;
use goldens::{Goldens, Tol, compare};

const LAYER: usize = 3;
/// transformers computes in f32; we round q, k, v and the indexer keys to
/// f16 as llama.cpp does (summation order alone would be about 1e-6, the
/// rounding is about 1.5e-4 here). The selections are still compared exactly.
const TOL: Tol = Tol::new(3e-4, 1e-3);

fn ids(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

/// Runs prefill and the four decode steps through the QSA block, comparing
/// the output and the selection of each step. Returns the largest absolute
/// difference of the outputs.
fn run_layer() -> f32 {
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2)).unwrap();
    assert_eq!(model.layer_kinds()[LAYER][0], "qsa");
    let mut session = model.block_session(64).unwrap();
    session.record_selection(LAYER, 0, true).unwrap();
    let prefill = ids(&g, "input_ids.prefill");
    let decode = ids(&g, "input_ids.decode");
    let mut worst = 0f32;
    let mut step = |prefix: &str, toks: &[Token]| {
        let x = g.rows(&format!("{prefix}layer.{LAYER}.attn_hc.pre"), 0, toks.len());
        let y = session.run(LAYER, 0, &x, toks).unwrap();
        let ours: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        let r = compare(
            &format!("tiny-qwen4 {prefix}layer {LAYER} qsa mixer.out"),
            &ours,
            &g.f32(&format!("{prefix}layer.{LAYER}.mixer.out")),
            TOL,
        );
        worst = worst.max(r.max_abs);

        // the selection: same positions, in the same slots
        let (width, sel) = session.last_selection(LAYER, 0).unwrap().unwrap();
        let want = g.i64(&format!("{prefix}layer.{LAYER}.indexer.topk"));
        assert_eq!(
            width,
            g.shape(&format!("{prefix}layer.{LAYER}.indexer.topk"))[1]
        );
        assert_eq!(sel, want, "{prefix}layer {LAYER} indexer.topk");
    };
    step("prefill.", &prefill);
    for (s, &t) in decode.iter().enumerate() {
        step(&format!("decode.{s}."), &[t]);
    }
    worst
}

#[test]
fn tiny_qwen4_qsa_block_matches_transformers() {
    let _serial = serial();
    let worst = run_layer();
    eprintln!("qsa mixer.out: largest abs diff over prefill and decode: {worst:.3e}");
}

/// A prefill in two chunks, the second continuing from the first's cache,
/// gives the same output and selections as one chunk.
#[test]
fn tiny_qwen4_qsa_prefill_in_chunks_matches_transformers() {
    let _serial = serial();
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2)).unwrap();
    let mut session = model.block_session(64).unwrap();
    session.record_selection(LAYER, 0, true).unwrap();
    let prefill = ids(&g, "input_ids.prefill");
    let name = format!("prefill.layer.{LAYER}.attn_hc.pre");
    let want_out = g.f32(&format!("prefill.layer.{LAYER}.mixer.out"));
    let want_sel = g.i64(&format!("prefill.layer.{LAYER}.indexer.topk"));
    let (mut out, mut sel) = (Vec::new(), Vec::new());
    for (from, to) in [(0, 19), (19, prefill.len())] {
        let x = g.rows(&name, from, to - from);
        let y = session.run(LAYER, 0, &x, &prefill[from..to]).unwrap();
        out.extend(y.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        sel.extend(session.last_selection(LAYER, 0).unwrap().unwrap().1);
    }
    compare("qsa prefill in two chunks", &out, &want_out, TOL);
    assert_eq!(sel, want_sel);
}
