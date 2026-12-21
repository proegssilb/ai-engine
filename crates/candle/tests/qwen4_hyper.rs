//! Hyper-connections of `qwen4exp` (block 2a) against the transformers
//! goldens: the pre-mix, the injection weights, the residual update and the
//! head mixer, for every layer and both sublayers, prefill and decode. The
//! blocks' own outputs are the goldens' (`mixer.out`, `moe.out`), so this
//! tests the residual machinery alone.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_candle::{LoadOptions, Model};
use candle_core::Tensor;
use common::serial;
use goldens::{Goldens, Tol, compare};

/// Max abs diffs are printed; the mix is a few f32 ops, so the tolerance is tight.
const TOL: Tol = Tol::new(2e-5, 1e-4);

fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1().unwrap()
}

fn check(name: &str, ours: &Tensor, golden: &[f32], worst: &mut f32) {
    let ours = flat(ours);
    let r = compare(name, &ours, golden, TOL);
    *worst = worst.max(r.max_abs);
    assert_eq!(r.failures, 0, "{r:?}");
}

#[test]
fn tiny_qwen4_hyper_connections_match_transformers() {
    let _serial = serial();
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2)).unwrap();
    let kinds = model.layer_kinds();
    let n_layer = g.config("n_layer");
    let mut worst = 0f32;
    let mut prefixes = vec![("prefill.".to_string(), 44usize)];
    prefixes.extend((0..4).map(|s| (format!("decode.{s}."), 1)));
    for (p, t) in &prefixes {
        for (il, kind) in kinds.iter().enumerate().take(n_layer) {
            // PLE (when the layer has it) is sublayer 0: the mixers follow it
            let off = kind.len() - 2;
            let layer_in = g.rows(&format!("{p}layer.{il}.in"), 0, *t);
            let mut res = layer_in.clone();
            if off == 1 {
                // the golden `attn_hc.in` is the layer input plus PLE's output
                let ple = g.rows(&format!("{p}layer.{il}.ple.out"), 0, *t);
                res = (&res + &ple).unwrap();
                check(
                    &format!("{p}layer {il} attn_hc.in"),
                    &res,
                    &g.f32(&format!("{p}layer.{il}.attn_hc.in")),
                    &mut worst,
                );
            }
            for (side, out, sub) in [("attn_hc", "mixer", off), ("mlp_hc", "moe", off + 1)] {
                let tag = format!("{p}layer.{il}.{side}");
                let (pre, w) = model.hyper_pre(il, sub, &res).unwrap();
                check(
                    &format!("{tag}.pre"),
                    &pre,
                    &g.f32(&format!("{tag}.pre")),
                    &mut worst,
                );
                check(
                    &format!("{tag}.inject_w"),
                    &w,
                    &g.f32(&format!("{tag}.inject_w")),
                    &mut worst,
                );
                let y = g.rows(&format!("{p}layer.{il}.{out}.out"), 0, *t);
                res = model.hyper_inject(il, sub, &res, &y, &w).unwrap();
                if side == "attn_hc" {
                    // the next sublayer's golden input is the intermediate
                    check(
                        &format!("{p}layer {il} after attention"),
                        &res,
                        &g.f32(&format!("{p}layer.{il}.mlp_hc.in")),
                        &mut worst,
                    );
                }
            }
            check(
                &format!("{p}layer {il} out"),
                &res,
                &g.f32(&format!("{p}layer.{il}.out")),
                &mut worst,
            );
        }
        let last = g.rows(&format!("{p}layer.{}.out", n_layer - 1), 0, *t);
        let mix = model.hyper_head(&last).unwrap();
        check(
            &format!("{p}final.mix"),
            &mix,
            &g.f32(&format!("{p}final.mix")),
            &mut worst,
        );
    }
    eprintln!("qwen4 hyper: max abs diff over everything {worst:e}");
}
