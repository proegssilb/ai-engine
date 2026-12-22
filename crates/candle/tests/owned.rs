//! The owned GPU decode path (`owned.rs`, graph replay of one token's step)
//! against candle's own path, on real Qwen 3 MoE and `qwen4exp` models on the first GPU.
//! Needs the `cuda` feature, a GPU and `AIE_CANDLE_TEST_MODELS` (see
//! `real_models.rs`); otherwise it does nothing.
//!
//! The model generates greedily on candle's path; then the prompt and those
//! tokens are fed one at a time with the owned path and with candle's ops
//! alone (our kernels off, the reference of `kernels.rs`), and the logits
//! compared under the rule `kernels.rs` uses: the owned path
//! sums in a different order than candle's (the router, the quantized
//! matvecs), so it may route a near tie differently; it must stay within a
//! small multiple of what a rounding-sized nudge of the reference's router
//! logits moves them, and miss the top token only on near ties.
//!
//! Every token after the prompt is a decode step of the owned path. The
//! first runs launch by launch; the later ones replay one graph per 256-key
//! bucket (the prompts are short, so a long generation crosses a bucket).

#![cfg(feature = "cuda")]

mod common;

use aie_backend::Model as _;
use aie_candle::{LoadOptions, Model, Place, Placement, owned_decode_steps, set_owned_decode};
use common::{candle_greedy, compare, serial};
use std::path::Path;
use std::sync::Arc;

const PROMPTS: &[&str] = &[
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain why the square root of 2 is irrational.",
    "Compare TCP and UDP, and say when you would use each.",
];
/// More than 256 decoded tokens, so the second bucket is entered.
const STEPS: usize = 300;

fn load(path: &Path) -> Arc<Model> {
    let mut placement = Placement::single(Place::Cuda(0));
    // the GPU path keeps the embeddings in RAM
    placement
        .by_tensor
        .insert("token_embd.weight".into(), Place::Cpu);
    let opts = LoadOptions {
        placement: Some(placement),
        ..LoadOptions::default()
    };
    Model::load(path, &opts).expect("the model loads on GPU 0")
}

/// Logits after the prompt and after each of `tokens`, fed one at a time.
fn forced(
    model: &Arc<Model>,
    prompt: &[aie_backend::Token],
    tokens: &[aie_backend::Token],
) -> Vec<Vec<f32>> {
    let mut s = model.new_session(2048);
    let mut out = vec![model.forward_logits(&mut s, prompt).unwrap()];
    for t in &tokens[..tokens.len() - 1] {
        out.push(model.forward_logits(&mut s, &[*t]).unwrap());
    }
    out
}

#[test]
fn owned_decode_matches_candle_on_real_models() {
    let _g = serial();
    let Some(list) = std::env::var_os("AIE_CANDLE_TEST_MODELS") else {
        eprintln!("AIE_CANDLE_TEST_MODELS isn't set: no real models tried");
        return;
    };
    if candle_core::Device::new_cuda(0).is_err() {
        eprintln!("no CUDA device: skipped");
        return;
    }
    for path in std::env::split_paths(&list) {
        let model = load(&path);
        // only these architectures have an owned path
        let arch = model.description();
        if !arch.starts_with("qwen3moe") && !arch.starts_with("qwen4exp") {
            eprintln!("{}: not qwen3moe or qwen4exp, skipped", path.display());
            continue;
        }
        let (mut steps, mut owned_misses, mut nudge_misses) = (0, 0, 0);
        for text in PROMPTS {
            let prompt = model.tokenize(text, true).unwrap();
            set_owned_decode(Some(false));
            let tokens = candle_greedy(&model, &prompt, STEPS).tokens;
            if tokens.len() < 2 {
                continue;
            }
            // candle's path with our kernels (the path the owned one replaces)
            let kernels = forced(&model, &prompt, &tokens);
            // the reference and the rounding floor are candle ops alone, as in
            // tests/kernels.rs: the nudge only acts with the kernels off
            aie_kernels::set_enabled(false);
            let reference = forced(&model, &prompt, &tokens);
            aie_kernels::set_reference_nudge(true);
            let nudged = forced(&model, &prompt, &tokens);
            aie_kernels::set_reference_nudge(false);
            aie_kernels::set_enabled(true);
            set_owned_decode(Some(true));
            let ran_before = owned_decode_steps();
            let owned = forced(&model, &prompt, &tokens);
            set_owned_decode(None);
            assert!(
                owned_decode_steps() > ran_before,
                "{}: the owned path did not run (see the 'owned decode is off' line above)",
                path.display()
            );

            let diff = compare(&owned, &reference);
            let noise = compare(&nudged, &reference);
            let kernels_diff = compare(&kernels, &reference);
            eprintln!(
                "{} {text:?}\n  owned vs reference: {diff}\n  candle+kernels vs reference: {kernels_diff}\n  nudged reference vs reference: {noise}",
                path.display()
            );
            assert!(
                noise.median > 0.0,
                "the nudge changed nothing, so there is no rounding floor to compare with"
            );
            steps += diff.steps;
            owned_misses += diff.steps - diff.agree;
            nudge_misses += noise.steps - noise.agree;
            assert!(
                diff.worst_gap < 0.5,
                "a miss {} logits below the top is not a near tie",
                diff.worst_gap
            );
            let bar = (3.0 * noise.median).max(0.05);
            assert!(
                diff.median <= bar,
                "typical logit difference {} is more than rounding ({} for a nudge)",
                diff.median,
                noise.median
            );
        }
        eprintln!(
            "{}: top token missed on {owned_misses} of {steps} steps (nudge: {nudge_misses})",
            path.display()
        );
        let allowed = (3 * nudge_misses + 4).min(steps / 32);
        assert!(
            owned_misses <= allowed,
            "the owned path missed the top token on {owned_misses} of {steps} steps \
             (allowed {allowed}; a rounding-sized nudge missed {nudge_misses})"
        );
    }
}
