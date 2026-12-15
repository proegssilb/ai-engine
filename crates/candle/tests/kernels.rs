//! Our own CUDA kernels (`aie-kernels`) against their candle-op references,
//! on a real model on the first GPU. Needs the `cuda` feature, a GPU, and
//! `AIE_CANDLE_TEST_MODELS` (see `real_models.rs`); otherwise it does nothing.
//!
//! The model generates 64 tokens greedily with the kernels; then both
//! versions are fed the prompt and those tokens one at a time, and their
//! logits are compared step by step. The kernels sum in a different order,
//! so the logits differ by rounding, and a near tie between two experts can
//! route a token differently. What must hold: the same top token at least
//! 62 of 64 steps, every miss a near tie (gap under 0.5 logits), and the
//! typical (median) step's largest logit difference small.

#![cfg(feature = "cuda")]

mod common;

use aie_backend::Model as _;
use aie_candle::{LoadOptions, Model, Place, Placement};
use common::{candle_greedy, serial};
use std::path::Path;
use std::sync::Arc;

const PROMPTS: &[&str] = &[
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain why the square root of 2 is irrational.",
];
const STEPS: usize = 64;

fn load(path: &Path) -> Arc<Model> {
    let mut placement = Placement::single(Place::Cuda(0));
    // the candle GPU path keeps the embeddings in RAM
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
    let mut s = model.new_session(1024);
    let mut out = vec![model.forward_logits(&mut s, prompt).unwrap()];
    for t in &tokens[..tokens.len() - 1] {
        out.push(model.forward_logits(&mut s, &[*t]).unwrap());
    }
    out
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

#[test]
fn kernels_match_the_reference_on_real_models() {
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
        for text in PROMPTS {
            let prompt = model.tokenize(text, true).unwrap();
            aie_kernels::set_enabled(true);
            let run = candle_greedy(&model, &prompt, STEPS);
            let tokens = run.tokens;
            if tokens.len() < 2 {
                continue;
            }
            let with = forced(&model, &prompt, &tokens);
            aie_kernels::set_enabled(false);
            let without = forced(&model, &prompt, &tokens);
            aie_kernels::set_enabled(true);

            let mut agree = 0;
            let mut worst_gap = 0.0f32;
            let mut diffs = Vec::new();
            for (a, b) in with.iter().zip(&without) {
                let d = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                diffs.push(d);
                let (ta, tb) = (argmax(a), argmax(b));
                if ta == tb {
                    agree += 1;
                } else {
                    // how far below the reference's top the kernel's pick is
                    worst_gap = worst_gap.max(b[tb] - b[ta]);
                }
            }
            diffs.sort_by(f32::total_cmp);
            let median = diffs[diffs.len() / 2];
            let max = *diffs.last().unwrap();
            let n = with.len();
            eprintln!(
                "{} {text:?}: top token agrees {agree}/{n}, worst miss gap {worst_gap:.3}, \
                 largest logit difference median {median:.4} max {max:.4}",
                path.display()
            );
            assert!(agree + 2 >= n, "only {agree} of {n} steps agree");
            assert!(
                worst_gap < 0.5,
                "a miss {worst_gap} logits below the top is not a near tie"
            );
            assert!(
                median < 0.25,
                "typical logit difference {median} is more than rounding"
            );
        }
    }
}
