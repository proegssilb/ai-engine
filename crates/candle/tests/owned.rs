//! The owned GPU decode path (`owned.rs`, graph replay of one token's step)
//! against candle's own path, on real Qwen 3 MoE and `qwen4exp` models on the first GPU.
//! Needs the `cuda` feature, a GPU and `AIE_CANDLE_TEST_MODELS` (see
//! `real_models.rs`); otherwise it does nothing.
//!
//! The model generates greedily on candle's path; then the prompt and those
//! tokens are fed one at a time with the owned path, with candle's ops alone
//! (our kernels off, the reference of `kernels.rs`), and with that reference
//! nudged by one ulp at every block input. The owned path may miss the
//! reference's top token only at steps where a nudged run misses it too: see
//! `common/nudge.rs` for the rule and why. `AIE_NUDGE_VARIANTS` sets the
//! number of nudged runs (3). All prompts of a model are run and printed
//! before anything fails.
//!
//! Every token after the prompt is a decode step of the owned path. The
//! first runs launch by launch; the later ones replay one graph per 256-key
//! bucket (the prompts are short, so a long generation crosses a bucket).

#![cfg(feature = "cuda")]

mod common;
#[path = "common/nudge.rs"]
mod nudge;

use aie_backend::Model as _;
use aie_candle::{LoadOptions, Model, Place, Placement, owned_decode_steps, set_owned_decode};
use common::{candle_greedy, compare, serial};
use nudge::{judge, nudged_runs};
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
        let mut failures = Vec::new();
        for text in PROMPTS {
            let prompt = model.tokenize(text, true).unwrap();
            set_owned_decode(Some(false));
            let tokens = candle_greedy(&model, &prompt, STEPS).tokens;
            if tokens.len() < 2 {
                continue;
            }
            // candle's path with our kernels (the path the owned one replaces)
            let kernels = forced(&model, &prompt, &tokens);
            // the reference and its nudged runs are candle ops alone, as in
            // tests/kernels.rs
            aie_kernels::set_enabled(false);
            let reference = forced(&model, &prompt, &tokens);
            let nudged = nudged_runs(&model, || forced(&model, &prompt, &tokens));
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

            let verdict = judge(&owned, &reference, &nudged);
            eprintln!(
                "{} {text:?}\n{}  candle+kernels vs reference: {}",
                path.display(),
                verdict.table("owned vs reference"),
                compare(&kernels, &reference)
            );
            assert!(
                nudged.iter().any(|n| compare(n, &reference).max > 0.0),
                "the nudge changed nothing, so it says nothing about rounding"
            );
            failures.extend(verdict.failures.iter().map(|f| format!("{text:?}: {f}")));
        }
        assert!(
            failures.is_empty(),
            "{}:\n{}",
            path.display(),
            failures.join("\n")
        );
    }
}
