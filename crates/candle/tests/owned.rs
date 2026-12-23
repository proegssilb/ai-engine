//! The owned GPU decode path (`owned.rs`, graph replay of one token's step)
//! against candle's own path, on real Qwen 3 MoE and `qwen4exp` models on the
//! first GPU. Needs the `cuda` feature, a GPU and `AIE_CANDLE_TEST_MODELS`
//! (see `real_models.rs`); otherwise it does nothing.
//!
//! The pass condition is `common/bitexact.rs`: every decode step restarts
//! from the reference's state (candle's path with our kernels), and the owned
//! path, by graph and without, must give the reference's bits, logits and
//! state; a batched decode step must give the same bits run to run. The
//! tokens are those candle's path generates greedily
//! (`AIE_OWNED_TEST_STEPS` of them, 300 by default, so the second 256-key
//! bucket is entered). Kernels that decline are errors. What the kernels
//! compute is checked against f64 on the tiny model only (`owned_qwen4.rs`).
//! With `AIE_TEST_NUDGE_DIAG=1` the table of `common/nudge.rs` is printed too.

#![cfg(feature = "cuda")]

#[path = "common/bitexact.rs"]
mod bitexact;
mod common;
#[path = "common/nudge.rs"]
mod nudge;

use aie_backend::Model as _;
use aie_candle::{
    LoadOptions, Model, Place, Placement, owned_decode_steps, set_decode_reference,
    set_owned_decode, set_owned_graphs,
};
use bitexact::{Path, Strict, batch, first_divergence, gpu_and_driver, restart};
use common::{candle_greedy, compare, serial};
use nudge::{judge, nudged_runs};
use std::path::Path as FilePath;
use std::sync::Arc;

const PROMPTS: &[&str] = &[
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain why the square root of 2 is irrational.",
    "Compare TCP and UDP, and say when you would use each.",
];
/// More than 256 decoded tokens, so the second bucket is entered.
const STEPS: usize = 300;
/// The decode steps of the batch comparison.
const BATCH_STEPS: usize = 32;

fn load(path: &FilePath) -> Arc<Model> {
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

/// Candle's path with our kernels: the reference.
fn reference() {
    set_decode_reference(true);
    set_owned_decode(Some(false));
    set_owned_graphs(None);
}

/// Logits after the prompt and after each of `tokens`, fed one at a time,
/// from the run's own history.
fn forced(
    model: &Arc<Model>,
    prompt: &[aie_backend::Token],
    tokens: &[aie_backend::Token],
) -> Vec<Vec<f32>> {
    let mut s = model.new_session(2048);
    let mut out = vec![model.forward_logits(&mut s, prompt).unwrap()];
    for t in tokens {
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
    let length = std::env::var("AIE_OWNED_TEST_STEPS").map_or(STEPS, |v| {
        v.parse().expect("AIE_OWNED_TEST_STEPS is a number")
    });
    for path in std::env::split_paths(&list) {
        let model = load(&path);
        // only these architectures have an owned path
        let arch = model.description();
        if !arch.starts_with("qwen3moe") && !arch.starts_with("qwen4exp") {
            eprintln!("{}: not qwen3moe or qwen4exp, skipped", path.display());
            continue;
        }
        let _strict = Strict::on();
        eprintln!(
            "{}\nGPU and driver: {} (bit for bit; no tolerance)",
            path.display(),
            gpu_and_driver()
        );
        let paths = [
            Path {
                name: "owned (graph)",
                set: &|| set_owned_decode(Some(true)),
            },
            Path {
                name: "owned (launches, no graph)",
                set: &|| {
                    set_owned_decode(Some(true));
                    set_owned_graphs(Some(false));
                },
            },
            Path {
                name: "owned (graph, again)",
                set: &|| {
                    set_owned_decode(Some(true));
                    set_owned_graphs(None);
                },
            },
        ];
        let mut failures = Vec::new();
        let (mut prompts, mut generated) = (Vec::new(), Vec::new());
        for text in PROMPTS {
            let prompt = model.tokenize(text, true).unwrap();
            reference();
            let tokens = candle_greedy(&model, &prompt, length).tokens;
            if tokens.is_empty() {
                continue;
            }
            let ran = owned_decode_steps();
            let (steps, found) =
                restart(&model, &prompt, &tokens, &reference, &paths, &mut |step| {
                    step();
                    Ok(())
                });
            assert_eq!(
                owned_decode_steps() - ran,
                (paths.len() * steps.len()) as u64,
                "{}: the owned path's steps (see any 'owned decode' line above)",
                path.display()
            );
            failures.extend(found.iter().map(|f| format!("{text:?}: {f}")));

            // information only: each path from its own history
            set_owned_decode(Some(true));
            let free = forced(&model, &prompt, &tokens);
            reference();
            eprintln!(
                "{text:?}: {} steps; owned from its own history: {}",
                steps.len(),
                first_divergence(&steps, &free[1..])
            );
            aie_kernels::set_enabled(false);
            let plain = forced(&model, &prompt, &tokens);
            aie_kernels::set_enabled(true);
            eprintln!(
                "  candle's ops alone (kernels off) against candle+kernels: {}",
                compare(&plain, &forced(&model, &prompt, &tokens))
            );
            if std::env::var("AIE_TEST_NUDGE_DIAG").is_ok_and(|v| v == "1") {
                aie_kernels::set_enabled(false);
                let nudged = nudged_runs(&model, || forced(&model, &prompt, &tokens));
                aie_kernels::set_enabled(true);
                let verdict = judge(&free, &plain, &nudged);
                eprintln!(
                    "{}",
                    verdict.table("diagnostic: owned against candle's ops, with nudges")
                );
            }
            prompts.push(prompt);
            generated.push(tokens);
        }
        reference();
        let steps = generated.iter().map(Vec::len).fold(BATCH_STEPS, usize::min);
        failures.extend(batch(&model, &prompts, steps, &|i, at| {
            generated[i][at - prompts[i].len()]
        }));
        set_decode_reference(false);
        set_owned_decode(None);
        set_owned_graphs(None);
        assert!(
            failures.is_empty(),
            "{}:\n{}",
            path.display(),
            failures.join("\n")
        );
    }
}
