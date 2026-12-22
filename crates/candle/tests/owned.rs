//! The owned GPU decode path (`owned.rs`, graph replay of one token's step)
//! against candle's own path, on real Qwen 3 MoE and `qwen4exp` models on the first GPU.
//! Needs the `cuda` feature, a GPU and `AIE_CANDLE_TEST_MODELS` (see
//! `real_models.rs`); otherwise it does nothing.
//!
//! The model generates greedily on candle's path; then the prompt and those
//! tokens are fed one at a time with the owned path and with candle's ops
//! alone (our kernels off, the reference of `kernels.rs`), and the logits
//! compared: the owned path sums in a different order than candle's (the
//! router, the quantized matvecs), so it may route a near tie differently.
//! How far that moves a logit depends on the model (the hybrid Qwen 4, with
//! recurrent state, amplifies rounding), so the bar comes from the noise
//! floor measured in the same run, as in `real_models.rs`: the reference
//! again, its router logits nudged by a rounding-sized amount. See `verdict`
//! for the rule; it is applied after every prompt of every model has run.
//!
//! Every token after the prompt is a decode step of the owned path. The
//! first runs launch by launch; the later ones replay one graph per 256-key
//! bucket (the prompts are short, so a long generation crosses a bucket).

mod common;

use common::Diff;

/// A miss wider than this, in logits, is more than a near tie (unless the
/// nudge's own misses on this model are wider).
const MAX_GAP: f32 = 0.5;
/// However noisy the model is, a wider miss than this fails.
const MAX_NOISY_GAP: f32 = 3.0;

/// The rule for one model, over its prompts: `runs` holds, for each, the
/// owned path and the nudged reference, both against the reference.
///
/// - on every prompt, the median (over the steps) of the largest logit
///   difference is at most 3 times the nudge's (at least 0.05);
/// - the owned path misses the top token at most `3 * nudge + 4` times, and
///   on at most one step in 32;
/// - every miss is a near tie (gap under `MAX_GAP`). Only if the nudge's own
///   misses are wider may the owned path's be: up to 1.5 times the nudge's
///   widest over all prompts (at most `MAX_NOISY_GAP`), and then with at most
///   2 misses per 64 steps more than the nudge's.
///
/// A broken path (a wrong kernel, a stale state) moves most steps' logits and
/// misses many tokens, which the first two catch however noisy the model is.
///
/// Returns what broke it.
fn verdict(runs: &[(Diff, Diff)]) -> Vec<String> {
    let mut broken = Vec::new();
    let (mut steps, mut misses, mut nudge_misses) = (0, 0, 0);
    let (mut widest, mut nudge_widest) = (0.0f32, 0.0f32);
    for (i, (owned, nudge)) in runs.iter().enumerate() {
        steps += owned.steps;
        misses += owned.steps - owned.agree;
        nudge_misses += nudge.steps - nudge.agree;
        widest = widest.max(owned.worst_gap);
        nudge_widest = nudge_widest.max(nudge.worst_gap);
        if nudge.median.is_nan() || nudge.median <= 0.0 {
            broken.push(format!(
                "prompt {i}: the nudge changed nothing, so there is no rounding floor to compare with"
            ));
        }
        let bar = (3.0 * nudge.median).max(0.05);
        if owned.median.is_nan() || owned.median > bar {
            broken.push(format!(
                "prompt {i}: typical logit difference {} is more than rounding ({} for a nudge)",
                owned.median, nudge.median
            ));
        }
    }
    let mut allowed = (3 * nudge_misses + 4).min(steps / 32);
    if widest >= MAX_GAP {
        allowed = allowed.min(nudge_misses + 2 * steps.div_ceil(64));
        let gap = (1.5 * nudge_widest).clamp(MAX_GAP, MAX_NOISY_GAP);
        if widest > gap {
            broken.push(format!(
                "a miss {widest:.3} logits below the top is not a near tie \
                 (allowed {gap:.3}; the nudge's widest is {nudge_widest:.3})"
            ));
        }
    }
    if misses > allowed {
        broken.push(format!(
            "the top token missed on {misses} of {steps} steps \
             (allowed {allowed}; a rounding-sized nudge missed {nudge_misses})"
        ));
    }
    broken
}

#[test]
fn the_rule_follows_the_noise_floor() {
    let run = |misses: usize, worst_gap, median| Diff {
        agree: 300 - misses,
        steps: 300,
        worst_gap,
        median,
        max: 4.0,
    };
    let passes = |owned, nudge| verdict(&[(owned, nudge)]).is_empty();
    let quiet = || run(2, 0.2, 0.1);
    let noisy = || run(5, 1.7, 1.0);
    assert!(passes(run(4, 0.218, 0.1), quiet()));
    assert!(passes(run(2, 0.663, 1.05), noisy()));
    // wider misses only as far as the noise goes
    assert!(!passes(run(1, 0.6, 0.1), quiet()));
    assert!(!passes(run(1, 2.6, 1.0), noisy()));
    assert!(!passes(run(1, 3.1, 1.0), run(5, 2.9, 1.0)));
    // a broken path: many misses, or most steps' logits moved
    assert!(!passes(run(100, 0.4, 1.0), noisy()));
    assert!(!passes(run(2, 0.4, 3.5), noisy()));
    assert!(!passes(run(0, 0.0, f32::INFINITY), noisy()));
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::common::{candle_greedy, compare, serial};
    use super::*;
    use aie_backend::Model as _;
    use aie_candle::{LoadOptions, Model, Place, Placement, owned_decode_steps, set_owned_decode};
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
        let mut failures = Vec::new();
        for path in std::env::split_paths(&list) {
            let model = load(&path);
            // only these architectures have an owned path
            let arch = model.description();
            if !arch.starts_with("qwen3moe") && !arch.starts_with("qwen4exp") {
                eprintln!("{}: not qwen3moe or qwen4exp, skipped", path.display());
                continue;
            }
            let mut runs = Vec::new();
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
                runs.push((diff, noise));
            }
            let misses = |d: fn(&(Diff, Diff)) -> &Diff| {
                runs.iter().map(|r| d(r).steps - d(r).agree).sum::<usize>()
            };
            eprintln!(
                "{}: top token missed on {} of {} steps (nudge: {})",
                path.display(),
                misses(|r| &r.0),
                runs.iter().map(|r| r.0.steps).sum::<usize>(),
                misses(|r| &r.1)
            );
            for why in verdict(&runs) {
                failures.push(format!("{}: {why}", path.display()));
            }
        }
        assert!(failures.is_empty(), "owned decode differs: {failures:#?}");
    }
}
