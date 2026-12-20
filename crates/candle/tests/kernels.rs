//! Our own CUDA kernels (`aie-kernels`) against their candle-op references,
//! on a real model on the first GPU. Needs the `cuda` feature, a GPU, and
//! `AIE_CANDLE_TEST_MODELS` (see `real_models.rs`); otherwise it does nothing.
//! Four prompts are short; the fifth is over 300 tokens so the MoE prefill kernel runs. Set `AIE_CANDLE_ATTN_KERNEL_MIN_LEN=1` to
//! include the decode-attention kernel (it is used from 1024 positions).
//!
//! The model generates 64 tokens greedily with the kernels; then it is fed
//! the prompt and those tokens one at a time three ways: with the kernels,
//! with the reference, and with the reference on router logits nudged by a
//! rounding-sized amount (`set_reference_nudge`). The kernels sum in a
//! different order, so their routing differs from the reference's by
//! rounding, and a near tie between two experts in any of 48 layers can
//! route a token differently. The nudged run measures how far such
//! rounding-sized changes move the final logits on this model: the kernel
//! must stay within a small multiple of that (typical logit difference at
//! most 3x the nudge's), miss the top token only on near ties (gap under
//! 0.5), and, over all prompts together, miss it on at most 3x the nudge's
//! misses plus 4, and never on more than 1 step in 32. A
//! per-prompt count is too small to tell: on 8 prompts the kernels missed 8
//! of 512 steps, the nudge 4.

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
    "Write a Rust function that merges two sorted vectors into one sorted vector.",
    "Compare TCP and UDP, and say when you would use each.",
    LONG_PROMPT,
];
/// Over 300 tokens, so the first step (the prompt) is a prefill of more
/// rows than `AIE_CANDLE_FUSED_MOE_PREFILL_ROWS` (128 by default) and runs
/// the MoE prefill kernel.
const LONG_PROMPT: &str = "A hash table stores key and value pairs so that a value can be found \
from its key in roughly constant time. It keeps an array of buckets. To insert a pair, the table \
runs the key through a hash function, which turns the key into a large integer, and reduces that \
integer modulo the number of buckets to pick one. Two different keys can land in the same bucket; \
this is called a collision, and every practical design has to deal with it.\n\n\
There are two common ways to handle collisions. In separate chaining, each bucket holds a small \
list of the pairs that hashed to it, and a lookup walks that list comparing keys. In open \
addressing, all pairs live in the array itself, and a colliding key is placed in another slot found \
by probing: linear probing tries the next slot, quadratic probing tries slots at growing \
distances, and double hashing uses a second hash function to choose the step. Open addressing is \
friendly to the processor cache, but it degrades quickly as the table fills, and deleting a key \
needs a marker so that later probes do not stop too early.\n\n\
The load factor, the number of stored pairs divided by the number of buckets, controls the cost of \
all this. When it grows past a threshold, usually between one half and one, the table allocates a \
larger array, often twice the size, and moves every pair into its new bucket. A single insert can \
therefore be slow, while the average cost over many inserts stays constant. Some designs spread \
the move over several later operations to avoid a long pause.\n\n\
The quality of the hash function matters as much as the layout. A weak function sends many keys to \
few buckets and turns a lookup into a linear scan, and a table fed by untrusted input can be \
attacked on purpose with keys chosen to collide. Many languages therefore seed their hash \
functions with a random value chosen at program start. Explain in your own words how a lookup \
works in each of the two designs above, and say which one you would pick for a cache that is read \
far more often than it is written.";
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

struct Diff {
    agree: usize,
    steps: usize,
    worst_gap: f32,
    median: f32,
    max: f32,
}

impl std::fmt::Display for Diff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "top token agrees {}/{}, worst miss gap {:.3}, largest logit difference median {:.4} max {:.4}",
            self.agree, self.steps, self.worst_gap, self.median, self.max
        )
    }
}

/// Step by step: does `a` pick `b`'s top token, how far below `b`'s top is
/// a miss, and the largest difference over the vocabulary.
fn compare(a: &[Vec<f32>], b: &[Vec<f32>]) -> Diff {
    let mut agree = 0;
    let mut worst_gap = 0.0f32;
    let mut diffs = Vec::new();
    for (x, y) in a.iter().zip(b) {
        diffs.push(
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max),
        );
        let (tx, ty) = (argmax(x), argmax(y));
        if tx == ty {
            agree += 1;
        } else {
            worst_gap = worst_gap.max(y[ty] - y[tx]);
        }
    }
    diffs.sort_by(f32::total_cmp);
    Diff {
        agree,
        steps: a.len(),
        worst_gap,
        median: diffs[diffs.len() / 2],
        max: *diffs.last().unwrap(),
    }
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
        let (mut steps, mut kernel_misses, mut nudge_misses) = (0, 0, 0);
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
            aie_kernels::set_reference_nudge(true);
            let nudged = forced(&model, &prompt, &tokens);
            aie_kernels::set_reference_nudge(false);
            aie_kernels::set_enabled(true);

            let kernel = compare(&with, &without);
            let noise = compare(&nudged, &without);
            eprintln!(
                "{} {text:?}\n  kernel vs reference: {kernel}\n  nudged reference vs reference: {noise}",
                path.display()
            );
            steps += kernel.steps;
            kernel_misses += kernel.steps - kernel.agree;
            nudge_misses += noise.steps - noise.agree;
            // the prompt step alone (the prefill pass's final-position
            // logits), under the same rules: a near tie at most, and no more
            // than rounding noise (the nudge's) in the logits
            let (first, first_noise) = (
                compare(&with[..1], &without[..1]),
                compare(&nudged[..1], &without[..1]),
            );
            assert!(
                first.worst_gap < 0.5,
                "the prompt step missed the top token by {} logits, not a near tie",
                first.worst_gap
            );
            assert!(
                first.max <= (3.0 * first_noise.max).max(0.05),
                "the prompt step's logits differ by {} (a nudge: {})",
                first.max,
                first_noise.max
            );
            assert!(
                kernel.worst_gap < 0.5,
                "a miss {} logits below the top is not a near tie",
                kernel.worst_gap
            );
            // rounding noise, with room for the kernel's different (not
            // worse) order of summing
            let bar = (3.0 * noise.median).max(0.05);
            assert!(
                kernel.median <= bar,
                "typical logit difference {} is more than rounding ({} for a nudge)",
                kernel.median,
                noise.median
            );
        }
        eprintln!(
            "{}: top token missed on {kernel_misses} of {steps} steps (nudge: {nudge_misses})",
            path.display()
        );
        let allowed = (3 * nudge_misses + 4).min(steps / 32);
        assert!(
            kernel_misses <= allowed,
            "the kernels missed the top token on {kernel_misses} of {steps} steps \
             (allowed {allowed}; a rounding-sized nudge missed {nudge_misses})"
        );
    }
}
