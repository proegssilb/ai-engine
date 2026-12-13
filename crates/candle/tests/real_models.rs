//! The candle engine against llama.cpp on real models.
//!
//! Set `AIE_CANDLE_TEST_MODELS` to a list of GGUF paths (`:` between them on
//! Linux) to run this; without it the test does nothing. Run it with
//! `--release` and `-- --nocapture` to see the numbers: the models are real
//! sizes.
//!
//! Each model runs with its default model code (see the crate docs).
//!
//! For each model and prompt: llama.cpp generates 64 tokens greedily; candle
//! is then fed the prompt and llama.cpp's tokens one at a time ("teacher
//! forced"), and at each step we check that its own top token is the one
//! llama.cpp chose. Quantized models are not bit-identical between engines
//! (the sums run in a different order), so a near tie can go either way.
//! What tells a near tie from a real difference is the gap: how far below
//! candle's top logit candle puts llama.cpp's token. Every miss must be a
//! near tie (gap under `MAX_GAP`), and at least 56 of 64 steps must agree.
//! (The Gemma 3 bug the spike found gave misses of 3 to 12 logits.)

mod common;

use aie_backend::Model as _;
use common::{LlamaCpp, candle_greedy, serial};
use std::path::Path;

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "fn fibonacci(n: u64) -> u64 {\n    // returns the n-th Fibonacci number\n",
    "Three things to check before a long hike:\n1.",
];

const TOKENS: usize = 64;
const REQUIRED: usize = 56;
/// A miss wider than this, in logits, is a real difference, not a tie.
const MAX_GAP: f32 = 0.5;

#[test]
fn teacher_forced_agreement_on_real_models() {
    let Some(list) = std::env::var_os("AIE_CANDLE_TEST_MODELS") else {
        eprintln!("AIE_CANDLE_TEST_MODELS isn't set: no real models tried");
        return;
    };
    let _serial = serial();
    let mut failures = Vec::new();
    for path in std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()) {
        compare(&path, &mut failures);
    }
    // every prompt is reported before the test fails
    assert!(
        failures.is_empty(),
        "below {REQUIRED}/{TOKENS}: {failures:#?}"
    );
}

/// `AIE_CANDLE_TEST_CODE=own` or `upstream` forces the model code (to compare
/// the two); unset, every model runs its default.
fn forced_code() -> Option<aie_candle::ModelCode> {
    match std::env::var("AIE_CANDLE_TEST_CODE").as_deref() {
        Ok("own") => Some(aie_candle::ModelCode::Own),
        Ok("upstream") => Some(aie_candle::ModelCode::Upstream),
        _ => None,
    }
}

fn compare(path: &Path, failures: &mut Vec<String>) {
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let llama = LlamaCpp::load(path);
    let opts = aie_candle::LoadOptions {
        model_code: forced_code(),
        ..Default::default()
    };
    let model = aie_candle::Model::load(path, &opts).expect("candle loads the model");
    for text in PROMPTS {
        let prompt = model.tokenize(text, true).unwrap();
        let want = llama.greedy(&prompt, TOKENS);
        let n = want.tokens.len();

        // teacher forced: after the prompt and each of llama.cpp's tokens
        // so far, is candle's top token llama.cpp's next one?
        let mut session = model.new_session(1024);
        let mut logits = model.forward_logits(&mut session, &prompt).unwrap();
        let mut hits = 0;
        let mut worst_gap = 0f32;
        for (i, &t) in want.tokens.iter().enumerate() {
            let top = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if top as i32 == t {
                hits += 1;
            } else {
                worst_gap = worst_gap.max(logits[top] - logits[t as usize]);
            }
            if i + 1 < n {
                logits = model.forward_logits(&mut session, &[t]).unwrap();
            }
        }

        // free running, for information: how far the two stay together
        let free = candle_greedy(&model, &prompt, TOKENS);
        let together = free
            .tokens
            .iter()
            .zip(&want.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        eprintln!(
            "{name} ({:?} code) | {text:?} | teacher-forced {hits}/{n} (widest miss gap {worst_gap:.3}) | \
             free-running identical for {together}/{n}",
            model.model_code()
        );
        if hits + (TOKENS - REQUIRED) < n {
            failures.push(format!("{name}, {text:?}: only {hits} of {n} tokens agree"));
        }
        if worst_gap >= MAX_GAP {
            failures.push(format!(
                "{name}, {text:?}: a miss {worst_gap:.3} logits wide is more than a near tie"
            ));
        }
    }
}
