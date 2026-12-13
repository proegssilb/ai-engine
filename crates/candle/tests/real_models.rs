//! The candle engine against llama.cpp on real models.
//!
//! Set `AIE_CANDLE_TEST_MODELS` to a list of GGUF paths (`:` between them on
//! Linux) to run this; without it the test does nothing. Run it with
//! `--release` and `-- --nocapture` to see the numbers: the models are real
//! sizes.
//!
//! For each model and prompt: llama.cpp generates 64 tokens greedily; candle
//! is then fed the prompt and llama.cpp's tokens one at a time ("teacher
//! forced"), and at each step we check that its own top token is the one
//! llama.cpp chose. Quantized models are not bit-identical between engines
//! (the sums run in a different order), so a near tie can go either way:
//! at least 60 of 64 steps must agree.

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
const REQUIRED: usize = 60;

#[test]
fn teacher_forced_agreement_on_real_models() {
    let Some(list) = std::env::var_os("AIE_CANDLE_TEST_MODELS") else {
        eprintln!("AIE_CANDLE_TEST_MODELS isn't set: no real models tried");
        return;
    };
    let _serial = serial();
    for path in std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()) {
        compare(&path);
    }
}

fn compare(path: &Path) {
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let llama = LlamaCpp::load(path);
    let model = aie_candle::Model::load(path, None).expect("candle loads the model");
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
            "{name} | {text:?} | teacher-forced {hits}/{n} (widest miss gap {worst_gap:.3}) | \
             free-running identical for {together}/{n}"
        );
        assert!(
            hits + (TOKENS - REQUIRED) >= n,
            "{name}, {text:?}: only {hits} of {n} tokens agree"
        );
    }
}
