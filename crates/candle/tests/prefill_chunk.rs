//! Prefill chunk sizes: a prompt taken in pieces of 512, 1024 or 2048 tokens
//! gives the same logits, in a session ([`LoadOptions::prefill_chunk_tokens`])
//! and in the batcher ([`BatchOptions::step_tokens`]). Tiny models on the CPU.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::{Engine as _, Request, Sampling, Token};
use aie_candle::{BatchOptions, LoadOptions, MAX_PREFILL_CHUNK, MIN_PREFILL_CHUNK, Model};
use common::{Kind, Remove, serial, tiny};
use goldens::{Tol, compare_logits};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::time::Duration;

/// Longer than the largest chunk below, so each size cuts it, and QSA's
/// attention takes its queries in several pieces.
const PROMPT: usize = 2100;
const DECODE: usize = 4;
/// As between a batch and a sequence alone (`batch.rs`): another order of
/// sums, and then the rounding to f16.
const TOL: Tol = Tol::new(1e-3, 5e-3);

fn load(path: &Path, chunk: usize) -> Arc<Model> {
    let opts = LoadOptions {
        model_code: Some(aie_candle::ModelCode::Own),
        prefill_chunk_tokens: chunk,
        ..LoadOptions::with_threads(2)
    };
    Model::load(path, &opts).expect("tiny model loads")
}

fn prompt(model: &Model) -> Vec<Token> {
    let v = model.tokenizer().n_vocab();
    (0..PROMPT).map(|i| ((i * 7 + 3) % v) as Token).collect()
}

fn argmax(l: &[f32]) -> Token {
    (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b }) as Token
}

/// The logits after the prompt and after each of `DECODE - 1` greedy tokens,
/// and those tokens with the one the last logits choose.
fn run(model: &Arc<Model>) -> (Vec<Vec<f32>>, Vec<Token>) {
    let mut s = model.new_session((PROMPT + DECODE + 8) as u32);
    let mut logits = vec![model.forward_logits(&mut s, &prompt(model)).unwrap()];
    let mut tokens = vec![argmax(&logits[0])];
    while tokens.len() < DECODE {
        let l = model
            .forward_logits(&mut s, &[*tokens.last().unwrap()])
            .unwrap();
        tokens.push(argmax(&l));
        logits.push(l);
    }
    (logits, tokens)
}

/// The greedy tokens of the batcher with steps of `step_tokens`.
fn batched(model: &Arc<Model>, step_tokens: usize) -> Vec<Token> {
    let n_ctx = (PROMPT + DECODE + 8) as u32;
    let engine = model
        .batcher(BatchOptions {
            max_batch: 1,
            kv_tokens: n_ctx as usize + 16,
            step_tokens,
            n_ctx,
            ..BatchOptions::default()
        })
        .unwrap();
    let (tx, rx) = mpsc::channel();
    engine
        .submit(Request {
            prompt: prompt(model),
            images: Vec::new(),
            max_tokens: DECODE,
            sampling: Sampling::greedy(),
            constraint: None,
            cache_key: None,
            retain: false,
            cancel: Default::default(),
            on_token: Box::new(|_| true),
            done: Box::new(move |r| {
                let _ = tx.send(r);
            }),
        })
        .unwrap();
    rx.recv_timeout(Duration::from_secs(300))
        .expect("the request was not finished in time")
        .unwrap()
        .tokens
}

fn check(name: &str, path: &Path) {
    let base = load(path, 512);
    let (want, tokens) = run(&base);
    let vocab = want[0].len();
    for chunk in [1024, 2048] {
        let model = load(path, chunk);
        let (got, got_tokens) = run(&model);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            compare_logits(&format!("{name} chunk {chunk} step {i}"), g, w, vocab, TOL);
        }
        assert_eq!(got_tokens, tokens, "{name} chunk {chunk}");
    }
    for step in [512, 1024, 2048] {
        assert_eq!(batched(&base, step), tokens, "{name} step_tokens {step}");
    }
}

#[test]
fn tiny_qwen4_chunk_sizes_agree() {
    let _serial = serial();
    check("qwen4", &goldens::dir().join("tiny-qwen4.gguf"));
}

#[test]
fn tiny_attention_models_chunk_sizes_agree() {
    let _serial = serial();
    for kind in [Kind::Qwen3, Kind::Qwen3Moe] {
        let path = tiny(kind, kind.default_vocab()).expect("vocabulary file");
        let _remove = Remove(path.clone());
        check(&format!("{kind:?}"), &path);
    }
}

#[test]
fn a_chunk_outside_the_range_is_refused() {
    let path = goldens::dir().join("tiny-qwen4.gguf");
    for chunk in [0, MIN_PREFILL_CHUNK - 1, MAX_PREFILL_CHUNK + 1] {
        let opts = LoadOptions {
            prefill_chunk_tokens: chunk,
            ..LoadOptions::with_threads(1)
        };
        let e = Model::load(&path, &opts).err().expect("refused");
        assert!(e.0.contains("prefill chunk"), "{e}");
    }
}

/// QSA's bounded prefill (only the picked keys, the queries and the pooled
/// keys cut into pieces) against dense attention over all keys with the
/// choice as a mask, on a prompt of thousands of tokens.
#[test]
fn tiny_qwen4_bounded_qsa_prefill_matches_dense() {
    let _serial = serial();
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            aie_candle::set_qsa_prefill_test(false, 0);
        }
    }
    let _reset = Reset;
    let model = load(&goldens::dir().join("tiny-qwen4.gguf"), 1024);
    aie_candle::set_qsa_prefill_test(true, 0);
    let (want, tokens) = run(&model);
    let vocab = want[0].len();
    // the default budget, and one so small that the 512 queries of a slice
    // go in many groups and the pooled keys are scored a few at a time
    for score_bytes in [0, 16 << 10] {
        aie_candle::set_qsa_prefill_test(false, score_bytes);
        let (got, got_tokens) = run(&model);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            compare_logits(
                &format!("score bytes {score_bytes} step {i}"),
                g,
                w,
                vocab,
                TOL,
            );
        }
        assert_eq!(got_tokens, tokens, "score bytes {score_bytes}");
    }
}
