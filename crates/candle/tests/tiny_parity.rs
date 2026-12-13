//! The candle engine against llama.cpp on tiny models with random F32
//! weights: for each architecture, greedy generation must agree token for
//! token. F32 weights leave no quantization noise, so any difference is a
//! difference in the math.
//!
//! The models use the vocabularies of llama.cpp's own test files
//! (`vendor/llama.cpp/models/ggml-vocab-*.gguf`) and are written to the temp
//! directory; nothing is downloaded.

mod common;

use aie_backend::Model as _;
use common::{Kind, LlamaCpp, Remove, candle_greedy, serial, tiny};

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "fn fibonacci(n: u64) -> u64 {\n    // returns the n-th Fibonacci number\n",
    "Three things to check before a long hike:\n1.",
    "hi",
];

fn check(kind: Kind, vocab: &str) {
    let _serial = serial();
    let Some(path) = tiny(kind, vocab) else {
        return;
    };
    let _remove = Remove(path.clone());
    let llama = LlamaCpp::load(&path);
    let model = aie_candle::Model::load(&path, Some(2)).expect("candle loads");
    for text in PROMPTS {
        let prompt = model.tokenize(text, true).unwrap();
        let want = llama.greedy(&prompt, 32);
        let got = candle_greedy(&model, &prompt, 32);
        assert_eq!(
            got, want,
            "{kind:?} with the {vocab} vocabulary, prompt {text:?}"
        );
        eprintln!(
            "{kind:?}/{vocab} {text:?}: {} tokens agree",
            got.tokens.len()
        );
    }
}

#[test]
fn qwen3_matches_llama_cpp() {
    check(Kind::Qwen3, "qwen2");
}

#[test]
fn qwen3moe_matches_llama_cpp() {
    check(Kind::Qwen3Moe, "qwen2");
}

#[test]
fn llama_matches_llama_cpp() {
    check(Kind::Llama, "llama-spm");
}

#[test]
fn gemma3_matches_llama_cpp() {
    check(Kind::Gemma3, "llama-spm");
}

#[test]
fn gemma3_with_rope_scaling_matches_llama_cpp() {
    check(Kind::Gemma3Scaled, "llama-spm");
}

/// The other pairings of architecture and vocabulary, for variety in token
/// ids and in which tokens end generation.
#[test]
fn other_vocabularies_match_llama_cpp() {
    check(Kind::Qwen3, "llama-spm");
    check(Kind::Llama, "qwen2");
}

/// `Tokenizer::is_eog` against llama.cpp's end-of-generation set, over every
/// token of several vocabularies.
#[test]
fn end_of_generation_tokens_match_llama_cpp() {
    let _serial = serial();
    for vocab in [
        "qwen2",
        "llama-spm",
        "llama-bpe",
        "gpt-2",
        "deepseek-llm",
        "gemma-4",
    ] {
        // the tokenizer crate may not support every family: skip those
        let Some(path) = tiny(Kind::Qwen3, vocab) else {
            continue;
        };
        let _remove = Remove(path.clone());
        let g = aie_gguf::Gguf::open_header(&path).unwrap();
        let Ok(tok) = aie_tokenizer::Tokenizer::from_gguf(&g) else {
            eprintln!("{vocab}: not supported by aie-tokenizer, skipped");
            continue;
        };
        let llama = LlamaCpp::load(&path);
        let mut eog = 0;
        for id in 0..llama.n_vocab() as i32 {
            assert_eq!(tok.is_eog(id), llama.is_eog(id), "{vocab}: token {id}");
            eog += usize::from(tok.is_eog(id));
        }
        eprintln!("{vocab}: {eog} end-of-generation tokens, all as in llama.cpp");
    }
}
