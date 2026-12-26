//! The candle engine against llama.cpp on tiny models with random F32
//! weights: for each architecture, greedy generation must agree token for
//! token. F32 weights leave no quantization noise, so any difference is a
//! difference in the math.
//!
//! The models use the vocabularies of llama.cpp's own test files
//! (`vendor/llama.cpp/models/ggml-vocab-*.gguf`) and are written to the temp
//! directory; nothing is downloaded.

mod common;
// Not in common/mod.rs: aie-worker's tests include that file.
#[path = "common/llama_logits.rs"]
mod llama_logits;

use aie_backend::Model as _;
use aie_candle::{LoadOptions, ModelCode};
use common::{Kind, LlamaCpp, Remove, argmax, candle_greedy, serial, tiny};

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "fn fibonacci(n: u64) -> u64 {\n    // returns the n-th Fibonacci number\n",
    "Three things to check before a long hike:\n1.",
    "hi",
];

fn check(kind: Kind, vocab: &str) {
    check_with(kind, vocab, None);
}

/// With `code` forced if given; otherwise the default code of the arch.
fn check_with(kind: Kind, vocab: &str, code: Option<ModelCode>) {
    let _serial = serial();
    let Some(path) = tiny(kind, vocab) else {
        return;
    };
    let _remove = Remove(path.clone());
    let llama = LlamaCpp::load(&path);
    let opts = LoadOptions {
        model_code: code,
        ..LoadOptions::with_threads(2)
    };
    let model = aie_candle::Model::load(&path, &opts).expect("candle loads");
    for text in PROMPTS {
        let prompt = model.tokenize(text, true).unwrap();
        let want = llama.greedy(&prompt, 32);
        let got = candle_greedy(&model, &prompt, 32);
        assert_eq!(
            got,
            want,
            "{kind:?} ({:?}) with the {vocab} vocabulary, prompt {text:?}",
            model.model_code()
        );
        eprintln!(
            "{kind:?}/{vocab}/{:?} {text:?}: {} tokens agree",
            model.model_code(),
            got.tokens.len()
        );
    }
}

/// The default code (upstream) and our own, forced: both must match.
/// The widest gap, in logits, by which the default (upstream) code may
/// prefer another token than llama.cpp did.
const TOLERANCE: f32 = 0.01;

/// Teacher-forced agreement for the default code: llama.cpp generates, and at
/// each step candle's own top token must be llama.cpp's, or else within
/// [`TOLERANCE`] logits of it (a near tie). Prints how many steps missed.
fn check_teacher_forced(kind: Kind, vocab: &str) {
    let _serial = serial();
    let Some(path) = tiny(kind, vocab) else {
        return;
    };
    let _remove = Remove(path.clone());
    let llama = LlamaCpp::load(&path);
    let model =
        aie_candle::Model::load(&path, &LoadOptions::with_threads(2)).expect("candle loads");
    for text in PROMPTS {
        let prompt = model.tokenize(text, true).unwrap();
        let want = llama.greedy(&prompt, 32);
        let mut session = model.new_session(1024);
        let mut logits = model.forward_logits(&mut session, &prompt).unwrap();
        let (mut misses, mut worst) = (0, 0f32);
        for (i, &t) in want.tokens.iter().enumerate() {
            common::assert_finite(&format!("{kind:?}/{vocab}, step {i}"), &logits);
            let top = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if top as i32 != t {
                misses += 1;
                worst = worst.max(logits[top] - logits[t as usize]);
            }
            if i + 1 < want.tokens.len() {
                logits = model.forward_logits(&mut session, &[t]).unwrap();
            }
        }
        eprintln!(
            "{kind:?}/{vocab}/{:?} {text:?}: teacher-forced {}/{} agree, widest miss gap {worst:.5} logits",
            model.model_code(),
            want.tokens.len() - misses,
            want.tokens.len()
        );
        assert!(
            worst < TOLERANCE,
            "{kind:?}/{vocab}, {text:?}: {misses} misses, the widest {worst} logits"
        );
    }
}

#[test]
fn qwen3_matches_llama_cpp() {
    check(Kind::Qwen3, "qwen2");
}

#[test]
fn qwen3_own_code_matches_llama_cpp() {
    check_with(Kind::Qwen3, "qwen2", Some(ModelCode::Own));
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
fn llama_own_code_matches_llama_cpp() {
    check_with(Kind::Llama, "llama-spm", Some(ModelCode::Own));
}

#[test]
fn gemma3_matches_llama_cpp() {
    check(Kind::Gemma3, "llama-spm");
}

#[test]
fn gemma3_with_rope_scaling_matches_llama_cpp() {
    check(Kind::Gemma3Scaled, "llama-spm");
}

#[test]
fn muse_glimmer_matches_llama_cpp() {
    check(Kind::MuseGlimmer, "qwen2");
}

/// Greedy tokens don't show the logit scale or the softcap (both keep the
/// order), so here the values are compared: llama.cpp's logits and ours for
/// the same tokens, a prompt and 24 steps after it. Both round to f16, but
/// not quite alike: llama.cpp's tiled CPU flash attention (long prompts)
/// keeps the queries in f32. Hence [`TOLERANCE`].
#[test]
fn muse_glimmer_logits_match_llama_cpp() {
    let _serial = serial();
    let Some(path) = tiny(Kind::MuseGlimmer, "qwen2") else {
        return;
    };
    let _remove = Remove(path.clone());
    let llama = llama_logits::Llama::load(&path, false);
    let model =
        aie_candle::Model::load(&path, &LoadOptions::with_threads(2)).expect("candle loads");
    for text in PROMPTS {
        let prompt = model.tokenize(text, true).unwrap();
        let (tokens, want) = llama.run(Default::default(), &prompt, None, 24);
        let mut session = model.new_session(1024);
        let mut got = vec![model.forward_logits(&mut session, &prompt).unwrap()];
        for &t in tokens.iter().take(want.len().saturating_sub(1)) {
            got.push(model.forward_logits(&mut session, &[t]).unwrap());
        }
        got.truncate(want.len());
        let diff = common::compare(&got, &want);
        eprintln!("muse-glimmer {text:?} ({} tokens): {diff}", prompt.len());
        assert!(
            diff.agree == diff.steps && diff.max < TOLERANCE,
            "muse-glimmer {text:?}: {diff}"
        );
    }
}

/// The other pairings of architecture and vocabulary, for variety in token
/// ids and in which tokens end generation.
#[test]
fn other_vocabularies_match_llama_cpp() {
    check_with(Kind::Qwen3, "llama-spm", Some(ModelCode::Own));
    check_with(Kind::Llama, "qwen2", Some(ModelCode::Own));
    // Upstream rounds nothing to f16 where llama.cpp does, so two nearly
    // tied tokens can go either way here: see `check_teacher_forced`.
    check_teacher_forced(Kind::Qwen3, "llama-spm");
    check_teacher_forced(Kind::Llama, "qwen2");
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

/// The two ways to run the experts of a Qwen 3 MoE (one job over chunks, one
/// `QMatMul` per expert matrix) are the same math: greedy output must match.
#[test]
fn moe_modes_agree() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Qwen3Moe, Kind::Qwen3Moe.default_vocab()) else {
        return;
    };
    let _remove = Remove(path.clone());
    let load = |moe| {
        let opts = LoadOptions {
            moe,
            ..LoadOptions::with_threads(2)
        };
        aie_candle::Model::load(&path, &opts).expect("candle loads")
    };
    let one_job = load(aie_candle::MoeMode::OneJob);
    let per_expert = load(aie_candle::MoeMode::PerExpert);
    for text in PROMPTS {
        let prompt = one_job.tokenize(text, true).unwrap();
        let a = candle_greedy(&one_job, &prompt, 32);
        let b = candle_greedy(&per_expert, &prompt, 32);
        assert_eq!(a, b, "prompt {text:?}");
    }
}
