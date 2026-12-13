//! Against llama.cpp's own tokenizer tests: the vocabulary-only GGUF files and
//! expected token ids in `vendor/llama.cpp/models` (`ggml-vocab-*.gguf`,
//! `.inp`, `.out`), which llama.cpp's `test-tokenizer-0` checks itself
//! against. Same call as that test: no BOS/EOS, special tokens not parsed.
//!
//! Skips with a message if the llama.cpp submodule isn't checked out.

use aie_tokenizer::Tokenizer;
use std::path::{Path, PathBuf};

fn vocab(name: &str) -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/llama.cpp/models")
        .join(format!("ggml-vocab-{name}.gguf"));
    if p.exists() {
        Some(p)
    } else {
        eprintln!(
            "skipping: {} not found (git submodule update --init)",
            p.display()
        );
        None
    }
}

fn open(path: &Path) -> Tokenizer {
    let g = aie_gguf::Gguf::open_header(path).expect("vocab file reads");
    Tokenizer::from_gguf(&g).expect("tokenizer builds")
}

/// The `.inp`/`.out` pairs, split as `test-tokenizer-0.cpp` splits them.
fn cases(path: &Path) -> Vec<(String, Vec<i32>)> {
    let inp = std::fs::read_to_string(path.with_extension("gguf.inp")).unwrap();
    let out = std::fs::read_to_string(path.with_extension("gguf.out")).unwrap();
    let mut inputs: Vec<&str> = inp.split("\n__ggml_vocab_test__\n").collect();
    // the C++ reader stops at the end, so a trailing separator ends the list
    if inp.ends_with("\n__ggml_vocab_test__\n") {
        inputs.pop();
    }
    let outputs: Vec<Vec<i32>> = out
        .lines()
        .map(|l| l.split_whitespace().map(|t| t.parse().unwrap()).collect())
        .collect();
    assert_eq!(inputs.len(), outputs.len(), "inputs and outputs pair up");
    inputs
        .into_iter()
        .map(str::to_string)
        .zip(outputs)
        .collect()
}

#[test]
fn qwen2_matches_llama_cpps_expected_tokens() {
    let Some(path) = vocab("qwen2") else { return };
    let tok = open(&path);
    let cases = cases(&path);
    assert!(cases.len() > 30, "the test file has its cases");
    for (text, want) in cases {
        let got = tok.tokenize(&text, false).unwrap();
        assert_eq!(got, want, "tokenizing {text:?}");
        // and back: the pieces spell the text again
        let bytes: Vec<u8> = got.iter().flat_map(|&t| tok.piece(t, false)).collect();
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            text,
            "detokenizing {text:?}"
        );
    }
}

#[test]
fn qwen2_special_tokens_are_read_only_when_asked() {
    let Some(path) = vocab("qwen2") else { return };
    let tok = open(&path);
    let text = "<|im_start|>user\nhi<|im_end|>";
    let with = tok.tokenize(text, true).unwrap();
    let im_start = with[0];
    assert_eq!(tok.piece(im_start, true), b"<|im_start|>");
    // a control token renders as nothing unless asked
    assert_eq!(tok.piece(im_start, false), b"");
    assert_eq!(
        *with.last().unwrap(),
        tok.tokenize("<|im_end|>", true).unwrap()[0]
    );
    // without `special` the markers are plain text
    let without = tok.tokenize(text, false).unwrap();
    assert!(!without.contains(&im_start));
    assert!(without.len() > with.len());
    // Qwen adds no BOS
    assert_eq!(
        tok.tokenize("hi", true).unwrap(),
        tok.tokenize("hi", false).unwrap()
    );
}

#[test]
fn other_tokenizers_are_refused_not_guessed() {
    for name in ["llama-spm", "gpt-2", "llama-bpe"] {
        let Some(path) = vocab(name) else { return };
        let g = aie_gguf::Gguf::open_header(&path).unwrap();
        let e = Tokenizer::from_gguf(&g).err().expect("refused");
        assert!(e.0.contains("isn't supported yet"), "{name}: {e}");
    }
}

#[test]
fn an_id_outside_the_vocabulary_renders_nothing() {
    let Some(path) = vocab("qwen2") else { return };
    let tok = open(&path);
    assert!(tok.piece(-1, true).is_empty());
    assert!(tok.piece(tok.n_vocab() as i32, true).is_empty());
}
