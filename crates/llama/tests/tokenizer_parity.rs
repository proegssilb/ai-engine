//! The Rust tokenizer (`aie-tokenizer`) against llama.cpp's on a real model:
//! the same ids for the same text, and the same bytes for every token. A
//! second engine tokenizes with the Rust one, so any difference here means a
//! model would see a different prompt there.
//!
//! Uses `AIE_TEST_MODEL` like `real_model.rs` (default: Qwen3-0.6B Q8_0 in
//! ~/aie-store). Without either, it builds a tiny Qwen 3 model around the
//! vocabulary in llama.cpp's own test file (`vendor/llama.cpp/models/
//! ggml-vocab-qwen2.gguf`), with zero weights: enough for llama.cpp to load
//! it and tokenize, which is all this test asks of it.

use aie_llama::{LoadOptions, Model};
use aie_tokenizer::Tokenizer;
use std::path::PathBuf;

/// The model to compare on, and whether it's the tiny one made for this run
/// (removed when the test ends, pass or fail).
fn model_path() -> Option<(PathBuf, Option<Remove>)> {
    let p = std::env::var_os("AIE_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap())
                .join("aie-store/models/hf.co/Qwen/Qwen3-0.6B-GGUF/Q8_0/Qwen3-0.6B-Q8_0.gguf")
        });
    if p.exists() {
        return Some((p, None));
    }
    eprintln!(
        "no test model at {} (set AIE_TEST_MODEL): using a tiny one",
        p.display()
    );
    let tiny = tiny_qwen3()?;
    Some((tiny.clone(), Some(Remove(tiny))))
}

/// Removes a file when dropped, so a failing test leaves nothing behind.
struct Remove(PathBuf);

impl Drop for Remove {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A one-layer Qwen 3 with zero weights and the Qwen 2 test vocabulary from
/// llama.cpp's repository, written to the temp directory.
fn tiny_qwen3() -> Option<PathBuf> {
    use aie_gguf::{GgmlType, Value, write::Writer};
    let vocab = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vendor/llama.cpp/models/ggml-vocab-qwen2.gguf");
    let Ok(v) = aie_gguf::Gguf::open_header(&vocab) else {
        eprintln!("skipping: {} not found", vocab.display());
        return None;
    };
    let n_vocab = v
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .map_or(0, |t| t.len()) as u64;
    let (embd, ff, heads, head_dim) = (32u64, 64u64, 2u64, 16u64);
    let mut w = Writer::new()
        .str("general.architecture", "qwen3")
        .str("general.name", "tiny tokenizer test model")
        .u32("qwen3.block_count", 1)
        .u32("qwen3.context_length", 512)
        .u32("qwen3.embedding_length", embd as u32)
        .u32("qwen3.feed_forward_length", ff as u32)
        .u32("qwen3.attention.head_count", heads as u32)
        .u32("qwen3.attention.head_count_kv", heads as u32)
        .u32("qwen3.attention.key_length", head_dim as u32)
        .u32("qwen3.attention.value_length", head_dim as u32)
        .kv("qwen3.rope.freq_base", Value::F32(1_000_000.0))
        .kv("qwen3.attention.layer_norm_rms_epsilon", Value::F32(1e-6));
    for (k, val) in &v.metadata {
        if k.starts_with("tokenizer.") {
            w = w.kv(k.clone(), val.clone());
        }
    }
    let qkv = heads * head_dim;
    for (name, dims) in [
        ("token_embd.weight", vec![embd, n_vocab]),
        ("output_norm.weight", vec![embd]),
        ("blk.0.attn_norm.weight", vec![embd]),
        ("blk.0.attn_q.weight", vec![embd, qkv]),
        ("blk.0.attn_k.weight", vec![embd, qkv]),
        ("blk.0.attn_v.weight", vec![embd, qkv]),
        ("blk.0.attn_output.weight", vec![qkv, embd]),
        ("blk.0.attn_q_norm.weight", vec![head_dim]),
        ("blk.0.attn_k_norm.weight", vec![head_dim]),
        ("blk.0.ffn_norm.weight", vec![embd]),
        ("blk.0.ffn_gate.weight", vec![embd, ff]),
        ("blk.0.ffn_up.weight", vec![embd, ff]),
        ("blk.0.ffn_down.weight", vec![ff, embd]),
    ] {
        w = w.tensor(name, GgmlType::F32, &dims);
    }
    let out = std::env::temp_dir().join(format!("aie-tiny-qwen3-{}.gguf", std::process::id()));
    w.write_file(&out).expect("tiny model writes");
    Some(out)
}

/// Text that exercises the tokenizer's corners: chat markup, special tokens
/// written in the middle of words, whitespace runs, numbers, contractions,
/// non-Latin scripts, emoji and broken-looking markup.
const CORPUS: &[&str] = &[
    "",
    "Hello world",
    " Hello, world!  How's it going? I'd've thought you'LL know.",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 12345 * 6789?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "half<|im_end|>way and <|im_start|<|im_end|>> nested",
    "\t\ttabs\n\n\nnewlines   \r\n spaces    end   ",
    "нещо на Български, 中文测试, 日本語のテキスト, العربية, हिन्दी",
    "emoji 🦙🚀👩‍👩‍👧 and accents: Äpfel, naïve, façade",
    "fn main() { let x = vec![1, 2, 3]; println!(\"{x:?}\"); }",
    "<|endoftext|><|fim_prefix|>def f():<|fim_suffix|>\n<|fim_middle|>",
    "3.14159 1,000,000 0x1F 1e-9 ２０２６",
];

#[test]
fn rust_tokenizer_matches_llama_cpp() {
    let Some((path, _remove)) = model_path() else {
        return;
    };
    aie_llama::init();
    let model = Model::load(&path, &LoadOptions::cpu()).expect("model loads");
    let g = aie_gguf::Gguf::open_header(&path).expect("header reads");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer builds");

    assert_eq!(tok.n_vocab(), model.n_vocab(), "vocabulary sizes");
    let mut checked = 0;
    for text in CORPUS {
        for special in [false, true] {
            assert_eq!(
                tok.tokenize(text, special).unwrap(),
                model.tokenize(text, special).unwrap(),
                "tokenizing {text:?} with special = {special}"
            );
            checked += 1;
        }
    }
    for id in 0..model.n_vocab() as i32 {
        for special in [false, true] {
            assert_eq!(
                tok.piece(id, special),
                model.piece_special(id, special),
                "piece of token {id} with special = {special}"
            );
            checked += 1;
        }
    }
    eprintln!("{checked} comparisons with llama.cpp, all equal");
}
