//! The Rust tokenizer (`aie-tokenizer`) against llama.cpp's on real models:
//! the same ids for the same text, and the same bytes for every token. A
//! second engine tokenizes with the Rust one, so any difference here means a
//! model would see a different prompt there.
//!
//! The models: `AIE_TOKENIZER_TEST_MODELS`, a list of GGUF paths (`:`
//! between them), to check several families at once, for example Qwen 3,
//! SmolLM2 and Gemma 3. Without it, `AIE_TEST_MODEL` like `real_model.rs`
//! (default: Qwen3-0.6B Q8_0 in ~/aie-store) if that file exists. And
//! always three tiny models built around the vocabularies in llama.cpp's own
//! test files (`vendor/llama.cpp/models/ggml-vocab-*.gguf`) with zero
//! weights, enough for llama.cpp to load them and tokenize: a Qwen 3
//! (byte-level BPE), a Llama 3 (BPE with `ignore_merges`) and a Llama 2
//! (SentencePiece).

use aie_llama::{LoadOptions, Model};
use aie_tokenizer::Tokenizer;
use std::path::{Path, PathBuf};

/// The real models to compare on, if any are given or found.
fn real_models() -> Vec<PathBuf> {
    if let Some(list) = std::env::var_os("AIE_TOKENIZER_TEST_MODELS") {
        let paths: Vec<PathBuf> = std::env::split_paths(&list)
            .filter(|p| !p.as_os_str().is_empty())
            .collect();
        if !paths.is_empty() {
            return paths;
        }
    }
    let p = std::env::var_os("AIE_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap())
                .join("aie-store/models/hf.co/Qwen/Qwen3-0.6B-GGUF/Q8_0/Qwen3-0.6B-Q8_0.gguf")
        });
    if p.exists() {
        vec![p]
    } else {
        eprintln!(
            "no test model at {} (set AIE_TOKENIZER_TEST_MODELS or AIE_TEST_MODEL)",
            p.display()
        );
        Vec::new()
    }
}

/// Removes a file when dropped, so a failing test leaves nothing behind.
struct Remove(PathBuf);

impl Drop for Remove {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A one-layer model of `arch` (`qwen3` or `llama`) with zero weights and
/// the vocabulary of llama.cpp's `ggml-vocab-{vocab}.gguf`, written to the
/// temp directory.
fn tiny(arch: &str, vocab: &str) -> Option<PathBuf> {
    use aie_gguf::{GgmlType, Value, write::Writer};
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../vendor/llama.cpp/models/ggml-vocab-{vocab}.gguf"
    ));
    let Ok(v) = aie_gguf::Gguf::open_header(&file) else {
        eprintln!("skipping: {} not found", file.display());
        return None;
    };
    let n_vocab = v
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .map_or(0, |t| t.len()) as u64;
    let (embd, ff, heads, head_dim) = (32u64, 64u64, 2u64, 16u64);
    let k = |key: &str| format!("{arch}.{key}");
    let mut w = Writer::new()
        .str("general.architecture", arch)
        .str("general.name", "tiny tokenizer test model")
        .u32(k("block_count"), 1)
        .u32(k("context_length"), 512)
        .u32(k("embedding_length"), embd as u32)
        .u32(k("feed_forward_length"), ff as u32)
        .u32(k("attention.head_count"), heads as u32)
        .u32(k("attention.head_count_kv"), heads as u32)
        .u32(k("attention.key_length"), head_dim as u32)
        .u32(k("attention.value_length"), head_dim as u32)
        .kv(k("rope.freq_base"), Value::F32(1_000_000.0))
        .kv(k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
    for (key, val) in &v.metadata {
        if key.starts_with("tokenizer.") {
            w = w.kv(key.clone(), val.clone());
        }
    }
    let qkv = heads * head_dim;
    let mut tensors = vec![
        ("token_embd.weight", vec![embd, n_vocab]),
        ("output_norm.weight", vec![embd]),
        ("blk.0.attn_norm.weight", vec![embd]),
        ("blk.0.attn_q.weight", vec![embd, qkv]),
        ("blk.0.attn_k.weight", vec![embd, qkv]),
        ("blk.0.attn_v.weight", vec![embd, qkv]),
        ("blk.0.attn_output.weight", vec![qkv, embd]),
        ("blk.0.ffn_norm.weight", vec![embd]),
        ("blk.0.ffn_gate.weight", vec![embd, ff]),
        ("blk.0.ffn_up.weight", vec![embd, ff]),
        ("blk.0.ffn_down.weight", vec![ff, embd]),
    ];
    if arch == "qwen3" {
        tensors.push(("blk.0.attn_q_norm.weight", vec![head_dim]));
        tensors.push(("blk.0.attn_k_norm.weight", vec![head_dim]));
    }
    for (name, dims) in tensors {
        w = w.tensor(name, GgmlType::F32, &dims);
    }
    let out = std::env::temp_dir().join(format!(
        "aie-tiny-{arch}-{vocab}-{}.gguf",
        std::process::id()
    ));
    w.write_file(&out).expect("tiny model writes");
    Some(out)
}

/// Text that exercises the tokenizer's corners: chat markup of each family,
/// special tokens written in the middle of words, whitespace runs, numbers,
/// contractions, non-Latin scripts, emoji and broken-looking markup.
const CORPUS: &[&str] = &[
    "",
    " ",
    "  ",
    "Hello world",
    " Hello, world!  How's it going? I'd've thought you'LL know.",
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 12345 * 6789?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<start_of_turn>user\nhi there<end_of_turn>\n<start_of_turn>model\n",
    "<bos><eos><pad> <s> </s> <unk>x<mask>",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>",
    "half<|im_end|>way and <|im_start|<|im_end|>> nested",
    "\t\ttabs\n\n\nnewlines   \r\n spaces    end   ",
    "a\u{2581}literal\u{2581}\u{2581}metaspace \u{2581}",
    "нещо на Български, 中文测试, 日本語のテキスト, العربية, हिन्दी",
    "emoji 🦙🚀👩‍👩‍👧 and accents: Äpfel, naïve, façade",
    "control \u{1}\u{7f} and private use \u{e000}\u{10ffff}",
    "fn main() { let x = vec![1, 2, 3]; println!(\"{x:?}\"); }",
    "<|endoftext|><|fim_prefix|>def f():<|fim_suffix|>\n<|fim_middle|>",
    "<repo_name>me/repo<file_sep>src/a.rs\n<jupyter_code>print(1)",
    "3.14159 1,000,000 0x1F 1e-9 ２０２６ 123456789012",
];

/// Compare the two tokenizers on one model file.
fn compare(path: &Path) {
    aie_llama::init();
    let model = Model::load(path, &LoadOptions::cpu()).expect("model loads");
    let g = aie_gguf::Gguf::open_header(path).expect("header reads");
    let tok = Tokenizer::from_gguf(&g).expect("tokenizer builds");
    let name = path.display();

    assert_eq!(tok.n_vocab(), model.n_vocab(), "{name}: vocabulary sizes");
    let mut checked = 0;
    for text in CORPUS {
        for special in [false, true] {
            assert_eq!(
                tok.tokenize(text, special).unwrap(),
                model.tokenize(text, special).unwrap(),
                "{name}: tokenizing {text:?} with special = {special}"
            );
            checked += 1;
        }
    }
    for id in 0..model.n_vocab() as i32 {
        for special in [false, true] {
            assert_eq!(
                tok.piece(id, special),
                model.piece_special(id, special),
                "{name}: piece of token {id} with special = {special}"
            );
            checked += 1;
        }
    }
    eprintln!("{name}: {checked} comparisons with llama.cpp, all equal");
}

#[test]
fn rust_tokenizer_matches_llama_cpp_on_real_models() {
    for path in real_models() {
        compare(&path);
    }
}

#[test]
fn rust_tokenizer_matches_llama_cpp_on_tiny_models() {
    for (arch, vocab) in [
        ("qwen3", "qwen2"),
        ("llama", "llama-spm"),
        ("llama", "llama-bpe"),
    ] {
        let Some(path) = tiny(arch, vocab) else {
            continue;
        };
        let _remove = Remove(path.clone());
        compare(&path);
    }
}
