//! Muse-Glimmer's text path: the loader against llama.cpp on a tiny random
//! model (the same convention as [`tiny_parity`]), and the refusals of files
//! this engine would run wrong.

mod common;

use aie_backend::Model as _;
use aie_candle::{Devices, LoadOptions, Place, Placement, predict, support};
use aie_gguf::{Gguf, write::Writer};
use common::{Kind, LlamaCpp, Remove, Tweak, candle_greedy, serial, tiny_with};
use std::path::{Path, PathBuf};

const PROMPTS: &[&str] = &[
    "The capital of France is",
    "fn fibonacci(n: u64) -> u64 {\n    // returns the n-th Fibonacci number\n",
    "Three things to check before a long hike:\n1.",
    "hi",
];

/// The tiny model at `source`, written again without the metadata key `kv`
/// and the tensor `tensor`.
fn rewritten(source: &Path, name: &str, kv: Option<&str>, tensor: Option<&str>) -> Remove {
    let g = Gguf::open(source).unwrap();
    let bytes = std::fs::read(source).unwrap();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        if Some(k.as_str()) != kv {
            w = w.kv(k.clone(), v.clone());
        }
    }
    for t in &g.tensors {
        if Some(t.name.as_str()) != tensor {
            let at = g.file_offset(t) as usize;
            let data = bytes[at..at + t.size as usize].to_vec();
            w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
        }
    }
    let path: PathBuf = std::env::temp_dir().join(format!(
        "aie-candle-muse-glimmer-{name}-{}.gguf",
        std::process::id()
    ));
    w.write_file(&path).expect("writing the model");
    Remove(path)
}

/// Greedy generation must agree with llama.cpp token for token, on every
/// prompt: the graph (gate, post-norms, weightless embedding norm, RoPE on
/// the sliding layers only, scale-then-softcap) is the same.
#[test]
fn matches_llama_cpp() {
    let _serial = serial();
    let Some(path) = tiny_with(
        Kind::MuseGlimmer,
        Kind::MuseGlimmer.default_vocab(),
        &Tweak::default(),
    ) else {
        return;
    };
    let _remove = Remove(path.clone());
    let llama = LlamaCpp::load(&path);
    let model =
        aie_candle::Model::load(&path, &LoadOptions::with_threads(2)).expect("candle loads");
    for text in PROMPTS {
        let prompt = model.tokenize(text, true).unwrap();
        let want = llama.greedy(&prompt, 32);
        let got = candle_greedy(&model, &prompt, 32);
        assert_eq!(got, want, "prompt {text:?}");
        eprintln!("{text:?}: {} tokens agree", got.tokens.len());
    }
}

/// What `predict` says the file needs is what the model takes: the output
/// gate, the post-norms and the weightless embedding norm all count.
#[test]
fn predicted_memory_matches_the_allocation() {
    let _serial = serial();
    let Some(path) = tiny_with(
        Kind::MuseGlimmer,
        Kind::MuseGlimmer.default_vocab(),
        &Tweak::default(),
    ) else {
        return;
    };
    let _remove = Remove(path.clone());
    let model = aie_candle::Model::load(
        &path,
        &LoadOptions {
            devices: Devices::all_cpu(),
            ..LoadOptions::with_threads(2)
        },
    )
    .expect("candle loads");
    let cpu = Placement::single(Place::Cpu);
    let shards = aie_gguf::open_shards(&path, false).expect("the headers parse");
    assert_eq!(support(&shards), Ok(()));
    assert_eq!(&predict(model.config(), &shards, &cpu), model.allocated());
}

/// A file without `logit_scale` would zero every logit under llama.cpp's
/// default of 0: refused by name, before anything runs.
#[test]
fn a_file_without_logit_scale_is_refused() {
    let _serial = serial();
    let Some(path) = tiny_with(
        Kind::MuseGlimmer,
        Kind::MuseGlimmer.default_vocab(),
        &Tweak::default(),
    ) else {
        return;
    };
    let source = Remove(path.clone());
    let bad = rewritten(
        &source.0,
        "no-scale",
        Some("muse-glimmer.logit_scale"),
        None,
    );
    let shards = aie_gguf::open_shards(&bad.0, false).unwrap();
    let why = support(&shards).expect_err("support refuses");
    assert!(why.contains("logit_scale"), "{why}");
    let e = aie_candle::Model::load(&bad.0, &LoadOptions::with_threads(2))
        .err()
        .expect("the loader refuses");
    assert!(e.to_string().contains("logit_scale"), "{e}");
}

/// Every tensor the engine computes with must be in the file: dropping the
/// attention gate leaves it nothing to run.
#[test]
fn a_missing_attention_gate_is_refused() {
    let _serial = serial();
    let Some(path) = tiny_with(
        Kind::MuseGlimmer,
        Kind::MuseGlimmer.default_vocab(),
        &Tweak::default(),
    ) else {
        return;
    };
    let source = Remove(path.clone());
    let bad = rewritten(&source.0, "no-gate", None, Some("blk.0.attn_gate.weight"));
    let shards = aie_gguf::open_shards(&bad.0, false).unwrap();
    let why = support(&shards).expect_err("support refuses");
    assert!(why.contains("blk.0.attn_gate.weight"), "{why}");
    let e = aie_candle::Model::load(&bad.0, &LoadOptions::with_threads(2))
        .err()
        .expect("the loader refuses");
    assert!(e.to_string().contains("attn_gate.weight"), "{e}");
}
