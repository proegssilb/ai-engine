//! Flint's text path: the loader against llama.cpp on a tiny random model
//! (the same convention as [`tiny_parity`]), with prompts that cross the
//! sliding window and the prefill kernel's row threshold, in both prefill
//! environments; and proof that the attention sinks are computed.

mod common;

use aie_backend::Model as _;
use aie_candle::{Devices, LoadOptions, Place, Placement, predict, support};
use aie_gguf::{Gguf, write::Writer};
use common::{Kind, LlamaCpp, Remove, candle_greedy, serial, tiny};
use std::path::{Path, PathBuf};

/// Long enough (past the window of 8 and the 32-row prefill threshold) that
/// every sequence attends over masked and unmasked keys alike.
const PROMPTS: &[&str] = &[
    "The capital of France is Paris, and its largest city is Lyon. \
     The river through it is the Seine. ",
    "Three things to check before a long hike: water, map, and boots. \
     fn fibonacci(n: u64) -> u64 { n } // the n-th Fibonacci number, twice",
    "hi",
];

fn parity() {
    let Some(path) = tiny(Kind::Flint, Kind::Flint.default_vocab()) else {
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

/// Greedy generation must agree with llama.cpp token for token, with the
/// default environment and with `AIE_CANDLE_PREFILL_ATTN=candle`: the env is
/// read once per process, so the second run re-executes this test binary.
#[test]
fn matches_llama_cpp_in_both_prefill_envs() {
    {
        let _serial = serial();
        parity();
    }
    if std::env::var_os("AIE_FLINT_CHILD").is_none() {
        let exe = std::env::current_exe().expect("this test binary");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "matches_llama_cpp_in_both_prefill_envs",
                "--nocapture",
            ])
            .env("AIE_CANDLE_PREFILL_ATTN", "candle")
            .env("AIE_FLINT_CHILD", "1")
            .status()
            .expect("running the candle-prefill child");
        assert!(status.success(), "the candle prefill child failed");
    }
}

/// What `predict` says the file needs is what the model takes: the sinks,
/// the leading dense layers' place among the routed ones and the shared
/// expert all count.
#[test]
fn predicted_memory_matches_the_allocation() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Flint, Kind::Flint.default_vocab()) else {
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

/// The tiny model at `source`, written again with `blk.<l>.attn_sinks.weight`
/// zeroed (or dropped, with `drop`), everything else untouched.
fn sinks_rewritten(source: &Path, name: &str, drop: bool) -> Remove {
    let g = Gguf::open(source).unwrap();
    let bytes = std::fs::read(source).unwrap();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        w = w.kv(k.clone(), v.clone());
    }
    for t in &g.tensors {
        if t.name.ends_with("attn_sinks.weight") {
            if drop {
                continue;
            }
            let n = t.size as usize / 4;
            let data = vec![0u8; n * 4];
            w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
        } else {
            let at = g.file_offset(t) as usize;
            let data = bytes[at..at + t.size as usize].to_vec();
            w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
        }
    }
    let path: PathBuf = std::env::temp_dir().join(format!(
        "aie-candle-flint-{name}-{}.gguf",
        std::process::id()
    ));
    w.write_file(&path).expect("writing the model");
    Remove(path)
}

/// The synthetic sinks are clearly non-zero, so zeroing them must move the
/// logits: an engine that ignored them would agree with itself here.
#[test]
fn zeroed_sinks_change_the_logits() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Flint, Kind::Flint.default_vocab()) else {
        return;
    };
    let source = Remove(path.clone());
    let zeroed = sinks_rewritten(&source.0, "sinks-zero", false);
    let model =
        aie_candle::Model::load(&source.0, &LoadOptions::with_threads(2)).expect("candle loads");
    let mut session = model.new_session(1024);
    let prompt = model.tokenize(PROMPTS[0], true).unwrap();
    let with = model.forward_logits(&mut session, &prompt).unwrap();
    common::assert_finite("with sinks", &with);
    let model = aie_candle::Model::load(&zeroed.0, &LoadOptions::with_threads(2))
        .expect("candle loads the zeroed model");
    let mut session = model.new_session(1024);
    let without = model.forward_logits(&mut session, &prompt).unwrap();
    common::assert_finite("without sinks", &without);
    let gap = with
        .iter()
        .zip(&without)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gap > 1e-3, "zeroing the sinks moved nothing (max {gap})");
}

/// A sink a layer must have: dropping one leaves the engine computing
/// something else than the file describes.
#[test]
fn a_missing_sink_is_refused() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Flint, Kind::Flint.default_vocab()) else {
        return;
    };
    let source = Remove(path.clone());
    let bad = sinks_rewritten(&source.0, "no-sink", true);
    let shards = aie_gguf::open_shards(&bad.0, false).unwrap();
    let why = support(&shards).expect_err("support refuses");
    assert!(why.contains("attn_sinks.weight"), "{why}");
    let e = aie_candle::Model::load(&bad.0, &LoadOptions::with_threads(2))
        .err()
        .expect("the loader refuses");
    assert!(e.to_string().contains("attn_sinks.weight"), "{e}");
}

/// The router's bias (`blk.N.ffn_exp_probs_b.bias`), which a production
/// Flint file may carry: refused by name, not silently dropped.
#[test]
fn a_router_bias_is_refused() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Flint, Kind::Flint.default_vocab()) else {
        return;
    };
    let source = Remove(path.clone());
    let g = Gguf::open(&source.0).unwrap();
    let bytes = std::fs::read(&source.0).unwrap();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        w = w.kv(k.clone(), v.clone());
    }
    for t in &g.tensors {
        let at = g.file_offset(t) as usize;
        w = w.tensor_data(
            t.name.clone(),
            t.ty,
            &t.dims,
            bytes[at..at + t.size as usize].to_vec(),
        );
    }
    let zeros: Vec<u8> = [0f32; 8].iter().flat_map(|f| f.to_le_bytes()).collect();
    w = w.tensor_data(
        String::from("blk.1.ffn_exp_probs_b.bias"),
        aie_gguf::GgmlType::F32,
        &[8u64],
        zeros,
    );
    let path: PathBuf =
        std::env::temp_dir().join(format!("aie-candle-flint-bias-{}.gguf", std::process::id()));
    w.write_file(&path).expect("writing the model");
    let bad = Remove(path);
    let shards = aie_gguf::open_shards(&bad.0, false).unwrap();
    let why = support(&shards).expect_err("support refuses");
    assert!(why.contains("ffn_exp_probs_b.bias"), "{why}");
}
