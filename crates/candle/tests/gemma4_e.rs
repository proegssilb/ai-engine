//! Gemma 4 E-series — per-layer embeddings and shared keys and values — on
//! the tiny Gemma 4 of `fixtures/goldens/`: a per-layer embedding table of
//! width [`N_PL`] feeds every layer's block a gate, projection and post-norm
//! of its own, and the last [`SHARED`] layers read the keys and values of the
//! layers before them instead of keeping any (their own key, value and
//! key-norm tensors are left out of the file, as a converted file leaves
//! them out). The model is written here with the `aie-gguf` writer and
//! checked against the vendored llama.cpp.
#![allow(unsafe_code)]

mod common;
#[path = "common/goldens.rs"]
mod goldens;
#[path = "common/llama_logits.rs"]
mod llama_logits;

use aie_backend::{Sampling, Session as _, Token};
use aie_candle::{
    BatchSeq, Devices, LoadOptions, Model, Place, Placement, kv_per_token, predict, support,
};
use aie_gguf::{GgmlType, Gguf, Value, write::Writer};
use common::{Remove, argmax, serial};
use goldens::{Tol, compare, compare_logits};
use llama_logits::{Llama, Settings, relative};
use std::path::Path;
use std::sync::Arc;

/// As for the other architectures: keys and values are rounded to f16.
const TOL: Tol = Tol::new(5e-4, 5e-3);

/// The tiny Gemma 4's width and depth (see `tools/goldens/gemma4_goldens.py`).
const EMBD: u64 = 32;
const LAYERS: u64 = 4;
/// `gemma4.embedding_length_per_layer_input`: one table row's width.
const N_PL: u64 = 8;
/// `gemma4.attention.shared_kv_layers`: the run's last layers read the keys
/// and values of the layers before them (`start = LAYERS - SHARED = 2`: the
/// sliding layer 2 reads layer 0, the full layer 3 reads layer 1).
const SHARED: u64 = 2;

fn prompt() -> Vec<Token> {
    let n: usize = std::env::var("AIE_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    (0..n).map(|i| [5, 17, 29, 41, 53, 61, 7][i % 7]).collect()
}
const DECODE: &[Token] = &[11, 23, 35, 47];

/// A deterministic stream of numbers (xorshift): the same model every run.
struct Random(u64);

impl Random {
    /// `n` values in `[-scale, scale)`.
    fn values(&mut self, n: u64, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// Norm weights: around 1, never 0.
    fn norm(&mut self, n: u64) -> Vec<f32> {
        self.values(n, 0.4).iter().map(|v| 1.0 + v).collect()
    }
}

/// The tiny Gemma 4 written again as an E-series run: the per-layer
/// embedding hparams set, the per-layer tensors appended (dims innermost
/// first, as GGUF lists them; a token's row of the table holds layer `l`'s
/// width-`N_PL` slice at `l * N_PL`, layer-major), and the shared layers'
/// own key, value and key-norm tensors left out. Returns the path and the
/// vocabulary size.
fn e_model() -> (Remove, usize) {
    let source = goldens::dir().join("tiny-gemma4.gguf");
    let g = Gguf::open(&source).expect("the tiny-gemma4 fixture");
    let bytes = std::fs::read(&source).expect("the tiny-gemma4 fixture");
    let vocab = g
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .map_or(0, |t| t.len());
    let mut rnd = Random(0x8BAD_F00D_1234_5678);
    let fan = |n: u64| (3.0 / n as f32).sqrt();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        // the converter writes both E-series hparams as 0 when absent; the
        // file carries them, so they are replaced, not added twice
        if !matches!(
            k.as_str(),
            "gemma4.embedding_length_per_layer_input" | "gemma4.attention.shared_kv_layers"
        ) {
            w = w.kv(k.clone(), v.clone());
        }
    }
    w = w
        .u32("gemma4.embedding_length_per_layer_input", N_PL as u32)
        .u32("gemma4.attention.shared_kv_layers", SHARED as u32);
    let shared = |name: &str| {
        (SHARED as usize..LAYERS as usize).any(|l| {
            name == format!("blk.{l}.attn_k.weight")
                || name == format!("blk.{l}.attn_v.weight")
                || name == format!("blk.{l}.attn_k_norm.weight")
        })
    };
    for t in &g.tensors {
        if shared(&t.name) {
            continue;
        }
        let from = g.file_offset(t) as usize;
        let data = bytes[from..from + t.size as usize].to_vec();
        w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
    }
    let add = |w: Writer, name: &str, dims: Vec<u64>, values: Vec<f32>| {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.tensor_data(name, GgmlType::F32, &dims, data)
    };
    let width = N_PL * LAYERS;
    // one row per token, every layer's slice in it: nothing zero anywhere
    let table: Vec<f32> = (0..vocab).flat_map(|_| rnd.values(width, 1.0)).collect();
    w = add(
        w,
        "per_layer_token_embd.weight",
        vec![width, vocab as u64],
        table,
    );
    w = add(
        w,
        "per_layer_model_proj.weight",
        vec![EMBD, width],
        rnd.values(EMBD * width, fan(EMBD)),
    );
    w = add(w, "per_layer_proj_norm.weight", vec![N_PL], rnd.norm(N_PL));
    // every layer's block runs on every layer, the shared ones included
    for l in 0..LAYERS {
        let p = format!("blk.{l}.");
        w = add(
            w,
            &format!("{p}inp_gate.weight"),
            vec![EMBD, N_PL],
            rnd.values(EMBD * N_PL, fan(EMBD)),
        );
        w = add(
            w,
            &format!("{p}proj.weight"),
            vec![N_PL, EMBD],
            rnd.values(N_PL * EMBD, fan(N_PL)),
        );
        w = add(
            w,
            &format!("{p}post_norm.weight"),
            vec![EMBD],
            rnd.norm(EMBD),
        );
    }
    let path = std::env::temp_dir().join(format!(
        "aie-candle-tiny-gemma4-e-{}-{vocab}-{n_pl}-{shared}.gguf",
        std::process::id(),
        n_pl = N_PL,
        shared = SHARED,
    ));
    w.write_file(&path).expect("the E-series model writes");
    (Remove(path), vocab)
}

fn load(path: &Path) -> Arc<Model> {
    Model::load(
        path,
        &LoadOptions {
            devices: Devices::all_cpu(),
            ..LoadOptions::with_threads(2)
        },
    )
    .expect("candle loads the E-series Gemma 4")
}

/// Prefill and forced decode, step by step against llama.cpp.
#[test]
fn logits_match_llama_cpp() {
    let _serial = serial();
    // the per-layer gate's gelu must compute the way llama.cpp's CPU build does
    aie_candle::set_ggml_rounding(aie_candle::ggml::GELU);
    let (file, vocab) = e_model();
    let model = load(&file.0);
    let llama = Llama::load(&file.0, false);
    let (_, theirs) = llama.run(Default::default(), &prompt(), Some(DECODE), 0);
    let mut session = model.new_session(256);
    let mut feed = prompt();
    for (step, want) in theirs.iter().enumerate() {
        let ours = model.forward_logits(&mut session, &feed).unwrap();
        compare_logits(&format!("llama.cpp, step {step}"), &ours, want, vocab, TOL);
        feed = vec![DECODE[step]];
    }
    aie_candle::set_ggml_rounding(0);
}

/// The embedding row and every layer's output, against llama.cpp's.
#[test]
fn every_layer_matches_llama_cpp() {
    let _serial = serial();
    aie_candle::set_ggml_rounding(aie_candle::ggml::GELU);
    let (file, _) = e_model();
    let model = load(&file.0);
    let llama = Llama::load(&file.0, false);
    let theirs = llama.layers(Settings::default(), &prompt());
    drop(llama);
    let mut session = model.new_session(256);
    aie_candle::capture_layers(true);
    let _ = model.forward_logits(&mut session, &prompt()).unwrap();
    let ours = aie_candle::captured_layers();
    aie_candle::capture_layers(false);
    aie_candle::set_ggml_rounding(0);
    assert_eq!(ours.len(), LAYERS as usize + 1);
    assert_eq!(ours.len(), theirs.len());
    for (i, (o, t)) in ours.iter().zip(theirs.iter()).enumerate().skip(1) {
        let (max, rms) = relative(o, t);
        eprintln!("layer {i}: max rel {max:.3e}, RMS rel {rms:.3e}");
        assert!(
            rms < 5e-3 && max < 5e-2,
            "layer {i} differs from llama.cpp: max rel {max:.3e}, RMS rel {rms:.3e}"
        );
    }
}

/// A second prompt that shares the start of the first rolls the cache back —
/// across the shared layers, whose sources' slots the rollback must cut too —
/// and gives what a fresh session gives.
#[test]
fn a_cached_prefix_gives_the_same_tokens() {
    let _serial = serial();
    let (file, _) = e_model();
    let model = load(&file.0);
    let long: Vec<Token> = (0..40).map(|i| 5 + i as Token * 7).collect();
    let second: Vec<Token> = [&long[..19], &long[30..40]].concat();
    let run = |s: &mut aie_candle::Session, p: &[Token]| {
        s.generate(p, 12, &Sampling::greedy(), &mut |_| true)
            .unwrap()
    };
    let mut warm = model.new_session(256);
    run(&mut warm, &long);
    let (got, want) = (
        run(&mut warm, &second),
        run(&mut model.new_session(256), &second),
    );
    assert_eq!(got.reused_tokens, 19);
    assert_eq!(got.tokens, want.tokens);
}

/// Prompts of different lengths — past the sliding window's eight tokens, so
/// the shared layers read their sources' slots long after the window moved on
/// — decoded together give what each gives alone.
#[test]
fn batched_sequences_give_what_each_gives_alone() {
    let _serial = serial();
    let (file, _) = e_model();
    let model = load(&file.0);
    let long: Vec<Token> = (0..40).map(|i| 5 + i as Token * 7).collect();
    let prompts = [&long[..5], &long[3..20], &long[..40]];
    let mut pool = model.new_batch_pool(3 * 256).unwrap();
    let mut seqs: Vec<BatchSeq> = prompts.iter().map(|_| BatchSeq::new()).collect();
    let mut feed: Vec<Vec<Token>> = prompts.iter().map(|p| p.to_vec()).collect();
    let mut got = vec![Vec::new(); prompts.len()];
    for _ in 0..10 {
        let mut work: Vec<_> = seqs
            .iter_mut()
            .zip(&feed)
            .map(|(s, t)| (s, t.as_slice(), true))
            .collect();
        let out = model.forward_batch_logits(&mut pool, &mut work).unwrap();
        for (i, l) in out.into_iter().enumerate() {
            let l = l.expect("logits");
            feed[i] = vec![argmax(&l) as Token];
            got[i].push(l);
        }
    }
    for (i, p) in prompts.iter().enumerate() {
        let mut session = model.new_session(256);
        let mut feed = p.to_vec();
        for (step, together) in got[i].iter().enumerate() {
            let alone = model.forward_logits(&mut session, &feed).unwrap();
            let what = format!("sequence {i}, step {step}");
            compare(&what, together, &alone, Tol::new(1e-4, 1e-3));
            feed = vec![argmax(together) as Token];
        }
    }
}

/// The shared layers keep no keys and values: the accounting counts what the
/// dense model counts minus the two shared layers' share, and `support`
/// accepts the file the writer made.
#[test]
fn the_shared_layers_own_no_keys_and_values() {
    let _serial = serial();
    let (file, _) = e_model();
    let model = load(&file.0);
    let cpu = Placement::single(Place::Cpu);
    let shards = aie_gguf::open_shards(&file.0, false).expect("the headers parse");
    assert_eq!(support(&shards), Ok(()));
    assert_eq!(&predict(model.config(), &shards, &cpu), model.allocated());
    // keys and values of the two layers that keep them, f32: layer 0's
    // 2·2·8 and layer 1's 2·1·16 per token, times four bytes
    assert_eq!(kv_per_token(model.config(), &cpu)[&Place::Cpu], 256);
    let dense = Model::load(
        &goldens::dir().join("tiny-gemma4.gguf"),
        &LoadOptions::with_threads(2),
    )
    .expect("the dense tiny-gemma4 loads");
    // all four layers keep them: twice what the E-series run counts
    assert_eq!(kv_per_token(dense.config(), &cpu)[&Place::Cpu], 512);
}

/// A prompt twenty tokens past the window's eight, decoded one token at a
/// time well past it: the shared layers read their sources' slots through the
/// whole run, on rows the vendor prunes before the shared layers and we
/// compute and mask.
#[test]
fn a_prompt_past_the_window_matches_llama_cpp() {
    let _serial = serial();
    aie_candle::set_ggml_rounding(aie_candle::ggml::GELU);
    let (file, vocab) = e_model();
    let model = load(&file.0);
    let llama = Llama::load(&file.0, false);
    let long: Vec<Token> = (0..20).map(|i| 5 + i as Token * 7).collect();
    let (_, theirs) = llama.run(Default::default(), &long, Some(DECODE), 0);
    let mut session = model.new_session(256);
    let mut feed = long.clone();
    for (step, want) in theirs.iter().enumerate() {
        let ours = model.forward_logits(&mut session, &feed).unwrap();
        compare_logits(&format!("llama.cpp, step {step}"), &ours, want, vocab, TOL);
        feed = vec![DECODE[step]];
    }
    aie_candle::set_ggml_rounding(0);
}
