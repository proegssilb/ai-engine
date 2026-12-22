//! The owned GPU decode path for `qwen4exp` against candle's own path, on a
//! small quantized model made here (the golden tiny model is all f32 and too
//! narrow for the GPU kernels): recurrent state, PLE, hyper-connections and
//! sparse attention, well past the length where its indexer starts dropping
//! blocks, so that the steps choose blocks on the GPU. On the CPU the model
//! is only checked to load and to have an owned step for every block.
//! Real models are compared by `owned.rs`.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_candle::{LoadOptions, Model, ModelCode};
use aie_gguf::{GgmlType, Gguf, Value, write::Writer};
use common::{Remove, serial};
use std::path::PathBuf;
use std::sync::Arc;

/// The model's sizes: what the GPU kernels need (8 query heads per kv head,
/// matrix widths in whole blocks of 32).
const N: usize = 64;
const STREAMS: usize = 4;
const LOW_RANK: usize = 32;
const HEADS: usize = 8;
const HEADS_KV: usize = 1;
const HEAD: usize = 64;
const SSM_D: usize = 16;
const SSM_NK: usize = 2;
const SSM_NV: usize = 4;
const CONV: usize = 4;
const INDEX_HEADS: usize = 2;
const INDEX_KEY: usize = 32;
const TOP_K: usize = 280;
/// The longest context the model takes.
const CONTEXT: usize = 1024;
const EXPERTS: usize = 8;
const FF: usize = 64;
const PLE_HEAD: usize = 16;
const PLE_SIZES: [u64; 4] = [41, 43, 47, 53];
const VOCAB: usize = 512;

/// The longest context the test feeds.
const CONTEXT: usize = 1024;

struct Rng(u64);

impl Rng {
    /// Uniform in `-scale..scale`.
    fn next(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// ggml's Q8_0: an f16 scale and 32 signed bytes per block.
fn q8_0_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in v.as_chunks::<32>().0 {
        let max = block.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let d = half::f16::from_f32(max / 127.0);
        out.extend(d.to_le_bytes());
        let inv = if d.to_f32() > 0.0 {
            1.0 / d.to_f32()
        } else {
            0.0
        };
        out.extend(block.iter().map(|x| (x * inv).round() as i8 as u8));
    }
    out
}

/// The sizes of tensor `name` (innermost first), whether a file would have it
/// quantized, and the spread of its values (`None`: all ones).
fn shape(name: &str) -> (Vec<usize>, bool, Option<f32>) {
    let wide = STREAMS * N;
    let (q, kv) = (HEADS * HEAD, HEADS_KV * HEAD);
    let (value, conv) = (SSM_NV * SSM_D, 2 * SSM_NK * SSM_D + SSM_NV * SSM_D);
    // a matrix whose outputs are about as large as its inputs
    let mat = |cols: usize, rows: usize, quant: bool| {
        (vec![cols, rows], quant, Some(1.7 / (cols as f32).sqrt()))
    };
    let f32s = |dims: Vec<usize>, scale: f32| (dims, false, Some(scale));
    let ones = |n: usize| (vec![n], false, None);
    let tail = match name.strip_prefix("blk.") {
        Some(rest) => rest.split_once('.').expect("blk.N.name").1,
        None => name,
    };
    match tail {
        "token_embd.weight" => (vec![N, VOCAB], true, Some(1.0)),
        "output.weight" => mat(N, VOCAB, true),
        "per_layer_token_embd.weight" => f32s(vec![PLE_HEAD, 184], 1.0),
        "output_hc_norm.weight" | "hc_attn_norm.weight" | "hc_ffn_norm.weight" => ones(wide),
        "output_hc_down.weight" => mat(wide, LOW_RANK, true),
        "output_hc_up.weight" | "hc_attn_up.weight" | "hc_ffn_up.weight" => {
            mat(LOW_RANK, wide, true)
        }
        "hc_attn_down_inject.weight" | "hc_ffn_down_inject.weight" => {
            mat(wide, LOW_RANK + STREAMS, true)
        }
        "ssm_a" => f32s(vec![SSM_NV], 1.0),
        "ssm_dt.bias" => f32s(vec![SSM_NV], 1.0),
        "ssm_conv1d.weight" => f32s(vec![CONV, conv], 0.5),
        "ssm_beta_alpha.weight" => mat(N, 2 * SSM_NV, true),
        "attn_qkv_gate.weight" => mat(N, conv + value, true),
        "ssm_norm.weight" => ones(SSM_D),
        "ssm_out.weight" => mat(value, N, true),
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" => {
            (vec![N, FF, EXPERTS], true, Some(1.7 / (N as f32).sqrt()))
        }
        "ffn_down_exps.weight" => (vec![FF, N, EXPERTS], true, Some(1.7 / (FF as f32).sqrt())),
        "ffn_gate_inp.weight" => mat(N, EXPERTS, false),
        "ffn_down_shexp.weight" => mat(FF, N, true),
        "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" => mat(N, FF, true),
        "ffn_gate_inp_shexp.weight" => mat(N, 1, false),
        "ple_conv1d.weight" => f32s(vec![CONV, wide], 0.5),
        "ple_key.weight" => mat(N, wide, false),
        "ple_value.weight" => mat(N, N, false),
        "ple_norm_conv.weight" | "ple_norm_key.weight" | "ple_norm_query.weight" => ones(wide),
        "indexer.q_proj.weight" => mat(N, INDEX_HEADS * INDEX_KEY, false),
        "indexer.k_proj.weight" => mat(N, INDEX_KEY, false),
        "indexer.q_norm.weight" | "indexer.k_norm.weight" => ones(INDEX_KEY),
        "attn_q_norm.weight" | "attn_k_norm.weight" => ones(HEAD),
        "attn_q.weight" => mat(N, 2 * q, true),
        "attn_k.weight" | "attn_v.weight" => mat(N, kv, true),
        "attn_output.weight" => mat(q, N, true),
        other => panic!("no shape for {name} ({other})"),
    }
}

/// The golden tiny model's file with the sizes above and made-up weights,
/// the large matrices in Q8_0 if `quantized` (the GPU kernels need that).
fn synthetic(quantized: bool) -> PathBuf {
    let src = goldens::dir().join("tiny-qwen4.gguf");
    let g = Gguf::open_header(&src).unwrap();
    let u = |v: usize| Value::U32(v as u32);
    let ints = |v: &[u64]| Value::Array(10, v.iter().map(|&x| Value::U64(x)).collect());
    let sized = [
        ("embedding_length", u(N)),
        ("attention.head_count", u(HEADS)),
        ("attention.head_count_kv", u(HEADS_KV)),
        ("attention.key_length", u(HEAD)),
        ("attention.value_length", u(HEAD)),
        ("rope.dimension_count", u(32)),
        ("rope.dimension_sections", ints(&[8, 4, 4, 0])),
        ("expert_count", u(EXPERTS)),
        ("expert_used_count", u(2)),
        ("expert_feed_forward_length", u(FF)),
        ("expert_shared_feed_forward_length", u(FF)),
        ("ssm.conv_kernel", u(CONV)),
        ("ssm.state_size", u(SSM_D)),
        ("ssm.group_count", u(SSM_NK)),
        ("ssm.time_step_rank", u(SSM_NV)),
        ("ssm.inner_size", u(SSM_NV * SSM_D)),
        ("hyper_connection.count", u(STREAMS)),
        ("hyper_connection.low_rank", u(LOW_RANK)),
        ("attention.indexer.head_count", u(INDEX_HEADS)),
        ("attention.indexer.key_length", u(INDEX_KEY)),
        ("attention.indexer.top_k", u(TOP_K)),
        ("context_length", u(CONTEXT)),
        ("ple.heads_per_ngram", u(2)),
        ("embedding_length_per_layer_input", u(PLE_HEAD)),
        ("ple.head_offsets", ints(&[0, 41, 84, 131])),
        ("ple.head_vocab_sizes", ints(&PLE_SIZES)),
    ]
    .map(|(k, v)| (format!("qwen4exp.{k}"), v));
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        let v = sized.iter().find(|(k2, _)| k2 == k).map_or(v, |(_, v)| v);
        w = w.kv(k.clone(), v.clone());
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for t in &g.tensors {
        let (dims, quant, scale) = shape(&t.name);
        let n: usize = dims.iter().product();
        let mut values: Vec<f32> = match scale {
            Some(s) => (0..n).map(|_| rng.next(s)).collect(),
            None => vec![1.0; n],
        };
        // The decay is `exp(softplus(..) * a)`. In a real model `a` is
        // `-exp(A_log)`, so the recurrent state fades; with a positive `a`
        // it grows until it overflows. The range is `make_tiny.py`'s.
        if t.name.ends_with("ssm_a") {
            for v in &mut values {
                *v = -0.5 * 16f32.powf((*v + 1.0) / 2.0);
            }
        }
        let (ty, data) = if quant && quantized {
            (GgmlType(8), q8_0_bytes(&values))
        } else {
            (GgmlType::F32, f32_bytes(&values))
        };
        let dims: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        w = w.tensor_data(t.name.clone(), ty, &dims, data);
    }
    let path = std::env::temp_dir().join(format!("aie-q4-owned-{}.gguf", std::process::id()));
    w.write_file(&path).unwrap();
    path
}

fn load(path: &std::path::Path, opts: LoadOptions) -> Arc<Model> {
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        ..opts
    };
    Model::load(path, &opts).expect("the model loads")
}

/// Token `i` of the fed sequence (never the end-of-text token).
fn token(i: usize) -> aie_backend::Token {
    ((i * 37 + i * i * 11) % (VOCAB - 8)) as aie_backend::Token + 3
}

#[test]
fn the_synthetic_model_loads_and_has_a_step_for_every_block() {
    let _serial = serial();
    let path = synthetic(true);
    let _remove = Remove(path.clone());
    let model = load(&path, LoadOptions::with_threads(2));
    let launches = model
        .owned_decode_launches()
        .expect("every block has a step");
    let golden = load(
        &goldens::dir().join("tiny-qwen4.gguf"),
        LoadOptions::with_threads(2),
    );
    // the same blocks; more query heads, so more per-head launches in QSA
    let extra = launches.len() - golden.owned_decode_launches().unwrap().len();
    assert_eq!(extra, 2 * (HEADS - 4));
    let mut s = model.new_session(64);
    let prompt: Vec<_> = (0..6).map(token).collect();
    for tokens in [&prompt[..], &[token(6)], &[token(7)]] {
        let logits = model.forward_logits(&mut s, tokens).unwrap();
        common::assert_finite("the synthetic model", &logits);
    }
}

/// The model the GPU test compares on stays finite for its whole context, well
/// past the length at which the indexer drops blocks. All in f32: candle's
/// quantized product on the CPU turns a NaN in its input into a number, so
/// with Q8_0 weights a recurrent state gone NaN does not reach the logits.
#[test]
fn the_synthetic_model_stays_finite_for_its_whole_context() {
    let _serial = serial();
    let path = synthetic(false);
    let _remove = Remove(path.clone());
    let model = load(&path, LoadOptions::with_threads(2));
    let mut s = model.new_session(CONTEXT as u32);
    for i in 0..CONTEXT {
        let logits = model.forward_logits(&mut s, &[token(i)]).unwrap();
        common::assert_finite(&format!("{} keys", i + 1), &logits);
    }
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use aie_candle::{Place, Placement, owned_decode_steps, set_owned_decode};
    use common::compare;

    const PROMPT: usize = 8;
    /// Well past the length at which every block is kept (`TOP_K` keys and
    /// the unfinished block, 283): the 256-key bucket, then two buckets in
    /// which the indexer drops more and more of the blocks.
    const KEYS: usize = 640;

    fn load_gpu(path: &std::path::Path) -> Arc<Model> {
        let mut placement = Placement::single(Place::Cuda(0));
        placement
            .by_tensor
            .insert("token_embd.weight".into(), Place::Cpu);
        load(
            path,
            LoadOptions {
                placement: Some(placement),
                ..LoadOptions::default()
            },
        )
    }

    /// The logits after the prompt and after each later token, the step that
    /// ends at `n` keys taking the path `owned` says.
    fn forced(model: &Arc<Model>, owned: impl Fn(usize) -> bool) -> Vec<Vec<f32>> {
        let mut s = model.new_session(KEYS as u32 + 16);
        set_owned_decode(Some(false));
        let prompt: Vec<_> = (0..PROMPT).map(token).collect();
        let mut out = vec![model.forward_logits(&mut s, &prompt).unwrap()];
        for i in PROMPT..KEYS {
            set_owned_decode(Some(owned(i + 1)));
            out.push(model.forward_logits(&mut s, &[token(i)]).unwrap());
        }
        set_owned_decode(None);
        out
    }

    #[test]
    fn owned_qwen4_decode_matches_candle() {
        let _serial = serial();
        if candle_core::Device::new_cuda(0).is_err() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        let path = synthetic(true);
        let _remove = Remove(path.clone());
        let model = load_gpu(&path);

        let kernels = forced(&model, |_| false);
        aie_kernels::set_enabled(false);
        let reference = forced(&model, |_| false);
        aie_kernels::set_reference_nudge(true);
        let nudged = forced(&model, |_| false);
        aie_kernels::set_reference_nudge(false);
        aie_kernels::set_enabled(true);

        // the owned path takes every step
        let before = owned_decode_steps();
        let owned = forced(&model, |_| true);
        assert_eq!(
            owned_decode_steps() - before,
            (KEYS - PROMPT) as u64,
            "the owned path's steps (see any 'owned decode' line above)"
        );
        // the two paths taking turns on one sequence: each reads the state
        // and KV the other wrote
        let before = owned_decode_steps();
        let turns = forced(&model, |keys| (keys / 3) % 2 == 0);
        assert!(owned_decode_steps() > before, "no owned step in turns");

        let noise = compare(&nudged, &reference);
        eprintln!(
            "candle+kernels vs reference: {}\nnudged reference vs reference: {noise}",
            compare(&kernels, &reference)
        );
        let kernels = compare(&kernels, &reference);
        for (name, got) in [("owned", owned), ("taking turns", turns)] {
            let diff = compare(&got, &reference);
            eprintln!("{name} vs reference: {diff}");
            // no worse than a small multiple of candle's own kernels or of a
            // rounding-sized nudge of the reference
            let bar = (3.0 * noise.median.max(kernels.median)).max(0.05);
            assert!(diff.median <= bar, "{name}: median {} > {bar}", diff.median);
            assert!(diff.worst_gap < 0.5, "{name}: a miss that is no near tie");
            let missed = diff.steps - diff.agree;
            let allowed = 3 * (noise.steps - noise.agree).max(kernels.steps - kernels.agree) + 4;
            assert!(missed <= allowed, "{name}: {missed} top tokens missed");
        }
    }
}
