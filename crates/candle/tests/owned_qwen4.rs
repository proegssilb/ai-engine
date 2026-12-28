//! The owned GPU decode path for `qwen4exp` against candle's own path, on a
//! small quantized model made here (the golden tiny model is all f32 and too
//! narrow for the GPU kernels): recurrent state, PLE, hyper-connections and
//! sparse attention, well past the length where its indexer starts dropping
//! blocks, so that the steps choose blocks on the GPU. On the GPU the pass
//! condition is `common/bitexact.rs` (same GPU, same build: same bits) and
//! `common/f64check.rs` (every kernel call against f64). On the CPU the model
//! is only checked to load, to have an owned step for every block, and to run
//! a step again from the same state. Real models are compared by `owned.rs`.

#[cfg(feature = "cuda")]
#[path = "common/bitexact.rs"]
mod bitexact;
mod common;
#[cfg(feature = "cuda")]
#[path = "common/f64check.rs"]
mod f64check;
#[path = "common/goldens.rs"]
mod goldens;
#[path = "common/nudge.rs"]
mod nudge;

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

/// The nudge changes the logits a little, the same way for the same seed,
/// and nothing once it is off.
#[test]
fn a_nudge_moves_the_logits_and_off_is_off() {
    let _serial = serial();
    let path = synthetic(false);
    let _remove = Remove(path.clone());
    let model = load(&path, LoadOptions::with_threads(2));
    let run = || {
        let mut s = model.new_session(64);
        let prompt: Vec<_> = (0..6).map(token).collect();
        let mut out = vec![model.forward_logits(&mut s, &prompt).unwrap()];
        for i in 6..12 {
            out.push(model.forward_logits(&mut s, &[token(i)]).unwrap());
        }
        out
    };
    let plain = run();
    model.set_input_nudge(1);
    let (one, again) = (run(), run());
    model.set_input_nudge(2);
    let two = run();
    model.set_input_nudge(0);
    assert_eq!(run(), plain);
    assert_eq!(one, again);
    assert_ne!(one, plain);
    assert_ne!(one, two);
    let diff = common::compare(&one, &plain);
    assert!(diff.max < 0.01, "one ulp moved a logit by {}", diff.max);
}

/// Going back one step and taking it again gives the same bits, though the
/// rows the step writes are NaN in between: what the GPU test's restarts
/// rest on, checked on the CPU's path.
#[test]
fn a_step_taken_again_from_the_same_state_gives_the_same_bits() {
    let _serial = serial();
    let path = synthetic(true);
    let _remove = Remove(path.clone());
    let model = load(&path, LoadOptions::with_threads(2));
    let mut s = model.new_session(128);
    let prompt: Vec<_> = (0..14).map(token).collect();
    model.forward_logits(&mut s, &prompt).unwrap();
    // past a block of KV rows and several of the indexer's
    for i in 14..40 {
        let len = s.checkpoint().unwrap();
        let first = model.forward_logits(&mut s, &[token(i)]).unwrap();
        let state = s.state_bits().unwrap();
        s.rewind(len).unwrap();
        s.checkpoint().unwrap();
        let again = model.forward_logits(&mut s, &[token(i)]).unwrap();
        assert_eq!(s.state_bits().unwrap(), state, "at {len} keys");
        assert_eq!(again, first, "at {len} keys");
    }
}

/// The diagnostic table of `common/nudge.rs` on made-up logits of two tokens.
mod rule {
    use super::nudge::judge;

    /// One row per step: the reference picks token 0, and a `true` picks 1.
    fn run(misses: &[bool]) -> Vec<Vec<f32>> {
        misses
            .iter()
            .map(|&m| {
                if m {
                    vec![0.99, 1.01]
                } else {
                    vec![1.01, 0.99]
                }
            })
            .collect()
    }

    #[test]
    fn a_miss_that_a_nudge_shares_passes() {
        let reference = run(&[false; 4]);
        let nudged = [run(&[false; 4]), run(&[false, true, false, false])];
        let v = judge(&run(&[false, true, false, false]), &reference, &nudged);
        assert!(v.failures.is_empty(), "{:?}", v.failures);
        assert_eq!(v.misses.len(), 1);
        assert_eq!(v.misses[0].1, [2]);
    }

    #[test]
    fn a_miss_that_no_nudge_shares_fails_whatever_its_gap() {
        let reference = run(&[false; 4]);
        let nudged = [run(&[false, true, false, false])];
        let v = judge(&run(&[false, false, true, false]), &reference, &nudged);
        assert!(v.misses[0].0.gap < 0.05);
        assert_eq!(v.failures.len(), 1, "{:?}", v.failures);
        assert!(v.failures[0].starts_with("step 2:"), "{:?}", v.failures);
    }

    #[test]
    fn the_median_difference_is_bounded() {
        let reference = run(&[false; 3]);
        let far: Vec<_> = reference.iter().map(|r| vec![r[0] + 0.06, r[1]]).collect();
        let v = judge(&far, &reference, std::slice::from_ref(&reference));
        assert_eq!(v.failures.len(), 1, "{:?}", v.failures);
        // nudged runs that move as far raise the bar
        let v = judge(&far, &reference, std::slice::from_ref(&far));
        assert!(v.failures.is_empty(), "{:?}", v.failures);
    }

    #[test]
    fn a_logit_that_is_not_finite_fails() {
        let reference = run(&[false; 3]);
        let mut bad = reference.clone();
        bad[1][0] = f32::NAN;
        let good = std::slice::from_ref(&reference);
        assert!(!judge(&bad, &reference, good).failures.is_empty());
        assert!(!judge(&reference, &bad, good).failures.is_empty());
        let bad_nudge = std::slice::from_ref(&bad);
        assert!(!judge(&reference, &reference, bad_nudge).failures.is_empty());
    }
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::*;
    use aie_candle::{
        BatchSeq, Place, Placement, owned_decode_steps, owned_graph_replays, set_decode_reference,
        set_owned_decode, set_owned_graphs,
    };
    use bitexact::{Path, Strict, batch, first_divergence, gpu_and_driver, restart};
    use common::compare;
    use nudge::{judge, nudged_runs};

    const PROMPT: usize = 8;
    /// Well past the length at which every block is kept (`TOP_K` keys and
    /// the unfinished block, 283): the 256-key bucket, then two buckets in
    /// which the indexer drops more and more of the blocks.
    const KEYS: usize = 640;
    /// Every kernel a decode step of this model launches.
    const KERNELS: [&str; 20] = [
        "matvec",
        "rms_norm",
        "elementwise AddMulSigmoid",
        "elementwise MulSigmoid",
        "elementwise MulSignedSqrtGate",
        "elementwise SigmoidScaled",
        "elementwise SiluMul",
        "elementwise SiluScaled",
        "elementwise SoftplusScale",
        "hc_pre",
        "hc_post",
        "conv_step",
        "gdn",
        "rope_partial",
        "index_store",
        "index_score",
        "block_select",
        "decode_attention",
        "topk_softmax",
        "moe_ffn",
    ];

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

    /// Candle's path with our kernels: the reference.
    fn reference() {
        set_decode_reference(true);
        set_owned_decode(Some(false));
        set_owned_graphs(None);
    }

    /// The logits after the prompt and after each later token, each run from
    /// its own history.
    fn forced(model: &Arc<Model>) -> Vec<Vec<f32>> {
        let mut s = model.new_session(KEYS as u32 + 16);
        let prompt: Vec<_> = (0..PROMPT).map(token).collect();
        let mut out = vec![model.forward_logits(&mut s, &prompt).unwrap()];
        for i in PROMPT..KEYS {
            out.push(model.forward_logits(&mut s, &[token(i)]).unwrap());
        }
        out
    }

    /// A prompt past the length where the indexer drops blocks, prefilled on
    /// the flash-attention kernel over each query's picked keys, against
    /// dense attention over all keys with the choice as a mask.
    #[test]
    fn qwen4_picked_key_prefill_on_the_kernel_matches_dense() {
        let _serial = serial();
        if candle_core::Device::new_cuda(0).is_err() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        let path = synthetic(true);
        let _remove = Remove(path.clone());
        let model = load_gpu(&path);
        let prompt: Vec<_> = (0..KEYS).map(token).collect();
        let run = |dense| {
            aie_candle::set_qsa_prefill_test(dense, 0);
            let mut s = model.new_session(KEYS as u32 + 16);
            model.forward_logits(&mut s, &prompt)
        };
        let (want, got) = (run(true), run(false));
        aie_candle::set_qsa_prefill_test(false, 0);
        let (want, got) = (want.unwrap(), got.unwrap());
        goldens::compare_logits(
            "picked-key prefill",
            &got,
            &want,
            want.len(),
            goldens::Tol::new(1e-3, 5e-3),
        );
    }

    /// Decode steps after a prompt with pictures: the rotation positions are
    /// no longer the indices, and a single token inside a picture is left to
    /// candle's path. The same bits as the reference.
    #[test]
    fn owned_qwen4_decode_after_an_image_matches_candle() {
        let _serial = serial();
        if candle_core::Device::new_cuda(0).is_err() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        let path = synthetic(true);
        let _remove = Remove(path.clone());
        let model = load_gpu(&path);
        let mut rng = Rng(7);
        let mut picture = |start: usize, rows: usize, cols: usize| aie_backend::EmbedSpan {
            start,
            kind: aie_backend::SpanKind::Image { rows, cols },
            id: [start as u8; 32],
            embeddings: (0..rows * cols * N).map(|_| rng.next(1.0)).collect(),
        };
        // the second picture lies past the length at which the indexer drops
        // blocks, and some tokens follow it
        const LEN: usize = 344;
        let images = [picture(20, 3, 7), picture(295, 4, 5)];
        let prompt: Vec<_> = (0..LEN).map(token).collect();
        // the prompt up to inside the second picture at once, then by token
        const CHUNK: usize = 300;
        let run = || {
            let mut pool = model.new_batch_pool(KEYS).unwrap();
            let mut seq = BatchSeq::new();
            seq.set_images(images.to_vec());
            let mut feed = |tokens: &[aie_backend::Token]| {
                let mut work = [(&mut seq, tokens, true)];
                let mut out = model.forward_batch_logits(&mut pool, &mut work).unwrap();
                out.pop().flatten().expect("logits")
            };
            let mut out = vec![feed(&prompt[..CHUNK])];
            out.extend(prompt[CHUNK..].iter().map(|&t| feed(&[t])));
            out
        };
        reference();
        let want = run();
        set_owned_decode(Some(true));
        let before = owned_decode_steps();
        let got = run();
        let steps = owned_decode_steps() - before;
        set_owned_decode(None);
        set_decode_reference(false);
        // all single tokens but those of the second picture
        let in_picture = 295 + 20 - CHUNK;
        assert_eq!(steps as usize, prompt.len() - CHUNK - in_picture);
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            assert!(
                got == want,
                "step {i}: {}",
                compare(std::slice::from_ref(got), std::slice::from_ref(want))
            );
        }
    }

    /// Two sequences decoding in one step, then beside a third one's prompt
    /// chunk: each takes owned steps, with the bits it has when it runs alone.
    #[test]
    fn owned_qwen4_sequences_of_a_batch_match_each_alone() {
        let _serial = serial();
        if candle_core::Device::new_cuda(0).is_err() {
            eprintln!("no CUDA device: skipped");
            return;
        }
        let path = synthetic(true);
        let _remove = Remove(path.clone());
        let model = load_gpu(&path);
        set_owned_decode(Some(true));
        const STEPS: usize = 24;
        // the lengths: in different buckets, the second past the length at
        // which the indexer drops blocks, the first crossing a bucket
        let prompts: [Vec<_>; 2] = [
            (0..250).map(token).collect(),
            (0..400).map(|i| token(i + 3)).collect(),
        ];
        let next = |which: usize, at: usize| [token(at + 7 * which + 1)];
        let alone: Vec<Vec<Vec<f32>>> = prompts
            .iter()
            .enumerate()
            .map(|(which, prompt)| {
                let mut s = model.new_session(KEYS as u32);
                model.forward_logits(&mut s, prompt).unwrap();
                (0..STEPS)
                    .map(|at| model.forward_logits(&mut s, &next(which, at)).unwrap())
                    .collect()
            })
            .collect();

        let mut pool = model.new_batch_pool(4 * KEYS).unwrap();
        let [mut a, mut b, mut c] = <[BatchSeq; 3]>::default();
        for (seq, prompt) in [(&mut a, &prompts[0]), (&mut b, &prompts[1])] {
            model
                .forward_batch_logits(&mut pool, &mut [(seq, prompt.as_slice(), false)])
                .unwrap();
        }
        let chunk: Vec<_> = (0..16).map(token).collect();
        let before = owned_decode_steps();
        for at in 0..STEPS {
            let (ta, tb) = (next(0, at), next(1, at));
            let mut work = vec![(&mut a, &ta[..], true), (&mut b, &tb[..], true)];
            // between the two, so that the order of the results is tested
            let mixed = at >= STEPS / 2;
            if mixed {
                work.insert(1, (&mut c, chunk.as_slice(), true));
            }
            let mut out = model.forward_batch_logits(&mut pool, &mut work).unwrap();
            if mixed {
                let third = out.remove(1).expect("logits of the prompt chunk");
                assert!(third.iter().all(|v| v.is_finite()));
            }
            for (which, got) in out.into_iter().enumerate() {
                assert!(
                    got.as_ref() == alone[which].get(at),
                    "sequence {which}, step {at}: not the bits it has alone"
                );
            }
        }
        let steps = owned_decode_steps() - before;
        set_owned_decode(None);
        assert_eq!(steps, 2 * STEPS as u64, "every decode step is an owned one");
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
        let _strict = Strict::on();
        eprintln!(
            "GPU and driver: {} (bit for bit; no tolerance)",
            gpu_and_driver()
        );

        let prompt: Vec<_> = (0..PROMPT).map(token).collect();
        let tokens: Vec<_> = (PROMPT..KEYS).map(token).collect();
        let paths = [
            Path {
                name: "owned (graph)",
                set: &|| set_owned_decode(Some(true)),
            },
            Path {
                name: "owned (launches, no graph)",
                set: &|| {
                    set_owned_decode(Some(true));
                    set_owned_graphs(Some(false));
                },
            },
            Path {
                name: "owned (graph, again)",
                set: &|| {
                    set_owned_decode(Some(true));
                    set_owned_graphs(None);
                },
            },
        ];
        let mut stats = f64check::Stats::default();
        let (ran, replayed) = (owned_decode_steps(), owned_graph_replays());
        let (steps, mut failures) =
            restart(&model, &prompt, &tokens, &reference, &paths, &mut |step| {
                aie_kernels::probe::start();
                step();
                f64check::check(&aie_kernels::probe::take(), &mut stats)
            });
        eprintln!("kernel calls against f64:\n{stats}");
        let n = steps.len() as u64;
        assert_eq!(
            owned_decode_steps() - ran,
            paths.len() as u64 * n,
            "the owned path's steps (see any 'owned decode' line above)"
        );
        // two of the three by graph, but for the model's very first step
        assert!(
            owned_graph_replays() - replayed >= 2 * n - 1,
            "{} graph replays in {n} steps",
            owned_graph_replays() - replayed
        );
        if failures.is_empty() {
            assert_eq!(steps.len(), tokens.len());
            for name in KERNELS {
                assert!(stats.0.contains_key(name), "{name} was never checked");
            }
        }

        let prompts: Vec<Vec<_>> = [6, 9, 300]
            .iter()
            .map(|&len| (0..len).map(token).collect())
            .collect();
        set_owned_decode(Some(false));
        failures.extend(batch(&model, &prompts, 40, &|i, at| token(at + 7 * i)));

        // information only: each path from its own history
        set_owned_decode(Some(true));
        let free = forced(&model);
        reference();
        eprintln!(
            "owned from its own history: {}",
            first_divergence(&steps, &free[1..])
        );
        aie_kernels::set_enabled(false);
        let plain = forced(&model);
        aie_kernels::set_enabled(true);
        eprintln!(
            "candle's ops alone (kernels off) against candle+kernels: {}",
            compare(&plain, &forced(&model))
        );
        if std::env::var("AIE_TEST_NUDGE_DIAG").is_ok_and(|v| v == "1") {
            aie_kernels::set_enabled(false);
            let nudged = nudged_runs(&model, || forced(&model));
            aie_kernels::set_enabled(true);
            let verdict = judge(&free, &plain, &nudged);
            eprintln!(
                "{}",
                verdict.table("diagnostic: owned against candle's ops, with nudges")
            );
        }
        set_decode_reference(false);
        set_owned_decode(None);
        set_owned_graphs(None);
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
