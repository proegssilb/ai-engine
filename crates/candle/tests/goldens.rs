//! Our engine against Hugging Face transformers, on tiny random models whose
//! goldens are committed under `fixtures/goldens/` (see `tools/goldens`).
//!
//! * `tiny-qwen3`: an architecture we run today. Prefill and decode logits
//!   must match what transformers computed in f32.
//! * `tiny-qwen4`: Qwen4-35B-A3B in miniature (`qwen4exp`). We can't run it
//!   yet. These tests pin the fixture itself: the GGUF must say what the
//!   Hugging Face config said, and the golden file must have every tensor the
//!   future per-block tests will compare against.
//!
//! TODO(milestone 2, the Qwen4 blocks): once `qwen4exp` loads, compare per
//! block against the goldens of `tiny-qwen4`, each with its own test next to
//! the block, feeding it the golden input and comparing with the golden
//! output (names in `tools/goldens/README.md`):
//!   * hyper-connection: `layer.{i}.attn_hc.in` -> `.pre` and `.inject_w`;
//!     `layer.{i}.out` from `.in`, the mixer output and the inject weights
//!   * gated DeltaNet with its convolution: `layer.{i}.attn_hc.pre` ->
//!     `layer.{i}.mixer.out`, and `state.recurrent` / `state.conv` after the
//!     prefill and after each decode step
//!   * QSA attention with its indexer: the same, plus `indexer.topk`
//!   * MoE with the shared expert: `mlp_hc.pre` -> `moe.out` (router
//!     logits, top-k, routed and shared parts separately)
//!   * PLE n-gram embedding at layer 1: token ids -> `ple.ngram_emb`, then
//!     `ple.out`
//!   * the final hyper-connection mixer: `final.mix`, then `logits`

mod common;
// Not in common/mod.rs: aie-worker's tests include that file and have no candle_core.
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::Token;
use aie_candle::{LoadOptions, Model, ModelCode};
use aie_gguf::{Gguf, Value};
use common::serial;
use goldens::{Goldens, Tol, compare, compare_logits};
use std::sync::Arc;

fn tokens(g: &Goldens, name: &str) -> Vec<Token> {
    g.i64(name).iter().map(|&t| t as Token).collect()
}

/// Upstream computes in f32 throughout (measured worst: see the test output).
const TOL_UPSTREAM: Tol = Tol::new(1e-5, 1e-4);
/// Our own code rounds keys and values to f16 in the KV cache, so it sits
/// further from an f32 reference.
const TOL_OWN: Tol = Tol::new(5e-4, 5e-3);

/// The caller holds [`serial`].
fn end_to_end(name: &str, code: Option<ModelCode>, tol: Tol) {
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join(format!("{name}.goldens.safetensors")));
    let path = dir.join(format!("{name}.gguf"));
    let opts = LoadOptions {
        model_code: code,
        ..LoadOptions::with_threads(2)
    };
    let model: Arc<Model> = Model::load(&path, &opts).expect("candle loads the tiny model");
    let label = format!("{name} {:?}", model.model_code());
    let vocab = g.config("vocab");
    let prefill = tokens(&g, "input_ids.prefill");
    let decode = tokens(&g, "input_ids.decode");
    assert_eq!(g.shape("prefill.logits"), [prefill.len(), vocab]);

    // the whole prefill in one go: logits after its last token
    let mut session = model.new_session(256);
    let ours = model.forward_logits(&mut session, &prefill).unwrap();
    let all = g.f32("prefill.logits");
    let last = &all[(prefill.len() - 1) * vocab..];
    compare_logits(
        &format!("{label} prefill, last position"),
        &ours,
        last,
        vocab,
        tol,
    );

    // then the decode steps on the same session
    for (step, &t) in decode.iter().enumerate() {
        let ours = model.forward_logits(&mut session, &[t]).unwrap();
        let golden = g.f32(&format!("decode.{step}.logits"));
        compare_logits(
            &format!("{label} decode step {step}"),
            &ours,
            &golden,
            vocab,
            tol,
        );
    }

    // every position of the prefill, one token at a time
    let mut session = model.new_session(256);
    let mut ours = Vec::new();
    for &t in &prefill {
        ours.extend(model.forward_logits(&mut session, &[t]).unwrap());
    }
    compare_logits(
        &format!("{label} every prefill position, token by token"),
        &ours,
        &all,
        vocab,
        tol,
    );

    // and in two chunks, so a prefill continues from a non-empty cache
    let mut session = model.new_session(256);
    let split = prefill.len() / 2;
    model
        .forward_logits(&mut session, &prefill[..split])
        .unwrap();
    let ours = model
        .forward_logits(&mut session, &prefill[split..])
        .unwrap();
    compare_logits(
        &format!("{label} prefill in two chunks"),
        &ours,
        last,
        vocab,
        tol,
    );
}

/// The block test hook (`Model::block_session`) on an implemented block:
/// tiny-qwen3's layer 0 attention, alone, fed the golden hidden state through
/// the layer's own pre-norm (`Model::sublayer_pre_norm`; the goldens hold the
/// layer input, not the normed one), prefill then the decode steps on the
/// same session, against `layer.0.mixer.out`.
#[test]
fn tiny_qwen3_attention_block_alone_matches_transformers() {
    let _serial = serial();
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen3.goldens.safetensors"));
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        ..LoadOptions::with_threads(2)
    };
    let model = Model::load(&dir.join("tiny-qwen3.gguf"), &opts).unwrap();
    let mut session = model.block_session(64).unwrap();
    let prefill = tokens(&g, "input_ids.prefill");
    let decode = tokens(&g, "input_ids.decode");
    let mut run = |prefix: &str, toks: &[Token]| {
        let h = g.rows(&format!("{prefix}layer.0.in"), 0, toks.len());
        let x = model.sublayer_pre_norm(0, 0, &h).unwrap();
        let y = session.run(0, 0, &x, toks).unwrap();
        let ours: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
        compare(
            &format!("tiny-qwen3 {prefix}layer 0 attention block"),
            &ours,
            &g.f32(&format!("{prefix}layer.0.mixer.out")),
            TOL_OWN,
        );
    };
    run("prefill.", &prefill);
    for (s, &t) in decode.iter().enumerate() {
        run(&format!("decode.{s}."), &[t]);
    }
}

/// The same hook on tiny-qwen4: every block of every layer runs (none is
/// left unwritten) on its golden input and gives rows of the right width, and
/// a bad layer is refused.
#[test]
fn tiny_qwen4_every_block_runs() {
    let _serial = serial();
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let model = Model::load(&dir.join("tiny-qwen4.gguf"), &LoadOptions::with_threads(2)).unwrap();
    let mut session = model.block_session(64).unwrap();
    let toks = tokens(&g, "input_ids.prefill");
    let mut seen = std::collections::BTreeSet::new();
    for (layer, kinds) in model.layer_kinds().iter().enumerate() {
        for (sub, kind) in kinds.iter().enumerate() {
            let input = match *kind {
                "delta_net" | "qsa" => "attn_hc.pre",
                "moe_shared" => "mlp_hc.pre",
                "ple" => "in",
                k => panic!("unknown block kind {k}"),
            };
            let x = g.rows(&format!("prefill.layer.{layer}.{input}"), 0, toks.len());
            let y = session
                .run(layer, sub, &x, &toks)
                .unwrap_or_else(|e| panic!("layer {layer} {kind}: {e}"));
            assert_eq!(y.dims()[0], toks.len(), "layer {layer} {kind}");
            seen.insert(*kind);
        }
    }
    assert_eq!(
        seen.into_iter().collect::<Vec<_>>(),
        ["delta_net", "moe_shared", "ple", "qsa"]
    );
    let x = g.rows("prefill.layer.0.attn_hc.pre", 0, toks.len());
    assert!(session.run(99, 0, &x, &toks).is_err());
}

#[test]
fn tiny_qwen3_upstream_code_matches_transformers() {
    let _serial = serial();
    end_to_end("tiny-qwen3", Some(ModelCode::Upstream), TOL_UPSTREAM);
}

#[test]
fn tiny_qwen3_own_code_matches_transformers() {
    let _serial = serial();
    end_to_end("tiny-qwen3", Some(ModelCode::Own), TOL_OWN);
}

/// Turns llama.cpp's f16 rounding of queries, keys and values off while it
/// lives. tiny-muse-glimmer's QK norm scales the queries by 3.87, which makes
/// its attention so steep that the rounding alone moves the logits by about
/// 1e-2 from the f32 reference (llama.cpp with its f16 cache and flash
/// attention is as far from it, and with neither it agrees to 2e-5), so the
/// math is compared without it. The rounded path is compared with llama.cpp
/// in `tiny_parity.rs`.
struct F32Reference;

impl F32Reference {
    fn on() -> F32Reference {
        aie_candle::set_f32_reference(true);
        F32Reference
    }
}

impl Drop for F32Reference {
    fn drop(&mut self) {
        aie_candle::set_f32_reference(false);
    }
}

#[test]
fn tiny_muse_glimmer_matches_transformers() {
    let _serial = serial();
    let _f32 = F32Reference::on();
    end_to_end("tiny-muse-glimmer", None, TOL_OWN);
}

/// The GGUF says what the Hugging Face config said, the fixture has both
/// kinds of layer with a window shorter than the prompt, and each layer's
/// attention, alone, gives what transformers' gave: the sliding ones (RoPE)
/// and the global ones (none), with the gate and `wo`.
#[test]
fn tiny_muse_glimmer_attention_blocks_match_transformers() {
    let _serial = serial();
    let _f32 = F32Reference::on();
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-muse-glimmer.goldens.safetensors"));
    let gg = Gguf::open_header(dir.join("tiny-muse-glimmer.gguf")).unwrap();
    assert_eq!(gg.architecture(), Some("muse-glimmer"));
    let int = |key: &str| {
        gg.metadata[&format!("muse-glimmer.{key}")]
            .as_u64()
            .unwrap() as usize
    };
    assert_eq!(int("block_count"), g.config("n_layer"));
    assert_eq!(int("attention.head_count"), g.config("n_head"));
    assert_eq!(int("attention.head_count_kv"), g.config("n_head_kv"));
    assert!(g.config("n_head_kv") < g.config("n_head"));
    assert_eq!(int("attention.sliding_window"), g.config("sliding_window"));
    let pattern: Vec<i64> = gg.metadata["muse-glimmer.attention.sliding_window_pattern"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| i64::from(*v == Value::Bool(true)))
        .collect();
    assert_eq!(pattern, g.config_list("sliding_layers"));
    assert_eq!(pattern, g.config_list("rope_layers"));
    assert!(pattern.contains(&0) && pattern.contains(&1));
    let prefill = tokens(&g, "input_ids.prefill");
    let decode = tokens(&g, "input_ids.decode");
    assert!(prefill.len() > 2 * g.config("sliding_window"));

    let model = Model::load(
        &dir.join("tiny-muse-glimmer.gguf"),
        &LoadOptions::with_threads(2),
    )
    .unwrap();
    assert!(model.owned_decode_launches().is_err());
    for layer in 0..g.config("n_layer") {
        let mut session = model.block_session(64).unwrap();
        let mut run = |prefix: &str, toks: &[Token]| {
            let h = g.rows(&format!("{prefix}layer.{layer}.in"), 0, toks.len());
            let x = model.sublayer_pre_norm(layer, 0, &h).unwrap();
            let y = session.run(layer, 0, &x, toks).unwrap();
            let ours: Vec<f32> = y.flatten_all().unwrap().to_vec1().unwrap();
            compare(
                &format!("tiny-muse-glimmer {prefix}layer {layer} attention block"),
                &ours,
                &g.f32(&format!("{prefix}layer.{layer}.mixer.out")),
                TOL_OWN,
            );
        };
        run("prefill.", &prefill);
        for (s, &t) in decode.iter().enumerate() {
            run(&format!("decode.{s}."), &[t]);
        }
    }
}

/// The helpers themselves: a golden compared with itself, and with a
/// disturbed copy.
#[test]
fn compare_reports_differences() {
    let g = Goldens::load(&goldens::dir().join("tiny-qwen3.goldens.safetensors"));
    let logits = g.f32("prefill.logits");
    let vocab = g.config("vocab");
    let r = compare_logits("self", &logits, &logits, vocab, Tol::new(0.0, 0.0));
    assert_eq!((r.max_abs, r.failures, r.argmax), (0.0, 0, Some((44, 44))));
    let mut off = logits.clone();
    off[5] += 0.5;
    let r = std::panic::catch_unwind(|| compare("off", &off, &logits, Tol::new(0.1, 0.0)));
    assert!(r.is_err(), "a 0.5 difference passed a 0.1 tolerance");
}

// ---- tiny-qwen4: the fixture ----

fn arch_value<'a>(g: &'a Gguf, key: &str) -> &'a Value {
    g.metadata
        .get(&format!("qwen4exp.{key}"))
        .unwrap_or_else(|| panic!("the GGUF has no qwen4exp.{key}"))
}

fn arch_int(g: &Gguf, key: &str) -> usize {
    arch_value(g, key)
        .as_u64()
        .unwrap_or_else(|| panic!("qwen4exp.{key} is not an integer")) as usize
}

fn arch_ints(g: &Gguf, key: &str) -> Vec<i64> {
    arch_value(g, key)
        .as_array()
        .unwrap_or_else(|| panic!("qwen4exp.{key} is not an array"))
        .iter()
        .map(|v| match v {
            Value::Bool(b) => i64::from(*b),
            v => v.as_u64().expect("an integer") as i64,
        })
        .collect()
}

fn dims(g: &Gguf, name: &str) -> Vec<u64> {
    g.tensor(name)
        .unwrap_or_else(|| panic!("the GGUF has no tensor {name}"))
        .dims
        .clone()
}

#[test]
fn tiny_qwen4_gguf_matches_the_hugging_face_config() {
    let dir = goldens::dir();
    let g = Goldens::load(&dir.join("tiny-qwen4.goldens.safetensors"));
    let gg = Gguf::open_header(dir.join("tiny-qwen4.gguf")).unwrap();
    assert_eq!(gg.architecture(), Some("qwen4exp"));

    let n_layer = g.config("n_layer");
    let hidden = g.config("hidden");
    let recurrent = g.config_list("recurrent_layers");
    let ple_layers = g.config_list("ple_layers");
    let hc = g.config("hc_count");
    let n_expert = g.config("n_expert");
    assert_eq!(recurrent.len(), n_layer);

    // the whole model, and no multi-token-prediction layer
    assert_eq!(arch_int(&gg, "block_count"), n_layer);
    assert!(!gg.metadata.contains_key("qwen4exp.nextn_predict_layers"));
    assert_eq!(arch_int(&gg, "embedding_length"), hidden);
    assert_eq!(arch_int(&gg, "attention.head_count"), g.config("n_head"));
    assert_eq!(
        arch_int(&gg, "attention.head_count_kv"),
        g.config("n_head_kv")
    );
    assert_eq!(arch_int(&gg, "attention.key_length"), g.config("head_dim"));

    // which layers are DeltaNet, and the interval of the others
    assert_eq!(arch_ints(&gg, "attention.recurrent_layers"), recurrent);
    let interval = recurrent.iter().position(|&r| r == 0).unwrap() + 1;
    assert_eq!(arch_int(&gg, "full_attention_interval"), interval);
    assert!(
        recurrent
            .iter()
            .enumerate()
            .all(|(i, &r)| (r == 0) == ((i + 1) % interval == 0)),
        "{recurrent:?} is not the full-attention interval {interval}"
    );

    // llama.cpp's graph (and so any GGUF) always gates the DeltaNet norm with
    // a sigmoid, and the converter has no key for it: the reference must too
    assert_eq!(g.config("output_gate_sigmoid"), 1);

    // hyper-connections
    assert_eq!(arch_int(&gg, "hyper_connection.count"), hc);
    assert_eq!(
        arch_int(&gg, "hyper_connection.low_rank"),
        g.config("hc_lowrank")
    );

    // per-layer embeddings
    assert_eq!(arch_ints(&gg, "ple.layers"), ple_layers);
    assert_eq!(arch_int(&gg, "ple.ngram_size"), g.config("ple_ngram_size"));
    assert_eq!(
        arch_int(&gg, "ple.heads_per_ngram"),
        g.config("ple_heads_per_ngram")
    );
    assert_eq!(arch_int(&gg, "ple.eos_token_id"), g.config("eos_token_id"));
    let heads = (g.config("ple_ngram_size") - 1) * g.config("ple_heads_per_ngram");
    assert_eq!(arch_ints(&gg, "ple.head_vocab_sizes").len(), heads);
    assert_eq!(arch_ints(&gg, "ple.head_offsets").len(), heads);
    assert_eq!(
        arch_ints(&gg, "ple.layer_multipliers").len(),
        g.config("ple_ngram_size")
    );

    // experts, the shared expert, DeltaNet, the indexer
    assert_eq!(arch_int(&gg, "expert_count"), n_expert);
    assert_eq!(
        arch_int(&gg, "expert_used_count"),
        g.config("n_expert_used")
    );
    assert_eq!(
        arch_int(&gg, "expert_feed_forward_length"),
        g.config("expert_ffn")
    );
    assert_eq!(
        arch_int(&gg, "expert_shared_feed_forward_length"),
        g.config("shared_ffn")
    );
    assert_eq!(
        arch_int(&gg, "ssm.conv_kernel"),
        g.config("ssm_conv_kernel")
    );
    assert_eq!(arch_int(&gg, "ssm.state_size"), g.config("ssm_state"));
    assert_eq!(arch_int(&gg, "ssm.group_count"), g.config("ssm_groups"));
    assert_eq!(arch_int(&gg, "ssm.time_step_rank"), g.config("ssm_heads"));
    assert_eq!(
        arch_int(&gg, "ssm.inner_size"),
        g.config("ssm_heads") * g.config("ssm_state")
    );
    assert_eq!(
        arch_int(&gg, "attention.indexer.head_count"),
        g.config("indexer_heads")
    );
    assert_eq!(
        arch_int(&gg, "attention.indexer.key_length"),
        g.config("indexer_dim")
    );
    assert_eq!(
        arch_int(&gg, "attention.indexer.top_k"),
        g.config("indexer_top_k")
    );
    let ratio = g.config("compress_ratio") as i64;
    let want: Vec<i64> = recurrent
        .iter()
        .map(|&r| if r == 1 { 0 } else { ratio })
        .collect();
    assert_eq!(arch_ints(&gg, "attention.compress_ratios"), want);

    // the tensors each kind of layer has, and their shapes
    let (h, w) = (hidden as u64, (hidden * hc) as u64);
    assert_eq!(
        dims(&gg, "token_embd.weight"),
        [h, g.config("vocab") as u64]
    );
    assert_eq!(dims(&gg, "output_hc_norm.weight"), [w]);
    for (i, &is_recurrent) in recurrent.iter().enumerate() {
        let has = |t: &str| gg.tensor(&format!("blk.{i}.{t}")).is_some();
        let is_ple = ple_layers.contains(&(i as i64));
        assert_eq!(has("ssm_conv1d.weight"), is_recurrent == 1, "layer {i}");
        assert_eq!(has("attn_qkv_gate.weight"), is_recurrent == 1, "layer {i}");
        assert_eq!(has("attn_q.weight"), is_recurrent == 0, "layer {i}");
        assert_eq!(has("indexer.q_proj.weight"), is_recurrent == 0, "layer {i}");
        assert_eq!(has("ple_key.weight"), is_ple, "layer {i}");
        assert_eq!(dims(&gg, &format!("blk.{i}.hc_attn_norm.weight")), [w]);
        assert_eq!(dims(&gg, &format!("blk.{i}.hc_ffn_norm.weight")), [w]);
        assert_eq!(
            dims(&gg, &format!("blk.{i}.ffn_gate_inp.weight")),
            [h, n_expert as u64]
        );
        assert_eq!(
            dims(&gg, &format!("blk.{i}.ffn_gate_exps.weight")),
            [h, g.config("expert_ffn") as u64, n_expert as u64]
        );
    }
    assert!(gg.tensor("per_layer_token_embd.weight").is_some());
    assert!(
        gg.tensor(&format!("blk.{n_layer}.attn_norm.weight"))
            .is_none()
    );
}

#[test]
fn tiny_qwen4_goldens_are_complete() {
    let g = Goldens::load(&goldens::dir().join("tiny-qwen4.goldens.safetensors"));
    let n_layer = g.config("n_layer");
    assert_eq!(g.config_list("recurrent_layers").len(), n_layer);
    let hidden = g.config("hidden");
    let hc = g.config("hc_count");
    let recurrent = g.config_list("recurrent_layers");
    let ple_layers = g.config_list("ple_layers");
    let n_prefill = g.i64("input_ids.prefill").len();
    let n_decode = g.i64("input_ids.decode").len();
    assert!(n_prefill >= 40 && n_decode >= 2);
    // sparse selection really is exercised: more tokens than the budget
    assert!(n_prefill > g.config("indexer_top_k") * 4);

    let mut prefixes = vec![("prefill.".to_string(), n_prefill)];
    prefixes.extend((0..n_decode).map(|s| (format!("decode.{s}."), 1)));
    for (p, t) in prefixes {
        assert_eq!(g.shape(&format!("{p}embed.out")), [t, hidden]);
        assert_eq!(g.shape(&format!("{p}final.mix")), [t, hidden]);
        assert_eq!(g.shape(&format!("{p}logits")), [t, g.config("vocab")]);
        for (i, &is_recurrent) in recurrent.iter().enumerate() {
            let streams = [t, hc * hidden];
            assert_eq!(g.shape(&format!("{p}layer.{i}.in")), streams);
            assert_eq!(g.shape(&format!("{p}layer.{i}.out")), streams);
            for hcn in ["attn_hc", "mlp_hc"] {
                assert_eq!(g.shape(&format!("{p}layer.{i}.{hcn}.in")), streams);
                assert_eq!(g.shape(&format!("{p}layer.{i}.{hcn}.pre")), [t, hidden]);
                assert_eq!(g.shape(&format!("{p}layer.{i}.{hcn}.inject_w")), [t, hc]);
            }
            assert_eq!(g.shape(&format!("{p}layer.{i}.mixer.out")), [t, hidden]);
            assert_eq!(g.shape(&format!("{p}layer.{i}.moe.out")), [t, hidden]);
            assert_eq!(
                g.shape(&format!("{p}layer.{i}.moe.router_logits")),
                [t, g.config("n_expert")]
            );
            assert_eq!(
                g.shape(&format!("{p}layer.{i}.moe.topk_idx")),
                [t, g.config("n_expert_used")]
            );
            let is_ple = ple_layers.contains(&(i as i64));
            assert_eq!(g.has(&format!("{p}layer.{i}.ple.out")), is_ple, "layer {i}");
            if is_ple {
                assert_eq!(g.shape(&format!("{p}layer.{i}.ple.out")), streams);
                assert_eq!(g.shape(&format!("{p}layer.{i}.ple.ngram_emb")), [t, hidden]);
            }
            let ssm = [
                g.config("ssm_heads"),
                g.config("ssm_state"),
                g.config("ssm_state"),
            ];
            if is_recurrent == 1 {
                assert_eq!(g.shape(&format!("{p}layer.{i}.state.recurrent")), ssm);
                assert!(!g.has(&format!("{p}layer.{i}.indexer.topk")));
            } else {
                // the budget, plus the unfinished group of up to ratio - 1 tokens
                let k = g.config("indexer_top_k") + g.config("compress_ratio") - 1;
                assert_eq!(g.shape(&format!("{p}layer.{i}.indexer.topk")), [t, k]);
            }
        }
    }
    // the selection is sparse for the last query, and never picks the future
    let last = n_prefill - 1;
    for (i, _) in recurrent.iter().enumerate().filter(|&(_, &r)| r == 0) {
        let k = g.config("indexer_top_k") + g.config("compress_ratio") - 1;
        let top = g.i64(&format!("prefill.layer.{i}.indexer.topk"));
        for (q, row) in top.chunks(k).enumerate() {
            assert!(
                row.iter().all(|&x| x < q as i64 + 1),
                "layer {i}, query {q}: {row:?}"
            );
        }
        let kept = top[last * k..].iter().filter(|&&x| x >= 0).count();
        assert!(
            kept < n_prefill,
            "layer {i} keeps {kept} of {n_prefill} positions"
        );
    }
}
