//! `qwen4exp` loads (milestone 2f): the tiny model's weights are read, sized
//! and placed, and running it fails with a clear error until the blocks are
//! written. The blocks' math is tested against the goldens in `goldens.rs`
//! as each one lands.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_candle::{Arch, ExpertGating, LoadOptions, Model, ModelCode, Place, Placement, predict};
use common::serial;
use goldens::Goldens;
use std::sync::Arc;

fn load() -> Arc<Model> {
    let opts = LoadOptions::with_threads(2);
    Model::load(&goldens::dir().join("tiny-qwen4.gguf"), &opts).expect("tiny-qwen4 loads")
}

#[test]
fn tiny_qwen4_loads_with_our_own_code() {
    let _serial = serial();
    let m = load();
    assert_eq!(m.model_code(), ModelCode::Own);
    assert_eq!(m.config().arch, Arch::Qwen4Exp);
    assert_eq!(m.description(), "qwen4exp, 4 layers, candle");
}

#[test]
fn every_layer_has_the_blocks_its_kind_calls_for() {
    let _serial = serial();
    let g = Goldens::load(&goldens::dir().join("tiny-qwen4.goldens.safetensors"));
    let recurrent = g.config_list("recurrent_layers");
    let ple = g.config_list("ple_layers");
    let kinds = load().layer_kinds();
    assert_eq!(kinds.len(), g.config("n_layer"));
    for (il, k) in kinds.iter().enumerate() {
        let mut want = Vec::new();
        if ple.contains(&(il as i64)) {
            want.push("ple");
        }
        want.push(if recurrent[il] == 1 {
            "delta_net"
        } else {
            "qsa"
        });
        want.push("moe_shared");
        assert_eq!(*k, want, "layer {il}");
    }
    // the fixture really has all three kinds of layer
    assert!(kinds.iter().any(|k| k[0] == "qsa"));
    assert!(kinds.iter().any(|k| k[0] == "ple"));
    assert!(kinds.iter().any(|k| k == &["delta_net", "moe_shared"]));
}

#[test]
fn the_config_matches_the_goldens() {
    let _serial = serial();
    let g = Goldens::load(&goldens::dir().join("tiny-qwen4.goldens.safetensors"));
    let m = load();
    let c = m.config();
    let q = c.qwen4.as_ref().expect("a qwen4exp config");
    assert_eq!(c.n_layer, g.config("n_layer"));
    assert_eq!(c.n_embd, g.config("hidden"));
    assert_eq!(
        (c.n_head, c.n_head_kv),
        (g.config("n_head"), g.config("n_head_kv"))
    );
    assert_eq!(c.head_dim, g.config("head_dim"));
    assert_eq!(m.tokenizer().n_vocab(), g.config("vocab"));
    assert_eq!(c.n_expert, g.config("n_expert"));
    assert_eq!(c.n_expert_used, g.config("n_expert_used"));
    assert_eq!(c.n_ff_exp, g.config("expert_ffn"));
    assert_eq!(q.n_ff_shexp, g.config("shared_ffn"));
    assert_eq!(q.n_mtp_layers, 0);
    assert_eq!(q.expert_gating, ExpertGating::Softmax);
    let recurrent: Vec<bool> = g
        .config_list("recurrent_layers")
        .iter()
        .map(|&r| r == 1)
        .collect();
    assert_eq!(q.recurrent, recurrent);
    assert_eq!(q.hc_streams, g.config("hc_count"));
    assert_eq!(q.hc_low_rank, g.config("hc_lowrank"));
    assert_eq!(q.ssm.conv_kernel, g.config("ssm_conv_kernel"));
    assert_eq!(q.ssm.state_size, g.config("ssm_state"));
    assert_eq!(q.ssm.n_k_heads, g.config("ssm_groups"));
    assert_eq!(q.ssm.n_v_heads, g.config("ssm_heads"));
    assert_eq!(q.indexer.n_head, g.config("indexer_heads"));
    assert_eq!(q.indexer.head_dim, g.config("indexer_dim"));
    assert_eq!(q.indexer.top_k, g.config("indexer_top_k"));
    let ple = q.ple.as_ref().expect("PLE");
    let want: Vec<usize> = g
        .config_list("ple_layers")
        .iter()
        .map(|&l| l as usize)
        .collect();
    assert_eq!(ple.layers, want);
    assert_eq!(ple.ngram_size, g.config("ple_ngram_size"));
    assert_eq!(ple.heads_per_ngram, g.config("ple_heads_per_ngram"));
    assert_eq!(ple.eos_token_id as usize, g.config("eos_token_id"));
}

/// The loader checks every weight's shape against these sizes; the sizes
/// that matter are the file's, so also check the totals by name.
#[test]
fn the_weights_are_counted_from_the_file() {
    let _serial = serial();
    let path = goldens::dir().join("tiny-qwen4.gguf");
    let shards = aie_gguf::open_shards(&path, true).unwrap();
    let m = load();
    let a = m.allocated();
    // the n-gram table stays in the file: counted there, in no place
    let table = shards[0]
        .gguf
        .tensor("per_layer_token_embd.weight")
        .unwrap()
        .size;
    assert!(table > 0);
    assert_eq!(a.table_disk, table);
    assert_eq!(a.disk, 0);
    // no MTP layer here, so every tensor but the table is held in RAM,
    // some turned to f32, the router twice: never less than the file's
    let file: u64 = shards[0].gguf.tensors.iter().map(|t| t.size).sum();
    assert!(a.total_weights() >= file - table, "{a:?}");
    assert_eq!(a.weights.keys().collect::<Vec<_>>(), [&Place::Cpu]);
}

#[test]
fn predict_agrees_with_what_was_allocated() {
    let _serial = serial();
    let path = goldens::dir().join("tiny-qwen4.gguf");
    let shards = aie_gguf::open_shards(&path, true).unwrap();
    let m = load();
    let p = predict(m.config(), &shards, &Placement::single(Place::Cpu));
    assert_eq!(&p, m.allocated());
}

#[test]
fn running_it_fails_with_a_clear_error() {
    let _serial = serial();
    let g = Goldens::load(&goldens::dir().join("tiny-qwen4.goldens.safetensors"));
    let tokens: Vec<aie_backend::Token> = g
        .i64("input_ids.prefill")
        .iter()
        .map(|&t| t as aie_backend::Token)
        .collect();
    let m = load();
    let mut session = m.new_session(256);
    for _ in 0..2 {
        // twice: the first failure leaves the session usable
        let e = m.forward_logits(&mut session, &tokens).unwrap_err();
        let e = e.to_string();
        assert!(
            e.contains("qwen4exp") && e.contains("not implemented yet"),
            "{e}"
        );
    }
}
