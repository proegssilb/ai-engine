//! `qwen4exp` loads (milestone 2f): the tiny model's weights are read, sized
//! and placed. The blocks' math is tested against the goldens next to each
//! block (`qwen4_*.rs`), the whole model in `qwen4_e2e.rs`.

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

/// The tiny model's file written again with changes: `kv` set (or added),
/// and tensors of one value added.
fn rewritten(name: &str, kv: Vec<(String, aie_gguf::Value)>, extra: &[&str]) -> std::path::PathBuf {
    use aie_gguf::{GgmlType, Gguf, write::Writer};
    let src = goldens::dir().join("tiny-qwen4.gguf");
    let g = Gguf::open_header(&src).unwrap();
    let bytes = std::fs::read(&src).unwrap();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        if !kv.iter().any(|(k2, _)| k2 == k) {
            w = w.kv(k.clone(), v.clone());
        }
    }
    for (k, v) in kv {
        w = w.kv(k, v);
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
    for n in extra {
        w = w.tensor(*n, GgmlType::F32, &[4]);
    }
    let path = std::env::temp_dir().join(format!("aie-q4-{}-{name}.gguf", std::process::id()));
    w.write_file(&path).unwrap();
    path
}

#[test]
fn a_tensor_the_loader_does_not_read_is_refused() {
    let _serial = serial();
    // the file's own `ssm_dt.bias` and `attn_qkv_gate` are let through (the
    // tiny model loads); a bias or merged weight of anything else is not
    for extra in [
        "blk.0.attn_q.bias",
        "blk.3.attn_qkv.weight",
        "blk.0.ffn_gate_up.weight",
    ] {
        let path = rewritten("bias", Vec::new(), &[extra]);
        let r = Model::load(&path, &LoadOptions::with_threads(2));
        let _ = std::fs::remove_file(&path);
        let e = r
            .err()
            .unwrap_or_else(|| panic!("{extra} loaded"))
            .to_string();
        assert!(e.contains(extra) && e.contains("aren't supported"), "{e}");
    }
}

/// Sigmoid expert gating is refused when the file is read, not by the first
/// step that would run it (after earlier layers changed the state).
#[test]
fn sigmoid_expert_gating_is_refused_at_load() {
    let _serial = serial();
    let kv = vec![(
        "qwen4exp.expert_gating_func".to_string(),
        aie_gguf::Value::U32(2),
    )];
    let path = rewritten("sigmoid", kv, &[]);
    let r = Model::load(&path, &LoadOptions::with_threads(2));
    let _ = std::fs::remove_file(&path);
    let e = r.err().expect("sigmoid gating loaded").to_string();
    assert!(
        e.contains("sigmoid") && e.contains("expert_gating_func"),
        "{e}"
    );
}

/// A hybrid placement (layers on a GPU, routed experts in RAM) with the
/// GPU stood in for by the CPU: the whole sublayer, its shared expert and
/// its hyper-connection stay on the layer's home, only the routed experts
/// are placed away, and the accounting agrees with what was loaded.
#[test]
fn a_hybrid_placement_keeps_the_shared_expert_with_its_layer() {
    let _serial = serial();
    let path = goldens::dir().join("tiny-qwen4.gguf");
    let shards = aie_gguf::open_shards(&path, true).unwrap();
    let gpu = Place::Cuda(0);
    let mut p = Placement::single(gpu);
    p.layer_home = vec![gpu; 4];
    p.by_tensor.insert("token_embd.weight".into(), Place::Cpu);
    for il in 0..4 {
        for n in [
            "ffn_gate_inp",
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
        ] {
            p.by_tensor
                .insert(format!("blk.{il}.{n}.weight"), Place::Cpu);
        }
    }
    let mut opts = LoadOptions::with_threads(2);
    opts.devices = aie_candle::Devices::all_cpu();
    opts.placement = Some(p.clone());
    let m = Model::load(&path, &opts).expect("hybrid loads");
    for (il, places) in m.sublayer_places().iter().enumerate() {
        assert!(places.iter().all(|&x| x == gpu), "layer {il}: {places:?}");
    }
    let a = m.allocated();
    assert!(a.weights.contains_key(&gpu) && a.weights.contains_key(&Place::Cpu));
    assert_eq!(&predict(m.config(), &shards, &p), a);
    // the experts' bytes are in RAM, the shared expert's on the layer
    let exps: u64 = shards[0]
        .gguf
        .tensors
        .iter()
        .filter(|t| t.name.contains("_exps."))
        .map(|t| t.size)
        .sum();
    assert!(a.weights[&Place::Cpu] >= exps);
}

/// Only the attention layers keep K and V, and the sparse-attention layers
/// also the indexer's raw keys (one aux row of `indexer.head_dim` a token)
/// and pooled keys (one such row per block of `compress_ratio` tokens).
#[test]
fn only_attention_layers_count_kv() {
    let _serial = serial();
    let m = load();
    let c = m.config();
    let q = c.qwen4.as_ref().unwrap();
    let n_attn = q.recurrent.iter().filter(|r| !**r).count() as u64;
    assert!(n_attn > 0 && (n_attn as usize) < c.n_layer);
    let ratio = q.compress_ratios[q.recurrent.iter().position(|r| !r).unwrap()];
    assert_eq!(16 % ratio, 0, "the tiny model's blocks divide the pool's");
    let indexer = q.indexer.head_dim + q.indexer.head_dim.div_ceil(ratio);
    let per_layer = (2 * (c.n_head_kv * c.head_dim) + indexer) as u64 * 4;
    let kv = aie_candle::kv_per_token(c, &Placement::single(Place::Cpu));
    assert_eq!(kv[&Place::Cpu], n_attn * per_layer);
    assert_eq!(m.allocated().kv_per_token, kv);
}

/// A planned placement numbers the layers over every block, the MTP block
/// included: its extra home is accepted, a wrong count is not.
#[test]
fn a_planned_placement_may_have_a_home_for_the_mtp_block() {
    use aie_gguf::Value;
    let _serial = serial();
    let g = aie_gguf::Gguf::open_header(goldens::dir().join("tiny-qwen4.gguf")).unwrap();
    let ext = |k: &str| {
        let Value::Array(ty, a) = &g.metadata[k] else {
            panic!("{k} is not an array")
        };
        let mut a = a.clone();
        a.push(a[0].clone());
        (k.to_string(), Value::Array(*ty, a))
    };
    let path = rewritten(
        "mtp",
        vec![
            ("qwen4exp.block_count".into(), Value::U32(5)),
            ("qwen4exp.nextn_predict_layers".into(), Value::U32(1)),
            ext("qwen4exp.attention.recurrent_layers"),
            ext("qwen4exp.attention.compress_ratios"),
        ],
        &[],
    );
    let mut p = Placement::single(Place::Cpu);
    p.layer_home = vec![Place::Cpu; 5];
    let mut opts = LoadOptions::with_threads(2);
    opts.placement = Some(p.clone());
    let m = Model::load(&path, &opts);
    p.layer_home = vec![Place::Cpu; 6];
    opts.placement = Some(p);
    let bad = Model::load(&path, &opts);
    let _ = std::fs::remove_file(&path);
    let m = m.expect("homes for 4 layers + the MTP block");
    assert_eq!(m.config().n_layer, 4);
    let e = bad.err().expect("6 homes").to_string();
    assert!(e.contains("homes for 6 layers"), "{e}");
}

#[test]
fn the_output_head_must_be_on_one_place() {
    let _serial = serial();
    let path = goldens::dir().join("tiny-qwen4.gguf");
    for n in [
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
    ] {
        let mut p = Placement::single(Place::Cpu);
        p.by_tensor.insert(n.into(), Place::Cuda(0));
        let mut opts = LoadOptions::with_threads(2);
        opts.devices = aie_candle::Devices::all_cpu();
        opts.placement = Some(p);
        let r = Model::load(&path, &opts);
        if n == "output_hc_norm.weight" {
            // the norm names the head's place: the rest follows it only if
            // it is placed there too, so this one is refused as well
            assert!(r.is_err(), "{n}");
        } else {
            let e = r.err().unwrap_or_else(|| panic!("{n} loaded")).to_string();
            assert!(e.contains(n) && e.contains("head"), "{e}");
        }
    }
}
