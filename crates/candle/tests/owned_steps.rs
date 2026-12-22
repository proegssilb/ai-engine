//! What the owned GPU decode path launches (`owned_steps.rs`), checked on
//! the CPU: the list is made from the model's blocks without a GPU, and
//! `owned.rs` runs exactly that list.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_candle::{LoadOptions, Model, ModelCode};
use common::{Kind, Remove, serial, tiny};

fn load(path: &std::path::Path) -> std::sync::Arc<Model> {
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        ..LoadOptions::with_threads(2)
    };
    Model::load(path, &opts).expect("candle loads")
}

/// Qwen 3 MoE: the launches, in order, of one token.
#[test]
fn tiny_qwen3_moe_launches_are_unchanged() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Qwen3Moe, Kind::Qwen3Moe.default_vocab()) else {
        return;
    };
    let _remove = Remove(path.clone());
    let got = load(&path)
        .owned_decode_launches()
        .expect("every block has a step");

    let attention = |matvecs: usize| {
        let mut l = vec!["rmsnorm_f32", "quantize_q8_1"];
        l.extend(std::iter::repeat_n("mul_mat_vec_q8_1", matvecs));
        l.extend([
            "rmsnorm_f32",
            "rmsnorm_f32",
            "rope_f32",
            "rope_f32",
            "aie_owned_qkv_store",
            "aie_fattn_gather_f16",
            "flash_attn_mask_to_KV_max",
            "flash_attn_tile",
            "flash_attn_combine_results",
            "quantize_q8_1",
            "mul_mat_vec_q8_1",
            "aie_owned_add",
        ]);
        l
    };
    let experts = [
        "rmsnorm_f32",
        "aie_owned_matvec_f32",
        "topk_softmax_f32",
        "aie_quantize_q8_1",
        "aie_moe_gate_up",
        "aie_quantize_q8_1",
        "aie_moe_down",
        "aie_owned_add",
    ];
    // q, k and v stacked into one matrix (the default) or apart
    let matvecs = if std::env::var("AIE_CANDLE_FUSED_QKV").is_ok_and(|v| v == "0") {
        3
    } else {
        1
    };
    let mut want = Vec::new();
    for layer in 0..2 {
        want.extend(attention(matvecs).iter().map(|k| format!("{layer}.0 {k}")));
        want.extend(experts.iter().map(|k| format!("{layer}.1 {k}")));
    }
    want.extend(
        ["rmsnorm_f32", "quantize_q8_1", "mul_mat_vec_q8_1"]
            .iter()
            .map(|k| format!("2.0 {k}")),
    );
    assert_eq!(got, want);
}

/// `qwen4exp` (tiny: 4 layers, 4 streams, 4 heads; DeltaNet in layers 0 to
/// 2, QSA in layer 3, PLE before layer 1's DeltaNet): the launches, in
/// order, of one token. The counts come from the model's blocks.
#[test]
fn tiny_qwen4_launches_are_pinned() {
    let _serial = serial();
    let model = load(&goldens::dir().join("tiny-qwen4.gguf"));
    let got = model
        .owned_decode_launches()
        .expect("every block has a step");
    const STREAMS: usize = 4;
    const HEADS: usize = 4;

    const NORM: &str = "rmsnorm_f32";
    const QUANT: &str = "quantize_q8_1";
    const MATVEC: &str = "mul_mat_vec_q8_1";
    const DOT: &str = "aie_owned_matvec_f32";
    const ELEM: &str = "aie_elementwise_f32";
    const ADD: &str = "aie_owned_add";
    let repeat = |k: &'static str, n: usize| std::iter::repeat_n(k, n);
    // the streams' norms, the bottleneck, and the mix into one stream
    let hc_in: Vec<&str> = repeat(NORM, STREAMS)
        .chain([QUANT, MATVEC, ELEM, QUANT, MATVEC, "aie_hc_pre_gated_f32"])
        .collect();
    let delta_net: Vec<&str> = vec![
        QUANT,
        MATVEC, // q, k, v and gate
        MATVEC, // beta and alpha
        "aie_conv_step_f32",
        NORM, // q to length 1
        NORM, // k to length 1
        ELEM, // beta
        ELEM, // log decay
        "aie_gdn",
        NORM,
        ELEM, // gate
        QUANT,
        MATVEC,
    ];
    let qsa: Vec<&str> = [QUANT, MATVEC, MATVEC, MATVEC, MATVEC]
        .into_iter()
        // the indexer's queries (this and the two after aie_index_store are
        // launched only past the length at which every block is kept)
        .chain([MATVEC, NORM, "aie_rope_partial_f32"])
        .chain(repeat(NORM, HEADS)) // q, per head
        .chain([
            NORM,
            "aie_rope_partial_f32",
            "aie_rope_partial_f32",
            "aie_owned_qkv_store",
            "aie_index_store",
            "aie_index_score",
            "aie_block_select",
            "aie_fattn_gather_f16",
            "flash_attn_mask_to_KV_max",
            "flash_attn_tile",
            "flash_attn_combine_results",
        ])
        .chain(repeat(ELEM, HEADS)) // the output gate, per head
        .chain([QUANT, MATVEC])
        .collect();
    let experts: Vec<&str> = vec![
        // routed
        DOT,
        "topk_softmax_f32",
        "aie_quantize_q8_1",
        "aie_moe_gate_up",
        "aie_quantize_q8_1",
        "aie_moe_down",
        // shared
        QUANT,
        MATVEC,
        MATVEC,
        ELEM,
        QUANT,
        MATVEC,
        DOT,
        ELEM,
    ];
    let ple: Vec<&str> = [QUANT, MATVEC, MATVEC]
        .into_iter()
        .chain((0..STREAMS).flat_map(|_| [NORM, NORM, DOT, ELEM, NORM]))
        .chain(["aie_conv_step_f32", ADD, ADD])
        .collect();

    let mut want = Vec::new();
    let mut push = |layer: usize, sub: usize, kernels: &[&str]| {
        want.extend(kernels.iter().map(|k| format!("{layer}.{sub} {k}")));
    };
    for layer in 0..4 {
        let first = usize::from(layer == 1);
        if layer == 1 {
            push(layer, 0, &ple);
        }
        let mixer = if layer == 3 { &qsa } else { &delta_net };
        for (i, block) in [mixer, &experts].into_iter().enumerate() {
            push(layer, first + i, &hc_in);
            push(layer, first + i, block);
            push(layer, first + i, &["aie_hc_post_gated_f32"]);
        }
    }
    push(4, 0, &hc_in);
    push(4, 0, &[QUANT, MATVEC]);
    assert_eq!(got, want);
}

/// A block with no step: the owned path says which, and the model still runs
/// (on candle's path).
#[test]
fn a_dense_model_is_unsupported_and_falls_back() {
    let _serial = serial();
    let Some(path) = tiny(Kind::Llama, Kind::Llama.default_vocab()) else {
        return;
    };
    let _remove = Remove(path.clone());
    let model = load(&path);
    let why = model.owned_decode_launches().unwrap_err();
    let kind = model.layer_kinds()[0][1];
    assert_eq!(why, format!("owned decode unsupported: {kind}"));
    let mut session = model.new_session(64);
    let logits = model.forward_logits(&mut session, &[1, 2]).unwrap();
    assert!(!logits.is_empty());
}
