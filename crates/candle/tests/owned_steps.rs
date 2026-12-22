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

/// Qwen 4 has blocks with no step yet: the owned path says which, and the
/// model still runs (on candle's path).
#[test]
fn tiny_qwen4_is_unsupported_and_falls_back() {
    let _serial = serial();
    let model = load(&goldens::dir().join("tiny-qwen4.gguf"));
    let why = model.owned_decode_launches().unwrap_err();
    let kind = model.layer_kinds()[0][0];
    assert_eq!(why, format!("owned decode unsupported: {kind}"));
    let mut session = model.new_session(64);
    let logits = model.forward_logits(&mut session, &[1, 2]).unwrap();
    assert!(!logits.is_empty());
    assert!(!model.forward_logits(&mut session, &[3]).unwrap().is_empty());
}
