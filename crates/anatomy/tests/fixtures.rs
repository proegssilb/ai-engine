//! Checks against real model headers in `fixtures/`. The expected sizes for
//! Qwen3-30B-A3B come from the GPU placement spike, where llama.cpp reported
//! the same totals per buffer (spikes/placement/README.md).

#![forbid(unsafe_code)]

use aie_anatomy::{Anatomy, Error, KvShape, MoeShape, Subsystem};
use aie_gguf::write::Writer;
use aie_gguf::{GgmlType, Gguf};

const MIB: f64 = 1048576.0;

fn load(name: &str) -> Anatomy {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(name);
    let g = Gguf::open_header(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Anatomy::from_gguf(&g).unwrap()
}

fn mib(b: u64) -> f64 {
    (b as f64 / MIB * 10.0).round() / 10.0
}

#[test]
fn qwen3_30b_a3b() {
    let a = load("qwen3-30b-a3b-q4_k_m.header.gguf");
    assert_eq!(a.architecture, "qwen3moe");
    assert!(a.is_supported() && a.is_moe());
    assert_eq!(a.layers, 48);
    assert_eq!(
        a.moe,
        Some(MoeShape {
            experts: 128,
            experts_used: 8
        })
    );
    assert_eq!(
        a.kv,
        Some(KvShape {
            layers: 48,
            kv_heads: 4,
            key_len: 128,
            value_len: 128
        })
    );
    assert_eq!(a.context_train, Some(40960));

    let s = a.subsystem_bytes();
    // Totals llama.cpp reported on the GPU box for the same file.
    assert_eq!(mib(s[&Subsystem::RoutedExperts]), 16740.0);
    assert_eq!(mib(s[&Subsystem::Embeddings]), 166.9);
    assert_eq!(mib(s[&Subsystem::OutputHead]), 243.4);
    assert_eq!(mib(s[&Subsystem::Attention]), 492.2);
    assert_eq!(mib(s[&Subsystem::Router]), 48.0);
    assert!(!s.contains_key(&Subsystem::DenseFfn));
    assert!(!s.contains_key(&Subsystem::Other));
    assert_eq!(a.parts.len(), 579);
    assert_eq!(a.total_bytes(), s.values().sum::<u64>());

    // Experts aren't uniform: Q4_K_M keeps half the layers' down projections at q6_K.
    // Each [2048, 768, 128] expert tensor is 108 MiB in q4_K (8 blocks x 144 B x 768 x 128);
    // a q6_K down projection [768, 2048, 128] is 157.5 MiB (3 x 210 B x 2048 x 128).
    // So a layer is 3 x 108 = 324 MiB or 108 + 108 + 157.5 = 373.5 MiB, and
    // 24 x 324 + 24 x 373.5 = 16740 MiB, the total above.
    let per_layer = a.layer_bytes(Subsystem::RoutedExperts);
    assert_eq!(per_layer.len(), 48);
    let (min, max) = (
        *per_layer.iter().min().unwrap(),
        *per_layer.iter().max().unwrap(),
    );
    assert_eq!((mib(min), mib(max)), (324.0, 373.5));
    assert_eq!(per_layer.iter().filter(|&&b| b == max).count(), 24);
    assert_eq!(a.bytes_per_expert(0), Some(per_layer[0] / 128));
}

#[test]
fn qwen3_8b() {
    let a = load("qwen3-8b-q4_k_m.header.gguf");
    assert_eq!(a.architecture, "qwen3");
    assert!(a.is_supported() && !a.is_moe());
    assert_eq!(a.layers, 36);
    assert_eq!(
        a.kv,
        Some(KvShape {
            layers: 36,
            kv_heads: 8,
            key_len: 128,
            value_len: 128
        })
    );
    let s = a.subsystem_bytes();
    assert!(s.contains_key(&Subsystem::DenseFfn));
    assert!(!s.contains_key(&Subsystem::RoutedExperts));
    assert_eq!(a.bytes_per_expert(0), None);
    assert_eq!(
        a.layer_bytes(Subsystem::Attention)
            .iter()
            .filter(|&&b| b == 0)
            .count(),
        0
    );
}

#[test]
fn errors() {
    let dir = std::env::temp_dir().join(format!("aie-anatomy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("bad.gguf");

    Writer::new().write_header_file(&p).unwrap();
    assert_eq!(
        Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()).unwrap_err(),
        Error::NoArchitecture
    );

    Writer::new()
        .str("general.architecture", "x")
        .write_header_file(&p)
        .unwrap();
    assert!(matches!(
        Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()),
        Err(Error::MissingKey(_))
    ));

    Writer::new()
        .str("general.architecture", "x")
        .u32("x.block_count", 2)
        .tensor("blk.2.attn_q.weight", GgmlType::F32, &[4])
        .write_header_file(&p)
        .unwrap();
    let a = Anatomy::from_gguf(&Gguf::open_header(&p).unwrap());
    assert!(matches!(
        a,
        Err(Error::LayerOutOfRange {
            layer: 2,
            layers: 2,
            ..
        })
    ));

    // Unknown architectures still get an anatomy, flagged as unsupported.
    Writer::new()
        .str("general.architecture", "x")
        .u32("x.block_count", 1)
        .write_header_file(&p)
        .unwrap();
    let a = Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()).unwrap();
    assert!(!a.is_supported());
    assert_eq!(a.kv, None);
}

/// A two-file model the way gguf-split writes it: metadata in the first
/// file, tensors in both, `split.count`/`split.no` (u16) in each (issue #8).
#[test]
fn split_model_reads_every_file() {
    use aie_gguf::Value;
    let dir = std::env::temp_dir().join(format!("aie-anatomy-split-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let first = dir.join("m-00001-of-00002.gguf");
    Writer::new()
        .str("general.architecture", "x")
        .u32("x.block_count", 1)
        .kv("split.count", Value::U16(2))
        .kv("split.no", Value::U16(0))
        .tensor("token_embd.weight", GgmlType::F32, &[8, 4])
        .tensor("blk.0.attn_q.weight", GgmlType::F32, &[8, 8])
        .write_header_file(&first)
        .unwrap();
    Writer::new()
        .kv("split.count", Value::U16(2))
        .kv("split.no", Value::U16(1))
        .tensor("per_layer_token_embd.weight", GgmlType::F32, &[8, 100])
        .write_header_file(dir.join("m-00002-of-00002.gguf"))
        .unwrap();

    let shards = aie_gguf::open_shards(&first, false).unwrap();
    assert_eq!(shards.len(), 2);
    let a = Anatomy::from_shards(&shards).unwrap();
    assert_eq!(a.parts.len(), 3);
    assert_eq!(a.total_bytes(), (8 * 4 + 8 * 8 + 8 * 100) * 4);
    assert_eq!(
        a.subsystem_bytes()[&Subsystem::Embeddings],
        (8 * 4 + 8 * 100) * 4
    );
    // The first file alone is what was read before: shard 2 was missing.
    let first_only = Anatomy::from_gguf(&Gguf::open_header(&first).unwrap()).unwrap();
    assert_eq!(first_only.parts.len(), 2);

    // Opening a later part, or with a part missing, is an error.
    assert!(aie_gguf::open_shards(&dir.join("m-00002-of-00002.gguf"), false).is_err());
    std::fs::remove_file(dir.join("m-00002-of-00002.gguf")).unwrap();
    let e = aie_gguf::open_shards(&first, false)
        .unwrap_err()
        .to_string();
    assert!(e.contains("part 2 of 2"), "{e}");

    // The same tensor in two files.
    Writer::new()
        .kv("split.count", Value::U16(2))
        .kv("split.no", Value::U16(1))
        .tensor("blk.0.attn_q.weight", GgmlType::F32, &[8, 8])
        .write_header_file(dir.join("m-00002-of-00002.gguf"))
        .unwrap();
    let shards = aie_gguf::open_shards(&first, false).unwrap();
    assert_eq!(
        Anatomy::from_shards(&shards).unwrap_err(),
        Error::DuplicateTensor("blk.0.attn_q.weight".into())
    );
}

/// Qwen3-Next / Qwen 4 shape: a scalar `head_count_kv`, attention K/V in
/// every 4th layer, gated delta nets (with their own fused `attn_qkv` and
/// `ssm_*` tensors) in the rest (issue #9).
#[test]
fn hybrid_counts_kv_only_in_attention_layers() {
    let dir = std::env::temp_dir().join(format!("aie-anatomy-hybrid-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("hybrid.gguf");
    let mut w = Writer::new()
        .str("general.architecture", "qwen3next")
        .u32("qwen3next.block_count", 8)
        .u32("qwen3next.embedding_length", 64)
        .u32("qwen3next.attention.head_count", 16)
        .u32("qwen3next.attention.head_count_kv", 2)
        .u32("qwen3next.attention.key_length", 256)
        .u32("qwen3next.attention.value_length", 256)
        .u32("qwen3next.ssm.conv_kernel", 4)
        .u32("qwen3next.ssm.inner_size", 4096)
        .u32("qwen3next.ssm.state_size", 128)
        .u32("qwen3next.ssm.group_count", 16);
    for l in 0..8 {
        if l % 4 == 3 {
            for t in ["attn_q", "attn_k", "attn_v", "attn_output", "attn_k_norm"] {
                w = w.tensor(format!("blk.{l}.{t}.weight"), GgmlType::F32, &[4]);
            }
        } else {
            for t in ["attn_qkv", "attn_gate", "ssm_conv1d", "ssm_out"] {
                w = w.tensor(format!("blk.{l}.{t}.weight"), GgmlType::F32, &[4]);
            }
        }
    }
    w.write_header_file(&p).unwrap();
    let a = Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()).unwrap();
    assert_eq!(
        a.kv,
        Some(KvShape {
            layers: 2,
            kv_heads: 2,
            key_len: 256,
            value_len: 256
        })
    );
    assert_eq!(a.kv_heads_by_layer, [0, 0, 0, 2, 0, 0, 0, 2]);
    // 2 heads x (256 + 256) x 2 bytes = 2 KiB per token per attention layer.
    assert_eq!(a.kv_bytes(3, 1000, 2), 2048 * 1000);
    assert_eq!(a.kv_bytes(0, 1000, 2), 0);
    // conv: (4 - 1) x (4096 + 2 x 16 x 128) + state: 128 x 4096, in f32.
    let state = (3 * (4096 + 2 * 16 * 128) + 128 * 4096) * 4;
    assert_eq!(
        a.recurrent,
        Some(aie_anatomy::RecurrentShape {
            layers: 6,
            bytes_per_layer: state
        })
    );
    assert_eq!(a.recurrent_bytes(0), state);
    assert_eq!(a.recurrent_bytes(3), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A multi-token-prediction head after the trunk (Qwen 4, GLM 4.5): the
/// last `nextn_predict_layers` blocks, which llama.cpp skips unless it is
/// asked for speculative decoding, have no parts or KV, but still count as
/// layers.
#[test]
fn mtp_layers_are_left_out() {
    use aie_gguf::Value;
    let dir = std::env::temp_dir().join(format!("aie-anatomy-mtp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("mtp.gguf");
    let mut w = Writer::new()
        .str("general.architecture", "qwen4exp")
        .u32("qwen4exp.block_count", 5)
        .u32("qwen4exp.nextn_predict_layers", 1)
        .u32("qwen4exp.embedding_length", 64)
        .u32("qwen4exp.attention.head_count", 16)
        // an entry per block, the MTP head's included
        .kv(
            "qwen4exp.attention.head_count_kv",
            Value::Array(4, vec![Value::U32(2); 5]),
        )
        .u32("qwen4exp.attention.key_length", 256)
        .u32("qwen4exp.attention.value_length", 256)
        // llama.cpp needs it for qwen4exp, and so does the anatomy
        .u32("qwen4exp.attention.indexer.key_length", 128);
    for l in 0..5 {
        for t in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            w = w.tensor(format!("blk.{l}.{t}.weight"), GgmlType::F32, &[4]);
        }
    }
    w = w.tensor("blk.4.nextn.eh_proj.weight", GgmlType::F32, &[4]);
    w.write_header_file(&p).unwrap();
    let a = Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()).unwrap();
    // still a layer, as llama.cpp numbers layers for n_gpu_layers
    assert_eq!(a.layers, 5);
    assert!(
        a.parts.iter().all(|p| !p.name.starts_with("blk.4.")),
        "{:?}",
        a.parts
    );
    assert_eq!(a.parts.len(), 16);
    assert_eq!(a.kv_heads_by_layer, [2, 2, 2, 2]);
    assert_eq!(a.kv.unwrap().layers, 4);
    assert_eq!(a.kv_bytes(4, 1000, 2), 0);
    assert_eq!(a.recurrent_bytes(4), 0);
    // more MTP blocks than blocks is bad metadata
    Writer::new()
        .str("general.architecture", "qwen4exp")
        .u32("qwen4exp.block_count", 2)
        .u32("qwen4exp.nextn_predict_layers", 3)
        .write_header_file(&p)
        .unwrap();
    assert!(matches!(
        Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()),
        Err(Error::BadMetadata(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

/// LFM2 shape: a per-layer `head_count_kv` array, 0 for convolution layers.
#[test]
fn per_layer_kv_heads_array() {
    use aie_gguf::Value;
    let dir = std::env::temp_dir().join(format!("aie-anatomy-lfm2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("lfm2.gguf");
    let heads = [0u32, 0, 8, 0];
    Writer::new()
        .str("general.architecture", "lfm2")
        .u32("lfm2.block_count", 4)
        .u32("lfm2.embedding_length", 1024)
        .u32("lfm2.attention.head_count", 16)
        .kv(
            "lfm2.attention.head_count_kv",
            Value::Array(4, heads.iter().map(|&h| Value::U32(h)).collect()),
        )
        .u32("lfm2.shortconv.l_cache", 3)
        .write_header_file(&p)
        .unwrap();
    let a = Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()).unwrap();
    assert_eq!(a.kv_heads_by_layer, heads);
    assert_eq!(a.kv.unwrap().layers, 1);
    assert_eq!(a.kv.unwrap().key_len, 64);
    assert_eq!(a.recurrent_bytes(0), 1024 * 2 * 4);
    assert_eq!(a.recurrent.unwrap().layers, 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn kv_metadata_that_cant_be_real_is_refused() {
    use aie_gguf::Value;
    let dir = std::env::temp_dir().join(format!("aie-anatomy-badkv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("bad.gguf");
    let open = |p: &std::path::Path| Anatomy::from_gguf(&Gguf::open_header(p).unwrap());

    Writer::new()
        .str("general.architecture", "x")
        .u32("x.block_count", u32::MAX)
        .write_header_file(&p)
        .unwrap();
    assert!(matches!(open(&p), Err(Error::BadMetadata(_))));

    let base = || {
        Writer::new()
            .str("general.architecture", "x")
            .u32("x.block_count", 3)
            .u32("x.attention.head_count", 4)
    };
    base()
        .kv(
            "x.attention.head_count_kv",
            Value::Array(4, vec![Value::U32(1), Value::U32(0)]),
        )
        .write_header_file(&p)
        .unwrap();
    let e = open(&p).unwrap_err().to_string();
    assert!(e.contains("2 entries for 3 layers"), "{e}");
    base()
        .kv(
            "x.attention.head_count_kv",
            Value::Array(8, vec![Value::String("a".into()); 3]),
        )
        .write_header_file(&p)
        .unwrap();
    assert!(open(&p).unwrap_err().to_string().contains("non-integer"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The first file of a split model may hold only some layers' tensors: the
/// layers it doesn't show keep their KV cache rather than losing it.
#[test]
fn a_partial_tensor_table_keeps_every_layers_kv() {
    let dir = std::env::temp_dir().join(format!("aie-anatomy-partial-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("part1.gguf");
    Writer::new()
        .str("general.architecture", "x")
        .u32("x.block_count", 4)
        .u32("x.attention.head_count", 4)
        .u32("x.attention.head_count_kv", 2)
        .tensor("blk.0.attn_k.weight", GgmlType::F32, &[4])
        .tensor("blk.1.ssm_out.weight", GgmlType::F32, &[4])
        .write_header_file(&p)
        .unwrap();
    let a = Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()).unwrap();
    assert_eq!(a.kv_heads_by_layer, [2, 2, 2, 2]);
    assert_eq!(a.kv_bytes_per_token(2), 4 * a.kv_bytes(0, 1, 2));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Qwen 4 (`qwen4exp`) shape: QSA keeps an indexer key cache next to the
/// KV cache of each attention layer. llama.cpp caches the raw key and, when
/// the keys are pooled (a compress ratio above 0), the pooled key beside it.
/// On the real Qwen4-35B-A3B at 262144 tokens llama.cpp reported a 5120 MiB
/// KV cache and a 1280 MiB indexer cache over its 10 attention layers.
#[test]
fn qwen4_counts_the_indexer_key_cache() {
    use aie_gguf::Value;
    let dir = std::env::temp_dir().join(format!("aie-anatomy-qwen4-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let header = |name: &str, ratio: u32| {
        let p = dir.join(name);
        let mut w = Writer::new()
            .str("general.architecture", "qwen4exp")
            .u32("qwen4exp.block_count", 8)
            .u32("qwen4exp.embedding_length", 2048)
            .u32("qwen4exp.attention.head_count", 16)
            .u32("qwen4exp.attention.head_count_kv", 2)
            .u32("qwen4exp.attention.key_length", 256)
            .u32("qwen4exp.attention.value_length", 256)
            .u32("qwen4exp.attention.indexer.head_count", 4)
            .u32("qwen4exp.attention.indexer.key_length", 128)
            .kv(
                "qwen4exp.attention.compress_ratios",
                Value::Array(
                    4,
                    (0..8)
                        .map(|l| Value::U32(if l % 4 == 3 { ratio } else { 0 }))
                        .collect(),
                ),
            )
            .u32("qwen4exp.ssm.conv_kernel", 4)
            .u32("qwen4exp.ssm.inner_size", 4096)
            .u32("qwen4exp.ssm.state_size", 128)
            .u32("qwen4exp.ssm.group_count", 16);
        for l in 0..8 {
            let names: &[&str] = if l % 4 == 3 {
                &["attn_q", "attn_k", "attn_v", "attn_output"]
            } else {
                &["attn_qkv", "attn_gate", "ssm_conv1d", "ssm_out"]
            };
            for t in names {
                w = w.tensor(format!("blk.{l}.{t}.weight"), GgmlType::F32, &[4]);
            }
        }
        w.write_header_file(&p).unwrap();
        Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()).unwrap()
    };

    let a = header("pooled.gguf", 4);
    // 2 heads x (256 + 256) for K/V, plus 128 x 2 for the indexer
    assert_eq!(a.indexer_kv_len, 256);
    assert_eq!(a.kv_bytes(3, 1000, 2), (1024 + 256) * 2 * 1000);
    assert_eq!(a.kv_bytes(0, 1000, 2), 0);
    assert_eq!(a.kv_bytes_per_token(2), 2 * (1024 + 256) * 2);
    // the real model: 10 attention layers at 262144 tokens, f16
    assert_eq!(10 * a.kv_bytes(3, 262144, 2), (5120 + 1280) * 1024 * 1024);

    let a = header("unpooled.gguf", 0);
    assert_eq!(a.indexer_kv_len, 128);

    // llama.cpp won't load a qwen4exp model without the indexer's key
    // length, so neither does the anatomy
    let p = dir.join("no-indexer.gguf");
    Writer::new()
        .str("general.architecture", "qwen4exp")
        .u32("qwen4exp.block_count", 4)
        .u32("qwen4exp.embedding_length", 2048)
        .u32("qwen4exp.attention.head_count", 16)
        .u32("qwen4exp.attention.head_count_kv", 2)
        .write_header_file(&p)
        .unwrap();
    assert!(matches!(
        Anatomy::from_gguf(&Gguf::open_header(&p).unwrap()),
        Err(Error::BadMetadata(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
