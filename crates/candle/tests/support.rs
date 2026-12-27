//! `support` answers from the headers what `Model::load` finds out by
//! loading: on the tiny models, the two must agree.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_candle::{ExpertsOn, LoadOptions, Model, support};
use aie_gguf::{GgmlType, Gguf, Value, write::Writer};
use common::{Kind, Remove, Tweak, serial, tiny_with};
use std::path::{Path, PathBuf};

/// Both answers for the model at `path`: `support`'s, and the loader's.
fn both(path: &Path) -> (Result<(), String>, Result<(), String>) {
    let shards = aie_gguf::open_shards(path, false).expect("the headers parse");
    let loaded = Model::load(path, &LoadOptions::with_threads(2))
        .map(drop)
        .map_err(|e| e.to_string());
    (support(&shards, ExpertsOn::Cpu), loaded)
}

#[track_caller]
fn passes(what: &str, path: &Path) {
    let (s, l) = both(path);
    assert_eq!((s, l), (Ok(()), Ok(())), "{what}");
}

/// Both refuse, and `support`'s reason says each of `words`.
#[track_caller]
fn fails(what: &str, path: &Path, words: &[&str]) {
    let (s, l) = both(path);
    assert!(l.is_err(), "{what}: the loader loads it; support: {s:?}");
    let why = s.expect_err(what);
    for w in words {
        assert!(why.contains(w), "{what}: {why}");
    }
}

/// How to change a model file.
#[derive(Default)]
struct Change<'a> {
    kv: &'a [(&'a str, Value)],
    drop: Option<&'a str>,
    /// This tensor again, as zeros of another type.
    retype: Option<(&'a str, GgmlType)>,
    add: Option<&'a str>,
}

/// The model at `source` written again with `change`.
fn rewritten(source: &Path, name: &str, change: &Change) -> Remove {
    let g = Gguf::open(source).unwrap();
    let bytes = std::fs::read(source).unwrap();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        if !change.kv.iter().any(|(k2, _)| k2 == k) {
            w = w.kv(k.clone(), v.clone());
        }
    }
    for (k, v) in change.kv {
        w = w.kv(*k, v.clone());
    }
    for t in &g.tensors {
        if change.drop == Some(t.name.as_str()) {
            continue;
        }
        if let Some((n, ty)) = change.retype
            && n == t.name
        {
            // whole blocks of any type; neither side gets to the shape
            w = w.tensor(n, ty, &[256, 4]);
            continue;
        }
        let at = g.file_offset(t) as usize;
        let data = bytes[at..at + t.size as usize].to_vec();
        w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
    }
    if let Some(n) = change.add {
        w = w.tensor(n, GgmlType::F32, &[4]);
    }
    let path: PathBuf =
        std::env::temp_dir().join(format!("aie-support-{name}-{}.gguf", std::process::id()));
    w.write_file(&path).unwrap();
    Remove(path)
}

fn qwen4() -> PathBuf {
    goldens::dir().join("tiny-qwen4.gguf")
}

#[test]
fn every_supported_architecture_passes() {
    let _serial = serial();
    for kind in Kind::ALL {
        for split in [None, Some(3)] {
            let tweak = Tweak {
                split,
                ..Default::default()
            };
            let Some(path) = tiny_with(kind, kind.default_vocab(), &tweak) else {
                return;
            };
            let path = Remove(path);
            passes(&format!("{kind:?}, split {split:?}"), &path.0);
        }
    }
    passes("qwen4exp", &qwen4());
}

#[test]
fn refusals_name_their_reason() {
    let _serial = serial();
    let Some(path) = tiny_with(Kind::Qwen3, "qwen2", &Tweak::default()) else {
        return;
    };
    let source = Remove(path);
    let check = |what: &str, change: Change, words: &[&str]| {
        fails(what, &rewritten(&source.0, "bad", &change).0, words);
    };
    let kv = |key: &'static str, value: &str| [(key, Value::String(value.into()))];
    check(
        "architecture",
        Change {
            kv: &kv("general.architecture", "mamba"),
            ..Default::default()
        },
        &["architecture \"mamba\""],
    );
    check(
        "rope scaling",
        Change {
            kv: &kv("qwen3.rope.scaling.type", "yarn"),
            ..Default::default()
        },
        &["rope scaling \"yarn\""],
    );
    check(
        "pre-tokenizer",
        Change {
            kv: &kv("tokenizer.ggml.pre", "no-such"),
            ..Default::default()
        },
        &["pre-tokenizer \"no-such\""],
    );
    check(
        "tensor type",
        Change {
            retype: Some(("blk.1.attn_k.weight", GgmlType(21))),
            ..Default::default()
        },
        &["tensor type IQ3_S", "blk.1.attn_k.weight"],
    );
    check(
        "IQ4_NL outside the embeddings",
        Change {
            retype: Some(("output.weight", GgmlType::IQ4_NL)),
            ..Default::default()
        },
        &["tensor type IQ4_NL", "output.weight"],
    );
    for (extra, word) in [
        ("blk.0.attn_q.bias", "biases"),
        ("blk.0.attn_qkv.weight", "fused weights"),
        ("rope_factors_long.weight", "LongRoPE"),
    ] {
        check(
            extra,
            Change {
                add: Some(extra),
                ..Default::default()
            },
            &[extra, word],
        );
    }
    check(
        "missing tensor",
        Change {
            drop: Some("blk.2.ffn_up.weight"),
            ..Default::default()
        },
        &["no tensor \"blk.2.ffn_up.weight\""],
    );
    // a tensor nothing reads is left alone, whatever it is
    let extra = Change {
        add: Some("blk.0.something_else.weight"),
        ..Default::default()
    };
    passes("unread tensor", &rewritten(&source.0, "extra", &extra).0);
}

#[test]
fn a_vocabulary_bigger_than_the_embeddings_is_refused() {
    let _serial = serial();
    let tweak = Tweak {
        drop_rows: 1,
        ..Default::default()
    };
    let Some(path) = tiny_with(Kind::Qwen3, "qwen2", &tweak) else {
        return;
    };
    fails("rows", &Remove(path).0, &["embedding matrix"]);
}

/// The list of needed tensors against the loader: every tensor of a tiny
/// model, left out in turn, is missed by both or (`output.weight`, which may
/// be tied) by neither.
#[test]
fn each_missing_tensor_is_noticed_as_the_loader_does() {
    let _serial = serial();
    let mut sources = vec![(qwen4(), None)];
    for kind in [Kind::Qwen3Moe, Kind::Llama, Kind::Gemma3, Kind::Qwen3] {
        let Some(path) = tiny_with(kind, kind.default_vocab(), &Tweak::default()) else {
            return;
        };
        sources.push((path.clone(), Some(Remove(path))));
    }
    for (source, _keep) in &sources {
        for t in &Gguf::open_header(source).unwrap().tensors {
            let change = Change {
                drop: Some(&t.name),
                ..Default::default()
            };
            let file = rewritten(source, "missing", &change);
            if t.name == "output.weight" {
                passes(&t.name, &file.0);
            } else {
                fails(&t.name, &file.0, &[&t.name]);
            }
        }
    }
}

/// llama.cpp applies these two; the engine would silently leave them out.
#[test]
fn tensors_llama_cpp_applies_and_this_engine_lacks_are_refused() {
    let _serial = serial();
    let scale = Change {
        add: Some("per_layer_token_embd.scale"),
        ..Default::default()
    };
    fails(
        "PLE scale",
        &rewritten(&qwen4(), "scale", &scale).0,
        &["per_layer_token_embd.scale"],
    );
    let base = common::embedding_model("support-base", &common::last_pooling());
    passes("embedding model", &base.0);
    let dense = Change {
        add: Some("dense_2.weight"),
        ..Default::default()
    };
    fails(
        "dense",
        &rewritten(&base.0, "dense", &dense).0,
        &["dense_2.weight"],
    );
}

/// Experts of a type only the CPU takes. The loader on a GPU isn't run here.
#[test]
fn expert_types_depend_on_where_the_experts_run() {
    let _serial = serial();
    let Some(path) = tiny_with(Kind::Qwen3Moe, "qwen2", &Tweak::default()) else {
        return;
    };
    let path = Remove(path);
    // the tiny model's experts are F32
    let shards = aie_gguf::open_shards(&path.0, false).unwrap();
    assert_eq!(support(&shards, ExpertsOn::Cpu), Ok(()));
    let why = support(&shards, ExpertsOn::Gpu).unwrap_err();
    assert!(why.contains("F32") && why.contains("on a GPU"), "{why}");
}
