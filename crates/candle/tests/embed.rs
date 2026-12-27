//! Embeddings against Hugging Face transformers. The reference is the
//! goldens' `final.norm`, the hidden state after the final norm at every
//! position of tiny-qwen3: the model is causal, so the embedding of the
//! first `k` tokens is row `k - 1`, for any `k`.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::Token;
use aie_candle::{LoadOptions, Model};
use aie_gguf::Value;
use common::{embedding_model, last_pooling, serial};
use goldens::{Goldens, Tol, compare};
use std::sync::Arc;

/// transformers and this engine both compute in f32 on the CPU (the KV cache
/// too), in another order of operations: the same bound as for upstream's
/// code in `goldens.rs`.
const TOL_HF: Tol = Tol::new(1e-5, 1e-4);
/// One input beside others or alone: the same operations, but a matrix
/// product of another number of rows may round its last bit differently (at
/// most 6e-8 seen, on 4 of 48 inputs; the others are bit for bit the same).
const TOL_BATCH: Tol = Tol::new(2e-7, 5e-7);

const D: usize = 64;

fn load(chunk: usize) -> Arc<Model> {
    let file = embedding_model(&format!("candle-{chunk}"), &last_pooling());
    let opts = LoadOptions {
        prefill_chunk_tokens: chunk,
        ..LoadOptions::with_threads(2)
    };
    Model::load(&file.0, &opts).expect("loads the embedding model")
}

/// The golden tokens (prefill, then the decoded ones) and the hidden state
/// after each.
fn reference() -> (Vec<Token>, Vec<f32>) {
    let g = Goldens::load(&goldens::dir().join("tiny-qwen3.goldens.safetensors"));
    let mut tokens = g.i64("input_ids.prefill");
    let mut states = g.f32("prefill.final.norm");
    for (step, &t) in g.i64("input_ids.decode").iter().enumerate() {
        tokens.push(t);
        states.extend(g.f32(&format!("decode.{step}.final.norm")));
    }
    assert_eq!(states.len(), tokens.len() * D);
    (tokens.iter().map(|&t| t as Token).collect(), states)
}

fn row(states: &[f32], k: usize) -> &[f32] {
    &states[(k - 1) * D..k * D]
}

fn embed(model: &Model, inputs: &[&[Token]], chunk: usize) -> Vec<Vec<f32>> {
    model
        .embed_in_chunks(inputs, chunk, &|| false)
        .unwrap()
        .expect("not cancelled")
}

#[test]
fn every_prefix_in_one_call_and_alone_matches_transformers() {
    let _serial = serial();
    let model = load(1024);
    assert!(model.embeds());
    let (tokens, states) = reference();
    // longest first too, so that neighbours differ in length
    let lengths: Vec<usize> = (1..=tokens.len()).rev().collect();
    let inputs: Vec<&[Token]> = lengths.iter().map(|&k| &tokens[..k]).collect();
    assert!(model.embed_groups(&lengths).len() < lengths.len() / 8);
    let together = model.embed(&inputs, &|| false).unwrap().unwrap();
    assert_eq!(together.len(), inputs.len());
    let golden: Vec<f32> = lengths
        .iter()
        .flat_map(|&k| row(&states, k).to_vec())
        .collect();
    compare(
        "every prefix, packed, against transformers",
        &together.concat(),
        &golden,
        TOL_HF,
    );
    for (&k, packed) in lengths.iter().zip(&together) {
        let alone = embed(&model, &[&tokens[..k]], 1024);
        compare(&format!("{k} tokens alone"), &alone[0], packed, TOL_BATCH);
    }
}

/// Many one-token inputs take the batched one-token attention.
#[test]
fn one_token_inputs_together_match_transformers() {
    let _serial = serial();
    let model = load(1024);
    let (tokens, states) = reference();
    let inputs: Vec<&[Token]> = vec![&tokens[..1]; 5];
    let out = embed(&model, &inputs, 1024);
    for v in out {
        compare("one token, packed", &v, row(&states, 1), TOL_HF);
    }
}

#[test]
fn small_prefill_chunks_match_transformers() {
    let _serial = serial();
    let model = load(64);
    let (tokens, states) = reference();
    let k = [48, 3, 33, 16, 17, 1, 44];
    let inputs: Vec<&[Token]> = k.iter().map(|&k| &tokens[..k]).collect();
    let golden: Vec<f32> = k.iter().flat_map(|&k| row(&states, k).to_vec()).collect();
    // 1, 7, 16: inputs longer than the chunk run in pieces, the last of
    // some a single token; 100: several share a pass
    for chunk in [1, 7, 16, 47, 64, 100] {
        let out = embed(&model, &inputs, chunk);
        compare(
            &format!("prefill chunk {chunk}"),
            &out.concat(),
            &golden,
            TOL_HF,
        );
    }
    // and through the loaded chunk size, with an input longer than it
    let long: Vec<Token> = tokens.iter().cycle().take(200).copied().collect();
    let chunked = model.embed(&[&long, &tokens[..5]], &|| false).unwrap();
    let chunked = chunked.unwrap();
    let whole = embed(&model, &[&long], 1024);
    compare("200 tokens in chunks of 64", &chunked[0], &whole[0], TOL_HF);
    compare("after a long input", &chunked[1], row(&states, 5), TOL_HF);
}

#[test]
fn a_cancelled_call_gives_nothing_and_bad_inputs_are_errors() {
    let _serial = serial();
    let model = load(1024);
    let (tokens, _) = reference();
    assert!(model.embed(&[&tokens], &|| true).unwrap().is_none());
    assert!(model.embed(&[], &|| false).unwrap().unwrap().is_empty());
    for bad in [&[][..], &[-1][..], &[512][..]] {
        assert!(model.embed(&[&tokens, bad], &|| false).is_err(), "{bad:?}");
    }
}

#[test]
fn models_that_would_be_pooled_wrongly_are_refused_at_load() {
    let _serial = serial();
    let refused = |name: &str, extra: &[(&str, Value)]| {
        let file = embedding_model(name, extra);
        match Model::load(&file.0, &LoadOptions::with_threads(1)) {
            Ok(_) => panic!("{name} loaded"),
            Err(e) => e.to_string(),
        }
    };
    for (pooling, what) in [(1, "mean"), (2, "CLS"), (4, "rank")] {
        let kv = [("qwen3.pooling_type", Value::U32(pooling))];
        let e = refused(what, &kv);
        assert!(e.contains(what) && e.contains("last-token"), "{e}");
    }
    let e = refused(
        "causal",
        &[
            ("qwen3.pooling_type", Value::U32(3)),
            ("qwen3.attention.causal", Value::Bool(false)),
        ],
    );
    assert!(e.contains("causal"), "{e}");
    // pooling NONE is an ordinary model, which has no embeddings
    let file = embedding_model("none", &[("qwen3.pooling_type", Value::U32(0))]);
    let model = Model::load(&file.0, &LoadOptions::with_threads(1)).unwrap();
    assert!(!model.embeds());
    assert!(model.embed(&[&[1]], &|| false).is_err());
}

/// The daemon asks [`aie_candle::loadable`] before it starts a worker: it
/// refuses the dense layers this engine lacks, as the loader does.
#[test]
fn an_embedding_model_with_dense_layers_is_refused_from_its_headers() {
    let _serial = serial();
    let plain = embedding_model("plain", &last_pooling());
    let open = |p| aie_gguf::open_shards(p, false).expect("the headers parse");
    assert_eq!(aie_candle::loadable(&open(&plain.0)), Ok(()));
    let g = aie_gguf::Gguf::open(&plain.0).unwrap();
    let bytes = std::fs::read(&plain.0).unwrap();
    let mut w = aie_gguf::write::Writer::new();
    for (key, value) in &g.metadata {
        w = w.kv(key.clone(), value.clone());
    }
    for t in &g.tensors {
        let from = g.file_offset(t) as usize;
        let data = bytes[from..from + t.size as usize].to_vec();
        w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
    }
    let dense = common::Remove(plain.0.with_extension("dense.gguf"));
    w.tensor("dense_2.weight", aie_gguf::GgmlType::F32, &[8, 8])
        .write_file(&dense.0)
        .unwrap();
    let why = aie_candle::loadable(&open(&dense.0)).unwrap_err();
    assert!(why.contains("dense"), "{why}");
    assert!(Model::load(&dense.0, &LoadOptions::with_threads(1)).is_err());
}
