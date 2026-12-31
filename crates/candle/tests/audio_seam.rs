//! The audio capability seam: whether a model takes recordings is its
//! `mmproj` file's projector's business, never its architecture's. A tiny
//! Qwen 3 — no audio of its own in llama.cpp's world — paired with a
//! `gemma4ua`-style mmproj of a matching width takes a recording end to end.
//!
//! The fixtures are built here with the `aie-gguf` writer (no Python in CI):
//! the Qwen 3 is `fixtures/goldens/tiny-qwen3.gguf` with the three audio
//! marks added to its vocabulary and the matrices padded to match; the mmproj
//! is written from scratch. The embedder is a short matrix product, so its
//! reference is a naive product over the file's raw bytes, indexed the other
//! way round; the engine's substitution path is checked against runs that
//! feed the same embeddings by hand.

mod common;

use aie_backend::{EmbedSpan, SpanKind, Token};
use aie_candle::audio::{AudioProjector, Embedder};
use aie_candle::{Devices, LoadOptions, Model};
use aie_gguf::{GgmlType, Gguf, Value, write::Writer};
use common::serial;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const FRAME: usize = 160;
const SAMPLES: usize = 1000;
const WIDTH: usize = 64; // tiny-qwen3's embedding width
/// The audio marks' ids in the fixture below: appended after the 512 the
/// golden vocabulary has.
const BEGIN: Token = 512;
const PLACEHOLDER: Token = 513;
const END: Token = 514;
const N_MARKS: u32 = 3;

/// Deterministic values in `[-scale, scale)`.
fn random(n: usize, scale: f32, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 40) as f32 / (1u64 << 24) as f32;
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("aie-audio-seam-{name}-{}.gguf", std::process::id()))
}

fn goldens(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/goldens")
        .join(name)
}

/// The goldens' tiny Qwen 3 with `<|audio>`, `<|audio|>` and `<audio|>` added
/// to its vocabulary (as control tokens, as the real files mark them) and its
/// embedding and output matrices padded to the new size.
fn qwen3_with_audio_marks() -> PathBuf {
    let source = goldens("tiny-qwen3.gguf");
    let g = Gguf::open(&source).unwrap();
    let bytes = std::fs::read(&source).unwrap();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        w = match k.as_str() {
            "tokenizer.ggml.tokens" => {
                let mut tokens: Vec<Value> = v.as_array().unwrap().to_vec();
                for mark in ["<|audio>", "<|audio|>", "<audio|>"] {
                    tokens.push(Value::String(mark.into()));
                }
                w.kv(k.clone(), Value::Array(8, tokens))
            }
            "tokenizer.ggml.token_type" => {
                let mut types: Vec<Value> = v.as_array().unwrap().to_vec();
                // 3 is control: a special token (the array's element type is
                // kept as the file has it)
                types.extend((0..N_MARKS).map(|_| Value::I32(3)));
                w.kv(k.clone(), Value::Array(5, types))
            }
            _ => w.kv(k.clone(), v.clone()),
        };
    }
    for t in &g.tensors {
        let from = g.file_offset(t) as usize;
        let mut data = bytes[from..from + t.size as usize].to_vec();
        // the matrices keyed by the vocabulary gain a row per new mark
        if matches!(t.name.as_str(), "token_embd.weight" | "output.weight") {
            assert_eq!(t.dims, vec![WIDTH as u64, 512]);
            data.extend(bytes_of(&random(WIDTH * N_MARKS as usize, 0.5, 7)));
            w = w.tensor_data(
                t.name.clone(),
                t.ty,
                &[t.dims[0], t.dims[1] + N_MARKS as u64],
                data,
            );
        } else {
            w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
        }
    }
    let path = temp("qwen3-audio");
    w.write_file(&path).unwrap();
    path
}

/// An `mmproj` file with one audio projector: `projector` as written under
/// `clip.audio.projector_type` (`None` leaves the key out), giving embeddings
/// `width` wide from frames of `frame` samples.
fn audio_mmproj(name: &str, projector: Option<&str>, width: usize, frame: usize) -> PathBuf {
    let mut w = Writer::new()
        .str("general.architecture", "clip")
        .str("general.type", "mmproj")
        .str("general.name", name)
        .kv("clip.has_audio_encoder", Value::Bool(true))
        .u32("clip.audio.projection_dim", width as u32)
        .u32("clip.audio.embedding_length", frame as u32);
    if let Some(p) = projector {
        w = w.str("clip.audio.projector_type", p);
    }
    // GGUF lists dimensions innermost first: [frame, width]
    let weight = random(width * frame, 0.05, 11);
    w = w.tensor_data(
        "mm.a.input_projection.weight",
        GgmlType::F32,
        &[frame as u64, width as u64],
        bytes_of(&weight),
    );
    let path = temp(name);
    w.write_file(&path).unwrap();
    path
}

fn load(path: &Path) -> Arc<Model> {
    let opts = LoadOptions {
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    Model::load(path, &opts).expect("candle loads the model")
}

/// The frames of `samples` projected by the file's matrix, computed here over
/// the raw bytes — an independent index order from the engine's tensor.
fn naive_embed(mmproj: &Path, frames: &[f32], width: usize, frame: usize) -> Vec<f32> {
    let g = Gguf::open(mmproj).unwrap();
    let t = g.tensor("mm.a.input_projection.weight").unwrap();
    assert_eq!(t.dims, vec![frame as u64, width as u64]);
    let bytes = std::fs::read(mmproj).unwrap();
    let from = g.file_offset(t) as usize;
    let weight: Vec<f64> = bytes[from..from + t.size as usize]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f64::from(f32::from_le_bytes(*b)))
        .collect();
    let tokens = frames.len() / frame;
    let mut out = vec![0.0; tokens * width];
    for (t, row) in (0..tokens).zip(out.chunks_mut(width)) {
        for (w, slot) in row.iter_mut().enumerate() {
            // the outer dimension (width) strides the whole frame
            let mut sum = 0.0;
            for i in 0..frame {
                sum += f64::from(frames[t * frame + i]) * weight[w * frame + i];
            }
            *slot = sum as f32;
        }
    }
    out
}

fn samples() -> Vec<f32> {
    random(SAMPLES, 0.4, 3)
}

/// What [`Embedder::load`] says of a file it refuses.
fn load_err(mmproj: &Path, model: &Model) -> String {
    match Embedder::load(mmproj, model) {
        Ok(_) => panic!("{}: it should be refused", mmproj.display()),
        Err(e) => e.to_string(),
    }
}

fn span(embeddings: Vec<f32>, tokens: usize, start: usize) -> EmbedSpan {
    EmbedSpan {
        start,
        kind: SpanKind::Audio { tokens },
        id: [9; 32],
        embeddings: embeddings.into(),
    }
}

/// A prompt with one recording's place in its middle: the marks around a run
/// of placeholders, and where the first placeholder is.
fn prompt(tokens: usize) -> (Vec<Token>, usize) {
    let text: Vec<Token> = (20..40).collect();
    let mut ids = Vec::with_capacity(text.len() + tokens + 2);
    ids.extend_from_slice(&text[..6]);
    ids.push(BEGIN);
    let start = ids.len();
    ids.resize(ids.len() + tokens, PLACEHOLDER);
    ids.push(END);
    ids.extend_from_slice(&text[6..]);
    (ids, start)
}

#[test]
fn the_embedder_matches_a_naive_matrix_product() {
    let _serial = serial();
    let model = load(&qwen3_with_audio_marks());
    assert_eq!(model.audio_width(), Some(WIDTH));
    let mmproj = audio_mmproj("gemma4ua", Some("gemma4ua"), WIDTH, FRAME);
    let embedder = Embedder::load(&mmproj, &model).unwrap();
    assert_eq!(embedder.tokens(SAMPLES), 7);
    let header = Gguf::open_header(&mmproj).unwrap();
    assert!(aie_candle::audio::in_file(&header));
    assert_eq!(
        AudioProjector::from_mmproj(&header),
        Some(AudioProjector::Gemma4Ua)
    );
    assert_eq!(AudioProjector::Gemma4Ua.name(), "gemma4ua");
    assert_eq!(
        aie_candle::audio::weight_bytes(&header),
        Some(embedder.host_bytes())
    );

    let s = samples();
    let frames = embedder.frames(&s);
    assert_eq!(frames.len(), 7 * FRAME);
    // the last frame is padded with zeros
    assert!(frames[SAMPLES..].iter().all(|&x| x == 0.0));
    let got = embedder.embed(&s).unwrap();
    let want = naive_embed(&mmproj, &frames, WIDTH, FRAME);
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 1e-3, "embedding {i}: {g} vs {w}");
    }
    std::fs::remove_file(&mmproj).ok();
}

#[test]
fn a_qwen3_takes_a_recording_end_to_end() {
    let _serial = serial();
    let model = load(&qwen3_with_audio_marks());
    let mmproj = audio_mmproj("gemma4ua-e2e", Some("gemma4ua"), WIDTH, FRAME);
    let embedder = Embedder::load(&mmproj, &model).unwrap();
    let s = samples();
    let tokens = embedder.tokens(s.len());
    let (ids, start) = prompt(tokens);

    let run = |embeddings: Option<Vec<f32>>| {
        let mut pool = model.new_batch_pool(256).unwrap();
        let mut seq = aie_candle::BatchSeq::new();
        if let Some(e) = embeddings {
            seq.set_images(vec![span(e, tokens, start)]);
        }
        let mut work = [(&mut seq, ids.as_slice(), true)];
        model
            .forward_batch_logits(&mut pool, &mut work)
            .unwrap()
            .remove(0)
            .unwrap()
    };

    let embeddings = embedder.embed(&s).unwrap();
    assert_eq!(embeddings.len(), tokens * WIDTH);
    let with_audio = run(Some(embeddings.clone()));
    assert!(with_audio.iter().all(|x| x.is_finite()));
    // the same embeddings, computed independently, give the same logits
    let manual = naive_embed(&mmproj, &embedder.frames(&s), WIDTH, FRAME);
    let by_hand = run(Some(manual));
    for (a, b) in with_audio.iter().zip(&by_hand) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    // and deterministically
    let again = run(Some(embeddings));
    assert_eq!(with_audio, again);
    // without the recording the placeholders keep their own rows: different
    // logits, so the substitution really happened
    let text_only = run(None);
    let gap = with_audio
        .iter()
        .zip(&text_only)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gap > 1e-3, "the recording changed nothing (gap {gap})");
    std::fs::remove_file(&mmproj).ok();
}

#[test]
fn unknown_projectors_are_refused_by_name() {
    let _serial = serial();
    let model = load(&qwen3_with_audio_marks());
    for kind in ["gemma3na", "qwen3vl_merger", "gemma4uv"] {
        let mmproj = audio_mmproj("unknown", Some(kind), WIDTH, FRAME);
        let header = Gguf::open_header(&mmproj).unwrap();
        assert!(AudioProjector::from_mmproj(&header).is_none(), "{kind}");
        assert!(!aie_candle::audio::in_file(&header), "{kind}");
        let e = load_err(&mmproj, &model);
        assert!(e.contains(kind), "{e}");
        assert!(e.contains("isn't one this engine runs"), "{e}");
        std::fs::remove_file(&mmproj).ok();
    }
    // no projector key at all, and a file that is not an mmproj
    let mmproj = audio_mmproj("none", None, WIDTH, FRAME);
    let e = load_err(&mmproj, &model);
    assert!(e.contains("no audio projector"), "{e}");
    std::fs::remove_file(&mmproj).ok();
    let e = load_err(&goldens("tiny-qwen3.gguf"), &model);
    assert!(e.contains("not an mmproj file"), "{e}");
}

#[test]
fn a_width_the_model_does_not_take_is_refused() {
    let _serial = serial();
    let model = load(&qwen3_with_audio_marks());
    let mmproj = audio_mmproj("narrow", Some("gemma4ua"), 32, FRAME);
    let e = load_err(&mmproj, &model);
    assert!(e.contains("32 wide"), "{e}");
    assert!(e.contains("doesn't take"), "{e}");
    std::fs::remove_file(&mmproj).ok();
}

/// The gates that are not the projector's, on the engine side: the vocabulary
/// holds the marks as special tokens, and any owned engine substitutes spans
/// at the model's width. (The worker's halves — missing marks, a non-batched
/// engine — are tested with the loader in `aie-worker`.)
#[test]
fn the_marks_are_special_and_every_engine_takes_audio() {
    let _serial = serial();
    let model = load(&qwen3_with_audio_marks());
    assert!(model.tokenizer().is_special(BEGIN));
    assert!(model.tokenizer().is_special(PLACEHOLDER));
    assert!(model.tokenizer().is_special(END));
    // the goldens' tiny Qwen 3 knows none of them, but still takes audio at
    // its width: the seam does not gate on the vocabulary
    let plain = load(&goldens("tiny-qwen3.gguf"));
    assert!(!plain.tokenizer().is_special(BEGIN));
    assert_eq!(plain.audio_width(), Some(WIDTH));
    // neither does it take pictures: that gate is its own
    assert_eq!(plain.image_width(), None);
    // Gemma 4 keeps taking audio too, through the same seam
    let gemma = load(&goldens("tiny-gemma4.gguf"));
    assert_eq!(gemma.audio_width(), Some(gemma.config().n_embd));
    // Qwen 4's M-RoPE is refused until its audio positions are verified
    let qwen4 = load(&goldens("tiny-qwen4.gguf"));
    assert_eq!(qwen4.audio_width(), None);
    assert_eq!(qwen4.image_width(), Some(qwen4.config().n_embd));
}
