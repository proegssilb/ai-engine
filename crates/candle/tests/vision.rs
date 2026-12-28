//! The vision tower against Hugging Face transformers on a tiny random one
//! (`tools/goldens/make_tiny_vision.py`), and what it refuses to load.

mod common;
// Not in common/mod.rs: aie-worker's tests include that file and have no candle_core.
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::{EmbedSpan, Engine, Error, Request, Sampling, SpanKind};
use aie_candle::vision::{Trace, Vision, token_limit};
use aie_candle::{BatchOptions, LoadOptions, Model};
use aie_gguf::write::Writer;
use aie_gguf::{GgmlType, Gguf, Value};
use aie_image::{Params, Prepared};
use candle_core::DType;
use common::serial;
use goldens::{Goldens, Tol, compare};
use half::{bf16, f16};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Everything is computed in f32, as the reference is (measured worst: see the
/// test output).
const TOL_F32: Tol = Tol::new(1e-5, 1e-4);
/// The weights rounded to a 16-bit format before they are widened.
const TOL_F16: Tol = Tol::new(5e-3, 5e-2);
const TOL_BF16: Tol = Tol::new(5e-2, 5e-1);

fn mmproj() -> PathBuf {
    goldens::dir().join("tiny-qwen4-mmproj.gguf")
}

fn text_model() -> Arc<Model> {
    let path = goldens::dir().join("tiny-qwen4.gguf");
    Model::load(&path, &LoadOptions::with_threads(2)).expect("candle loads tiny-qwen4")
}

fn golden_picture(g: &Goldens, n: usize) -> Prepared {
    let shape = g.shape(&format!("{n}.rgb"));
    Prepared {
        width: shape[1],
        height: shape[0],
        rgb: g
            .tensor(&format!("{n}.rgb"))
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap(),
        id: [0; 32],
    }
}

/// Every picture of the golden file through the tower in `path`.
fn matches_transformers(path: &Path, label: &str, tol: Tol) {
    let g = Goldens::load(&goldens::dir().join("tiny-qwen4-vision.goldens.safetensors"));
    let model = text_model();
    let vision = Vision::load(path, &model).unwrap();
    let params = vision.params().clone();
    assert_eq!((params.patch, params.merge), (4, 2));
    assert_eq!((params.min_pixels, params.max_pixels), (64 * 64, 4096 * 64));
    for n in 0..3 {
        let picture = golden_picture(&g, n);
        let Trace {
            pixels,
            blocks,
            out,
        } = vision.trace(&picture).unwrap();

        // transformers repeats a still picture for the convolution's two
        // frames, `[patches, channels, frames, 4, 4]`; we keep one of them
        let theirs = g
            .tensor(&format!("{n}.pixel_values"))
            .to_dtype(DType::F32)
            .unwrap();
        let patches = theirs.dims()[0];
        let theirs = theirs.reshape((patches, 3, 2, 16)).unwrap();
        for frame in 0..2 {
            let one = theirs.narrow(2, frame, 1).unwrap().flatten_all().unwrap();
            let one: Vec<f32> = one.to_vec1().unwrap();
            compare(&format!("{label} {n}.pixel_values"), &pixels, &one, TOL_F32);
        }

        assert_eq!(blocks.len(), 2);
        for (i, ours) in blocks.iter().enumerate() {
            let name = format!("{n}.block.{i}");
            compare(&format!("{label} {name}"), ours, &g.f32(&name), tol);
        }
        let golden = g.f32(&format!("{n}.out"));
        compare(&format!("{label} {n}.out"), &out, &golden, tol);
        let (rows, cols) = picture.grid(&params);
        assert_eq!(out.len(), rows * cols * 32);
        assert_eq!(vision.encode(&picture).unwrap(), out);
    }
}

#[test]
fn the_tiny_tower_matches_transformers() {
    let _serial = serial();
    matches_transformers(&mmproj(), "f32", TOL_F32);
}

#[test]
fn a_lower_cap_shrinks_the_largest_picture_and_the_scratch() {
    let _serial = serial();
    let mut vision = Vision::load(&mmproj(), &text_model()).unwrap();
    let (max, scratch) = (vision.params().max_pixels, vision.scratch_bytes());
    vision.lower_max_tokens(usize::MAX);
    assert_eq!(vision.params().max_pixels, max);
    vision.lower_max_tokens(100);
    assert_eq!(vision.params().max_pixels, 100 * 64);
    assert!(vision.scratch_bytes() < scratch);
    vision.lower_max_tokens(1);
    assert_eq!(vision.params().max_pixels, vision.params().min_pixels);
}

/// All of it together: a picture file is prepared, encoded, and answered
/// about by the batching engine, and another picture changes the logits.
#[test]
fn a_picture_file_reaches_the_answer() {
    let _serial = serial();
    let model = text_model();
    let vision = Vision::load(&mmproj(), &model).unwrap();
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../image/tests/data");
    let logits = |file: &str| {
        let bytes = std::fs::read(data.join(file)).unwrap();
        let picture = aie_image::prepare(&bytes, vision.params()).unwrap();
        let (rows, cols) = picture.grid(vision.params());
        // 509 is the tiny model's image placeholder
        let mut prompt = vec![5, 6, 7];
        prompt.extend(vec![509; rows * cols]);
        prompt.extend([8, 9]);
        let engine = model
            .batcher(BatchOptions {
                max_batch: 1,
                kv_tokens: 16384,
                n_ctx: 8192,
                ..BatchOptions::default()
            })
            .unwrap();
        engine.record_logits();
        let (tx, rx) = std::sync::mpsc::channel();
        engine
            .submit(Request {
                prompt,
                spans: vec![EmbedSpan {
                    start: 3,
                    kind: SpanKind::Image { rows, cols },
                    id: picture.id,
                    embeddings: vision.encode(&picture).unwrap().into(),
                }],
                max_tokens: 3,
                sampling: Sampling::greedy(),
                constraint: None,
                cache_key: None,
                retain: false,
                cancel: Default::default(),
                on_token: Box::new(|_| true),
                done: Box::new(move |r| tx.send(r).unwrap()),
            })
            .unwrap();
        rx.recv().unwrap().unwrap();
        engine.take_logits().remove(0).1
    };
    let one = logits("source-noise.png");
    assert!(one.iter().all(|l| l.is_finite()));
    assert_eq!(one, logits("source-noise.png"));
    assert_ne!(one, logits("source-down.png"));
}

/// A change to make to the tiny tower's file.
enum Change<'a> {
    Metadata(&'a str, Value),
    Drop(&'a str),
    /// The tensor's dimensions, innermost first.
    Shape(&'a str, &'a [u64]),
    /// Every tensor in this type.
    Type(GgmlType),
}

/// A copy of the tiny tower's file with `change` made.
fn changed(name: &str, change: Change) -> PathBuf {
    let source = mmproj();
    let gguf = Gguf::open(&source).unwrap();
    let bytes = std::fs::read(&source).unwrap();
    let mut out = Writer::new();
    for (key, value) in &gguf.metadata {
        let value = match &change {
            Change::Metadata(k, v) if k == key => v.clone(),
            _ => value.clone(),
        };
        out = out.kv(key, value);
    }
    for t in &gguf.tensors {
        let start = gguf.file_offset(t) as usize;
        let data = bytes[start..start + t.size as usize].to_vec();
        match &change {
            Change::Drop(n) if *n == t.name => {}
            Change::Shape(n, dims) if *n == t.name => {
                out = out.tensor(&t.name, t.ty, dims);
            }
            Change::Type(ty) => {
                assert_eq!(t.ty, GgmlType::F32);
                let values = data.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b));
                out = match *ty {
                    GgmlType::F16 => {
                        let d = values.flat_map(|v| f16::from_f32(v).to_le_bytes());
                        out.tensor_data(&t.name, *ty, &t.dims, d.collect())
                    }
                    GgmlType::BF16 => {
                        let d = values.flat_map(|v| bf16::from_f32(v).to_le_bytes());
                        out.tensor_data(&t.name, *ty, &t.dims, d.collect())
                    }
                    // the loader must refuse it before reading it
                    _ => out.tensor(&t.name, *ty, &t.dims),
                };
            }
            _ => out = out.tensor_data(&t.name, t.ty, &t.dims, data),
        }
    }
    let dir = std::env::temp_dir().join(format!("aie-vision-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.gguf"));
    out.write_file(&path).unwrap();
    path
}

#[test]
fn half_precision_weights_work() {
    let _serial = serial();
    for (ty, name, tol) in [
        (GgmlType::F16, "f16", TOL_F16),
        (GgmlType::BF16, "bf16", TOL_BF16),
    ] {
        let path = changed(name, Change::Type(ty));
        matches_transformers(&path, name, tol);
        let model = text_model();
        let half = Vision::load(&path, &model).unwrap().host_bytes();
        assert_eq!(
            half * 2,
            Vision::load(&mmproj(), &model).unwrap().host_bytes()
        );
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn a_bad_file_is_refused_with_a_reason() {
    let _serial = serial();
    let model = text_model();
    let refused = |path: &Path, reason: &str| {
        let Err(Error(e)) = Vision::load(path, &model) else {
            panic!("loaded despite: {reason}");
        };
        assert!(e.contains(reason), "{e:?} doesn't say {reason:?}");
    };
    refused(
        &goldens::dir().join("tiny-qwen4.gguf"),
        "not a vision (mmproj) file",
    );
    refused(&goldens::dir().join("no-such-file.gguf"), "no-such-file");
    let case = |name: &str, change: Change, reason: &str| {
        let path = changed(name, change);
        refused(&path, reason);
        std::fs::remove_file(path).unwrap();
    };
    case(
        "projector",
        Change::Metadata(
            "clip.projector_type",
            Value::String("qwen2vl_merger".into()),
        ),
        "projector type qwen2vl_merger is not supported",
    );
    let deep = vec![Value::Bool(false), Value::Bool(true)];
    case(
        "deepstack",
        Change::Metadata("clip.vision.is_deepstack_layers", Value::Array(7, deep)),
        "deepstack",
    );
    case(
        "width",
        Change::Metadata("clip.vision.projection_dim", Value::U32(64)),
        "embeddings 64 wide, but the model's are 32 wide",
    );
    case(
        "missing",
        Change::Drop("v.blk.1.ln2.bias"),
        "tensor v.blk.1.ln2.bias is missing",
    );
    case(
        "shape",
        Change::Shape("mm.0.weight", &[128, 64]),
        "tensor mm.0.weight has shape [64, 128], expected [128, 128]",
    );
    case(
        "type",
        Change::Type(GgmlType(28)),
        "only f32, f16 and bf16 are supported",
    );
}

#[test]
fn a_picture_it_cannot_take_is_refused() {
    let _serial = serial();
    let model = text_model();
    let mut vision = Vision::load(&mmproj(), &model).unwrap();
    let picture = |width: usize, height: usize| Prepared {
        width,
        height,
        rgb: vec![0; width * height * 3],
        id: [0; 32],
    };
    assert!(vision.encode(&picture(12, 8)).is_err());
    assert!(vision.encode(&picture(8 * 65, 8 * 64)).is_err());
    let mut short = picture(16, 16);
    short.rgb.pop();
    assert!(vision.encode(&short).is_err());

    // a lower maximum lowers what it may need
    let before = vision.scratch_bytes();
    vision.lower_max_tokens(256);
    assert_eq!(vision.params().max_pixels, 256 * 64);
    assert!(vision.scratch_bytes() < before);
    vision.encode(&picture(128, 128)).unwrap();
}

/// A tower of the real one's size (Qwen4-35B-A3B's mmproj, weights in F16),
/// giving embeddings as wide as tiny-qwen4's. The weights are small noise.
fn full_size_tower() -> PathBuf {
    const HIDDEN: u64 = 1152;
    let mut seed = 1u64;
    let mut noise = |dims: &[u64]| -> Vec<u8> {
        let n: u64 = dims.iter().product();
        (0..n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let v = (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                f16::from_f32(v * 0.05).to_le_bytes()
            })
            .collect()
    };
    let source = Gguf::open(mmproj()).unwrap();
    let mut out = Writer::new();
    for (key, value) in &source.metadata {
        let number = match key.as_str() {
            "clip.vision.patch_size" => Some(16),
            "clip.vision.embedding_length" => Some(HIDDEN as u32),
            "clip.vision.feed_forward_length" => Some(4304),
            "clip.vision.block_count" => Some(27),
            "clip.vision.attention.head_count" => Some(16),
            _ => None,
        };
        let value = match number {
            Some(n) => Value::U32(n),
            None if key == "clip.vision.is_deepstack_layers" => continue,
            None => value.clone(),
        };
        out = out.kv(key, value);
    }
    let mut add = |out: Writer, name: String, dims: &[u64]| {
        out.tensor_data(name, GgmlType::F16, dims, noise(dims))
    };
    let conv = [16, 16, 3, HIDDEN];
    out = add(out, "v.patch_embd.weight".into(), &conv);
    out = add(out, "v.patch_embd.weight.1".into(), &conv);
    out = add(out, "v.patch_embd.bias".into(), &[HIDDEN]);
    out = add(out, "v.position_embd.weight".into(), &[HIDDEN, 2304]);
    let mut linear = |mut out: Writer, name: String, inputs: u64, outputs: u64| {
        out = add(out, format!("{name}.weight"), &[inputs, outputs]);
        add(out, format!("{name}.bias"), &[outputs])
    };
    for i in 0..27 {
        let name = |part: &str| format!("v.blk.{i}.{part}");
        out = linear(out, name("attn_qkv"), HIDDEN, 3 * HIDDEN);
        out = linear(out, name("attn_out"), HIDDEN, HIDDEN);
        out = linear(out, name("ffn_up"), HIDDEN, 4304);
        out = linear(out, name("ffn_down"), 4304, HIDDEN);
    }
    out = linear(out, "mm.0".into(), 4 * HIDDEN, 4 * HIDDEN);
    out = linear(out, "mm.2".into(), 4 * HIDDEN, 32);
    for i in 0..27 {
        for part in ["ln1", "ln2"] {
            for half in ["weight", "bias"] {
                out = add(out, format!("v.blk.{i}.{part}.{half}"), &[HIDDEN]);
            }
        }
    }
    for half in ["weight", "bias"] {
        out = add(out, format!("v.post_ln.{half}"), &[HIDDEN]);
    }
    let path = std::env::temp_dir().join(format!("aie-full-mmproj-{}.gguf", std::process::id()));
    out.write_file(&path).unwrap();
    path
}

/// Times one picture, for a run by hand:
///
/// ```text
/// AIE_MMPROJ=mmproj-F16.gguf AIE_MODEL=model.gguf AIE_IMAGE=photo.jpg \
///   AIE_DEVICE=cuda cargo test --release --features cuda -p aie-candle \
///   --test vision timing -- --ignored --nocapture
/// ```
///
/// All are optional, but a real `AIE_MMPROJ` needs its own `AIE_MODEL` (their
/// widths must match). Without `AIE_MMPROJ` a full-size tower of random weights
/// is written to the temporary directory (with tiny-qwen4 as the text model),
/// and without `AIE_IMAGE` the picture is 1024x1024 noise.
#[test]
#[ignore = "slow; run by hand"]
fn timing() {
    let var = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let mut opts = LoadOptions::default();
    if std::env::var("AIE_DEVICE").is_ok_and(|d| d.starts_with("cuda")) {
        opts.device = candle_core::Device::new_cuda(0).unwrap();
    }
    let model_path = var("AIE_MODEL").unwrap_or_else(|| goldens::dir().join("tiny-qwen4.gguf"));
    let model = Model::load(&model_path, &opts).unwrap();
    let synthetic = var("AIE_MMPROJ").is_none();
    let path = var("AIE_MMPROJ").unwrap_or_else(full_size_tower);
    let start = std::time::Instant::now();
    let vision = Vision::load(&path, &model).unwrap();
    println!("loaded in {:.2?}", start.elapsed());
    if synthetic {
        std::fs::remove_file(&path).unwrap();
    }
    println!(
        "weights {} MiB in host memory, at most {} MiB of scratch",
        vision.host_bytes() >> 20,
        vision.scratch_bytes() >> 20
    );
    let start = std::time::Instant::now();
    let picture = match var("AIE_IMAGE") {
        Some(p) => aie_image::prepare(&std::fs::read(p).unwrap(), vision.params()).unwrap(),
        None => Prepared {
            width: 1024,
            height: 1024,
            rgb: (0..1024 * 1024 * 3)
                .map(|i| (i * 7919 % 251) as u8)
                .collect(),
            id: [0; 32],
        },
    };
    let (rows, cols) = picture.grid(vision.params());
    println!(
        "prepared {}x{} ({} tokens) in {:.2?}",
        picture.width,
        picture.height,
        rows * cols,
        start.elapsed()
    );
    for run in 1..=2 {
        let start = std::time::Instant::now();
        let out = vision.encode(&picture).unwrap();
        let took = start.elapsed();
        let n = out.len() as f32;
        let mean = out.iter().sum::<f32>() / n;
        let rms = (out.iter().map(|v| v * v).sum::<f32>() / n).sqrt();
        let (min, max) = out
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(out.iter().all(|v| v.is_finite()));
        println!("run {run}: {took:.2?}; mean {mean:.4}, rms {rms:.4}, {min:.3} to {max:.3}");
    }
}

/// No picture is resized to more tokens than the tower takes, whatever its
/// shape and the cap: pure arithmetic, over the sizes `smart_resize` accepts.
#[test]
fn no_picture_passes_the_token_limit() {
    let mut worst_at_64 = 0;
    // (patch, merge): a small block, to try every width, and Qwen4's
    for (patch, merge, heights, step) in [(2, 2, 40, 1), (16, 2, 200, 13)] {
        let side: usize = patch * merge;
        for cap in [64, 65, 100, 128, 200, 500, 1024, 4096] {
            let params = Params {
                patch,
                merge,
                min_pixels: 64 * side * side,
                max_pixels: cap * side * side,
                mean: [0.5; 3],
                std: [0.5; 3],
            };
            let limit = token_limit(&params);
            for h in 1..=heights {
                for w in (h..=200 * h).step_by(step) {
                    let (min, max) = (params.min_pixels, params.max_pixels);
                    let (a, b) = aie_image::smart_resize(h, w, side, min, max).unwrap();
                    let tokens = a / side * (b / side);
                    assert!(tokens <= limit, "{w}x{h}, cap {cap}: {tokens} > {limit}");
                    if cap == 64 {
                        worst_at_64 = worst_at_64.max(tokens);
                    }
                }
            }
        }
    }
    // the maximum alone is not a bound, and this one is close
    assert!(worst_at_64 >= 124, "{worst_at_64}");
    // the default cap is still the limit itself
    let params = Params {
        patch: 16,
        merge: 2,
        min_pixels: 64 * 1024,
        max_pixels: 4096 * 1024,
        mean: [0.5; 3],
        std: [0.5; 3],
    };
    assert_eq!(token_limit(&params), 4096);
}
