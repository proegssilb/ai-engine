//! How far our engine is from llama.cpp on the CPU, and how much of that its
//! rounding explains (`aie_candle::ggml`), on a random Gemma 4 made here:
//! deeper and wider than the golden one, with a few very large activations,
//! and with F32, Q8_0 and Q4_K weights. `--nocapture` prints the table.
//!
//! What is left should be of the size of the "1 ulp" rows: ours against ours
//! with every block's input moved by one ulp, which grows with depth here.
//!
//! The `f32_chunks` tests store the matrices of a model in F32, a few layers
//! to a file, so that nothing is rounded to 8 bits; on a real model:
//!
//! ```text
//! AIE_GEMMA4_REAL=gemma-4-12b-it-Q4_K_M.gguf AIE_GEMMA4_TMP=/some/dir \
//!     cargo test --release -p aie-candle --test gemma4_rounding real -- --ignored --nocapture
//! ```
//!
//! What is left must be of the size of our own difference after moving the
//! input by one ulp (`SENSITIVITY`), in the "+ f32 kv" column: f16 keys and
//! values round a last-bit difference up to a whole f16 step here and there,
//! so they are f32 there on both sides. ggml also computes the RoPE angles in
//! f32, we in f64, which shows at long positions (no switch for that one).
//!
//! Gemma 4 12B, all 48 layers, 2026-12-28: at most 2.4 times the one-ulp
//! difference, and below it in 154 of 169 rows. With its quantised weights
//! `real_models.rs` can still fail on it: one switch of the three moves the
//! widest miss of the Q8_0 file from 2.8 logits to 0.
//!
//! For Q8_0 weights on AVX-512 VNNI or AVX-VNNI, candle's repacked kernel
//! quantises the activations in blocks of 256 values where llama.cpp takes 32.
//! `MISTRALRS_FORCE_AVX2=1` (candle's own switch) takes it off that kernel.

mod common;
#[path = "common/llama_logits.rs"]
mod llama_logits;

use aie_backend::Token;
use aie_candle::{Devices, LoadOptions, Model, ggml};
use aie_gguf::write::Writer;
use aie_gguf::{GgmlType, Gguf, Value};
use candle_core::quantized::{GgmlDType, QTensor, ggml_file::qtensor_from_ggml};
use candle_core::{Device, Tensor};
use common::{Remove, serial};
use llama_logits::{Llama, Settings, relative};
use std::io::{BufWriter, Read as _, Seek as _, SeekFrom, Write as _};
use std::ops::Range;
use std::path::{Path, PathBuf};

const Q8_0: GgmlType = GgmlType(8);
const EMBD: u64 = 512;
const FF: u64 = 1024;
const LAYERS: u64 = 16;
const HEADS: u64 = 4;
/// Head sizes of the full and the sliding layers.
const HEAD: (u64, u64) = (128, 64);
/// A multiple of 16, as candle's repacked kernels want of the output rows.
const VOCAB: usize = 480;

struct Random(u64);

impl Random {
    /// Uniform in `[-limit, limit]`.
    fn values(&mut self, n: u64, limit: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                ((self.0 >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * limit
            })
            .collect()
    }
}

/// The golden model's metadata and tokenizer with the shapes above; matrices
/// stored as `kind`.
fn write(kind: GgmlType) -> PathBuf {
    let tiny = Gguf::open_header(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/tiny-gemma4.gguf"),
    )
    .expect("the golden model");
    // `a` on the even layers, `b` on the odd ones
    let pattern = |id: u32, a: Value, b: Value| {
        let of = |l| if l % 2 == 0 { a.clone() } else { b.clone() };
        Value::Array(id, (0..LAYERS).map(of).collect())
    };
    let mut w = Writer::new();
    for (key, value) in &tiny.metadata {
        let u = |n: u64| Value::U32(n as u32);
        let mut value = value.clone();
        match key.strip_prefix("gemma4.").unwrap_or(key) {
            "block_count" => value = u(LAYERS),
            "embedding_length" => value = u(EMBD),
            "feed_forward_length" => value = u(FF),
            "attention.head_count_kv" => value = pattern(5, Value::I32(2), Value::I32(1)),
            "attention.sliding_window_pattern" => {
                value = pattern(7, Value::Bool(true), Value::Bool(false))
            }
            "attention.key_length" | "attention.value_length" | "rope.dimension_count" => {
                value = u(HEAD.0)
            }
            "attention.key_length_swa"
            | "attention.value_length_swa"
            | "rope.dimension_count_swa" => value = u(HEAD.1),
            "tokenizer.ggml.tokens" | "tokenizer.ggml.scores" | "tokenizer.ggml.token_type" => {
                let Value::Array(_, all) = &mut value else {
                    panic!("{key} isn't an array")
                };
                while all.len() < VOCAB {
                    let like = match &all[all.len() - 1] {
                        Value::String(_) => Value::String(format!("<pad_{}>", all.len())),
                        other => other.clone(),
                    };
                    all.push(like);
                }
            }
            _ => {}
        }
        w = w.kv(key.clone(), value);
    }

    let mut rnd = Random(0x9E37_79B9_7F4A_7C15);
    let mut add = |name: String, dims: Vec<u64>, values: Vec<f32>| {
        let mut bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut stored = GgmlType::F32;
        if dims.len() == 2 && kind != GgmlType::F32 {
            let shape = (dims[1] as usize, dims[0] as usize);
            let t = Tensor::from_vec(values, shape, &Device::Cpu).unwrap();
            let dtype = if kind == Q8_0 {
                GgmlDType::Q8_0
            } else {
                GgmlDType::Q4K
            };
            bytes = QTensor::quantize(&t, dtype)
                .unwrap()
                .data()
                .unwrap()
                .into_owned();
            stored = kind;
        }
        let next = std::mem::take(&mut w);
        w = next.tensor_data(name, stored, &dims, bytes);
    };

    add(
        "rope_freqs.weight".into(),
        vec![HEAD.0 / 2],
        (0..HEAD.0 / 2).map(|i| 1.0 + i as f32 * 0.02).collect(),
    );
    // a few dimensions far larger than the rest, as trained Gemma models have
    let mut embd = rnd.values(EMBD * VOCAB as u64, 0.2);
    for row in embd.chunks_mut(EMBD as usize) {
        for v in row.iter_mut().skip(7).step_by(256) {
            *v *= 40.0;
        }
    }
    add("token_embd.weight".into(), vec![EMBD, VOCAB as u64], embd);
    add(
        "output_norm.weight".into(),
        vec![EMBD],
        vec![1.0; EMBD as usize],
    );
    for l in 0..LAYERS {
        let p = |s: &str| format!("blk.{l}.{s}.weight");
        let full = l % 2 == 1;
        let head = if full { HEAD.0 } else { HEAD.1 };
        let kv = if full { 1 } else { 2 } * head;
        for norm in [
            "attn_norm",
            "post_attention_norm",
            "ffn_norm",
            "post_ffw_norm",
        ] {
            add(p(norm), vec![EMBD], vec![1.0; EMBD as usize]);
        }
        add(p("layer_output_scale"), vec![1], vec![1.0]);
        add(p("attn_q_norm"), vec![head], vec![1.0; head as usize]);
        add(p("attn_k_norm"), vec![head], vec![1.0; head as usize]);
        let mut matrix = |name: &str, n_in: u64, n_out: u64, gain: f32| {
            let limit = gain * (3.0 / n_in as f32).sqrt();
            add(p(name), vec![n_in, n_out], rnd.values(n_in * n_out, limit));
        };
        matrix("attn_q", EMBD, HEADS * head, 1.0);
        matrix("attn_k", EMBD, kv, 1.0);
        if !full {
            matrix("attn_v", EMBD, kv, 1.0);
        }
        matrix("attn_output", HEADS * head, EMBD, 0.5);
        // wide enough to reach GELU's cut-offs
        matrix("ffn_gate", EMBD, FF, 4.0);
        matrix("ffn_up", EMBD, FF, 1.0);
        matrix("ffn_down", FF, EMBD, 0.5);
    }

    let path = std::env::temp_dir().join(format!(
        "aie-candle-gemma4-rounding-{}-{}.gguf",
        std::process::id(),
        kind.0
    ));
    w.write_file(&path).expect("the model writes");
    path
}

/// Every sum `ggml` names done as llama.cpp does it, with its f16 cache.
const ALL: u8 = ggml::GELU | ggml::RMS | ggml::F32_QUERIES;

/// The RMS differences of one setting of `ggml` against llama.cpp.
struct Gap {
    layers: Vec<f32>,
    logits: f32,
    widest: f32,
    same_top: bool,
}

/// Logits of each step and the layer outputs of one run.
type Run = (Vec<Vec<f32>>, Vec<Vec<f32>>);

fn gap((ours, layers): &Run, (theirs, their_layers): &Run) -> Gap {
    assert_eq!(layers.len(), their_layers.len());
    let pairs = || ours.iter().zip(theirs);
    Gap {
        layers: layers
            .iter()
            .zip(their_layers)
            .map(|(a, b)| relative(a, b).1)
            .collect(),
        logits: pairs().map(|(a, b)| relative(a, b).1).fold(0.0, f32::max),
        widest: pairs()
            .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f32::max),
        same_top: pairs().all(|(a, b)| common::argmax(a) == common::argmax(b)),
    }
}

#[test]
fn ggml_rounding_explains_the_gap() {
    let _serial = serial();
    let prompt: Vec<Token> = std::iter::once(2).chain((4..44).map(|i| i * 5)).collect();
    let forced: [Token; 2] = [100, 101];
    // the last one caches in f32 on both sides: f16 keys and values round a
    // difference in the last bit up to a whole f16 step here and there
    let settings = [
        ("none", 0),
        ("gelu", ggml::GELU),
        ("rms", ggml::RMS),
        ("f32 queries", ggml::F32_QUERIES),
        ("all", ALL),
        ("all, f32 kv", ALL | ggml::F32_CACHE),
    ];
    for (name, kind) in [
        ("F32", GgmlType::F32),
        ("Q8_0", Q8_0),
        ("Q4_K", GgmlType::Q4_K),
    ] {
        let path = write(kind);
        let _remove = Remove(path.clone());
        let llama = Llama::load(&path, false);
        let fed = [forced[0], forced[1], 0];
        // by whether the cache is f32
        let theirs = [false, true].map(|f32_cache| {
            let settings = Settings {
                f32_cache,
                // (flash attention casts an f32 cache to f16 again)
                flash_attn: !f32_cache,
                ..Default::default()
            };
            let logits = llama.run(settings, &prompt, Some(&fed), 0).1;
            (logits, llama.layers(settings, &prompt))
        });
        drop(llama);

        let model = Model::load(
            &path,
            &LoadOptions {
                devices: Devices::all_cpu(),
                ..LoadOptions::with_threads(4)
            },
        )
        .expect("candle loads the model");
        // our logits of each step and our layer outputs, with `flags` and
        // with every block's input moved by one ulp if `nudge` isn't 0
        let ours = |flags: u8, nudge: u64| -> Run {
            aie_candle::set_ggml_rounding(flags);
            model.set_input_nudge(nudge);
            let mut session = model.new_session(256);
            aie_candle::capture_layers(true);
            let mut logits = vec![model.forward_logits(&mut session, &prompt).unwrap()];
            let layers = aie_candle::captured_layers();
            aie_candle::capture_layers(false);
            for t in forced {
                logits.push(model.forward_logits(&mut session, &[t]).unwrap());
            }
            aie_candle::set_ggml_rounding(0);
            model.set_input_nudge(0);
            (logits, layers)
        };
        let mut rows: Vec<(&str, Gap)> = settings
            .iter()
            .map(|&(setting, flags)| {
                let reference = &theirs[usize::from(flags & ggml::F32_CACHE != 0)];
                (setting, gap(&ours(flags, 0), reference))
            })
            .collect();
        // how far rounding alone moves this model: ours against ours
        for (setting, flags) in [
            ("1 ulp, f16 kv", ALL),
            ("1 ulp, f32 kv", ALL | ggml::F32_CACHE),
        ] {
            rows.push((setting, gap(&ours(flags, 1), &ours(flags, 0))));
        }

        eprintln!("{name} weights, RMS relative difference from llama.cpp");
        for (setting, g) in &rows {
            let depth: Vec<String> = [1, 2, 4, 8, 16]
                .iter()
                .map(|&l| format!("{:.1e}", g.layers[l]))
                .collect();
            eprintln!(
                "  {setting:>13}: after layers 1,2,4,8,16 {}; logits {:.1e}, widest {:.4}{}",
                depth.join(" "),
                g.logits,
                g.widest,
                if g.same_top { "" } else { ", other top token" },
            );
        }
        // the first (sliding) layer is llama.cpp's to the last bits once its
        // rounding is ours; for Q8_0 that needs candle off its repacked kernel
        let avx2 = std::env::var("MISTRALRS_FORCE_AVX2").as_deref() == Ok("1");
        if kind != Q8_0 || avx2 {
            let all = &rows[settings.len() - 2].1;
            let none = &rows[0].1;
            assert!(all.layers[1] < 1e-6, "{name}: {:e}", all.layers[1]);
            assert!(all.layers[1] * 10.0 < none.layers[1], "{name}");
        }
        if kind == GgmlType::F32 {
            let exact = &rows[settings.len() - 1].1;
            assert!(exact.layers[2] < 1e-5, "the first full layer, in f32");
        }
    }
}

/// With F32 weights and llama.cpp's rounding, less than this is the order of
/// sums.
const LIMIT: f32 = 1e-5;
/// Deeper layers amplify that. How much is measured, by moving our own input
/// by one ulp; llama.cpp may be this many times as far from us.
const SENSITIVITY: f32 = 4.0;
/// Layers to a file: of Gemma 4 12B about 16 GB in F32.
const CHUNK: usize = 12;
/// Logits compared: at the last prompt token and after forced ones.
const STEPS: usize = 4;
/// The teacher check's (`real_models.rs`).
const PROMPTS: &[&str] = &[
    "The capital of France is",
    "fn fibonacci(n: u64) -> u64 {\n    // returns the n-th Fibonacci number\n",
    "Three things to check before a long hike:\n1.",
];
/// Past the 1024 tokens of Gemma 4's sliding window.
const LONG: usize = 1500;

/// Write the layers `keep` of `source` as a model of its own, the other
/// tensors with them, every tensor in F32. One piece of a tensor is in memory
/// at a time.
fn write_chunk(source: &Path, keep: Range<usize>, out: &Path) -> std::io::Result<()> {
    let gguf = Gguf::open(source).expect("a GGUF file");
    assert!(
        gguf.get(aie_gguf::split::SPLIT_COUNT).is_none(),
        "a split model: merge it first"
    );
    let arch = gguf.architecture().expect("an architecture");
    let blocks = gguf.arch_u64("block_count").expect("a block count") as usize;
    let mut w = Writer::new();
    for (key, value) in &gguf.metadata {
        let value = match value {
            _ if *key == format!("{arch}.block_count") => Value::U32(keep.len() as u32),
            // one entry per layer
            Value::Array(id, all) if key.starts_with(arch) && all.len() == blocks => {
                Value::Array(*id, all[keep.clone()].to_vec())
            }
            _ => value.clone(),
        };
        w = w.kv(key.clone(), value);
    }
    let mut tensors = Vec::new();
    for t in &gguf.tensors {
        let name = match t.name.strip_prefix("blk.") {
            None => t.name.clone(),
            Some(rest) => {
                let (il, rest) = rest.split_once('.').expect("blk.N.");
                let il: usize = il.parse().expect("a layer number");
                if !keep.contains(&il) {
                    continue;
                }
                format!("blk.{}.{rest}", il - keep.start)
            }
        };
        w = w.tensor(name, GgmlType::F32, &t.dims);
        tensors.push(t);
    }

    let align = gguf.alignment;
    let mut file = std::fs::File::open(source)?;
    let mut to = BufWriter::new(std::fs::File::create(out)?);
    to.write_all(&w.header()?)?;
    for t in tensors {
        let row = t.dims[0];
        let row_bytes = t.ty.tensor_bytes(&[row]).expect("whole blocks") as usize;
        let mut rows = t.elements() / row;
        file.seek(SeekFrom::Start(gguf.file_offset(t)))?;
        while rows > 0 {
            let now = rows.min(256);
            rows -= now;
            let mut bytes = vec![0u8; now as usize * row_bytes];
            file.read_exact(&mut bytes)?;
            if t.ty != GgmlType::F32 {
                let dtype = match t.ty.0 {
                    1 => GgmlDType::F16,
                    8 => GgmlDType::Q8_0,
                    12 => GgmlDType::Q4K,
                    14 => GgmlDType::Q6K,
                    30 => GgmlDType::BF16,
                    other => panic!("{}: tensor type {other} isn't handled", t.name),
                };
                let dims = vec![now as usize, row as usize];
                let q = qtensor_from_ggml(dtype, &bytes, dims, &Device::Cpu).unwrap();
                let values = q.dequantize(&Device::Cpu).unwrap().flatten_all().unwrap();
                let values = values.to_vec1::<f32>().unwrap();
                bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
            to.write_all(&bytes)?;
        }
        let size = t.elements() * 4;
        to.write_all(&vec![0; (size.next_multiple_of(align) - size) as usize])?;
    }
    to.flush()
}

/// One prompt's greedy tokens in llama.cpp and what both of its runs gave.
struct Theirs {
    tokens: Vec<Token>,
    /// With the f16 cache, and with an f32 one and flash attention off.
    runs: [Run; 2],
}

/// A difference that rounding doesn't explain.
#[derive(Debug)]
#[allow(dead_code)] // read through `Debug`
struct Over {
    prompt: String,
    /// Of the whole model; `None` for the logits.
    layer: Option<usize>,
    gap: f32,
    /// Ours against ours, one ulp apart.
    one_ulp: f32,
}

/// llama.cpp against ours on one chunk, whose first layer is `first` of the
/// whole model. Returns what is over the limits.
fn compare_chunk(path: &Path, first: usize, prompts: &[(&str, Vec<Token>)]) -> Vec<Over> {
    let llama = Llama::load(path, false);
    let theirs: Vec<Theirs> = prompts
        .iter()
        .map(|(_, prompt)| {
            let (mut tokens, _) = llama.run(Settings::default(), prompt, None, STEPS - 1);
            // the logits before each forced token: one more gives the last
            tokens.push(0);
            let runs = [false, true].map(|f32_cache| {
                let settings = Settings {
                    f32_cache,
                    flash_attn: !f32_cache,
                    ..Default::default()
                };
                let logits = llama.run(settings, prompt, Some(&tokens), 0).1;
                (logits, llama.layers(settings, prompt))
            });
            tokens.pop();
            Theirs { tokens, runs }
        })
        .collect();
    drop(llama);

    let model = Model::load(
        path,
        &LoadOptions {
            devices: Devices::all_cpu(),
            ..Default::default()
        },
    )
    .expect("candle loads the chunk");
    let mut over = Vec::new();
    for ((name, prompt), theirs) in prompts.iter().zip(&theirs) {
        let ours = |flags: u8, nudge: u64| -> Run {
            aie_candle::set_ggml_rounding(flags);
            model.set_input_nudge(nudge);
            let mut session = model.new_session((prompt.len() + STEPS + 8) as u32);
            aie_candle::capture_layers(true);
            let mut logits = vec![model.forward_logits(&mut session, prompt).unwrap()];
            let layers = aie_candle::captured_layers();
            aie_candle::capture_layers(false);
            for &t in &theirs.tokens {
                logits.push(model.forward_logits(&mut session, &[t]).unwrap());
            }
            aie_candle::set_ggml_rounding(0);
            model.set_input_nudge(0);
            (logits, layers)
        };
        let hooked = ours(ALL, 0);
        let rows = [
            gap(&ours(0, 0), &theirs.runs[0]),
            gap(&hooked, &theirs.runs[0]),
            gap(&ours(ALL | ggml::F32_CACHE, 0), &theirs.runs[1]),
            gap(&ours(ALL, 1), &hooked),
        ];
        eprintln!(
            "layers {first}.., {name} ({} tokens): RMS relative difference\n  \
             {:>9}  no hooks  gelu,rms,q  + f32 kv  ours, 1 ulp apart",
            prompt.len(),
            ""
        );
        let [a, b, c, d] = &rows;
        let columns = a.layers.iter().zip(&b.layers).zip(&c.layers).zip(&d.layers);
        for (il, (((a, b), c), d)) in columns.enumerate() {
            let what = match il {
                0 => "embedding".into(),
                _ => format!("layer {}", first + il - 1),
            };
            eprintln!("  {what:>9}  {a:.1e}   {b:.1e}     {c:.1e}   {d:.1e}");
        }
        let [a, b, c, d] = [0, 1, 2, 3].map(|r| rows[r].logits);
        eprintln!("  {:>9}  {a:.1e}   {b:.1e}     {c:.1e}   {d:.1e}", "logits");
        let [a, b, c, d] = [0, 1, 2, 3].map(|r| rows[r].widest);
        eprintln!("  {:>9}  {a:.4}    {b:.4}      {c:.4}    {d:.4}", "widest");
        let of = |r: &Gap| [r.layers.as_slice(), &[r.logits]].concat();
        let (gaps, one_ulp) = (of(&rows[2]), of(&rows[3]));
        for (i, (&gap, &one_ulp)) in gaps.iter().zip(&one_ulp).enumerate() {
            if gap.is_nan() || gap > LIMIT.max(SENSITIVITY * one_ulp) {
                over.push(Over {
                    prompt: name.to_string(),
                    layer: (i + 1 < gaps.len()).then(|| first + i.saturating_sub(1)),
                    gap,
                    one_ulp,
                });
            }
        }
    }
    over
}

/// Every chunk of `source` in turn, each file deleted before the next one.
fn f32_chunks(source: &Path, tmp: &Path, long_prompt: bool) -> Vec<Over> {
    let header = Gguf::open_header(source).expect("a GGUF file");
    let blocks = header.arch_u64("block_count").expect("a block count") as usize;
    let tokenizer = aie_tokenizer::Tokenizer::from_gguf(&header).expect("the tokenizer loads");
    let tokenize = |text: &str| tokenizer.tokenize(text, true).unwrap();
    let mut prompts: Vec<(&str, Vec<Token>)> = ["capital", "fibonacci", "hike"]
        .into_iter()
        .zip(PROMPTS.iter().map(|&p| tokenize(p)))
        .collect();
    if long_prompt {
        let mut long = PROMPTS[2].to_string();
        while tokenize(&long).len() < LONG {
            long = format!("{long}\n{}", PROMPTS[2]);
        }
        prompts.push(("long", tokenize(&long)));
    }

    let mut over = Vec::new();
    for first in (0..blocks).step_by(CHUNK) {
        let path = tmp.join(format!(
            "aie-gemma4-f32-{}-{first}.gguf",
            std::process::id()
        ));
        // removed also when something below fails
        let _remove = Remove(path.clone());
        write_chunk(source, first..blocks.min(first + CHUNK), &path).expect("the chunk writes");
        // the long prompt once: the later chunks have the same kinds of layer
        let skip = usize::from(long_prompt && first > 0);
        let prompts = &prompts[..prompts.len() - skip];
        over.extend(compare_chunk(&path, first, prompts));
    }
    over
}

/// The chunks of the random Q4_K model. Without the long prompt, which takes
/// minutes in a debug build.
#[test]
fn f32_chunks_of_the_random_model_match_llama_cpp() {
    let _serial = serial();
    let source = write(GgmlType::Q4_K);
    let _remove = Remove(source.clone());
    let over = f32_chunks(&source, &std::env::temp_dir(), false);
    assert!(over.is_empty(), "{over:#?}");
}

#[test]
#[ignore = "needs a real model: AIE_GEMMA4_REAL and AIE_GEMMA4_TMP"]
fn f32_chunks_of_a_real_model_match_llama_cpp() {
    let _serial = serial();
    let var = |name: &str| std::env::var_os(name).unwrap_or_else(|| panic!("{name} isn't set"));
    let over = f32_chunks(
        Path::new(&var("AIE_GEMMA4_REAL")),
        Path::new(&var("AIE_GEMMA4_TMP")),
        true,
    );
    assert!(over.is_empty(), "{over:#?}");
}
