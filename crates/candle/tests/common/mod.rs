//! Shared by the tests: tiny random models, and llama.cpp's greedy output.
#![allow(dead_code)]

use aie_backend::{Sampling, Stop, Token};
use aie_gguf::{GgmlType, Value, write::Writer};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// llama.cpp and candle both keep a thread per core busy; several tests at
/// once slow each other down a hundredfold. Hold this while a test runs.
pub fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// The architectures under test.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Qwen3,
    Qwen3Moe,
    Llama,
    Gemma3,
    /// Gemma 3 with the linear RoPE scaling its larger sizes use.
    Gemma3Scaled,
    MuseGlimmer,
    Flint,
}

impl Kind {
    pub const ALL: [Kind; 7] = [
        Kind::Qwen3,
        Kind::Qwen3Moe,
        Kind::Llama,
        Kind::Gemma3,
        Kind::Gemma3Scaled,
        Kind::MuseGlimmer,
        Kind::Flint,
    ];

    fn arch(self) -> &'static str {
        match self {
            Kind::Qwen3 => "qwen3",
            Kind::Qwen3Moe => "qwen3moe",
            Kind::Llama => "llama",
            Kind::Gemma3 | Kind::Gemma3Scaled => "gemma3",
            Kind::MuseGlimmer => "muse-glimmer",
            Kind::Flint => "flint",
        }
    }

    /// The llama.cpp test vocabulary this kind is built around.
    pub fn default_vocab(self) -> &'static str {
        match self {
            Kind::Qwen3 | Kind::Qwen3Moe | Kind::Flint => "qwen2",
            Kind::Llama | Kind::Gemma3 | Kind::Gemma3Scaled => "llama-spm",
            // Muse-Glimmer converts with the GPT-2 vocabulary
            Kind::MuseGlimmer => "gpt-2",
        }
    }
}

/// Removes a file when dropped, so a failing test leaves nothing behind.
pub struct Remove(pub PathBuf);

impl Drop for Remove {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        // the first file of a split model takes the other parts with it
        for count in 2..=16 {
            for part in aie_gguf::split::part_paths(&self.0, count).unwrap_or_default() {
                let _ = std::fs::remove_file(part);
            }
        }
    }
}

/// A deterministic stream of numbers (xorshift): the same model every run.
struct Random(u64);

impl Random {
    /// `n` values in `[-scale, scale)`.
    fn values(&mut self, n: u64, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                let u = (self.0 >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// Norm weights: around 1, never 0.
    fn norm(&mut self, n: u64) -> Vec<f32> {
        self.values(n, 0.4).iter().map(|v| 1.0 + v).collect()
    }
}

/// A tiny model of `kind` with random F32 weights and the vocabulary of
/// llama.cpp's `ggml-vocab-{vocab}.gguf`, written to the temp directory.
/// `None` (and a note) if the vocabulary file isn't there.
pub fn tiny(kind: Kind, vocab: &str) -> Option<PathBuf> {
    tiny_with(kind, vocab, &Tweak::default())
}

/// Changes to a tiny model that a test wants.
#[derive(Default)]
pub struct Tweak {
    /// Rows the embedding matrix has beyond the vocabulary.
    pub pad_rows: u64,
    /// Rows it lacks of the vocabulary.
    pub drop_rows: u64,
    /// An extra tensor of this name (one value).
    pub extra_tensor: Option<&'static str>,
    /// An extra metadata key (without the architecture prefix).
    pub extra_kv: Option<(&'static str, Value)>,
    /// A chat template (`tokenizer.chat_template`), for the worker's chat input.
    pub chat_template: Option<&'static str>,
    /// Write the model as this many files (`...-00001-of-0000N.gguf`) and
    /// return the first.
    pub split: Option<u32>,
}

/// [`tiny`] with `tweak` applied.
pub fn tiny_with(kind: Kind, vocab: &str, tweak: &Tweak) -> Option<PathBuf> {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../vendor/llama.cpp/models/ggml-vocab-{vocab}.gguf"
    ));
    let Ok(v) = aie_gguf::Gguf::open_header(&file) else {
        eprintln!("skipping: {} not found", file.display());
        return None;
    };
    let n_vocab = v
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .map_or(0, |t| t.len()) as u64;
    let n_rows = n_vocab + tweak.pad_rows - tweak.drop_rows;
    let a = kind.arch();
    let k = |s: &str| format!("{a}.{s}");

    let (embd, ff, heads, kv_heads, head_dim, layers) = match kind {
        Kind::Qwen3 => (64u64, 96u64, 4u64, 2u64, 16u64, 3u64),
        Kind::Qwen3Moe => (64, 48, 4, 2, 16, 2),
        Kind::Llama => (64, 96, 4, 2, 16, 3),
        // six layers: five sliding ones and one global
        Kind::Gemma3 | Kind::Gemma3Scaled => (32, 64, 2, 1, 16, 6),
        Kind::MuseGlimmer => (64, 96, 4, 2, 16, 6),
        // three layers, the first one dense; routed and shared experts alike
        Kind::Flint => (64, 48, 4, 2, 16, 3),
    };
    let (experts, used) = (8u64, 2u64);
    let shexp_ff = 24u64;
    let (q, kv) = (heads * head_dim, kv_heads * head_dim);

    let mut w = Writer::new()
        .str("general.architecture", a)
        .str("general.name", format!("tiny random {a}"))
        .u32(k("block_count"), layers as u32)
        .u32(k("context_length"), 512)
        .u32(k("embedding_length"), embd as u32)
        .u32(k("attention.head_count"), heads as u32)
        .u32(k("attention.head_count_kv"), kv_heads as u32)
        .u32(k("attention.key_length"), head_dim as u32)
        .u32(k("attention.value_length"), head_dim as u32)
        .kv(k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
    w = match kind {
        Kind::Qwen3Moe => w
            .u32(k("feed_forward_length"), ff as u32)
            .u32(k("expert_feed_forward_length"), ff as u32)
            .u32(k("expert_count"), experts as u32)
            .u32(k("expert_used_count"), used as u32),
        Kind::Flint => {
            let flags = |v: &[bool]| Value::Array(7, v.iter().map(|&b| Value::Bool(b)).collect());
            w.u32(k("feed_forward_length"), ff as u32)
                .u32(k("expert_feed_forward_length"), ff as u32)
                .u32(k("expert_count"), experts as u32)
                .u32(k("expert_used_count"), used as u32)
                .u32(k("expert_shared_count"), 1)
                .u32(k("expert_shared_feed_forward_length"), shexp_ff as u32)
                .kv(k("expert_weights_norm"), Value::Bool(true))
                // the vendored llama.cpp reads this one as required, and its
                // graph builds only for a named function: SOFTMAX (1)
                .u32(k("expert_gating_func"), 1)
                .u32(k("leading_dense_block_count"), 1)
                // short window and a middle layer that neither slides nor
                // rotates, so both patterns are exercised
                .u32(k("attention.sliding_window"), 8)
                .kv(
                    k("attention.sliding_window_pattern"),
                    flags(&[true, true, false]),
                )
                .kv(k("attention.rope_pattern"), flags(&[true, false, true]))
        }
        _ => w.u32(k("feed_forward_length"), ff as u32),
    };
    w = match kind {
        Kind::Qwen3 | Kind::Qwen3Moe => w.kv(k("rope.freq_base"), Value::F32(1_000_000.0)),
        Kind::Llama => w
            .kv(k("rope.freq_base"), Value::F32(130_000.0))
            .u32(k("rope.dimension_count"), head_dim as u32),
        Kind::Gemma3 | Kind::Gemma3Scaled => {
            let w = w
                .kv(k("rope.freq_base"), Value::F32(1_000_000.0))
                .kv(k("rope.freq_base_swa"), Value::F32(10_000.0))
                // short, so that the prompts and what follows run past it
                .u32(k("attention.sliding_window"), 8);
            if matches!(kind, Kind::Gemma3Scaled) {
                w.str(k("rope.scaling.type"), "linear")
                    .kv(k("rope.scaling.factor"), Value::F32(8.0))
            } else {
                w
            }
        }
        Kind::MuseGlimmer => {
            // six layers as llama.cpp's period-4 fallback gives them: every
            // fourth one full; no `rope.freq_base_swa`, so the sliding ones
            // take the training base
            let pattern = Value::Array(
                7,
                [true, true, true, false, true, true]
                    .iter()
                    .map(|&b| Value::Bool(b))
                    .collect(),
            );
            w.kv(k("rope.freq_base"), Value::F32(1_000_000.0))
                .u32(k("attention.sliding_window"), 8)
                .kv(k("attention.sliding_window_pattern"), pattern)
                .kv(k("final_logit_softcapping"), Value::F32(10.0))
                .kv(k("logit_scale"), Value::F32(2.0))
        }
        // no `rope.freq_base`: the global 10000 default, sliding layers included
        Kind::Flint => w,
    };
    if let Some((key, val)) = &tweak.extra_kv {
        w = w.kv(k(key), val.clone());
    }
    if let Some(t) = tweak.chat_template {
        w = w.str("tokenizer.chat_template", t);
    }
    for (key, val) in &v.metadata {
        if key.starts_with("tokenizer.")
            && !(tweak.chat_template.is_some() && key == "tokenizer.chat_template")
        {
            w = w.kv(key.clone(), val.clone());
        }
    }

    let mut rnd = Random(0x9E37_79B9_7F4A_7C15 ^ (a.len() as u64) << 32 ^ layers);
    let fan = |n: u64| (3.0 / n as f32).sqrt();
    // (name, dims in GGUF order: innermost first, values)
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut add =
        |name: String, dims: Vec<u64>, values: Vec<f32>| tensors.push((name, dims, values));
    let matrix = |rnd: &mut Random, name: String, n_in: u64, n_out: u64| {
        (name, vec![n_in, n_out], rnd.values(n_in * n_out, fan(n_in)))
    };

    add(
        "token_embd.weight".into(),
        vec![embd, n_rows],
        rnd.values(embd * n_rows, 1.0),
    );
    add("output_norm.weight".into(), vec![embd], rnd.norm(embd));
    // Qwen 3, Muse-Glimmer and Flint have their own output matrix (the
    // vendored llama.cpp requires Flint's); the others share the embeddings
    if matches!(kind, Kind::Qwen3 | Kind::MuseGlimmer | Kind::Flint) {
        let (n, d, v) = matrix(&mut rnd, "output.weight".into(), embd, n_rows);
        add(n, d, v);
    }
    for l in 0..layers {
        let p = |s: &str| format!("blk.{l}.{s}");
        add(p("attn_norm.weight"), vec![embd], rnd.norm(embd));
        for (name, n_in, n_out) in [
            ("attn_q.weight", embd, q),
            ("attn_k.weight", embd, kv),
            ("attn_v.weight", embd, kv),
            ("attn_output.weight", q, embd),
        ] {
            let (n, d, v) = matrix(&mut rnd, p(name), n_in, n_out);
            add(n, d, v);
        }
        if !matches!(kind, Kind::Llama) {
            add(p("attn_q_norm.weight"), vec![head_dim], rnd.norm(head_dim));
            add(p("attn_k_norm.weight"), vec![head_dim], rnd.norm(head_dim));
        }
        if matches!(kind, Kind::MuseGlimmer) {
            let (n, d, v) = matrix(&mut rnd, p("attn_gate.weight"), embd, q);
            add(n, d, v);
        }
        // clearly non-zero and not hugely negative: a sink that vanishes in
        // the exponential would hide a bug that ignores it
        if matches!(kind, Kind::Flint) {
            add(p("attn_sinks.weight"), vec![heads], rnd.values(heads, 2.0));
        }
        add(p("ffn_norm.weight"), vec![embd], rnd.norm(embd));
        if matches!(kind, Kind::Gemma3 | Kind::Gemma3Scaled | Kind::MuseGlimmer) {
            add(p("post_attention_norm.weight"), vec![embd], rnd.norm(embd));
            add(p("post_ffw_norm.weight"), vec![embd], rnd.norm(embd));
        }
        let routed = matches!(kind, Kind::Qwen3Moe) || (matches!(kind, Kind::Flint) && l >= 1);
        if routed {
            let (n, d, v) = matrix(&mut rnd, p("ffn_gate_inp.weight"), embd, experts);
            add(n, d, v);
            for (name, n_in, n_out) in [
                ("ffn_gate_exps.weight", embd, ff),
                ("ffn_up_exps.weight", embd, ff),
                ("ffn_down_exps.weight", ff, embd),
            ] {
                add(
                    p(name),
                    vec![n_in, n_out, experts],
                    rnd.values(n_in * n_out * experts, fan(n_in)),
                );
            }
            if matches!(kind, Kind::Flint) {
                for (name, n_in, n_out) in [
                    ("ffn_gate_shexp.weight", embd, shexp_ff),
                    ("ffn_up_shexp.weight", embd, shexp_ff),
                    ("ffn_down_shexp.weight", shexp_ff, embd),
                ] {
                    let (n, d, v) = matrix(&mut rnd, p(name), n_in, n_out);
                    add(n, d, v);
                }
            }
        } else {
            for (name, n_in, n_out) in [
                ("ffn_gate.weight", embd, ff),
                ("ffn_up.weight", embd, ff),
                ("ffn_down.weight", ff, embd),
            ] {
                let (n, d, v) = matrix(&mut rnd, p(name), n_in, n_out);
                add(n, d, v);
            }
        }
    }
    if let Some(name) = tweak.extra_tensor {
        add(name.into(), vec![1], vec![1.0]);
    }
    for (name, dims, values) in tensors {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        w = w.tensor_data(name, GgmlType::F32, &dims, bytes);
    }
    let out = std::env::temp_dir().join(format!(
        "aie-candle-tiny-{a}-{}-{vocab}-{}-{}.gguf",
        matches!(kind, Kind::Gemma3Scaled) as u8,
        std::process::id(),
        tweak.pad_rows * 1000
            + tweak.drop_rows * 10
            + tweak.extra_tensor.is_some() as u64
            + tweak.extra_kv.is_some() as u64 * 2
    ));
    match tweak.split {
        Some(count) => {
            // the parts are named `{prefix}-0000k-of-0000N.gguf`
            let prefix = out.with_extension("");
            let parts = w.write_split(&prefix, count).expect("tiny model writes");
            Some(parts[0].clone())
        }
        None => {
            w.write_file(&out).expect("tiny model writes");
            Some(out)
        }
    }
}

/// What one engine produced.
#[derive(Debug, PartialEq)]
pub struct Run {
    pub tokens: Vec<Token>,
    pub stop: Stop,
}

/// llama.cpp, loaded once per model file.
pub struct LlamaCpp {
    model: Arc<aie_llama::Model>,
}

impl LlamaCpp {
    pub fn load(path: &Path) -> LlamaCpp {
        aie_llama::init();
        let model = aie_llama::Model::load(path, &aie_llama::LoadOptions::cpu())
            .unwrap_or_else(|e| panic!("llama.cpp can't load {}: {e}", path.display()));
        LlamaCpp {
            model: Arc::new(model),
        }
    }

    pub fn is_eog(&self, t: Token) -> bool {
        self.model.is_eog(t)
    }

    pub fn n_vocab(&self) -> usize {
        self.model.n_vocab()
    }

    /// Greedy generation of up to `n` tokens from `prompt`, in a fresh context.
    pub fn greedy(&self, prompt: &[Token], n: usize) -> Run {
        let mut ctx = aie_llama::Context::new(
            self.model.clone(),
            aie_llama::ContextParams {
                n_ctx: 1024,
                ..Default::default()
            },
        )
        .expect("llama.cpp context");
        let out = ctx
            .generate(prompt, n, &Sampling::greedy(), |_| true)
            .expect("llama.cpp generates");
        Run {
            tokens: out.tokens,
            stop: out.stop,
        }
    }
}

/// Greedy generation with the candle engine in a fresh session.
pub fn candle_greedy(model: &Arc<aie_candle::Model>, prompt: &[Token], n: usize) -> Run {
    use aie_backend::Session as _;
    let mut s = model.new_session(1024);
    let out = s
        .generate(prompt, n, &Sampling::greedy(), &mut |_| true)
        .expect("candle generates");
    Run {
        tokens: out.tokens,
        stop: out.stop,
    }
}

// ---- logits compared step by step (kernels.rs, owned.rs) ----

pub struct Diff {
    pub agree: usize,
    pub steps: usize,
    pub worst_gap: f32,
    pub median: f32,
    pub max: f32,
}

impl std::fmt::Display for Diff {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "top token agrees {}/{}, worst miss gap {:.3}, largest logit difference median {:.4} max {:.4}",
            self.agree, self.steps, self.worst_gap, self.median, self.max
        )
    }
}

/// Panics if a logit is NaN or infinite. Such a row has no top token and no
/// distance to another row, so no comparison of it means anything.
pub fn assert_finite(what: &str, logits: &[f32]) {
    if let Some(at) = logits.iter().position(|x| !x.is_finite()) {
        let bad = logits.iter().filter(|x| !x.is_finite()).count();
        panic!(
            "{what}: {bad} of {} logits are not finite (first at {at}: {})",
            logits.len(),
            logits[at]
        );
    }
}

/// Step by step: does `a` pick `b`'s top token, how far below `b`'s top is
/// a miss, and the largest difference over the vocabulary.
pub fn compare(a: &[Vec<f32>], b: &[Vec<f32>]) -> Diff {
    let mut agree = 0;
    let mut worst_gap = 0.0f32;
    let mut diffs = Vec::new();
    for (step, (x, y)) in a.iter().zip(b).enumerate() {
        assert_finite(&format!("step {step}, the logits compared"), x);
        assert_finite(&format!("step {step}, the logits compared against"), y);
        diffs.push(
            x.iter()
                .zip(y)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max),
        );
        let (tx, ty) = (argmax(x), argmax(y));
        if tx == ty {
            agree += 1;
        } else {
            worst_gap = worst_gap.max(y[ty] - y[tx]);
        }
    }
    diffs.sort_by(f32::total_cmp);
    Diff {
        agree,
        steps: a.len(),
        worst_gap,
        median: diffs[diffs.len() / 2],
        max: *diffs.last().unwrap(),
    }
}

pub fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

/// The goldens' tiny-qwen3 as an embedding model: the same weights, with
/// `extra` added to (or in place of) its metadata, written to the temp
/// directory as `name`.
pub fn embedding_model(name: &str, extra: &[(&str, Value)]) -> Remove {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/tiny-qwen3.gguf");
    let bytes = std::fs::read(&source).expect("the tiny-qwen3 fixture");
    let g = aie_gguf::Gguf::open(&source).expect("the tiny-qwen3 fixture");
    let mut w = Writer::new();
    for (key, value) in &g.metadata {
        if !extra.iter().any(|(k, _)| k == key) {
            w = w.kv(key.clone(), value.clone());
        }
    }
    for (key, value) in extra {
        w = w.kv(*key, value.clone());
    }
    for t in &g.tensors {
        let from = g.file_offset(t) as usize;
        let data = bytes[from..from + t.size as usize].to_vec();
        w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
    }
    let path = std::env::temp_dir().join(format!("aie-embed-{name}-{}.gguf", std::process::id()));
    w.write_file(&path).expect("writing the embedding model");
    Remove(path)
}

/// What makes [`embedding_model`] one like Qwen3-Embedding: last-token
/// pooling, and an EOS at the end of every text.
pub fn last_pooling() -> Vec<(&'static str, Value)> {
    vec![
        ("qwen3.pooling_type", Value::U32(3)),
        ("tokenizer.ggml.add_eos_token", Value::Bool(true)),
    ]
}
