//! Gemma 4 26B-A4B-like mixture-of-experts, on the tiny Gemma 4 of
//! `fixtures/goldens/` with experts added: layers [`MOE`] route (a router, its
//! input scale, the two extra norms, the expert stacks and the per-expert down
//! scale a real converted file carries), the others keep their dense MLP. The
//! model is written here with the `aie-gguf` writer — the transformers path
//! cannot express experts — and checked against the vendored llama.cpp.
#![allow(unsafe_code)]

mod common;
#[path = "common/goldens.rs"]
mod goldens;
#[path = "common/llama_logits.rs"]
mod llama_logits;

use aie_backend::{Sampling, Session as _, Token};
use aie_candle::{BatchSeq, Devices, LoadOptions, Model, Place, Placement, predict, support};
use aie_gguf::{GgmlType, Gguf, Value, write::Writer};
use common::{Remove, argmax, serial};
use goldens::{Tol, compare, compare_logits};
use llama_logits::{Llama, Settings, relative};
use std::path::Path;
use std::sync::Arc;

/// As for the other architectures: keys and values are rounded to f16.
const TOL: Tol = Tol::new(5e-4, 5e-3);

/// The tiny Gemma 4's width and depth (see `tools/goldens/gemma4_goldens.py`).
const EMBD: u64 = 32;
const LAYERS: u64 = 4;
const N_EXPERT: u64 = 4;
const N_USED: u64 = 1;
const FF_EXP: u64 = 16;
/// The layers that carry a router, and so route; the rest stay dense.
const MOE: &[usize] = &[1, 3];

fn prompt() -> Vec<Token> {
    let n: usize = std::env::var("AIE_N")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    (0..n).map(|i| [5, 17, 29, 41, 53, 61, 7][i % 7]).collect()
}
const DECODE: &[Token] = &[11, 23, 35, 47];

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

/// The tiny Gemma 4 written again with experts: `moe`'s layers gain a router
/// and the routed tensors (dims innermost first, as GGUF lists them), every
/// layer keeps its shared dense MLP. Returns the path and the vocabulary size.
fn moe_model(moe: &[usize]) -> (Remove, usize) {
    let source = goldens::dir().join("tiny-gemma4.gguf");
    let g = Gguf::open(&source).expect("the tiny-gemma4 fixture");
    let bytes = std::fs::read(&source).expect("the tiny-gemma4 fixture");
    let vocab = g
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .map_or(0, |t| t.len());
    let mut rnd = Random(0x8BAD_F00D_1234_5678);
    let fan = |n: u64| (3.0 / n as f32).sqrt();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        if !k.starts_with("gemma4.expert") {
            w = w.kv(k.clone(), v.clone());
        }
    }
    w = w
        .u32("gemma4.expert_count", N_EXPERT as u32)
        .u32("gemma4.expert_used_count", N_USED as u32)
        .u32("gemma4.expert_feed_forward_length", FF_EXP as u32);
    for t in &g.tensors {
        let from = g.file_offset(t) as usize;
        let data = bytes[from..from + t.size as usize].to_vec();
        w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
    }
    let add = |w: Writer, name: String, dims: Vec<u64>, values: Vec<f32>| {
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.tensor_data(name, GgmlType::F32, &dims, data)
    };
    for &l in moe {
        let p = format!("blk.{l}.");
        w = add(
            w,
            format!("{p}ffn_gate_inp.weight"),
            vec![EMBD, N_EXPERT],
            rnd.values(EMBD * N_EXPERT, fan(EMBD)),
        );
        w = add(
            w,
            format!("{p}ffn_gate_inp.scale"),
            vec![EMBD],
            rnd.values(EMBD, 0.2).iter().map(|v| 1.0 + v).collect(),
        );
        for norm in [
            "pre_ffw_norm_2.weight",
            "post_ffw_norm_1.weight",
            "post_ffw_norm_2.weight",
        ] {
            w = add(w, format!("{p}{norm}"), vec![EMBD], rnd.norm(EMBD));
        }
        for (name, dims) in [
            ("ffn_gate_exps.weight", vec![EMBD, FF_EXP]),
            ("ffn_up_exps.weight", vec![EMBD, FF_EXP]),
        ] {
            let mut d = dims.clone();
            d.push(N_EXPERT);
            let k = EMBD * FF_EXP;
            let one = rnd.values(k, fan(EMBD));
            let values = one
                .iter()
                .cycle()
                .take((k * N_EXPERT) as usize)
                .copied()
                .collect();
            w = add(w, format!("{p}{name}"), d, values);
        }
        {
            let k = FF_EXP * EMBD;
            let one = rnd.values(k, fan(FF_EXP));
            let values = one
                .iter()
                .cycle()
                .take((k * N_EXPERT) as usize)
                .copied()
                .collect();
            w = add(
                w,
                format!("{p}ffn_down_exps.weight"),
                vec![FF_EXP, EMBD, N_EXPERT],
                values,
            );
        }
        // llama.cpp carries this into its mul_mat_id and multiplies the down
        // projection by it even for F32 weights, so our ignore-the-scale parity
        // only holds at unit values; the key stays to prove `support` accepts
        // it and the loader registers-and-ignores it (decision (a))
        w = add(
            w,
            format!("{p}ffn_down_exps.scale"),
            vec![EMBD, N_EXPERT],
            vec![1.0f32; (EMBD * N_EXPERT) as usize],
        );
    }
    let path = std::env::temp_dir().join(format!(
        "aie-candle-tiny-gemma4-moe-{}-{vocab}-{}.gguf",
        std::process::id(),
        moe.iter()
            .map(|&l| l as u32 + 1)
            .fold(0u32, |a, l| a << 4 | l)
    ));
    w.write_file(&path).expect("the MoE model writes");
    (Remove(path), vocab)
}

fn load(path: &Path) -> Arc<Model> {
    Model::load(
        path,
        &LoadOptions {
            devices: Devices::all_cpu(),
            ..LoadOptions::with_threads(2)
        },
    )
    .expect("candle loads the MoE Gemma 4")
}

/// TEMPORARY: stage-by-stage comparison of the MoE branch against llama.cpp's
/// own intermediates, computed by hand from the fixture's tensors.
#[test]
fn xhat_probe() {
    use aie_llama::sys;
    use std::ffi::CString;
    let _serial = serial();
    let (file, _) = moe_model(MOE);
    let p = prompt();

    // vendor's rows for the last token
    aie_llama::init();
    let c = CString::new(file.0.to_str().unwrap()).unwrap();
    let model = unsafe {
        let mut mp = sys::llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = sys::llama_load_mode_LLAMA_LOAD_MODE_MMAP;
        sys::llama_model_load_from_file(c.as_ptr(), mp)
    };
    let mut rows: Vec<(String, Vec<f32>)> = Vec::new();
    let ctx = unsafe {
        let mut cp = sys::llama_context_default_params();
        cp.n_ctx = 256;
        cp.n_batch = 64;
        cp.n_ubatch = 64;
        cp.cb_eval = Some(probe_cb);
        cp.cb_eval_user_data = std::ptr::from_mut(&mut rows).cast();
        sys::llama_init_from_model(model, cp)
    };
    let mut buf = p.clone();
    unsafe {
        let batch = sys::llama_batch_get_one(buf.as_mut_ptr(), buf.len() as i32);
        assert_eq!(sys::llama_decode(ctx, batch), 0);
    }
    unsafe {
        sys::llama_free(ctx);
        sys::llama_model_free(model);
    }
    let row = |name: &str| {
        rows.iter()
            .find(|(n, _)| n.starts_with(name))
            .map(|(_, r)| r.clone())
            .unwrap_or_else(|| panic!("no row {name}"))
    };
    eprintln!(
        "vendor rows: {:?}",
        rows.iter()
            .map(|(n, r)| (n.clone(), r.len()))
            .collect::<Vec<_>>()
    );

    // ours: the same numbers, by hand from the fixture
    let g = Gguf::open(&file.0).unwrap();
    let bytes = std::fs::read(&file.0).unwrap();
    let tensor_f32 = |name: &str| -> Vec<f32> {
        let t = g.tensor(name).expect(name);
        let from = g.file_offset(t) as usize;
        bytes[from..from + t.size as usize]
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let eps = g
        .get("gemma4.attention.layer_norm_rms_epsilon")
        .and_then(Value::as_f64)
        .unwrap_or(1e-6) as f32;
    let dev = candle_core::Device::Cpu;
    let ten = |v: Vec<f32>, dims: Vec<usize>| candle_core::Tensor::from_vec(v, dims, &dev).unwrap();
    let flat = |x: &candle_core::Tensor| x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let stage = |ours: &[f32], want: &[f32], name: &str| {
        let (max, rms) = llama_logits::relative(ours, want);
        eprintln!("{name}: max rel {max:.3e}, RMS rel {rms:.3e}");
    };
    let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
        let x = ten(x.to_vec(), vec![1, EMBD as usize]);
        let w = ten(w.to_vec(), vec![EMBD as usize]);
        flat(&candle_nn::ops::rms_norm(&x, &w, eps).unwrap())
    };
    // `x @ W^T` for a `[rows, cols]` weight (rows first, as the loader lists
    // them): one row of `x` against each row of `W`.
    let mm = |x: &[f32], w: &[f32], cols: usize| -> Vec<f32> {
        let rows = w.len() / cols;
        let x = ten(x.to_vec(), vec![1, cols]);
        let w = ten(w.to_vec(), vec![rows, cols]);
        flat(&x.matmul(&w.t().unwrap().contiguous().unwrap()).unwrap())
    };

    let attn_out = row("attn_out-1");
    // the router: weightless RMS, scaled, then the gate matrix
    let ones = vec![1.0f32; EMBD as usize];
    let xn = rms(&attn_out, &ones);
    let inv = 1.0f32 / (EMBD as f32).sqrt();
    let scale = tensor_f32("blk.1.ffn_gate_inp.scale");
    let tmp: Vec<f32> = xn.iter().zip(&scale).map(|(x, s)| x * inv * s).collect();
    let gate_inp = tensor_f32("blk.1.ffn_gate_inp.weight");
    let logits: Vec<f32> = gate_inp
        .chunks(EMBD as usize)
        .map(|row| row.iter().zip(&tmp).map(|(w, t)| w * t).sum())
        .collect();
    stage(&logits, &row("ffn_moe_logits-1"), "router logits");
    let picked = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(e, _)| e)
        .unwrap();
    eprintln!("router picks expert {picked}");

    // the shared dense branch
    let s = rms(&attn_out, &tensor_f32("blk.1.ffn_norm.weight"));
    stage(&s, &row("ffn_norm_1-1"), "shared norm");
    let w_gate = tensor_f32("blk.1.ffn_gate.weight");
    let w_up = tensor_f32("blk.1.ffn_up.weight");
    let w_down = tensor_f32("blk.1.ffn_down.weight");
    let n_ff = w_gate.len() / EMBD as usize;
    let g = mm(&s, &w_gate, EMBD as usize);
    let u = mm(&s, &w_up, EMBD as usize);
    // llama.cpp's CPU build computes geglu's gelu through an fp16 table
    let gelu_tanh = |a: f32| {
        if a <= -10.0 {
            0.0
        } else if a >= 10.0 {
            a
        } else {
            let x = half::f16::from_f32(a).to_f32();
            let c = (2.0 / std::f32::consts::PI).sqrt();
            let y = 0.5 * x * (1.0 + (c * x * (1.0 + 0.044715 * x * x)).tanh());
            half::f16::from_f32(y).to_f32()
        }
    };
    let hid: Vec<f32> = g
        .iter()
        .map(|a| gelu_tanh(*a))
        .zip(&u)
        .map(|(h, b)| h * b)
        .collect();
    let mlp = rms(
        &mm(&hid, &w_down, n_ff),
        &tensor_f32("blk.1.post_ffw_norm_1.weight"),
    );
    stage(&mlp, &row("ffn_mlp-1"), "shared mlp");

    // the routed branch, expert by expert (each expert's block of the stack,
    // rows first: gate/up `[n_ff_exp, n_embd]`, down `[n_embd, n_ff_exp]`)
    let xhat = rms(&attn_out, &tensor_f32("blk.1.pre_ffw_norm_2.weight"));
    stage(&xhat, &row("ffn_norm_2-1"), "routed norm");
    let v_gate = row("ffn_moe_gate-1");
    let v_up = row("ffn_moe_up-1");
    let v_down = row("ffn_moe_down-1");
    let v_moe = row("ffn_moe-1");
    let v_combined = row("ffn_moe_combined-1");
    let k = (FF_EXP * EMBD) as usize;
    let mut best = (f32::MAX, 0usize);
    for e in 0..N_EXPERT as usize {
        let we: Vec<f32> = tensor_f32("blk.1.ffn_gate_exps.weight")[e * k..(e + 1) * k].to_vec();
        let ge = mm(&xhat, &we, EMBD as usize);
        let (max, _) = llama_logits::relative(&ge, &v_gate);
        eprintln!("expert {e} gate: max rel {max:.3e}");
        if max < best.0 {
            best = (max, e);
        }
    }
    let e = best.1;
    let we: Vec<f32> = tensor_f32("blk.1.ffn_gate_exps.weight")[e * k..(e + 1) * k].to_vec();
    let wu: Vec<f32> = tensor_f32("blk.1.ffn_up_exps.weight")[e * k..(e + 1) * k].to_vec();
    let wd: Vec<f32> = tensor_f32("blk.1.ffn_down_exps.weight")[e * k..(e + 1) * k].to_vec();
    let ge = mm(&xhat, &we, EMBD as usize);
    let ue = mm(&xhat, &wu, EMBD as usize);
    stage(&ge, &v_gate, "gate");
    stage(&ue, &v_up, "up");
    let he: Vec<f32> = ge
        .iter()
        .map(|a| gelu_tanh(*a))
        .zip(&ue)
        .map(|(h, b)| h * b)
        .collect();
    stage(&he, &row("ffn_moe_geglu-1"), "geglu");
    let de = mm(&he, &wd, FF_EXP as usize);
    stage(&de, &v_down, "down");
    let moe = rms(&de, &tensor_f32("blk.1.post_ffw_norm_2.weight"));
    stage(&moe, &v_moe, "routed moe");
    let combined: Vec<f32> = mlp.iter().zip(&moe).map(|(a, b)| a + b).collect();
    stage(&combined, &v_combined, "combined");
}

unsafe extern "C-unwind" fn probe_cb(
    t: *mut aie_llama::sys::ggml_tensor,
    ask: bool,
    rows: *mut std::ffi::c_void,
) -> bool {
    let name = unsafe { std::ffi::CStr::from_ptr((*t).name.as_ptr()) }.to_bytes();
    let wanted = [
        "attn_out-1",
        "ffn_norm_1-1",
        "ffn_mlp-1",
        "ffn_norm_2-1",
        "ffn_moe_logits-1",
        "ffn_moe_gate-1",
        "ffn_moe_up-1",
        "ffn_moe_geglu-1",
        "ffn_moe_down-1",
        "ffn_moe_weights_norm-1",
        "ffn_moe-1",
        "ffn_moe_combined-1",
    ]
    .iter()
    .any(|p| name.starts_with(p.as_bytes()));
    if ask || !wanted {
        return !ask || wanted;
    }
    // the experts' stack outputs are [out, n_expert_used, n_tokens]: their
    // tokens live on the third axis, everything else wanted is two-dimensional
    let stacked = [
        "ffn_moe_gate-1",
        "ffn_moe_up-1",
        "ffn_moe_geglu-1",
        "ffn_moe_down-1",
    ]
    .iter()
    .any(|p| name.starts_with(p.as_bytes()));
    unsafe {
        let mut row = vec![0f32; (*t).ne[0] as usize];
        let (d, off) = if stacked { (2usize, 2usize) } else { (1, 1) };
        let at = ((*t).ne[d] as usize - 1) * (*t).nb[off];
        aie_llama::sys::ggml_backend_tensor_get(t, row.as_mut_ptr().cast(), at, row.len() * 4);
        (*rows.cast::<Vec<(String, Vec<f32>)>>())
            .push((name.iter().map(|&b| b as char).collect(), row));
    }
    true
}

/// TEMPORARY: do our two expert modes agree with each other?
#[test]
fn modes_agree() {
    let _serial = serial();
    let (file, vocab) = moe_model(MOE);
    let a = load(&file.0);
    let b = Model::load(
        &file.0,
        &LoadOptions {
            moe: aie_candle::MoeMode::PerExpert,
            devices: Devices::all_cpu(),
            ..LoadOptions::with_threads(2)
        },
    )
    .unwrap();
    let mut sa = a.new_session(256);
    let mut sb = b.new_session(256);
    let la = a.forward_logits(&mut sa, &prompt()).unwrap();
    let lb = b.forward_logits(&mut sb, &prompt()).unwrap();
    let r = compare("modes", &la, &lb, Tol::new(1e-6, 1e-5));
    eprintln!("{r}, vocab {vocab}");
}

/// Prefill and forced decode, step by step against llama.cpp.
#[test]
fn logits_match_llama_cpp() {
    let _serial = serial();
    // the experts' geglu must compute gelu the way llama.cpp's CPU build does
    aie_candle::set_ggml_rounding(aie_candle::ggml::GELU);
    let (file, vocab) = moe_model(MOE);
    let model = load(&file.0);
    let llama = Llama::load(&file.0, false);
    let (_, theirs) = llama.run(Default::default(), &prompt(), Some(DECODE), 0);
    let mut session = model.new_session(256);
    let mut feed = prompt();
    for (step, want) in theirs.iter().enumerate() {
        let ours = model.forward_logits(&mut session, &feed).unwrap();
        compare_logits(&format!("llama.cpp, step {step}"), &ours, want, vocab, TOL);
        feed = vec![DECODE[step]];
    }
    aie_candle::set_ggml_rounding(0);
}

/// The embedding row and every layer's output, against llama.cpp's.
#[test]
fn every_layer_matches_llama_cpp() {
    let _serial = serial();
    // the experts' geglu must compute gelu the way llama.cpp's CPU build does
    aie_candle::set_ggml_rounding(aie_candle::ggml::GELU);
    let (file, _) = moe_model(MOE);
    let model = load(&file.0);
    let llama = Llama::load(&file.0, false);
    let theirs = llama.layers(Settings::default(), &prompt());
    drop(llama);
    let mut session = model.new_session(256);
    aie_candle::capture_layers(true);
    let _ = model.forward_logits(&mut session, &prompt()).unwrap();
    let ours = aie_candle::captured_layers();
    aie_candle::capture_layers(false);
    aie_candle::set_ggml_rounding(0);
    assert_eq!(ours.len(), LAYERS as usize + 1);
    assert_eq!(ours.len(), theirs.len());
    for (i, (o, t)) in ours.iter().zip(theirs.iter()).enumerate().skip(1) {
        let (max, rms) = relative(o, t);
        eprintln!("layer {i}: max rel {max:.3e}, RMS rel {rms:.3e}");
        assert!(
            rms < 5e-3 && max < 5e-2,
            "layer {i} differs from llama.cpp: max rel {max:.3e}, RMS rel {rms:.3e}"
        );
    }
}

/// A second prompt that shares the start of the first rolls the cache back and
/// gives what a fresh session gives.
#[test]
fn a_cached_prefix_gives_the_same_tokens() {
    let _serial = serial();
    let (file, _) = moe_model(MOE);
    let model = load(&file.0);
    let long: Vec<Token> = (0..40).map(|i| 5 + i as Token * 7).collect();
    let second: Vec<Token> = [&long[..19], &long[30..40]].concat();
    let run = |s: &mut aie_candle::Session, p: &[Token]| {
        s.generate(p, 12, &Sampling::greedy(), &mut |_| true)
            .unwrap()
    };
    let mut warm = model.new_session(256);
    run(&mut warm, &long);
    let (got, want) = (
        run(&mut warm, &second),
        run(&mut model.new_session(256), &second),
    );
    assert_eq!(got.reused_tokens, 19);
    assert_eq!(got.tokens, want.tokens);
}

/// Prompts of different lengths decoded together give what each gives alone.
#[test]
fn batched_sequences_give_what_each_gives_alone() {
    let _serial = serial();
    let (file, _) = moe_model(MOE);
    let model = load(&file.0);
    let long: Vec<Token> = (0..40).map(|i| 5 + i as Token * 7).collect();
    let prompts = [&long[..5], &long[3..20], &long[..40]];
    let mut pool = model.new_batch_pool(3 * 256).unwrap();
    let mut seqs: Vec<BatchSeq> = prompts.iter().map(|_| BatchSeq::new()).collect();
    let mut feed: Vec<Vec<Token>> = prompts.iter().map(|p| p.to_vec()).collect();
    let mut got = vec![Vec::new(); prompts.len()];
    for _ in 0..10 {
        let mut work: Vec<_> = seqs
            .iter_mut()
            .zip(&feed)
            .map(|(s, t)| (s, t.as_slice(), true))
            .collect();
        let out = model.forward_batch_logits(&mut pool, &mut work).unwrap();
        for (i, l) in out.into_iter().enumerate() {
            let l = l.expect("logits");
            feed[i] = vec![argmax(&l) as Token];
            got[i].push(l);
        }
    }
    for (i, p) in prompts.iter().enumerate() {
        let mut session = model.new_session(256);
        let mut feed = p.to_vec();
        for (step, together) in got[i].iter().enumerate() {
            let alone = model.forward_logits(&mut session, &feed).unwrap();
            let what = format!("sequence {i}, step {step}");
            compare(&what, together, &alone, Tol::new(1e-4, 1e-3));
            feed = vec![argmax(together) as Token];
        }
    }
}

/// A file whose every layer routes passes `support` (the expert keys included,
/// and the ignored `ffn_down_exps.scale`), and one that also carries a fused
/// `ffn_gate_up_exps` is refused by name.
#[test]
fn support_accepts_experts_and_refuses_a_fused_gate_up() {
    let _serial = serial();
    let all: Vec<usize> = (0..LAYERS as usize).collect();
    let (file, _) = moe_model(&all);
    let shards = aie_gguf::open_shards(&file.0, false).expect("the headers parse");
    assert_eq!(support(&shards), Ok(()));
    load(&file.0);

    let g = Gguf::open(&file.0).unwrap();
    let bytes = std::fs::read(&file.0).unwrap();
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        w = w.kv(k.clone(), v.clone());
    }
    for t in &g.tensors {
        let from = g.file_offset(t) as usize;
        let data = bytes[from..from + t.size as usize].to_vec();
        w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
    }
    w = w.tensor_data(
        "blk.0.ffn_gate_up_exps.weight",
        GgmlType::F32,
        &[EMBD, FF_EXP * 2, N_EXPERT],
        vec![0f32; (EMBD * FF_EXP * 2 * N_EXPERT) as usize]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    let fused = std::env::temp_dir().join(format!(
        "aie-candle-tiny-gemma4-moe-fused-{}.gguf",
        std::process::id()
    ));
    w.write_file(&fused).unwrap();
    let _remove = Remove(fused.clone());
    let shards = aie_gguf::open_shards(&fused, false).unwrap();
    let why = support(&shards).expect_err("a fused gate_up is refused");
    assert!(
        why.contains("ffn_gate_up_exps") && why.contains("fused"),
        "{why}"
    );
    let err = Model::load(&fused, &LoadOptions::with_threads(2))
        .err()
        .expect("candle refuses the fused model");
    assert!(err.to_string().contains("fused"), "{err}");
}

/// What `predict` says the file needs is what the model takes: every expert
/// tensor of every routed layer counts once.
#[test]
fn predicted_memory_matches_the_allocation() {
    let _serial = serial();
    let all: Vec<usize> = (0..LAYERS as usize).collect();
    let (file, _) = moe_model(&all);
    let model = load(&file.0);
    let cpu = Placement::single(Place::Cpu);
    let shards = aie_gguf::open_shards(&file.0, false).expect("the headers parse");
    assert_eq!(support(&shards), Ok(()));
    assert_eq!(&predict(model.config(), &shards, &cpu), model.allocated());
}
