//! Prefill and decode speed of a GGUF model on the CPU or on CUDA devices,
//! for comparing the two MoE paths (`--moe one-job` and `--moe per-expert`)
//! and the placements in one binary.
//!
//! ```text
//! cargo run --release -p aie-candle --example bench -- model.gguf \
//!     [--prompt-tokens 64] [--gen 32] [--threads N] [--moe one-job|per-expert] [--rounds 2] \
//!     [--device cpu|cuda:N] [--experts cpu|disk] [--split-gpus] [--model-code own|upstream] [--parity N] \
//!     [--prefill-chunk 512]
//! ```
//!
//! `--prefill-chunk N` (or `AIE_PREFILL_CHUNK_TOKENS`) is the server's
//! `prefill_chunk_tokens`.
//!
//! - `--device cuda:N` runs the whole model on that GPU (needs a build with
//!   `--features cuda`); the default code of the architecture runs unless
//!   `--model-code` says otherwise.
//! - `--experts cpu` (with `--device cuda:N`) is the hybrid placement for big
//!   MoE models, like llama.cpp's `-ot exps=CPU`: everything on the GPU
//!   (attention, norms, KV cache, output head) except the routers and
//!   experts, which stay in RAM and run on the CPU. Our own code only.
//! - `--experts disk` leaves the routed experts in the GGUF file: the
//!   experts each step selects are read with positioned reads, and with
//!   `--expert-cache-mb N` the most recently used ones stay in a cache of
//!   N MiB of RAM (phase 4b; the default 0 is phase 4a: nothing cached).
//!   `--drop-page-cache off` keeps the kernel's page cache of what is read
//!   (the default `on` drops it after each read, so the cache is not
//!   doubled; under a memory cap that can leave memory unused).
//!   On the CPU it is the whole model with experts on
//!   disk; with `--device cuda:N` it is the hybrid placement (attention on the
//!   GPU, routers in RAM, experts on disk). Our own code only. Bench it under
//!   a memory limit (cgroup `memory.max`) smaller than the model to see what
//!   disk-backed experts cost.
//! - `--split-gpus` splits the layers into two halves, the first on `cuda:0`
//!   and the second on `cuda:1` (our own code; embeddings stay in RAM).
//! - `--batch N` decodes `N` sequences (the same prompt length, different
//!   first tokens) together in one forward pass per step and reports the
//!   aggregate decode tokens/s (our own code only).
//! - `--parity N` also generates `N` tokens greedily, then loads the same
//!   file on the CPU with our own code and reports how many of the `N`
//!   tokens are the same.
//!
//! Always build with `--release`. One warm-up round runs first, untimed. The
//! `AIE_CANDLE_MOE` environment variable (`one-job` or `per-expert`) sets
//! `--moe` when the flag is absent. Candle fixes its thread pool at process
//! start from `CANDLE_NUM_THREADS` / `RAYON_NUM_THREADS`: to change the pool
//! set those in the environment (this program cannot, without unsafe code).
//! The count in effect is printed.

use aie_backend::{Model as _, Token};
use aie_candle::{BatchSeq, Config, LoadOptions, Model, ModelCode, MoeMode, Place, Placement};
use std::path::PathBuf;
use std::time::Instant;

struct Args {
    path: PathBuf,
    prompt_tokens: usize,
    gen_tokens: usize,
    threads: Option<usize>,
    moe: MoeMode,
    rounds: usize,
    /// `None`: the CPU.
    cuda: Option<usize>,
    split_gpus: bool,
    /// `--experts cpu`: routers and experts in RAM, the rest on the GPU.
    experts_cpu: bool,
    /// `--experts disk`: the routed experts stay in the file.
    experts_disk: bool,
    code: Option<ModelCode>,
    parity: usize,
    /// `--batch N`: how many sequences to decode together (0: the normal rounds).
    batch: usize,
    /// `--expert-cache-mb N`: RAM for the hot-expert cache, in bytes.
    expert_ram_cache_bytes: u64,
    /// `--drop-page-cache on|off`: `posix_fadvise(DONTNEED)` after each
    /// expert read from disk (default on).
    drop_page_cache: bool,
    /// `--prefill-chunk N`: prompt tokens per forward pass.
    prefill_chunk: usize,
}

fn parse_moe(s: &str) -> Result<MoeMode, String> {
    match s {
        "one-job" => Ok(MoeMode::OneJob),
        "per-expert" => Ok(MoeMode::PerExpert),
        _ => Err(format!("--moe takes one-job or per-expert, not {s:?}")),
    }
}

const USAGE: &str = "usage: bench <gguf> [--prompt-tokens N] [--gen N] [--threads N] [--moe one-job|per-expert] [--rounds N] [--device cpu|cuda:N] [--experts cpu|disk] [--split-gpus] [--model-code own|upstream] [--parity N] [--batch N] [--expert-cache-mb N] [--drop-page-cache on|off] [--prefill-chunk N]";

fn parse_args() -> Result<Args, String> {
    let mut path = None;
    let mut a = Args {
        path: PathBuf::new(),
        prompt_tokens: 64,
        gen_tokens: 32,
        threads: None,
        moe: MoeMode::OneJob,
        rounds: 2,
        cuda: None,
        split_gpus: false,
        experts_cpu: false,
        experts_disk: false,
        code: None,
        parity: 0,
        batch: 0,
        expert_ram_cache_bytes: 0,
        drop_page_cache: true,
        prefill_chunk: aie_candle::DEFAULT_PREFILL_CHUNK,
    };
    if let Ok(v) = std::env::var("AIE_CANDLE_MOE") {
        a.moe = parse_moe(&v)?;
    }
    if let Ok(v) = std::env::var("AIE_PREFILL_CHUNK_TOKENS") {
        a.prefill_chunk = v
            .trim()
            .parse()
            .map_err(|e| format!("AIE_PREFILL_CHUNK_TOKENS: {e}"))?;
    }
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        let num = |s: String| s.parse::<usize>().map_err(|e| format!("{arg}: {e}"));
        match arg.as_str() {
            "--prompt-tokens" => a.prompt_tokens = num(value(&arg)?)?,
            "--gen" => a.gen_tokens = num(value(&arg)?)?,
            "--threads" => a.threads = Some(num(value(&arg)?)?),
            "--rounds" => a.rounds = num(value(&arg)?)?,
            "--moe" => a.moe = parse_moe(&value(&arg)?)?,
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "--batch" => a.batch = num(value(&arg)?)?,
            "--expert-cache-mb" => a.expert_ram_cache_bytes = (num(value(&arg)?)? as u64) << 20,
            "--drop-page-cache" => {
                a.drop_page_cache = match value(&arg)?.as_str() {
                    "on" | "1" | "true" => true,
                    "off" | "0" | "false" => false,
                    v => return Err(format!("--drop-page-cache takes on or off, not {v:?}")),
                }
            }
            "--prefill-chunk" => a.prefill_chunk = num(value(&arg)?)?,
            "--parity" => a.parity = num(value(&arg)?)?,
            "--split-gpus" => a.split_gpus = true,
            "--experts" => match value(&arg)?.as_str() {
                "cpu" => a.experts_cpu = true,
                "disk" => a.experts_disk = true,
                e => return Err(format!("--experts takes cpu or disk, not {e:?}")),
            },
            "--device" => {
                a.cuda = match value(&arg)?.as_str() {
                    "cpu" => None,
                    d => Some(
                        d.strip_prefix("cuda:")
                            .and_then(|n| n.parse().ok())
                            .ok_or(format!("--device takes cpu or cuda:N, not {d:?}"))?,
                    ),
                }
            }
            "--model-code" => {
                a.code = Some(match value(&arg)?.as_str() {
                    "own" => ModelCode::Own,
                    "upstream" => ModelCode::Upstream,
                    c => return Err(format!("--model-code takes own or upstream, not {c:?}")),
                })
            }
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ => path = Some(PathBuf::from(arg)),
        }
    }
    if a.split_gpus && a.cuda.is_some() {
        return Err("--split-gpus and --device are exclusive".into());
    }
    if a.experts_cpu && a.cuda.is_none() {
        return Err("--experts cpu needs --device cuda:N".into());
    }
    if (a.experts_cpu || a.experts_disk) && a.code == Some(ModelCode::Upstream) {
        return Err("--experts runs on our own code: drop --model-code upstream".into());
    }
    if a.experts_cpu && a.experts_disk {
        return Err("--experts takes one of cpu or disk".into());
    }
    aie_candle::check_prefill_chunk(a.prefill_chunk)?;
    a.path = path.ok_or(USAGE)?;
    Ok(a)
}

/// Aggregate decode tokens/s of `n` sequences stepped together, each with
/// its own prompt of the same length (the first token differs, so that the
/// sequences do not all do the same work).
fn batch_round(model: &std::sync::Arc<Model>, prompt: &[Token], n: usize, gen_n: usize) -> f64 {
    // room for the sequence, and for the unused rest of its last block
    let per_seq = prompt.len() + gen_n + 8 + 16;
    let mut pool = model.new_batch_pool_for(n * per_seq, n).expect("pool");
    let mut seqs: Vec<BatchSeq> = (0..n).map(|_| BatchSeq::new()).collect();
    let prompts: Vec<Vec<Token>> = (0..n)
        .map(|i| {
            let mut p = prompt.to_vec();
            p[0] = (p[0] + i as Token) % model.tokenizer().n_vocab() as Token;
            p
        })
        .collect();
    // prefill, all together
    let mut work: Vec<_> = seqs
        .iter_mut()
        .zip(&prompts)
        .map(|(s, p)| (s, p.as_slice(), true))
        .collect();
    let mut next: Vec<Token> = model
        .forward_batch_logits(&mut pool, &mut work)
        .expect("prefill")
        .iter()
        .map(|l| argmax(l.as_ref().expect("logits")))
        .collect();
    let t = Instant::now();
    for _ in 0..gen_n {
        let toks: Vec<[Token; 1]> = next.iter().map(|&t| [t]).collect();
        let mut work: Vec<_> = seqs
            .iter_mut()
            .zip(&toks)
            .map(|(s, t)| (s, t.as_slice(), true))
            .collect();
        let out = model
            .forward_batch_logits(&mut pool, &mut work)
            .expect("decode");
        next = out.iter().map(|l| argmax(l.as_ref().unwrap())).collect();
    }
    (n * gen_n) as f64 / t.elapsed().as_secs_f64()
}

fn argmax(logits: &[f32]) -> Token {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as Token
}

/// A fixed prompt of `n` tokens: one sentence, repeated.
fn prompt(model: &Model, n: usize) -> Vec<Token> {
    let sentence = "The quick brown fox jumps over the lazy dog while the river runs past the old stone mill. ";
    let mut text = String::new();
    loop {
        text.push_str(sentence);
        let t = model.tokenize(&text, true).expect("tokenize");
        if t.len() >= n {
            return t[..n].to_vec();
        }
    }
}

/// (prefill tokens/s, decode tokens/s) of one round.
fn round(model: &std::sync::Arc<Model>, prompt: &[Token], gen_n: usize) -> (f64, f64) {
    let mut session = model.new_session((prompt.len() + gen_n + 8) as u32);
    let t = Instant::now();
    let mut logits = model.forward_logits(&mut session, prompt).expect("prefill");
    let prefill = prompt.len() as f64 / t.elapsed().as_secs_f64();
    let t = Instant::now();
    for _ in 0..gen_n {
        let next = argmax(&logits);
        logits = model.forward_logits(&mut session, &[next]).expect("decode");
    }
    (prefill, gen_n as f64 / t.elapsed().as_secs_f64())
}

/// The first `n` tokens of the greedy continuation of `prompt`.
fn greedy(model: &std::sync::Arc<Model>, prompt: &[Token], n: usize) -> Vec<Token> {
    let mut session = model.new_session((prompt.len() + n + 8) as u32);
    let mut logits = model.forward_logits(&mut session, prompt).expect("prefill");
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let next = argmax(&logits);
        out.push(next);
        logits = model.forward_logits(&mut session, &[next]).expect("decode");
    }
    out
}

/// Layers in two halves: the first on `cuda:0`, the second on `cuda:1`. The
/// embeddings stay in RAM; the output head goes with the last layer.
fn split_placement(path: &std::path::Path) -> Placement {
    let shards = aie_gguf::open_shards(path, true).expect("open the model");
    let n_layer = Config::from_gguf(&shards[0].gguf).expect("config").n_layer;
    let home = |il: usize| Place::Cuda(usize::from(il >= n_layer / 2));
    let last = home(n_layer - 1);
    let mut p = Placement::single(Place::Cpu);
    p.layer_home = (0..n_layer).map(home).collect();
    p.by_tensor.insert("output_norm.weight".into(), last);
    p.by_tensor.insert("output.weight".into(), last);
    p
}

/// Everything on `cuda:n` except the routers and experts, which are in RAM
/// (and the embeddings, which are always in RAM here).
fn hybrid_placement(path: &std::path::Path, n: usize, disk: bool) -> Placement {
    let shards = aie_gguf::open_shards(path, true).expect("open the model");
    let n_layer = Config::from_gguf(&shards[0].gguf).expect("config").n_layer;
    let mut p = Placement::single(Place::Cuda(n));
    p.layer_home = vec![Place::Cuda(n); n_layer];
    p.by_tensor.insert("token_embd.weight".into(), Place::Cpu);
    add_experts(&mut p, n_layer, disk);
    p
}

/// The routers and experts of every layer in RAM, the experts on disk if
/// `disk` says so.
fn add_experts(p: &mut Placement, n_layer: usize, disk: bool) {
    for il in 0..n_layer {
        for t in [
            "ffn_gate_inp",
            "ffn_gate_exps",
            "ffn_up_exps",
            "ffn_down_exps",
        ] {
            p.by_tensor
                .insert(format!("blk.{il}.{t}.weight"), Place::Cpu);
            if disk && t.ends_with("_exps") {
                p.on_disk.insert(format!("blk.{il}.{t}.weight"));
            }
        }
    }
}

/// Everything in RAM except the routed experts, which stay on disk.
fn disk_placement(path: &std::path::Path) -> Placement {
    let shards = aie_gguf::open_shards(path, true).expect("open the model");
    let n_layer = Config::from_gguf(&shards[0].gguf).expect("config").n_layer;
    let mut p = Placement::single(Place::Cpu);
    add_experts(&mut p, n_layer, true);
    p
}

/// The hot-expert cache's counters, when experts are on disk.
fn report_cache(model: &Model) {
    let c = model.expert_cache_stats();
    if model.allocated().disk == 0 {
        return;
    }
    let lookups = (c.hits + c.misses).max(1);
    println!(
        "expert cache: budget {} MiB, holds {} MiB in {} experts; {} hits, {} misses ({:.1}% hit), {} evictions, {} not admitted; read {:.2} GiB in {:.1} s",
        c.budget >> 20,
        c.resident_bytes >> 20,
        c.entries,
        c.hits,
        c.misses,
        100.0 * c.hits as f64 / lookups as f64,
        c.evictions,
        c.rejected,
        c.bytes_read as f64 / (1u64 << 30) as f64,
        c.read_ns as f64 / 1e9
    );
}

fn main() {
    let a = parse_args().unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2);
    });
    let mut opts = LoadOptions {
        threads: a.threads,
        moe: a.moe,
        model_code: a.code,
        expert_ram_cache_bytes: a.expert_ram_cache_bytes,
        drop_page_cache: a.drop_page_cache,
        prefill_chunk_tokens: a.prefill_chunk,
        ..Default::default()
    };
    if a.split_gpus {
        opts.placement = Some(split_placement(&a.path));
    } else if let (Some(n), true) = (a.cuda, a.experts_cpu) {
        opts.placement = Some(hybrid_placement(&a.path, n, false));
        // the hybrid layers run through our own code only
        opts.model_code.get_or_insert(ModelCode::Own);
        // the CUDA device is made from the placement, by `Devices`
    } else if let (Some(n), true) = (a.cuda, a.experts_disk) {
        opts.placement = Some(hybrid_placement(&a.path, n, true));
        opts.model_code.get_or_insert(ModelCode::Own);
    } else if a.experts_disk {
        opts.placement = Some(disk_placement(&a.path));
        opts.model_code.get_or_insert(ModelCode::Own);
    } else if let Some(n) = a.cuda {
        opts.device =
            candle_core::Device::new_cuda(n).expect("CUDA device (a --features cuda build?)");
    }
    let t = Instant::now();
    let model = Model::load(&a.path, &opts).expect("load");
    println!(
        "loaded in {:.1}s; {:?} code; {}; moe {:?}; candle threads {}; prompt {} tokens, generate {}; prefill chunk {}",
        t.elapsed().as_secs_f64(),
        model.model_code(),
        if a.split_gpus {
            "layers split over cuda:0 and cuda:1".to_string()
        } else if a.experts_disk {
            format!(
                "{} with routed experts on disk (cache {} MiB, page cache dropped: {})",
                a.cuda.map_or("cpu".to_string(), |n| format!("cuda:{n}")),
                a.expert_ram_cache_bytes >> 20,
                a.drop_page_cache
            )
        } else if a.experts_cpu {
            format!(
                "cuda:{} with routers and experts in RAM",
                a.cuda.unwrap_or(0)
            )
        } else {
            a.cuda.map_or("cpu".to_string(), |n| format!("cuda:{n}"))
        },
        a.moe,
        candle_core::utils::get_num_threads(),
        a.prompt_tokens,
        a.gen_tokens,
        a.prefill_chunk
    );
    if model.allocated().disk > 0 {
        println!(
            "experts on disk: {:.2} GiB",
            model.allocated().disk as f64 / (1u64 << 30) as f64
        );
    }
    for (place, bytes) in &model.allocated().weights {
        println!(
            "weights on {place}: {:.2} GiB",
            *bytes as f64 / (1u64 << 30) as f64
        );
    }
    let p = prompt(&model, a.prompt_tokens);
    if a.batch > 0 {
        batch_round(&model, &p, a.batch, a.gen_tokens.min(4)); // warm-up
        println!("round  sequences  aggregate decode tok/s");
        for r in 1..=a.rounds {
            let d = batch_round(&model, &p, a.batch, a.gen_tokens);
            println!("{r:>5}  {:>9}  {d:>22.2}", a.batch);
        }
        report_cache(&model);
        return;
    }
    round(&model, &p, a.gen_tokens.min(4)); // warm-up
    println!("round  prefill tok/s  decode tok/s");
    let (mut sp, mut sd) = (0.0, 0.0);
    for r in 1..=a.rounds {
        let (pf, dc) = round(&model, &p, a.gen_tokens);
        println!("{r:>5}  {pf:>13.1}  {dc:>12.2}");
        sp += pf;
        sd += dc;
    }
    let n = a.rounds.max(1) as f64;
    println!(" mean  {:>13.1}  {:>12.2}", sp / n, sd / n);
    report_cache(&model);
    // unless AIE_OWNED_DECODE=0: 0 means the decode figures are candle's path
    #[cfg(feature = "cuda")]
    println!("owned decode steps: {}", aie_candle::owned_decode_steps());

    if a.parity > 0 {
        let got = greedy(&model, &p, a.parity);
        // free the GPU before the CPU copy is loaded
        drop(model);
        let cpu = Model::load(
            &a.path,
            &LoadOptions {
                threads: a.threads,
                model_code: Some(ModelCode::Own),
                ..Default::default()
            },
        )
        .expect("load on the CPU");
        let want = greedy(&cpu, &p, a.parity);
        let same = got.iter().zip(&want).take_while(|(g, w)| g == w).count();
        println!(
            "parity with the CPU: first {same} of {} greedy tokens agree{}",
            a.parity,
            if same == a.parity { " (all)" } else { "" }
        );
    }
}
