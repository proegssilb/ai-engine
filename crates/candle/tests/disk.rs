//! Routed experts streamed from the GGUF file (phase 4a): the same logits as
//! experts in RAM, for one token and for batched steps, whole and split files,
//! and memory accounting that counts them as disk. Tiny `qwen3moe` models on
//! the CPU; no llama.cpp is run (only its test vocabularies are read).

mod common;

use aie_backend::Token;
use aie_candle::{
    BatchSeq, Config, Devices, LoadOptions, Model, ModelCode, Place, Placement, disk_scratch_bytes,
};
use common::{Kind, Remove, Tweak, serial, tiny_with};
use std::path::Path;
use std::sync::Arc;

const PROMPT: &str = "The capital of France is a city that many people visit";

fn make(split: Option<u32>) -> Option<Remove> {
    let tweak = Tweak {
        split,
        ..Default::default()
    };
    tiny_with(Kind::Qwen3Moe, Kind::Qwen3Moe.default_vocab(), &tweak).map(Remove)
}

fn load(path: &Path, placement: Option<Placement>) -> Result<Arc<Model>, String> {
    load_cached(path, placement, 0)
}

fn load_cached(
    path: &Path,
    placement: Option<Placement>,
    expert_ram_cache_bytes: u64,
) -> Result<Arc<Model>, String> {
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        expert_ram_cache_bytes,
        placement,
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    Model::load(path, &opts).map_err(|e| e.to_string())
}

/// Experts of the layers `on_disk` selects (all stacks of each) on disk.
fn with_disk(cfg: &Config, on_disk: impl Fn(usize) -> bool) -> Placement {
    let mut p = Placement::single(Place::Cpu);
    for il in (0..cfg.n_layer).filter(|il| on_disk(*il)) {
        for n in ["gate", "up", "down"] {
            p.on_disk.insert(format!("blk.{il}.ffn_{n}_exps.weight"));
        }
    }
    p
}

/// Logits after the prompt and three more tokens, one by one.
fn logits(model: &Arc<Model>) -> Vec<Vec<f32>> {
    use aie_backend::Model as _;
    let prompt = model.tokenize(PROMPT, true).unwrap();
    let mut session = model.new_session(256);
    let mut out = vec![model.forward_logits(&mut session, &prompt).unwrap()];
    for t in [3, 5, 7] {
        out.push(model.forward_logits(&mut session, &[t as Token]).unwrap());
    }
    out
}

/// Batched steps: three sequences prefill together, then decode together
/// (one of them joins late, so a prefill chunk sits beside decoding rows).
fn batched(model: &Arc<Model>) -> Vec<Vec<f32>> {
    let v = model.tokenizer().n_vocab();
    let prompt = |n: usize, salt: usize| -> Vec<Token> {
        (0..n)
            .map(|i| ((i * 7 + salt * 13 + 3) % v) as Token)
            .collect()
    };
    let mut pool = model.new_batch_pool(3 * 256).unwrap();
    let mut seqs = [BatchSeq::new(), BatchSeq::new(), BatchSeq::new()];
    let mut all = vec![];
    let mut feeds: Vec<[Option<Vec<Token>>; 3]> =
        vec![[Some(prompt(5, 0)), Some(prompt(17, 1)), None]];
    for r in 0..4i32 {
        feeds.push([
            Some(vec![3 + r]),
            Some(vec![5 + r]),
            (r == 1).then(|| prompt(9, 2)),
        ]);
    }
    for feed in feeds {
        let mut work: Vec<_> = seqs
            .iter_mut()
            .zip(&feed)
            .filter_map(|(s, t)| t.as_ref().map(|t| (s, t.as_slice(), true)))
            .collect();
        for l in model.forward_batch_logits(&mut pool, &mut work).unwrap() {
            all.push(l.expect("logits"));
        }
    }
    all
}

#[test]
fn experts_on_disk_give_the_same_logits_as_in_ram() {
    let _serial = serial();
    let Some(file) = make(None) else { return };
    let ram = load(&file.0, None).unwrap();
    let cfg = ram.config().clone();
    let (want, want_batched) = (logits(&ram), batched(&ram));
    // every layer, then only the first
    for (name, all) in [("all", true), ("first", false)] {
        let p = with_disk(&cfg, |il| all || il == 0);
        let model = load(&file.0, Some(p)).unwrap();
        assert_eq!(logits(&model), want, "{name}: one session");
        assert_eq!(batched(&model), want_batched, "{name}: batched");
    }
}

#[test]
fn experts_on_disk_work_in_split_files() {
    let _serial = serial();
    let (Some(whole), Some(split)) = (make(None), make(Some(4))) else {
        return;
    };
    let ram = load(&whole.0, None).unwrap();
    let want = logits(&ram);
    let p = with_disk(ram.config(), |_| true);
    let model = load(&split.0, Some(p)).unwrap();
    assert_eq!(logits(&model), want);
}

#[test]
fn experts_on_disk_are_counted_as_disk_and_the_dry_run_agrees() {
    let _serial = serial();
    let Some(file) = make(Some(2)) else { return };
    let ram = load(&file.0, None).unwrap();
    let cfg = ram.config().clone();
    let shards = aie_gguf::open_shards(&file.0, true).unwrap();
    let exps: u64 = shards
        .iter()
        .flat_map(|s| &s.gguf.tensors)
        .filter(|t| t.name.contains("_exps."))
        .map(|t| t.size)
        .sum();
    assert!(exps > 0);
    let p = with_disk(&cfg, |_| true);
    let model = load(&file.0, Some(p.clone())).unwrap();
    let a = model.allocated();
    let r = ram.allocated();
    assert_eq!(a.disk, exps);
    assert_eq!(r.disk, 0);
    // the experts are in no place: RAM holds exactly what the all-RAM model
    // holds, less the experts
    assert_eq!(a.weights[&Place::Cpu] + exps, r.weights[&Place::Cpu]);
    assert_eq!(&aie_candle::predict(&cfg, &shards, &p), a);
    // reading them needs scratch, in proportion to what a step selects
    assert_eq!(disk_scratch_bytes(&cfg, r, 512), 0);
    let per_expert = a.disk_expert_bytes();
    assert_eq!(per_expert, exps / (cfg.n_layer * cfg.n_expert) as u64);
    // 512 rows select every expert of a tiny layer
    let selected = cfg.n_expert as u64;
    assert_eq!(disk_scratch_bytes(&cfg, a, 512), 2 * selected * per_expert);
    // one layer on disk: only that layer's bytes
    let one = load(&file.0, Some(with_disk(&cfg, |il| il == 1))).unwrap();
    assert_eq!(one.allocated().disk, exps / cfg.n_layer as u64);
}

#[test]
fn only_expert_stacks_can_be_on_disk() {
    let _serial = serial();
    let Some(file) = make(None) else { return };
    let cfg = load(&file.0, None).unwrap().config().clone();
    for name in [
        "blk.0.attn_q.weight",
        "blk.0.ffn_gate_inp.weight",
        "token_embd.weight",
    ] {
        let mut p = with_disk(&cfg, |_| false);
        p.on_disk.insert(name.into());
        let e = load(&file.0, Some(p)).err().expect("refused");
        assert!(
            e.contains(name) && e.contains("only the routed experts"),
            "{e}"
        );
    }
    // a layer with one stack on disk and the others not
    let mut p = with_disk(&cfg, |_| false);
    p.on_disk.insert("blk.0.ffn_up_exps.weight".into());
    let e = load(&file.0, Some(p)).err().expect("refused");
    assert!(e.contains("on disk or all in memory"), "{e}");
    // the upstream model code cannot stream
    let opts = LoadOptions {
        model_code: Some(ModelCode::Upstream),
        placement: Some(with_disk(&cfg, |_| true)),
        devices: Devices::all_cpu(),
        ..LoadOptions::with_threads(2)
    };
    assert!(Model::load(&file.0, &opts).is_err());
}

#[test]
fn the_expert_cache_never_changes_the_logits_and_serves_repeats() {
    let _serial = serial();
    let Some(file) = make(None) else { return };
    let ram = load(&file.0, None).unwrap();
    let cfg = ram.config().clone();
    let (want, want_batched) = (logits(&ram), batched(&ram));
    let p = with_disk(&cfg, |_| true);
    let one_expert = load(&file.0, Some(p.clone()))
        .unwrap()
        .allocated()
        .disk_expert_bytes();
    let all = load(&file.0, Some(p.clone())).unwrap().allocated().disk;
    // none, a few experts, all of them, more than all
    for budget in [0, 3 * one_expert, all / 2, all, 4 * all] {
        let model = load_cached(&file.0, Some(p.clone()), budget).unwrap();
        assert_eq!(logits(&model), want, "budget {budget}: one session");
        assert_eq!(batched(&model), want_batched, "budget {budget}: batched");
        let s = model.expert_cache_stats();
        assert_eq!(s.budget, budget);
        assert!(s.resident_bytes <= budget, "budget {budget}: {s:?}");
        assert!(s.misses > 0, "{s:?}");
        if budget == 0 {
            assert_eq!((s.hits, s.entries), (0, 0));
        }
    }
    // the same prompt twice, a cache that holds everything: the second run
    // reads nothing
    let model = load_cached(&file.0, Some(p), 4 * all).unwrap();
    assert_eq!(logits(&model), want);
    let first = model.expert_cache_stats();
    assert_eq!(logits(&model), want);
    let second = model.expert_cache_stats();
    assert_eq!(
        second.bytes_read, first.bytes_read,
        "nothing was read again"
    );
    assert_eq!(second.misses, first.misses);
    assert!(second.hits > first.hits);
    assert_eq!(second.evictions, 0);
}

/// Reads on the reader threads, with and without `fadvise`, with one thread
/// or several: the logits do not change.
#[test]
fn reader_threads_and_fadvise_never_change_the_logits() {
    let _serial = serial();
    let Some(file) = make(None) else { return };
    let ram = load(&file.0, None).unwrap();
    let want = logits(&ram);
    let p = with_disk(ram.config(), |_| true);
    for (drop_page_cache, reader_threads, budget) in [
        (true, 1, 0),
        (false, 1, 0),
        (true, 4, 1 << 30),
        (false, 0, 1 << 30),
    ] {
        let opts = LoadOptions {
            model_code: Some(ModelCode::Own),
            expert_ram_cache_bytes: budget,
            drop_page_cache,
            reader_threads,
            placement: Some(p.clone()),
            devices: Devices::all_cpu(),
            ..LoadOptions::with_threads(2)
        };
        let model = Model::load(&file.0, &opts).unwrap();
        assert_eq!(
            logits(&model),
            want,
            "fadvise {drop_page_cache}, {reader_threads} readers, budget {budget}"
        );
    }
}

#[test]
fn fadvise_is_on_by_default() {
    assert!(LoadOptions::default().drop_page_cache);
    assert_eq!(LoadOptions::default().expert_ram_cache_bytes, 0);
}
