//! A dropped batcher gives its GPU memory back. Needs a GPU, and a build with
//! the `cuda` feature; skips itself without a GPU.
#![cfg(feature = "cuda")]

mod common;

use aie_backend::{Engine, Request, Sampling, Token};
use aie_candle::{BatchOptions, Devices, LoadOptions, Model, ModelCode, Place, Placement};
use candle_core::Device;
use common::{Kind, Remove, serial, tiny};
use std::sync::{Arc, atomic::AtomicBool, mpsc};
use std::time::{Duration, Instant};

/// cudarc keeps the error of a free that failed in a drop, for whoever asks
/// next (`check_err`).
fn stop_and_check(run_a_request: bool) {
    let device = match Device::new_cuda(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("no CUDA device, skipped: {e}");
            return;
        }
    };
    let Some(path) = tiny(Kind::Qwen3Moe, Kind::Qwen3Moe.default_vocab()) else {
        return;
    };
    let _remove = Remove(path.clone());
    let devices = Devices::new();
    devices.insert(Place::Cuda(0), device.clone());
    let opts = LoadOptions {
        model_code: Some(ModelCode::Own),
        placement: Some(Placement::single(Place::Cuda(0))),
        devices,
        ..LoadOptions::with_threads(2)
    };
    let model = Model::load(&path, &opts).expect("tiny model loads");
    let context = device.as_cuda_device().unwrap().cuda_stream();
    let context = context.context();
    let engine = model
        .batcher(BatchOptions {
            max_batch: 2,
            kv_tokens: 512,
            n_ctx: 256,
            ..BatchOptions::default()
        })
        .unwrap();
    if run_a_request {
        let (tx, rx) = mpsc::channel();
        engine
            .submit(Request {
                prompt: (3..13).map(|t| t as Token).collect(),
                spans: Vec::new(),
                max_tokens: 4,
                sampling: Sampling::greedy(),
                constraint: None,
                cache_key: Some(1),
                retain: true,
                cancel: Arc::new(AtomicBool::new(false)),
                on_token: Box::new(|_| true),
                done: Box::new(move |r| tx.send(r).unwrap()),
            })
            .unwrap();
        let reply = rx.recv_timeout(Duration::from_secs(120)).unwrap();
        assert_eq!(reply.unwrap().tokens.len(), 4);
    }
    context.check_err().expect("no error before the drop");

    drop(engine);
    // the thread lets go of the model first, then of its pool
    let until = Instant::now() + Duration::from_secs(60);
    while Arc::strong_count(&model) > 1 {
        assert!(Instant::now() < until, "the scheduler thread didn't exit");
        std::thread::sleep(Duration::from_millis(10));
    }
    let until = Instant::now() + Duration::from_secs(2);
    while Instant::now() < until {
        context.check_err().expect("the pool's memory is freed");
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn an_unused_batcher_frees_its_pool() {
    let _serial = serial();
    stop_and_check(false);
}

#[test]
fn a_used_batcher_frees_its_pool() {
    let _serial = serial();
    stop_and_check(true);
}
