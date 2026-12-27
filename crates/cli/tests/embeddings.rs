//! Embeddings end to end: the real binary serves a tiny embedding model,
//! made from the checked-in tiny Qwen3, through all three embedding APIs.
//! Needs no pulled model.

#![forbid(unsafe_code)]

use aie_gguf::write::Writer;
use aie_gguf::{Gguf, Value as Kv};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::Duration;

struct Daemon(Child, PathBuf);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = aie_sys::terminate(self.0.id());
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

/// The tiny Qwen3, rewritten at `to` as an embedding model: last-token
/// pooling, and an EOS after every text (Qwen3-Embedding's keys).
fn embedding_model(to: &Path) {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens/tiny-qwen3.gguf");
    let bytes = std::fs::read(&from).unwrap();
    let g = Gguf::open(&from).unwrap();
    let added = [
        ("qwen3.pooling_type", Kv::U32(3)),
        ("tokenizer.ggml.add_eos_token", Kv::Bool(true)),
    ];
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        if !added.iter().any(|(a, _)| *a == k.as_str()) {
            w = w.kv(k.clone(), v.clone());
        }
    }
    for (k, v) in added {
        w = w.kv(k, v);
    }
    for t in &g.tensors {
        let at = usize::try_from(g.file_offset(t)).unwrap();
        let data = bytes[at..at + usize::try_from(t.size).unwrap()].to_vec();
        w = w.tensor_data(t.name.clone(), t.ty, &t.dims, data);
    }
    w.write_file(to).unwrap();
}

async fn post(c: &reqwest::Client, base: &str, path: &str, body: Value) -> (u16, Value) {
    let r = c
        .post(format!("{base}{path}"))
        .json(&body)
        .send()
        .await
        .unwrap();
    let code = r.status().as_u16();
    (code, r.json().await.unwrap_or(Value::Null))
}

async fn loaded(c: &reqwest::Client, base: &str) -> usize {
    let ps = c.get(format!("{base}/api/ps")).send().await.unwrap();
    let ps: Value = ps.json().await.unwrap();
    ps["models"].as_array().unwrap().len()
}

/// A model loaded in RAM: /api/ps and the machine view report what its
/// process holds, not the size of its weights.
async fn memory_is_measured(c: &reqwest::Client, base: &str) {
    let get = |path: &str| {
        let r = c.get(format!("{base}{path}")).send();
        async { r.await.unwrap().json::<Value>().await.unwrap() }
    };
    let ps = get("/api/ps").await;
    let m = &ps["models"][0];
    let u = &m["usage"];
    let n = |v: &Value| v.as_u64().unwrap_or_else(|| panic!("{ps}"));
    assert_eq!(n(&m["size"]), n(&u["gpu"]) + n(&u["ram"]), "{ps}");
    assert_eq!(n(&m["size_vram"]), n(&u["gpu"]), "{ps}");
    assert!(n(&u["ram"]) > 0 && n(&m["size_weights"]) > 0, "{ps}");
    let h = &u["host"];
    assert_eq!(h["source"], "measured", "{ps}");
    assert_eq!(n(&h["bytes"]), n(&u["ram"]), "{ps}");
    let parts = ["weights", "context", "compute", "other"];
    assert_eq!(
        parts.map(|k| n(&h[k])).iter().sum::<u64>(),
        n(&u["ram"]),
        "{ps}"
    );
    assert!(n(&h["weights"]) > 0, "{ps}");

    let v = get("/api/aie/machine").await;
    let held = v["models"][0]["usage"]["ram"].as_u64();
    assert!(held > Some(0), "{v}");
    assert_eq!(v["ram"]["used_by_models"].as_u64(), held, "{v}");
    assert_eq!(v["ram"]["source"], "measured", "{v}");
}

fn floats(v: &Value) -> Vec<f64> {
    let a = v.as_array().unwrap_or_else(|| panic!("not a vector: {v}"));
    a.iter().map(|x| x.as_f64().unwrap()).collect()
}

fn assert_close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-4, "{a:?}\n{b:?}");
    }
}

fn assert_unit(v: &[f64]) {
    let len = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((len - 1.0).abs() < 1e-4, "length {len}");
}

#[tokio::test(flavor = "multi_thread")]
async fn serve_embeddings() {
    let home = std::env::temp_dir().join(format!("aie-e2e-embed-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!(
            "stores = [{:?}]\nn_ctx = 32\nthreads = 2\n",
            home.join("store")
        ),
    )
    .unwrap();
    let path = home.join("tiny-embed.gguf");
    embedding_model(&path);
    let model = path.display().to_string();
    // a port nothing else here takes
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .unwrap()
        .port();
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .arg("serve")
        .env("AIE_HOME", &home)
        .env("AIE_HOST", format!("127.0.0.1:{port}"))
        .env_remove("AIE_API_KEY")
        .spawn()
        .unwrap();
    let _d = Daemon(child, home.clone());
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    for _ in 0..100 {
        if c.get(&base).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    let (code, v) = post(&c, &base, "/api/show", json!({ "model": model })).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["capabilities"], json!(["embedding"]), "{v}");

    // no input only loads it; a num_ctx of 0 is unset (the long text below
    // is cut to the configured context, not to nothing)
    let unset = json!({ "model": model, "options": { "num_ctx": 0 } });
    let (code, v) = post(&c, &base, "/api/embed", unset).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["embeddings"], json!([]), "{v}");
    assert_eq!(loaded(&c, &base).await, 1);
    memory_is_measured(&c, &base).await;

    // a batch, in order, each the same as on its own; an empty string too
    let inputs = json!(["the capital of fibonacci", "experts keep", ""]);
    let (code, v) = post(
        &c,
        &base,
        "/api/embed",
        json!({ "model": model, "input": inputs }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    let batch: Vec<Vec<f64>> = v["embeddings"]
        .as_array()
        .unwrap()
        .iter()
        .map(floats)
        .collect();
    assert_eq!(batch.len(), 3, "{v}");
    batch.iter().for_each(|v| assert_unit(v));
    assert!(v["prompt_eval_count"].as_u64().unwrap() >= 3, "{v}");
    assert!(v["total_duration"].as_u64().unwrap() >= v["load_duration"].as_u64().unwrap());
    let (_, v) = post(
        &c,
        &base,
        "/api/embed",
        json!({ "model": model, "input": "experts keep" }),
    )
    .await;
    assert_close(&floats(&v["embeddings"][0]), &batch[1]);

    // the older endpoint: the same vector
    let (code, v) = post(
        &c,
        &base,
        "/api/embeddings",
        json!({ "model": model, "prompt": "experts keep" }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    assert_close(&floats(&v["embedding"]), &batch[1]);

    // dimensions: the first values, normalized again
    let (code, v) = post(
        &c,
        &base,
        "/v1/embeddings",
        json!({ "model": model, "input": "experts keep", "dimensions": 4 }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    let short = floats(&v["data"][0]["embedding"]);
    assert_eq!(short.len(), 4, "{v}");
    assert_unit(&short);
    let norm = batch[1][..4].iter().map(|x| x * x).sum::<f64>().sqrt();
    let cut: Vec<f64> = batch[1][..4].iter().map(|x| x / norm).collect();
    assert_close(&short, &cut);
    assert_eq!(v["object"], "list");
    assert_eq!(v["data"][0]["object"], "embedding");
    assert_eq!(v["data"][0]["index"], 0);
    assert_eq!(v["usage"]["prompt_tokens"], v["usage"]["total_tokens"]);
    let (code, v) = post(
        &c,
        &base,
        "/api/embed",
        json!({ "model": model, "input": "a", "dimensions": 100000 }),
    )
    .await;
    assert_eq!(code, 400, "{v}");
    assert!(
        v["error"]
            .as_str()
            .unwrap()
            .contains("exceeds embedding length"),
        "{v}"
    );

    // token ids, and base64 of the same values
    let tokens = json!({ "model": model, "input": [[1, 2, 3], [4]] });
    let (code, v) = post(&c, &base, "/v1/embeddings", tokens.clone()).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["usage"]["prompt_tokens"], 4, "{v}");
    let mut encoded = tokens;
    encoded["encoding_format"] = json!("base64");
    let (code, b) = post(&c, &base, "/v1/embeddings", encoded).await;
    assert_eq!(code, 200, "{b}");
    for i in 0..2 {
        let text = b["data"][i]["embedding"].as_str().expect("base64 text");
        // 4 characters for every 3 bytes of f32
        let dim = floats(&v["data"][i]["embedding"]).len();
        assert_eq!(text.len(), (dim * 4).div_ceil(3) * 4);
    }

    // too long for the context: ollama cuts it, OpenAI's and the older
    // ollama endpoint refuse it
    let long = vec![1; 100];
    let (code, v) = post(
        &c,
        &base,
        "/v1/embeddings",
        json!({ "model": model, "input": long }),
    )
    .await;
    assert_eq!(code, 400, "{v}");
    assert_eq!(v["error"]["code"], "context_length_exceeded", "{v}");
    let text = "experts keep ".repeat(100);
    let (code, v) = post(
        &c,
        &base,
        "/api/embed",
        json!({ "model": model, "input": text }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["prompt_eval_count"], 32, "{v}");
    for (path, body) in [
        (
            "/api/embed",
            json!({ "model": model, "input": text, "truncate": false }),
        ),
        ("/api/embeddings", json!({ "model": model, "prompt": text })),
    ] {
        let (code, v) = post(&c, &base, path, body).await;
        assert_eq!(code, 400, "{path}: {v}");
    }

    // generating is refused
    let (code, v) = post(
        &c,
        &base,
        "/api/generate",
        json!({ "model": model, "prompt": "hi" }),
    )
    .await;
    assert_eq!(code, 400, "{v}");

    // the placement view's check plans it for candle, whatever it was sent
    let intent = json!({
        "n_ctx": 32, "layers": [{ "tier": "Ram", "amount": "Rest" }], "subsystems": {},
        "embeddings": null, "output": null, "expert_cache_bytes": 0, "allow_repack": false,
    });
    let (code, v) = post(
        &c,
        &base,
        "/api/aie/placement/apply",
        json!({ "edits": [{ "model": model, "intent": intent }] }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["results"][0]["ok"], true, "{v}");
    let (code, v) = post(
        &c,
        &base,
        "/api/embed",
        json!({ "model": model, "input": "experts keep", "keep_alive": 0 }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    assert_close(&floats(&v["embeddings"][0]), &batch[1]);
    assert_eq!(loaded(&c, &base).await, 0);
}
