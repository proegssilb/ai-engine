//! The real binary end to end: `ai-engine serve` starts workers for requests
//! through the ollama and OpenAI APIs, placement can be set and is verified.
//! Needs Qwen3-0.6B Q8_0 pulled into ~/aie-store (or AIE_TEST_STORE); skips
//! otherwise.

#![forbid(unsafe_code)]

use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::time::Duration;

const MODEL: &str = "hf.co/Qwen/Qwen3-0.6B-GGUF";

struct Daemon(Child, PathBuf);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = aie_sys::terminate(self.0.id());
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

fn store() -> Option<PathBuf> {
    let s = std::env::var_os("AIE_TEST_STORE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap()).join("aie-store"));
    s.join("manifests/hf.co/Qwen/Qwen3-0.6B-GGUF/Q8_0.json")
        .exists()
        .then_some(s)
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

#[tokio::test(flavor = "multi_thread")]
async fn add_list_remove_local() {
    let home = std::env::temp_dir().join(format!("aie-e2e-add-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let store = home.join("store");
    std::fs::write(
        home.join("config.toml"),
        format!("stores = [{:?}]\n", store),
    )
    .unwrap();
    let port = 40000 + (std::process::id() % 10000) as u16;
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .arg("serve")
        .env("AIE_HOME", &home)
        .env("AIE_HOST", format!("127.0.0.1:{port}"))
        .spawn()
        .unwrap();
    let _d = Daemon(child, home.clone());
    let c = reqwest::Client::new();
    for _ in 0..100 {
        if c.get(&base).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // The user's own file: a copy of a header fixture.
    let src_dir = home.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    let src = src_dir.join("my-model-Q4_K_M.gguf");
    std::fs::copy(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/qwen3-8b-q4_k_m.header.gguf"),
        &src,
    )
    .unwrap();
    let bytes = std::fs::metadata(&src).unwrap().len();

    let cli = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
            .args(args)
            .env("AIE_HOST", &base)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ai-engine {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    // `add` registers the file under the name it was given...
    let out = cli(&[
        "add",
        src.to_str().unwrap(),
        "--name",
        "local-qwen",
        "--store",
        store.to_str().unwrap(),
    ]);
    assert!(out.contains("added local-qwen"), "{out}");

    // ...shows up in `list` and /api/tags, with the file's size...
    assert!(cli(&["list"]).contains("local-qwen"));
    let tags: Value = c
        .get(format!("{base}/api/tags"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let models = tags["models"].as_array().unwrap();
    assert_eq!(models.len(), 1, "{tags}");
    assert_eq!(models[0]["name"].as_str().unwrap(), "local-qwen");
    assert_eq!(models[0]["size"].as_u64().unwrap(), bytes);

    // ...and resolves like any other model.
    let (code, _) = post(&c, &base, "/api/show", json!({ "model": "local-qwen" })).await;
    assert_eq!(code, 200);

    // `rm` removes it from the store but never touches the user's file.
    assert!(cli(&["rm", "local-qwen"]).contains("deleted local-qwen"));
    assert!(!cli(&["list"]).contains("local-qwen"));
    let tags: Value = c
        .get(format!("{base}/api/tags"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(tags["models"].as_array().unwrap().len(), 0, "{tags}");
    assert_eq!(std::fs::metadata(&src).unwrap().len(), bytes, "source kept");
}

#[tokio::test(flavor = "multi_thread")]
async fn serve_load_chat_place() {
    let Some(store) = store() else {
        eprintln!("skipping: Qwen3-0.6B not in the test store");
        return;
    };
    let home = std::env::temp_dir().join(format!("aie-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!(
            "stores = [{:?}, {:?}]\nn_ctx = 2048\nthreads = 4\n",
            store,
            home.join("store2")
        ),
    )
    .unwrap();
    let port = 20000 + (std::process::id() % 20000) as u16;
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .arg("serve")
        .env("AIE_HOME", &home)
        .env("AIE_HOST", format!("127.0.0.1:{port}"))
        .spawn()
        .unwrap();
    let _d = Daemon(child, home.clone());
    let c = reqwest::Client::new();
    for _ in 0..100 {
        if c.get(&base).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // ollama chat, non-streaming: loads the model with llama.cpp's fit
    let (code, v) = post(&c, &base, "/api/chat", json!({
        "model": MODEL, "stream": false,
        "messages": [{ "role": "user", "content": "What is 2+2? Reply with the number only. /no_think" }],
        "options": { "temperature": 0, "num_predict": 30 }
    })).await;
    assert_eq!(code, 200, "{v}");
    assert!(
        v["message"]["content"].as_str().unwrap().contains('4'),
        "{v}"
    );
    assert_eq!(v["done"], true);

    // OpenAI chat
    let (code, v) = post(
        &c,
        &base,
        "/v1/chat/completions",
        json!({
            "model": MODEL, "messages": [{ "role": "user", "content": "Say hello. /no_think" }],
            "temperature": 0, "max_tokens": 5
        }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 5);

    // placement: auto, verified
    let p: Value = c
        .get(format!("{base}/api/aie/placement?model={MODEL}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(p["loaded"]["misplaced"], 0, "{p}");
    assert!(p["intent"].is_null());

    // save an intent (layers pinned in RAM, half the FFN on disk), reload, verify
    let intent = json!({
        "n_ctx": 2048, "layers": [{ "tier": "Ram", "amount": "Rest" }],
        "subsystems": { "DenseFfn": [{ "tier": "Ram", "amount": { "Fraction": 0.5 } }, { "tier": "Disk", "amount": "Rest" }] },
        "embeddings": null, "output": null, "expert_cache_bytes": 0, "allow_repack": false
    });
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": MODEL, "intent": intent, "reload": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let (code, _) = post(
        &c,
        &base,
        "/api/generate",
        json!({ "model": MODEL, "prompt": "Hi", "stream": false, "options": { "num_predict": 3 } }),
    )
    .await;
    assert_eq!(code, 200);
    let p: Value = c
        .get(format!("{base}/api/aie/placement?model={MODEL}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(p["loaded"]["misplaced"], 0, "{p}");
    let ffn = &p["loaded"]["planned"]["dense ffn"];
    assert!(
        ffn["ram"].as_u64().unwrap() > 0 && ffn["disk"].as_u64().unwrap() > 0,
        "{ffn}"
    );
    assert!(p["loaded"]["planned"]["attention"]["ram"].as_u64().unwrap() > 0);

    // live stats: the requests above are counted; the disk-tier FFN half
    // was just read, so it's in RAM
    let stats: Value = c
        .get(format!("{base}/api/aie/placement?model={MODEL}"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let s = &stats["loaded"]["stats"];
    assert!(
        s["requests"].as_u64().unwrap() >= 1 && s["completion_tokens"].as_u64().unwrap() >= 1,
        "{s}"
    );
    assert!(s["disk_tier_bytes"].as_u64().unwrap() > 0, "{s}");
    assert!(s["disk_tier_resident"].as_u64().unwrap() > 0, "{s}");
    // the RAM tier reports whether it's held and by what
    let rt = &s["ram_tier"];
    assert!(rt["bytes"].as_u64().unwrap() > 0, "{rt}");
    assert!(
        rt["held"].is_boolean() && rt["mechanisms"].as_array().is_some_and(|m| !m.is_empty()),
        "{rt}"
    );
    if rt["held_by_os"] == false {
        assert!(!rt["fixes"].as_array().unwrap().is_empty(), "{rt}");
    }

    // the host side: pinned to socket 0's CPUs, and measured
    let host = &stats["loaded"]["host"];
    assert_eq!(host["node"], 0, "{host}");
    assert_eq!(host["threads"], 4, "{host}"); // from config.toml
    assert_eq!(host["affinity"]["on_node"], true, "{host}");
    assert_eq!(host["affinity"]["nodes"], json!([0]), "{host}");
    assert!(host["affinity"]["cpus"].as_u64().unwrap() >= 1, "{host}");
    assert!(host["policy"]["mode"].is_string(), "{host}");
    assert_eq!(host["sockets"], 1, "{host}");
    assert!(host["problems"].as_array().unwrap().is_empty(), "{host}");
    let by_node = host["ram_tier_by_node"].as_object().unwrap();
    assert!(
        by_node.keys().all(|k| k == "0") && by_node.values().all(|v| v.as_u64().unwrap() > 0),
        "{host}"
    );
    assert!(host["memory_by_node"]["0"].as_u64().unwrap() > 0, "{host}");
    // the machine view carries it per model
    let m: Value = c
        .get(format!("{base}/api/aie/machine"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(m["models"][0]["host"]["node"], 0, "{m}");
    // a socket this machine doesn't have is refused before it's saved
    let mut other = intent.clone();
    other["host_node"] = json!(1);
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": MODEL, "intent": other }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 400);
    let msg = r.text().await.unwrap();
    assert!(msg.contains("socket 1 doesn't exist"), "{msg}");
    // socket 0 is fine
    other["host_node"] = json!(0);
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": MODEL, "intent": other }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);

    // a placement that can't work is refused before it's saved
    let bad = json!({ "n_ctx": 2048, "layers": [{ "tier": "Disk", "amount": "Rest" }], "subsystems": {}, "embeddings": null, "output": null, "expert_cache_bytes": 0, "allow_repack": false });
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": MODEL, "intent": bad }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 400);

    // `ai-engine run MODEL PROMPT`: one streamed reply on stdout, token stats on stderr
    let host = format!("127.0.0.1:{port}");
    let out = tokio::task::spawn_blocking({
        let host = host.clone();
        move || {
            Command::new(env!("CARGO_BIN_EXE_ai-engine"))
                .args(["run", MODEL, "Say hi."])
                .env("AIE_HOST", host)
                .output()
                .unwrap()
        }
    })
    .await
    .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.stdout.is_empty(), "no reply on stdout");
    assert!(String::from_utf8_lossy(&out.stderr).contains("tok/s"));
    // an unknown model is an error with the daemon's message and a non-zero exit
    let bad = tokio::task::spawn_blocking(move || {
        Command::new(env!("CARGO_BIN_EXE_ai-engine"))
            .args(["run", "hf.co/nobody/nothing-GGUF", "hi"])
            .env("AIE_HOST", host)
            .output()
            .unwrap()
    })
    .await
    .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("error:"));

    // keep_alive 0 unloads after the request
    post(&c, &base, "/api/generate", json!({ "model": MODEL, "prompt": "Hi", "stream": false, "keep_alive": 0, "options": { "num_predict": 1 } })).await;
    tokio::time::sleep(Duration::from_secs(2)).await;
    let ps: Value = c
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ps["models"].as_array().unwrap().len(), 0, "{ps}");

    // the machine view: devices from the probe subprocess, the store's disk
    let m: Value = c
        .get(format!("{base}/api/aie/machine"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        m["devices"].as_array().is_some_and(|d| !d.is_empty()),
        "{m}"
    );
    assert!(
        m["ram"]["total"].as_u64().unwrap() > 0 && m["disk"]["total"].as_u64().unwrap() > 0,
        "{m}"
    );

    // two stores: both disks shown; pulling into one that isn't configured is refused
    assert_eq!(m["disks"].as_array().unwrap().len(), 2, "{m}");
    let (code, v) = post(
        &c,
        &base,
        "/api/pull",
        json!({ "model": "hf.co/a/b:Q4_K_M", "store": "/nowhere", "stream": false }),
    )
    .await;
    assert_eq!(code, 400, "{v}");

    // unknown models are a clean 404
    let (code, v) = post(&c, &base, "/api/chat", json!({ "model": "hf.co/nobody/nothing:Q4_K_M", "messages": [{ "role": "user", "content": "x" }] })).await;
    assert_eq!(code, 404, "{v}");
}
