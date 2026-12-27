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
        // this test runs without keys, whatever the developer's shell has
        .env_remove("AIE_API_KEY")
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

    // ollama compatibility: the file's quant label, the template's
    // capabilities, and an ollama version clients accept
    let (code, v) = post(&c, &base, "/api/show", json!({ "model": MODEL })).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["details"]["quantization_level"], "Q8_0", "{v}");
    // Qwen3's template has tool calls and thinking, both served (#11)
    assert_eq!(
        v["capabilities"],
        json!(["completion", "tools", "thinking"])
    );
    let ver: Value = c
        .get(format!("{base}/api/version"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    // exactly the ollama release whose API shapes are followed (0.9.0:
    // `think`), as a plain x.y.z that clients' version checks can parse
    assert_eq!(ver["version"], "0.9.0", "{ver}");
    let parts: Vec<u32> = ver["version"]
        .as_str()
        .unwrap()
        .split('.')
        .map(|p| p.parse().unwrap())
        .collect();
    assert_eq!(parts.len(), 3, "{ver}");
    assert_eq!(ver["aie_version"], env!("CARGO_PKG_VERSION"), "{ver}");

    // The worker log keeps llama.cpp's load lines after a successful load
    // (issue #12): buffer sizes per device, KV cache, compute buffers.
    // Only this model's log: logs/<model name with / and : replaced>.log.
    let log_path = std::fs::read_dir(home.join("logs"))
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.to_string_lossy().contains("Qwen3-0.6B-GGUF"))
        .expect("no worker log for the model");
    let logs = std::fs::read_to_string(&log_path).unwrap();
    for needle in ["model buffer size", "KV buffer size", "compute buffer size"] {
        assert!(
            logs.contains(needle),
            "{needle:?} not in the worker log:\n{logs}"
        );
    }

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

    // tools and thinking go through the model's own template (#11)
    let tools = json!([{ "type": "function", "function": {
        "name": "read_file", "description": "Read a file from disk",
        "parameters": { "type": "object", "properties": { "path": { "type": "string" } }, "required": ["path"] } } }]);
    let (code, v) = post(
        &c,
        &base,
        "/v1/chat/completions",
        json!({
            "model": MODEL, "temperature": 0, "max_tokens": 200, "reasoning_effort": "none", "tools": tools,
            "messages": [{ "role": "user", "content": "Show me what is in src/main.rs" }]
        }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
    let call = &v["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "read_file", "{v}");
    let args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["path"], "src/main.rs", "{v}");
    // thinking comes back separately, not mixed into the answer
    let (code, v) = post(
        &c,
        &base,
        "/v1/chat/completions",
        json!({
            "model": MODEL, "temperature": 0, "max_tokens": 400,
            "messages": [{ "role": "user", "content": "What is 2+2? Answer with the number." }]
        }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    let m = &v["choices"][0]["message"];
    assert!(
        !m["reasoning_content"].as_str().unwrap_or("").is_empty(),
        "{v}"
    );
    assert!(!m["content"].as_str().unwrap().contains("<think>"), "{v}");
    // more than one choice isn't supported: say so instead of returning one
    let (code, v) = post(
        &c,
        &base,
        "/v1/chat/completions",
        json!({ "model": MODEL, "n": 2, "messages": [{ "role": "user", "content": "Hi" }] }),
    )
    .await;
    assert_eq!(code, 400, "{v}");
    assert!(
        v["error"]["message"].as_str().unwrap().contains("n = 2"),
        "{v}"
    );
    // a negative n and a malformed stop get the same 400
    for bad in [
        json!({ "n": -1 }),
        json!({ "stop": 5 }),
        json!({ "stop": [1] }),
    ] {
        let mut req = json!({ "model": MODEL, "messages": [{ "role": "user", "content": "Hi" }] });
        req.as_object_mut()
            .unwrap()
            .extend(bad.as_object().unwrap().clone());
        let (code, v) = post(&c, &base, "/v1/chat/completions", req).await;
        assert_eq!(code, 400, "{bad}: {v}");
    }

    // A prompt longer than the context (2048) is the client's error, with
    // OpenAI's code, and is refused before a stream starts (issue #13).
    let long = "hello ".repeat(3000);
    let overflow = json!({ "model": MODEL, "messages": [{ "role": "user", "content": long }] });
    let (code, v) = post(&c, &base, "/v1/chat/completions", overflow.clone()).await;
    assert_eq!(code, 400, "{v}");
    assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
    assert_eq!(v["error"]["code"], "context_length_exceeded", "{v}");
    let mut streaming = overflow;
    streaming["stream"] = json!(true);
    let (code, v) = post(&c, &base, "/v1/chat/completions", streaming).await;
    assert_eq!(code, 400, "{v}");
    assert_eq!(v["error"]["code"], "context_length_exceeded", "{v}");
    let (code, v) = post(
        &c,
        &base,
        "/api/generate",
        json!({ "model": MODEL, "prompt": long, "stream": false }),
    )
    .await;
    assert_eq!(code, 400, "{v}");
    assert!(
        v["error"].as_str().unwrap().contains("context is 2048"),
        "{v}"
    );
    // keep_alive 0 still unloads the model when the request is refused.
    let (code, _) = post(
        &c,
        &base,
        "/api/generate",
        json!({ "model": MODEL, "prompt": long, "stream": false, "keep_alive": 0 }),
    )
    .await;
    assert_eq!(code, 400);
    // Unloaded before the answer, not later by the 5-second idle reaper.
    let ps: Value = c
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        ps["models"],
        json!([]),
        "keep_alive 0 left the model loaded after a refused request"
    );
    // Load it again for the placement checks below.
    let (code, v) = post(&c, &base, "/v1/chat/completions", json!({
        "model": MODEL, "messages": [{ "role": "user", "content": "Hi /no_think" }], "max_tokens": 1
    })).await;
    assert_eq!(code, 200, "{v}");

    // Requests to a busy copy wait their turn, and ps says how many (#19).
    let slow = json!({ "model": MODEL, "prompt": "Count to one hundred.", "stream": false,
        "options": { "num_predict": 64, "temperature": 0 } });
    let jobs: Vec<_> = (0..2)
        .map(|_| {
            let (c, base, body) = (c.clone(), base.clone(), slow.clone());
            tokio::spawn(async move { post(&c, &base, "/api/generate", body).await })
        })
        .collect();
    let mut seen = 0;
    for _ in 0..200 {
        let ps: Value = c
            .get(format!("{base}/api/ps"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        seen = seen.max(ps["models"][0]["queued"].as_u64().unwrap_or(0));
        if seen > 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(seen, 1, "the second request never showed as queued");
    for j in jobs {
        let (code, v) = j.await.unwrap();
        assert_eq!(code, 200, "{v}");
    }
    let ps: Value = c
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ps["models"][0]["queued"], 0, "{ps}");
    // memory is what the process holds, not the size of the weights
    let m = &ps["models"][0];
    let (gpu, ram) = (&m["usage"]["gpu"], &m["usage"]["ram"]);
    assert!(ram.as_u64() > Some(0), "{ps}");
    assert_eq!(
        m["size"].as_u64(),
        gpu.as_u64().zip(ram.as_u64()).map(|(g, r)| g + r),
        "{ps}"
    );
    assert_eq!(m["usage"]["host"]["source"], "measured", "{ps}");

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
    assert_eq!(p["loaded"]["plan_measured"], true, "{p}");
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
    assert_eq!(p["loaded"]["plan_measured"], false, "{p}");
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

    // structured output (#63, #64): bad requests are refused, and llama.cpp,
    // which this server runs, says it can't rather than ignore the field
    for (path, body) in [
        (
            "/api/generate",
            json!({ "model": MODEL, "prompt": "Hi", "format": "yaml" }),
        ),
        (
            "/api/generate",
            json!({ "model": MODEL, "prompt": "Hi", "format": "json" }),
        ),
        (
            "/api/chat",
            json!({ "model": MODEL, "messages": [{ "role": "user", "content": "Hi" }], "format": { "type": "nope" } }),
        ),
        (
            "/v1/chat/completions",
            json!({ "model": MODEL, "messages": [{ "role": "user", "content": "Hi" }], "response_format": { "type": "json_object" } }),
        ),
    ] {
        let (code, v) = post(&c, &base, path, body).await;
        assert_eq!(code, 400, "{path}: {v}");
    }

    // two copies (#17): requests side by side each get one
    let mut two = other.clone();
    two["copies"] = json!({ "count": 2 });
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": MODEL, "intent": two, "reload": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    // the first is streaming (so copy 0 is busy) when the second arrives
    let mut first = c
        .post(format!("{base}/api/generate"))
        .header("X-Session-Id", "a")
        .json(&json!({ "model": MODEL, "prompt": "Count to fifty.", "options": { "num_predict": 40 } }))
        .send()
        .await
        .unwrap();
    assert_eq!(first.status().as_u16(), 200);
    assert!(first.chunk().await.unwrap().is_some());
    let r = c
        .post(format!("{base}/api/generate"))
        .header("X-Session-Id", "b")
        .json(&json!({ "model": MODEL, "prompt": "Hi", "stream": false, "options": { "num_predict": 3 } }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let rest = first.text().await.unwrap();
    assert!(rest.contains("\"done\":true"), "{rest}");
    // each copy served exactly one of the two
    let stats: Value = c
        .get(format!("{base}/api/aie/stats"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let served: Vec<(u64, u64)> = stats
        .as_object()
        .unwrap()
        .values()
        .flat_map(|m| m["copies"].as_array().cloned().unwrap_or_default())
        .map(|s| (s["copy"].as_u64().unwrap(), s["requests"].as_u64().unwrap()))
        .collect();
    assert_eq!(served, vec![(0, 1), (1, 1)], "{stats}");
    let ps: Value = c
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let copies: Vec<u64> = ps["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["copy"].as_u64())
        .collect();
    assert_eq!(copies, vec![0, 1], "{ps}");
    // sticky sessions (#18): session b is on copy 1, so the same chat twice
    // reuses all of its prompt but the last token; on copy 0 (session a's)
    // the cache holds another conversation of session a's own
    let chat = |key: &str| {
        json!({ "model": MODEL, "max_tokens": 2, "temperature": 0, "prompt_cache_key": key,
                "messages": [{ "role": "user", "content": "Name three rivers in Europe." }] })
    };
    let usage = |v: &Value| {
        (
            v["usage"]["prompt_tokens"].as_u64().unwrap(),
            v["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap(),
        )
    };
    let (code, v) = post(&c, &base, "/v1/chat/completions", chat("b")).await;
    assert_eq!(code, 200, "{v}");
    let (code, v) = post(&c, &base, "/v1/chat/completions", chat("b")).await;
    assert_eq!(code, 200, "{v}");
    let (prompt, cached) = usage(&v);
    assert_eq!(cached, prompt - 1, "{v}");
    let (code, v) = post(&c, &base, "/v1/chat/completions", chat("a")).await;
    assert_eq!(code, 200, "{v}");
    let (prompt, cached) = usage(&v);
    assert!(cached < prompt - 1, "{v}");
    // whichever copy a new session lands on, the cache there is another
    // session's, which it may not reuse
    let (code, v) = post(&c, &base, "/v1/chat/completions", chat("c")).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(usage(&v).1, 0, "{v}");
    let mut anonymous = chat("");
    anonymous
        .as_object_mut()
        .unwrap()
        .remove("prompt_cache_key");
    // requests without a session share one cache, but never a session's
    // (idle copies are picked lowest first, so these all land on copy 0)
    let (code, v) = post(&c, &base, "/v1/chat/completions", anonymous.clone()).await;
    assert_eq!(code, 200, "{v}");
    let (code, v) = post(&c, &base, "/v1/chat/completions", anonymous.clone()).await;
    assert_eq!(code, 200, "{v}");
    let (prompt, cached) = usage(&v);
    assert_eq!(cached, prompt - 1, "{v}");
    // a blank key is no session: it shares the anonymous cache
    let (code, v) = post(&c, &base, "/v1/chat/completions", chat(" ")).await;
    assert_eq!(code, 200, "{v}");
    let (prompt, cached) = usage(&v);
    assert_eq!(cached, prompt - 1, "{v}");
    // and a session after it may not reuse what the anonymous requests left
    let (code, v) = post(&c, &base, "/v1/chat/completions", chat("d")).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(usage(&v).1, 0, "{v}");
    // unloading the model stops every copy
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": MODEL, "intent": other, "reload": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let ps: Value = c
        .get(format!("{base}/api/ps"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(ps["models"].as_array().unwrap().len(), 0, "{ps}");
    // GPUs for more copies than asked for are refused
    let mut wrong = other.clone();
    wrong["copies"] = json!({ "count": 1, "gpus": [[0], [1]] });
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": MODEL, "intent": wrong }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 400);
    // by the bulk check and apply too
    let (code, v) = post(
        &c,
        &base,
        "/api/aie/placement/check",
        json!({ "edits": [{ "model": MODEL, "intent": wrong }] }),
    )
    .await;
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["fits"], false, "{v}");
    assert!(v.to_string().contains("copies.gpus lists 2 copies"), "{v}");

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

/// With an API key set, the endpoints that change models or placements need
/// it; reading and inference stay open. Needs no model.
#[tokio::test(flavor = "multi_thread")]
async fn api_key_guards_state_changing_endpoints() {
    let home = std::env::temp_dir().join(format!("aie-e2e-auth-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(home.join("config.toml"), "api_keys = [\"from-config\"]\n").unwrap();
    // a different port from the other test, which runs in the same process
    let port = 40000 + (std::process::id() % 20000) as u16;
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .arg("serve")
        .env("AIE_HOME", &home)
        .env("AIE_HOST", format!("127.0.0.1:{port}"))
        .env("AIE_API_KEY", "from-env")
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
    let delete = |key: Option<&str>| {
        let mut r = c
            .delete(format!("{base}/api/delete"))
            .json(&json!({ "model": "nobody/nothing" }));
        if let Some(k) = key {
            r = r.bearer_auth(k);
        }
        r.send()
    };
    // no key, a wrong key: refused before anything is looked at
    let r = delete(None).await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    assert_eq!(r.headers()["www-authenticate"], "Bearer");
    assert_eq!(delete(Some("wrong")).await.unwrap().status().as_u16(), 401);
    // either configured key gets through, to the handler's own answer
    // about a model that isn't there
    for k in ["from-config", "from-env"] {
        let code = delete(Some(k)).await.unwrap().status().as_u16();
        assert!(code == 400 || code == 404, "{k}: {code}");
    }
    for (path, body) in [
        ("/api/pull", json!({ "model": "nobody/nothing" })),
        (
            "/api/aie/add",
            json!({ "model": "x", "path": "/nonexistent" }),
        ),
        ("/api/aie/placement/apply", json!({ "edits": [] })),
    ] {
        let (code, v) = post(&c, &base, path, body).await;
        assert_eq!(code, 401, "{path}: {v}");
    }
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": "x", "intent": null }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 401);
    // an explicit load or unload needs the key too; plain loading doesn't
    let (code, v) = post(
        &c,
        &base,
        "/api/chat",
        json!({ "model": "nobody/nothing", "messages": [], "keep_alive": 0 }),
    )
    .await;
    assert_eq!(code, 401, "{v}");
    // the CLI sends AIE_API_KEY
    let out = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .args(["--host", &base, "rm", "nobody/nothing"])
        .env("AIE_API_KEY", "from-env")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!err.contains("API key"), "{err}");
    let out = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .args(["--host", &base, "rm", "nobody/nothing"])
        .env_remove("AIE_API_KEY")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("API key"), "{err}");
    // reading stays open
    let r = c.get(format!("{base}/api/tags")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 200);
}
