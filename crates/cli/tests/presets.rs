//! Presets end to end: the real binary, its workers and tiny random models on
//! the candle backend. The models need llama.cpp's test vocabularies, which
//! are there wherever the binary was built (vendor/llama.cpp).

#![forbid(unsafe_code)]

#[path = "../../candle/tests/common/mod.rs"]
mod common;

use aie_plan::{Backend, Intent, Tier};
use common::{Kind, Remove, Tweak, tiny_with};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::{Child, Command};
use std::time::Duration;

const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

struct Daemon {
    child: Child,
    home: PathBuf,
    host: String,
    http: reqwest::Client,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        self.stop();
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

fn serve(home: &PathBuf, host: &str) -> Child {
    Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .arg("serve")
        .env("AIE_HOME", home)
        .env("AIE_HOST", host)
        .env_remove("AIE_API_KEY")
        .env_remove("AIE_MANAGEMENT_HOST")
        .env_remove("AIE_MAX_BATCH")
        .env_remove("AIE_KV_TOKENS")
        .spawn()
        .unwrap()
}

impl Daemon {
    async fn start(name: &str) -> Daemon {
        let home = std::env::temp_dir().join(format!("aie-preset-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(
            home.join("config.toml"),
            format!(
                "stores = [{:?}]\nn_ctx = 128\nthreads = 1\npreset_min_uptime = \"0s\"\n",
                home.join("store")
            ),
        )
        .unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let host = format!("127.0.0.1:{port}");
        let d = Daemon {
            child: serve(&home, &host),
            home,
            host,
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
        };
        d.up().await;
        d
    }

    fn stop(&mut self) {
        let _ = aie_sys::terminate(self.child.id());
        let _ = self.child.wait();
    }

    async fn restart(&mut self) {
        self.stop();
        self.child = serve(&self.home, &self.host);
        self.up().await;
    }

    async fn up(&self) {
        for _ in 0..100 {
            if self.http.get(self.url("/")).send().await.is_ok() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("the daemon didn't come up");
    }

    fn url(&self, path: &str) -> String {
        format!("http://{}{path}", self.host)
    }

    async fn get(&self, path: &str) -> Value {
        let r = self.http.get(self.url(path)).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200, "{path}");
        r.json().await.unwrap()
    }

    async fn send(&self, method: reqwest::Method, path: &str, body: Value) -> (u16, Value) {
        let r = self.http.request(method, self.url(path)).json(&body);
        let r = tokio::time::timeout(Duration::from_secs(400), r.send())
            .await
            .unwrap_or_else(|_| panic!("{path}: no answer"))
            .unwrap();
        let code = r.status().as_u16();
        (code, r.json().await.unwrap_or(Value::Null))
    }

    /// Save a preset.
    async fn save(&self, name: &str, on_request: bool, models: &[&Value]) {
        let body = json!({ "name": name, "on_request": on_request, "models": models });
        let (code, v) = self
            .send(reqwest::Method::PUT, "/api/aie/presets", body)
            .await;
        assert_eq!(code, 200, "{v}");
    }

    /// Activate a preset and give what the switch did.
    async fn activate(&self, name: &str) -> Value {
        let body = json!({ "name": name });
        let (code, v) = self
            .send(reqwest::Method::POST, "/api/aie/presets/activate", body)
            .await;
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["failed"], json!([]), "{v}");
        v
    }

    async fn chat(&self, model: &str, num_ctx: Option<u32>) -> (u16, Value) {
        let mut options = json!({ "num_predict": 4 });
        if let Some(n) = num_ctx {
            options["num_ctx"] = json!(n);
        }
        let body = json!({ "model": model, "stream": false, "options": options,
            "messages": [{ "role": "user", "content": "Hello there" }] });
        self.send(reqwest::Method::POST, "/api/chat", body).await
    }

    async fn answers(&self, model: &str) {
        let (code, v) = self.chat(model, None).await;
        assert_eq!(code, 200, "{v}");
        assert_eq!(v["done"], true, "{v}");
        assert!(v["eval_count"].as_u64().unwrap() > 0, "{v}");
    }

    /// The loaded models' names, sorted.
    async fn loaded(&self) -> Vec<String> {
        let ps = self.get("/api/ps").await;
        let mut names: Vec<String> = ps["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["name"].as_str().unwrap().to_string())
            .collect();
        names.sort();
        names
    }

    /// The pid of the model's one worker: the daemon's child whose config file
    /// is named after it.
    fn worker(&self, model: &str) -> u32 {
        let file: String = model
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let parent = self.child.id().to_string();
        let mut found = Vec::new();
        for e in std::fs::read_dir("/proc").unwrap().flatten() {
            let Ok(pid) = e.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            let stat = std::fs::read_to_string(e.path().join("stat")).unwrap_or_default();
            // "pid (name) state ppid ..."
            let ppid = stat
                .rsplit_once(") ")
                .and_then(|(_, rest)| rest.split(' ').nth(1));
            if ppid != Some(parent.as_str()) {
                continue;
            }
            let cmd = std::fs::read(e.path().join("cmdline")).unwrap_or_default();
            if String::from_utf8_lossy(&cmd).contains(&format!("/{file}-")) {
                found.push(pid);
            }
        }
        assert_eq!(found.len(), 1, "{model}: {found:?}");
        found[0]
    }

    /// What `ai-engine <args>` does: whether it succeeded, stdout, stderr.
    fn cli(&self, args: &[&str]) -> (bool, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
            .args(args)
            .env("AIE_HOST", &self.host)
            .env_remove("AIE_API_KEY")
            .env_remove("AIE_MANAGEMENT_HOST")
            .output()
            .unwrap();
        (
            out.status.success(),
            String::from_utf8(out.stdout).unwrap(),
            String::from_utf8(out.stderr).unwrap(),
        )
    }
}

/// Tiny Llama models (the smallest of the test vocabularies), each a file of its
/// own (`rows` tells them apart within this test binary).
fn models<const N: usize>(rows: u64) -> ([Remove; N], [String; N]) {
    let files: [Remove; N] = std::array::from_fn(|i| {
        let tweak = Tweak {
            chat_template: Some(CHATML),
            pad_rows: rows + i as u64,
            ..Default::default()
        };
        let path = tiny_with(Kind::Llama, Kind::Llama.default_vocab(), &tweak)
            .expect("llama.cpp's test vocabularies (git submodule update --init)");
        Remove(path)
    });
    let names = std::array::from_fn(|i| files[i].0.to_str().unwrap().to_string());
    (files, names)
}

/// A preset entry with its own placement: RAM, candle.
fn placed(model: &str, n_ctx: u32) -> Value {
    let mut intent = Intent::all_on(Tier::Ram, n_ctx.into());
    intent.backend = Backend::Candle;
    json!({ "model": model, "intent": intent })
}

/// An entry placed automatically.
fn automatic(model: &str) -> Value {
    json!({ "model": model, "n_ctx": 128 })
}

fn sorted(names: &[&String]) -> Vec<String> {
    let mut v: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    v.sort();
    v
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_switches_presets_only_on_request_and_cuts_no_reply() {
    let (_files, [a, b, shared]) = models::<3>(10);
    let d = Daemon::start("switch").await;
    let (ea, eb, es) = (placed(&a, 4096), placed(&b, 128), automatic(&shared));
    d.save("a", false, &[&ea, &es]).await;
    d.save("b", false, &[&eb, &es]).await;
    d.activate("a").await;
    assert_eq!(d.loaded().await, sorted(&[&a, &shared]));
    let kept = d.worker(&shared);
    // a connection that closes during a write must not end either process
    for pid in [d.child.id(), kept] {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        let ignored = status.lines().find_map(|l| l.strip_prefix("SigIgn:"));
        let ignored = u64::from_str_radix(ignored.unwrap().trim(), 16).unwrap();
        // SIGPIPE is signal 13
        assert_ne!(ignored & (1 << 12), 0, "{status}");
    }

    // without on_request the model loads beside the preset's
    let first = d.worker(&a);
    d.answers(&b).await;
    assert_eq!(d.loaded().await, sorted(&[&a, &b, &shared]));
    assert_eq!(d.worker(&a), first);
    assert_eq!(d.get("/api/aie/presets").await["active"], "a");

    // activating again unloads what the preset doesn't have
    let r = d.activate("a").await;
    assert_eq!(r["unloaded"], json!([b]), "{r}");
    assert_eq!(d.loaded().await, sorted(&[&a, &shared]));
    assert_eq!(d.worker(&shared), kept);

    // a long reply on a's model, under way when a request asks for b's
    d.save("b", true, &[&eb, &es]).await;
    let n = 1000;
    let body = json!({ "model": a, "stream": true,
        "messages": [{ "role": "user", "content": "Hello there" }],
        "options": { "num_predict": n, "temperature": 1.0, "seed": 1 } });
    let mut reply = d
        .http
        .post(d.url("/api/chat"))
        .json(&body)
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status().as_u16(), 200);
    let mut got = Vec::new();
    got.extend(reply.chunk().await.unwrap().expect("a first chunk"));

    let asking = async {
        d.answers(&b).await;
        // answered while the old model still finishes its reply
        let status = d.get("/api/aie/presets").await;
        assert_eq!(status["switching"], "b", "{status}");
    };
    let reading = async {
        // the switch has begun and the reply is still being made
        let mut overlapped = false;
        for _ in 0..600 {
            let status = d.get("/api/aie/presets").await;
            let ps = d.get("/api/ps").await;
            let busy = ps["models"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["name"] == a.as_str() && m["active"] == 1);
            if status["switching"] == "b" && busy {
                overlapped = true;
                break;
            }
            if status["active"] == "b" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(overlapped, "the reply ended before the switch began");
        while let Some(chunk) = reply.chunk().await.unwrap() {
            got.extend(chunk);
        }
    };
    tokio::join!(asking, reading);

    let text = String::from_utf8(got).unwrap();
    assert!(!text.contains("\"error\""), "{text}");
    let last: Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(last["done"], true, "{last}");
    assert_eq!(last["done_reason"], "length", "{last}");
    assert_eq!(last["eval_count"], n, "{last}");

    // the switch ends once the reply has
    for _ in 0..100 {
        if d.get("/api/aie/presets").await["active"] == "b" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let status = d.get("/api/aie/presets").await;
    assert_eq!(status["active"], "b", "{status}");
    assert_eq!(status["last"]["unloaded"], json!([a]), "{status}");
    assert_eq!(status["last"]["kept"], json!([shared]), "{status}");
    assert_eq!(d.loaded().await, sorted(&[&b, &shared]));
    assert_eq!(d.worker(&shared), kept);
}

#[tokio::test(flavor = "multi_thread")]
async fn context_is_the_presets_and_a_restart_brings_it_back() {
    let (_files, [a, b]) = models::<2>(20);
    let mut d = Daemon::start("restart").await;
    d.save("work", false, &[&placed(&a, 128), &automatic(&b)])
        .await;
    d.activate("work").await;
    let workers = [d.worker(&a), d.worker(&b)];

    for model in [&a, &b] {
        let (code, v) = d.chat(model, Some(256)).await;
        assert_eq!(code, 400, "{v}");
        assert!(v["error"].as_str().unwrap().contains("preset work"), "{v}");
        let (code, v) = d.chat(model, Some(64)).await;
        assert_eq!(code, 200, "{v}");
    }
    assert_eq!([d.worker(&a), d.worker(&b)], workers, "nothing reloaded");

    d.restart().await;
    for _ in 0..300 {
        let status = d.get("/api/aie/presets").await;
        if status["active"] == "work" && status["switching"].is_null() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let status = d.get("/api/aie/presets").await;
    assert_eq!(status["active"], "work", "{status}");
    assert_eq!(d.loaded().await, sorted(&[&a, &b]));
    d.answers(&a).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_cli_saves_lists_uses_and_deletes_presets() {
    let (_files, [a, b]) = models::<2>(30);
    let d = Daemon::start("cli").await;
    let ok = |args: &[&str]| {
        let (ok, out, err) = d.cli(args);
        assert!(ok, "{args:?}: {out}{err}");
        out
    };
    let refused = |args: &[&str], why: &str| {
        let (ok, out, err) = d.cli(args);
        assert!(!ok && err.contains(why), "{args:?}: {out}{err}");
    };
    assert_eq!(ok(&["preset", "list"]), "no presets\n");
    refused(&["preset", "save", "empty"], "at least one model");

    // from what is loaded
    d.answers(&a).await;
    assert_eq!(
        ok(&["preset", "save", "mine"]),
        "saved preset mine (1 model)\n"
    );
    let file = d.home.join("other.json");
    let models = json!({ "models": [placed(&b, 128)] });
    std::fs::write(&file, models.to_string()).unwrap();
    let file = file.to_str().unwrap();
    ok(&["preset", "save", "other", "--file", file, "--on-request"]);
    let list = ok(&["preset", "list"]);
    assert_eq!(
        list,
        format!(
            "  mine\n    {a}  (context 128)\n  other  (on request)\n    {b}  (own placement)\n"
        )
    );

    assert_eq!(ok(&["preset", "use", "mine"]), format!("kept: {a}\n"));
    assert_eq!(
        ok(&["preset", "use", "other"]),
        format!("loaded: {b}\nunloaded: {a}\n")
    );
    assert!(ok(&["preset", "list"]).contains("* other"));
    refused(&["preset", "rm", "other"], "is active");
    refused(&["preset", "use", "nosuch"], "no preset nosuch");
    ok(&["preset", "off"]);
    assert_eq!(d.get("/api/aie/presets").await["active"], Value::Null);
    assert_eq!(d.loaded().await, std::slice::from_ref(&b));
    assert_eq!(ok(&["preset", "rm", "other"]), "deleted preset other\n");
    refused(&["preset", "rm", "other"], "no preset other");

    // a preset the server refuses: nonzero, and nothing changes
    let broken = d.home.join("broken.gguf");
    std::fs::copy(&a, &broken).unwrap();
    let models = json!({ "models": [automatic(broken.to_str().unwrap())] });
    let file = d.home.join("broken.json");
    std::fs::write(&file, models.to_string()).unwrap();
    let file = file.to_str().unwrap();
    ok(&["preset", "save", "broken", "--file", file]);
    // cut off after its header
    let cut = std::fs::OpenOptions::new()
        .write(true)
        .open(&broken)
        .unwrap();
    cut.set_len(cut.metadata().unwrap().len() - 1000).unwrap();
    refused(&["preset", "use", "broken"], "truncated");
    assert_eq!(d.get("/api/aie/presets").await["active"], Value::Null);
    assert_eq!(d.loaded().await, std::slice::from_ref(&b));
}
