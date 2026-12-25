//! A worker that dies in the middle of a reply: each API's stream ends with
//! an error in that API's shape, and the daemon says what happened. The real
//! binary, a worker and a tiny random model on the candle backend; skips
//! itself without llama.cpp's test vocabularies.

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

struct Daemon(Child, PathBuf);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = aie_sys::terminate(self.0.id());
        let _ = self.0.wait();
        let _ = std::fs::remove_dir_all(&self.1);
    }
}

/// The processes whose parent is `parent`: the daemon's workers.
fn children(parent: u32) -> Vec<u32> {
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
        if ppid == Some(parent.to_string().as_str()) {
            found.push(pid);
        }
    }
    found
}

#[tokio::test(flavor = "multi_thread")]
async fn a_worker_killed_mid_stream_gives_an_error_event() {
    let tweak = Tweak {
        chat_template: Some(CHATML),
        ..Default::default()
    };
    let Some(model) = tiny_with(Kind::Qwen3, Kind::Qwen3.default_vocab(), &tweak).map(Remove)
    else {
        return;
    };
    let home = std::env::temp_dir().join(format!("aie-death-{}", std::process::id()));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::write(
        home.join("config.toml"),
        format!(
            "stores = [{:?}]\nn_ctx = 4096\nthreads = 1\n",
            home.join("store")
        ),
    )
    .unwrap();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let base = format!("http://127.0.0.1:{port}");
    let said = home.join("daemon.err");
    let child = Command::new(env!("CARGO_BIN_EXE_ai-engine"))
        .arg("serve")
        .env("AIE_HOME", &home)
        .env("AIE_HOST", format!("127.0.0.1:{port}"))
        .env_remove("AIE_API_KEY")
        .stderr(std::fs::File::create(&said).unwrap())
        .spawn()
        .unwrap();
    let daemon_pid = child.id();
    let _d = Daemon(child, home.clone());
    let c = reqwest::Client::builder().no_proxy().build().unwrap();
    for _ in 0..100 {
        if c.get(&base).send().await.is_ok() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let name = model.0.to_str().unwrap().to_string();
    let mut intent = Intent::all_on(Tier::Ram, 4096);
    intent.backend = Backend::Candle;
    let r = c
        .put(format!("{base}/api/aie/placement"))
        .json(&json!({ "model": name, "intent": intent }))
        .send()
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200, "{}", r.text().await.unwrap());

    let messages = json!([{ "role": "user", "content": "Hello there" }]);
    let routes = [
        (
            "/v1/chat/completions",
            json!({ "model": name, "messages": messages, "max_tokens": 3000,
                "stream": true, "temperature": 1.0, "seed": 1 }),
        ),
        (
            "/api/chat",
            json!({ "model": name, "messages": messages,
                "options": { "num_predict": 3000, "temperature": 1.0, "seed": 1 } }),
        ),
        (
            "/v1/messages",
            json!({ "model": name, "messages": messages, "max_tokens": 3000,
                "stream": true, "temperature": 1.0 }),
        ),
    ];
    for (path, body) in routes {
        let mut r = c
            .post(format!("{base}{path}"))
            .header("anthropic-version", "2023-06-01")
            .json(&body)
            .send()
            .await
            .unwrap_or_else(|e| panic!("{path}: {e:?}"));
        // (the second and third come right after a worker's death)
        assert_eq!(
            r.status().as_u16(),
            200,
            "{path}: {}",
            r.text().await.unwrap()
        );
        let mut got = Vec::new();
        // some of the reply first (Anthropic's opening events come before any
        // token, so wait a little too)
        got.extend(r.chunk().await.unwrap().expect("a first chunk"));
        tokio::time::sleep(Duration::from_millis(300)).await;
        let workers = children(daemon_pid);
        assert_eq!(workers.len(), 1, "{path}: {workers:?}");
        let killed = Command::new("kill")
            .args(["-9", &workers[0].to_string()])
            .status()
            .unwrap();
        assert!(killed.success());
        while let Ok(Some(chunk)) = tokio::time::timeout(Duration::from_secs(30), r.chunk())
            .await
            .expect("the stream ends")
        {
            got.extend(chunk);
        }
        let text = String::from_utf8_lossy(&got);
        let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
        let end = lines[lines.len().saturating_sub(4)..].join("\n");
        println!("{path} ends:\n{end}");
        let error: Value = lines
            .iter()
            .filter_map(|l| {
                serde_json::from_str::<Value>(l.strip_prefix("data: ").unwrap_or(l)).ok()
            })
            .find(|v| !v["error"].is_null())
            .unwrap_or_else(|| panic!("{path}: no error event:\n{end}"));
        assert_eq!(
            text.matches("\"error\":").count(),
            1,
            "{path}: one error:\n{end}"
        );
        assert!(end.contains("process stopped before"), "{path}: {end}");
        match path {
            "/api/chat" => assert!(error["error"].is_string(), "{error}"),
            "/v1/messages" => {
                assert_eq!(error["type"], "error", "{error}");
                assert!(end.contains("event: error"), "{end}");
            }
            _ => assert_eq!(error["error"]["type"], "server_error", "{error}"),
        }
    }

    // the daemon noticed (at the next request or its five-second sweep)
    let mut log = String::new();
    for _ in 0..100 {
        log = std::fs::read_to_string(&said).unwrap();
        if log.matches("exited by itself").count() == 3 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    println!("{log}");
    assert_eq!(log.matches("exited by itself").count(), 3, "{log}");
    assert!(log.contains("signal: 9"), "{log}");
}
