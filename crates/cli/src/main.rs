//! `ai-engine`: daemon, worker and CLI in one binary.

#![forbid(unsafe_code)]

use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "ai-engine",
    version,
    about = "Run models on your own hardware, with control over where each part lives"
)]
struct Cli {
    /// Daemon address for client commands.
    #[arg(
        long,
        global = true,
        env = "AIE_HOST",
        default_value = "127.0.0.1:11435"
    )]
    host: String,
    /// The daemon's management address, when it has one: `pull`, `add`,
    /// `verify`, `rm`, `place` and `preset` go there instead of --host. For `serve`, where to
    /// put the web UI and model management (see README).
    #[arg(long, global = true, env = "AIE_MANAGEMENT_HOST")]
    management_host: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the daemon (API on AIE_HOST; data in AIE_HOME, default ~/.ai-engine).
    /// With --management-host / AIE_MANAGEMENT_HOST (or management_listen in
    /// config.toml) set, the web UI and model management move to that
    /// address, and AIE_HOST keeps only inference.
    Serve,
    /// Download a model: hf.co/OWNER/REPO[:TAG] or REGISTRY/REPO[:TAG].
    Pull {
        model: String,
        /// Which store (disk) to put it in, by root path; default the first.
        #[arg(long)]
        store: Option<String>,
        /// Also install the voices of a voices repo (hf.co/OWNER/REPO) into
        /// this text-to-speech model. If the model is installed, only the
        /// voices are added.
        #[arg(long)]
        voices: Option<String>,
        /// Also install an audio codec (hf.co/OWNER/REPO) into this GGUF
        /// model, which makes a model that writes audio tokens speak. If the
        /// model is installed, only the codec is downloaded.
        #[arg(long, conflicts_with = "voices")]
        codec: Option<String>,
    },
    /// Add a model that's already on this machine to the store, as
    /// local/NAME[:TAG]: a GGUF file, or a folder with a safetensors model
    /// (config.json and weights). A split GGUF is added from its first part
    /// (NAME-00001-of-0000N.gguf), the other parts with it. Files are
    /// hard-linked into the store when they're on the store's disk, else
    /// copied.
    Add {
        path: PathBuf,
        /// NAME or NAME:TAG (default: the file or folder name, tag latest).
        #[arg(long)]
        name: Option<String>,
        /// The model's vision file (mmproj GGUF), for image input. Without
        /// it, a single mmproj*.gguf beside the model is taken.
        #[arg(long)]
        vision: Option<PathBuf>,
        /// The folder of the model's audio codec (config.json and weights),
        /// for a GGUF that writes audio tokens.
        #[arg(long)]
        codec: Option<PathBuf>,
        /// Copy even when a hard link would do, so the store doesn't share
        /// the original file.
        #[arg(long)]
        copy: bool,
        /// Which store (disk) to put it in, by root path; default the first.
        #[arg(long)]
        store: Option<String>,
    },
    /// Check an installed model's files. A hf.co model is compared with
    /// its repo at the commit it was pulled at. Only reports, unless
    /// --repair is given.
    Verify {
        model: String,
        /// Download missing and damaged files again, from the same commit.
        #[arg(long)]
        repair: bool,
        /// Check file sizes only, not their content (SHA-256).
        #[arg(long)]
        quick: bool,
    },
    /// List downloaded models.
    #[command(alias = "ls")]
    List,
    /// Delete a downloaded model.
    Rm { model: String },
    /// Show loaded models.
    Ps,
    /// Chat with a model: one reply to PROMPT, or a conversation when there is none.
    /// The model is loaded with its saved placement, like any other request.
    Run {
        model: String,
        /// What to say. Without it, read lines from stdin until Ctrl-D or /bye.
        prompt: Option<String>,
    },
    /// Show a model's anatomy and, if loaded, where its weights really are.
    Place {
        model: String,
        /// Save a placement intent from a JSON file (see docs), applied at next load.
        #[arg(long)]
        set: Option<PathBuf>,
        /// Forget the saved placement (back to automatic).
        #[arg(long, conflicts_with = "set")]
        auto: bool,
        /// Unload the model now so the new placement applies at the next request.
        #[arg(long)]
        reload: bool,
    },
    /// Named sets of models to switch between.
    Preset {
        #[command(subcommand)]
        cmd: PresetCmd,
    },
    /// Internal: print the devices llama.cpp sees, as JSON (used by the daemon).
    #[command(hide = true)]
    Probe,
    /// Internal: what a placement would need, without loading (used by the daemon).
    #[command(hide = true)]
    DryRun {
        #[arg(long)]
        config: PathBuf,
    },
    /// Internal: one model's worker process, started by the daemon.
    #[command(hide = true)]
    Worker {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        socket: PathBuf,
    },
}

#[derive(Subcommand)]
enum PresetCmd {
    /// List the presets; `*` marks the active one.
    #[command(alias = "ls")]
    List,
    /// Save a preset, replacing one of the same name: the loaded models as
    /// they are placed now, or those in --file.
    Save {
        name: String,
        /// A JSON file with {"models": [...]} and optionally "on_request".
        #[arg(long)]
        file: Option<PathBuf>,
        /// Also switch to it when a request asks for a model it has.
        #[arg(long)]
        on_request: bool,
    },
    /// Switch to a preset: hold exactly its models.
    Use { name: String },
    /// Deactivate the active preset; its models stay loaded.
    Off,
    /// Delete a preset (not the active one).
    Rm { name: String },
}

fn main() {
    let cli = Cli::parse();
    // Exit quietly when a pipe closes (`ai-engine list | head`) instead of
    // panicking on the failed write, as command-line tools do. Not the server
    // or its workers: a connection that closes during a write would end them.
    if !matches!(cli.cmd, Cmd::Serve | Cmd::Worker { .. }) {
        let _ = aie_sys::sigpipe_default();
    }
    // Threads the runtime starts later (the blocking pool runs the model) get
    // the worker's socket pinning; before a worker applies one this does nothing.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .on_thread_start(aie_worker::numa::init_thread)
        .build()
        .expect("tokio runtime");
    let result = rt.block_on(async move {
        // where model management goes: the management address if there is one
        let mgmt = cli
            .management_host
            .clone()
            .filter(|h| !h.trim().is_empty())
            .unwrap_or_else(|| cli.host.clone());
        match cli.cmd {
            Cmd::Serve => {
                let mut cfg = aie_daemon::Config::load()?;
                if std::env::var_os("AIE_HOST").is_some() || cli.host != "127.0.0.1:11435" {
                    cfg.listen = aie_daemon::config::parse_host(&cli.host)
                        .ok_or(format!("bad --host {}", cli.host))?;
                }
                // the flag or AIE_MANAGEMENT_HOST overrides config.toml; an
                // empty one means one address
                if let Some(h) = &cli.management_host {
                    cfg.management_listen = if h.trim().is_empty() {
                        None
                    } else {
                        Some(
                            aie_daemon::config::parse_host(h)
                                .ok_or(format!("bad --management-host {h}"))?,
                        )
                    };
                }
                aie_daemon::serve(cfg).await
            }
            Cmd::Probe => {
                println!("{}", aie_worker::probe());
                Ok(())
            }
            Cmd::DryRun { config } => {
                let text = std::fs::read_to_string(&config)
                    .map_err(|e| format!("{}: {e}", config.display()))?;
                let cfg: aie_worker::Config = serde_json::from_str(&text)
                    .map_err(|e| format!("{}: {e}", config.display()))?;
                let d = aie_worker::dry_run(&cfg)?;
                println!("{}", serde_json::to_string(&d).map_err(|e| e.to_string())?);
                Ok(())
            }
            Cmd::Worker { config, socket } => {
                let text = std::fs::read_to_string(&config)
                    .map_err(|e| format!("{}: {e}", config.display()))?;
                let cfg: aie_worker::Config = serde_json::from_str(&text)
                    .map_err(|e| format!("{}: {e}", config.display()))?;
                aie_worker::run(cfg, &socket).await
            }
            Cmd::Pull {
                model,
                store,
                voices,
                codec,
            } => {
                let body = json!({ "model": model, "stream": true, "store": store,
                    "voices": voices, "codec": codec });
                progress_call(&mgmt, "/api/pull", body).await.map(drop)
            }
            Cmd::Add {
                path,
                name,
                vision,
                codec,
                copy,
                store,
            } => {
                add(
                    &mgmt,
                    &path,
                    vision.as_deref(),
                    codec.as_deref(),
                    name,
                    copy,
                    store,
                )
                .await
            }
            Cmd::Verify {
                model,
                repair,
                quick,
            } => verify(&mgmt, &model, repair, quick).await,
            Cmd::List => list(&cli.host).await,
            Cmd::Rm { model } => {
                call(
                    &mgmt,
                    reqwest::Method::DELETE,
                    "/api/delete",
                    Some(json!({ "model": model })),
                )
                .await?;
                println!("deleted {model}");
                Ok(())
            }
            Cmd::Ps => ps(&cli.host).await,
            Cmd::Preset { cmd } => preset(&mgmt, cmd).await,
            Cmd::Run { model, prompt } => run(&cli.host, &model, prompt).await,
            Cmd::Place {
                model,
                set,
                auto,
                reload,
            } => place(&mgmt, &model, set, auto, reload).await,
        }
    });
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// An HTTP client for the daemon, sending `AIE_API_KEY` (if set) as the
/// bearer key that a daemon with API keys asks for.
fn client() -> reqwest::Client {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Ok(k) = std::env::var("AIE_API_KEY")
        && !k.trim().is_empty()
        && let Ok(mut v) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", k.trim()))
    {
        v.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, v);
    }
    reqwest::Client::builder()
        .default_headers(headers)
        .build()
        .unwrap_or_default()
}

fn url(host: &str, path: &str) -> String {
    format!("{}{path}", base_url(host))
}

/// The daemon's base URL from an address as `serve` takes it (`host:port`,
/// `host`, `:port`), so --host and --management-host mean the same thing
/// to both. A wildcard listen address (`0.0.0.0`, `::`) is reached on
/// loopback; an `https://` URL is used as given.
fn base_url(host: &str) -> String {
    let h = host.trim().trim_end_matches('/');
    if h.starts_with("https://") {
        return h.to_string();
    }
    let bare = h.trim_start_matches("http://");
    if let Some(mut a) = aie_daemon::config::parse_host(bare) {
        if a.ip().is_unspecified() {
            a.set_ip(match a.ip() {
                std::net::IpAddr::V4(_) => std::net::Ipv4Addr::LOCALHOST.into(),
                std::net::IpAddr::V6(_) => std::net::Ipv6Addr::LOCALHOST.into(),
            });
        }
        return format!("http://{a}");
    }
    // a host name: the default port unless it has one
    if bare.contains(':') {
        format!("http://{bare}")
    } else {
        format!("http://{bare}:{}", aie_daemon::config::DEFAULT_PORT)
    }
}

async fn call(
    host: &str,
    method: reqwest::Method,
    path: &str,
    body: Option<Value>,
) -> Result<Value, String> {
    let mut req = client().request(method, url(host, path));
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.map_err(|e| {
        format!("can't reach the daemon at {host} ({e}); is `ai-engine serve` running?")
    })?;
    let status = resp.status();
    let v: Value = resp.json().await.unwrap_or(Value::Null);
    if !status.is_success() {
        return Err(v
            .get("error")
            .and_then(|e| e.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("HTTP {status}")));
    }
    Ok(v)
}

fn human(b: u64) -> String {
    let g = b as f64 / (1u64 << 30) as f64;
    if g >= 1.0 {
        format!("{g:.1} GiB")
    } else {
        format!("{:.0} MiB", b as f64 / (1u64 << 20) as f64)
    }
}

/// The name `add` gives a file or folder when none is given: its name without
/// `.gguf` and a split part's `-0000N-of-0000M`, with anything a model name
/// can't hold replaced by `-`.
fn default_add_name(path: &std::path::Path) -> String {
    let file = path
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut stem = file.strip_suffix(".gguf").unwrap_or(&file).to_string();
    if let Some((rest, of)) = stem.rsplit_once("-of-")
        && let Some((name, idx)) = rest.rsplit_once('-')
        && idx.len() == 5
        && of.len() == 5
        && idx.chars().chain(of.chars()).all(|c| c.is_ascii_digit())
    {
        stem = name.to_string();
    }
    let name: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || "-_.".contains(c) {
                c
            } else {
                '-'
            }
        })
        .collect();
    let name = name.trim_matches('.').to_string();
    if name.is_empty() {
        "model".into()
    } else {
        name
    }
}

async fn add(
    host: &str,
    path: &std::path::Path,
    vision: Option<&std::path::Path>,
    codec: Option<&std::path::Path>,
    name: Option<String>,
    copy: bool,
    store: Option<String>,
) -> Result<(), String> {
    // The daemon reads the file, so send it an absolute path; not resolved
    // through symlinks, so a split model's other parts are found beside the
    // path as given.
    let abs = std::path::absolute(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !abs.is_file() && !abs.is_dir() {
        return Err(format!("{}: not a file or folder", path.display()));
    }
    let vision = vision
        .map(|v| std::path::absolute(v).map_err(|e| format!("{}: {e}", v.display())))
        .transpose()?;
    let codec = codec
        .map(|c| std::path::absolute(c).map_err(|e| format!("{}: {e}", c.display())))
        .transpose()?;
    let name = name.unwrap_or_else(|| default_add_name(&abs));
    let body = json!({ "path": abs, "vision": vision, "codec": codec, "name": name,
        "copy": copy, "store": store, "stream": true });
    progress_call(host, "/api/aie/add", body).await.map(drop)
}

async fn verify(host: &str, model: &str, repair: bool, quick: bool) -> Result<(), String> {
    let body = json!({ "model": model, "repair": repair, "quick": quick, "stream": true });
    let last = progress_call(host, "/api/aie/verify", body).await?;
    let (text, ok) = verify_text(&last["reports"]);
    print!("{text}");
    if ok {
        Ok(())
    } else if repair {
        Err("problems remain".into())
    } else {
        Err("problems found".into())
    }
}

/// The reports of `/api/aie/verify` as text, and whether all is well. Ends
/// with the command that repairs, for models where it would do something.
fn verify_text(reports: &Value) -> (String, bool) {
    let mut out = String::new();
    let mut all_ok = reports.as_array().is_some_and(|r| !r.is_empty());
    // models to repair, with the bytes that takes
    let mut repairable: Vec<(String, u64)> = Vec::new();
    for r in reports.as_array().into_iter().flatten() {
        let s = |v: &Value| v.as_str().unwrap_or("").to_string();
        let model = s(&r["model"]);
        out += &format!("{model} in {}\n", s(&r["store"]));
        for n in r["notes"].as_array().into_iter().flatten() {
            out += &format!("  note: {}\n", s(n));
        }
        let mut ok = r["complete"] == true;
        let mut fixable = false;
        let mut download = 0u64;
        // why files can't be downloaded, with the files
        let mut unavailable: Vec<(String, Vec<String>)> = Vec::new();
        for f in r["findings"].as_array().into_iter().flatten() {
            let repaired = f["repaired"] == true;
            let wrong = !repaired && f["problem"] != "extra";
            ok &= !wrong;
            let file = s(&f["file"]);
            let size = match f["size"].as_u64() {
                Some(n) if n > 0 => format!(", {}", human(n)),
                _ => String::new(),
            };
            out += &format!(
                "  {}: {file}{size} ({}){}\n",
                s(&f["problem"]),
                s(&f["detail"]),
                match f["error"].as_str() {
                    Some(e) => format!(", not repaired: {e}"),
                    None if repaired => ", repaired".into(),
                    None => String::new(),
                }
            );
            if !wrong {
                continue;
            }
            match f["unavailable"].as_str() {
                Some(why) => match unavailable.iter_mut().find(|u| u.0 == why) {
                    Some(u) => u.1.push(file),
                    None => unavailable.push((why.into(), vec![file])),
                },
                None => {
                    fixable = true;
                    download += f["download"].as_u64().unwrap_or(0);
                }
            }
        }
        for (why, files) in unavailable {
            out += &format!("  can't download {}: {why}\n", files.join(", "));
        }
        if download > 0 {
            out += &format!("  total to download: {}\n", human(download));
        }
        if fixable {
            match repairable.iter_mut().find(|m| m.0 == model) {
                Some(m) => m.1 += download,
                None => repairable.push((model, download)),
            }
        }
        if ok {
            out += if r["quick"] == true {
                "  ok (sizes only)\n"
            } else {
                "  ok\n"
            };
        }
        all_ok &= ok;
    }
    for (model, download) in repairable {
        let what = match download {
            0 => "nothing to download".into(),
            n => format!("downloads {}", human(n)),
        };
        out += &format!("To repair ({what}), run:\n  ai-engine verify {model} --repair\n");
    }
    (out, all_ok)
}

/// POST `body` to an endpoint that streams `/api/pull`-style progress, and
/// show the progress on stderr.
async fn progress_call(host: &str, path: &str, body: Value) -> Result<Value, String> {
    let mut resp = client()
        .post(url(host, path))
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("can't reach the daemon at {host} ({e})"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let v: Value = resp.json().await.unwrap_or(Value::Null);
        return Err(v["error"]
            .as_str()
            .map(String::from)
            .unwrap_or_else(|| format!("HTTP {status}")));
    }
    let mut buf = Vec::new();
    let mut progress = PullProgress::new(std::io::stderr().is_terminal());
    let mut last = Value::Null;
    while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
        buf.extend_from_slice(&chunk);
        while let Some(i) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=i).collect();
            let Ok(v) = serde_json::from_slice::<Value>(&line) else {
                continue;
            };
            if let Some(e) = v.get("error") {
                eprint!("{}", progress.finish());
                return Err(e.as_str().unwrap_or("pull failed").to_string());
            }
            eprint!("{}", progress.event(&v));
            last = v;
        }
    }
    eprint!("{}", progress.finish());
    Ok(last)
}

/// Renders `/api/pull`'s progress for stderr. On a terminal, one line redrawn
/// in place with `\r`. Anywhere else (a pipe, a file, journald) `\r` would
/// pile hundreds of fragments onto one line, so each file gets its own lines
/// instead: one per update that reaches a new 10% step, and always a final
/// 100% line once the file is done.
struct PullProgress {
    tty: bool,
    /// The file whose progress is being shown.
    file: Option<FileProgress>,
}

struct FileProgress {
    status: String,
    total: u64,
    completed: u64,
    /// Non-terminal output: the last 10% step printed (0-10).
    step: Option<u64>,
}

/// Percent done; an empty file is done as soon as it's mentioned.
fn percent(completed: u64, total: u64) -> f64 {
    if total == 0 {
        100.0
    } else {
        100.0 * completed.min(total) as f64 / total as f64
    }
}

/// Whole 10% steps reached, 0-10, without overflow for any byte counts.
fn tenths(completed: u64, total: u64) -> u64 {
    if total == 0 {
        return 10;
    }
    (u128::from(completed.min(total)) * 10 / u128::from(total)) as u64
}

impl PullProgress {
    fn new(tty: bool) -> Self {
        PullProgress { tty, file: None }
    }

    fn line(status: &str, completed: u64, total: u64) -> String {
        format!(
            "{status}: {:>5.1}% of {}",
            percent(completed, total),
            human(total)
        )
    }

    /// What to print for one line of the stream. The line with verify's
    /// reports only ends the file being shown: its "success" would read as a
    /// result, and the report and exit code are that.
    fn event(&mut self, v: &Value) -> String {
        if v.get("reports").is_some() {
            return self.end_file(true);
        }
        let status = v["status"].as_str().unwrap_or("");
        let counts = v
            .get("total")
            .and_then(|x| x.as_u64())
            .zip(v.get("completed").and_then(|x| x.as_u64()));
        self.update(status, counts)
    }

    /// What to print for one update; `counts` is `(total, completed)` bytes.
    fn update(&mut self, status: &str, counts: Option<(u64, u64)>) -> String {
        let Some((total, completed)) = counts else {
            // Files are pulled one after another and a failure ends the
            // stream with an error, so a plain status means the file before
            // it is done.
            let mut out = self.end_file(true);
            out.push_str(status);
            out.push('\n');
            return out;
        };
        let mut out = String::new();
        // A new file: another status, another size, or a count that went
        // back (the same name pulled again).
        let same = self
            .file
            .as_ref()
            .is_some_and(|f| f.status == status && f.total == total && completed >= f.completed);
        if !same {
            out.push_str(&self.end_file(true));
            self.file = Some(FileProgress {
                status: status.to_string(),
                total,
                completed,
                step: None,
            });
        }
        let tty = self.tty;
        let f = self.file.as_mut().expect("set above");
        f.completed = completed;
        if tty {
            out.push_str(&format!("\r{}   ", Self::line(status, completed, total)));
            return out;
        }
        let step = tenths(completed, total);
        if f.step.is_none_or(|s| step > s) {
            f.step = Some(step);
            out.push_str(&Self::line(status, completed, total));
            out.push('\n');
        }
        out
    }

    /// Ends the file being shown, if any. `done` says it finished, so its
    /// 100% line is shown even if the update saying so was never received
    /// (the daemon drops progress updates when its client reads slowly).
    fn end_file(&mut self, done: bool) -> String {
        let Some(f) = self.file.take() else {
            return String::new();
        };
        let complete = done && f.completed < f.total;
        match (self.tty, complete) {
            (true, true) => format!("\r{}   \n", Self::line(&f.status, f.total, f.total)),
            (true, false) => "\n".into(),
            (false, _) if done && f.step != Some(10) => {
                format!("{}\n", Self::line(&f.status, f.total, f.total))
            }
            (false, _) => String::new(),
        }
    }

    /// Ends the output when the stream stops without a final status (an
    /// error, or the daemon went away): the file in flight isn't done.
    fn finish(&mut self) -> String {
        self.end_file(false)
    }
}

/// One streamed reply from /api/chat (ollama's NDJSON): the text goes to
/// stdout as it arrives, and a dim line on stderr says how many tokens and how
/// fast. Returns the reply, so a conversation can keep its history.
async fn chat_turn(host: &str, model: &str, history: &[Value]) -> Result<String, String> {
    let mut resp = client()
        .post(url(host, "/api/chat"))
        .json(&json!({ "model": model, "messages": history, "stream": true }))
        .send()
        .await
        .map_err(|e| {
            format!("can't reach the daemon at {host} ({e}); is `ai-engine serve` running?")
        })?;
    if !resp.status().is_success() {
        let status = resp.status();
        let v: Value = resp.json().await.unwrap_or(Value::Null);
        return Err(v
            .get("error")
            .and_then(|e| e.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("HTTP {status}")));
    }
    let mut reply = String::new();
    let mut buf = Vec::new();
    let mut out = std::io::stdout();
    while let Some(chunk) = resp.chunk().await.map_err(|e| e.to_string())? {
        buf.extend_from_slice(&chunk);
        while let Some(i) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=i).collect();
            let Ok(v) = serde_json::from_slice::<Value>(&line) else {
                continue;
            };
            if let Some(e) = v.get("error") {
                return Err(e.as_str().unwrap_or("chat failed").to_string());
            }
            if let Some(t) = v["message"]["content"].as_str() {
                reply.push_str(t);
                let _ = write!(out, "{t}");
                let _ = out.flush();
            }
            if v["done"].as_bool() == Some(true) {
                let _ = writeln!(out);
                eprintln!("{}", stats_line(&v, std::io::stderr().is_terminal()));
            }
        }
    }
    Ok(reply)
}

/// "N tokens, X tok/s" from a final event's `eval_count` and `eval_duration` (ns), dim on a terminal.
fn stats_line(done: &Value, dim: bool) -> String {
    let n = done["eval_count"].as_u64().unwrap_or(0);
    let ns = done["eval_duration"].as_u64().unwrap_or(0);
    let line = if ns > 0 {
        format!("{n} tokens, {:.1} tok/s", n as f64 / (ns as f64 / 1e9))
    } else {
        format!("{n} tokens")
    };
    if dim {
        format!("\x1b[2m{line}\x1b[0m")
    } else {
        line
    }
}

async fn run(host: &str, model: &str, prompt: Option<String>) -> Result<(), String> {
    let mut history: Vec<Value> = Vec::new();
    if let Some(p) = prompt {
        history.push(json!({ "role": "user", "content": p }));
        chat_turn(host, model, &history).await?;
        return Ok(());
    }
    // The prompt marker only when a person is typing, so a pipe's output stays clean.
    let tty = std::io::stdin().is_terminal();
    let mut lines = std::io::stdin().lock().lines();
    loop {
        if tty {
            print!(">>> ");
            let _ = std::io::stdout().flush();
        }
        let Some(line) = lines.next() else { break };
        let line = line.map_err(|e| e.to_string())?;
        let line = line.trim();
        if line == "/bye" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        history.push(json!({ "role": "user", "content": line }));
        let reply = chat_turn(host, model, &history).await?;
        history.push(json!({ "role": "assistant", "content": reply }));
    }
    Ok(())
}

async fn list(host: &str) -> Result<(), String> {
    let v = call(host, reqwest::Method::GET, "/api/tags", None).await?;
    println!("{:<55} {:>10}  {:<10} QUANT", "NAME", "SIZE", "FAMILY");
    for m in v["models"].as_array().into_iter().flatten() {
        println!(
            "{:<55} {:>10}  {:<10} {}",
            m["name"].as_str().unwrap_or(""),
            human(m["size"].as_u64().unwrap_or(0)),
            m["details"]["family"].as_str().unwrap_or(""),
            m["details"]["quantization_level"].as_str().unwrap_or("")
        );
    }
    Ok(())
}

async fn ps(host: &str) -> Result<(), String> {
    let v = call(host, reqwest::Method::GET, "/api/ps", None).await?;
    println!(
        "{:<55} {:>10} {:>10} {:>10} {:>7} {:>6} {:<9}  UNTIL",
        "NAME", "SIZE", "GPU", "RAM", "CONTEXT", "QUEUED", "ENGINE"
    );
    for m in v["models"].as_array().into_iter().flatten() {
        // `~`: not all of it could be measured
        let mark = if m["usage"]["source"] == "estimated" {
            "~"
        } else {
            ""
        };
        let size = |v: &Value| {
            v.as_u64()
                .map_or("-".to_string(), |b| format!("{mark}{}", human(b)))
        };
        println!(
            "{:<55} {:>10} {:>10} {:>10} {:>7} {:>6} {:<9}  {}",
            m["name"].as_str().unwrap_or(""),
            size(&m["size"]),
            size(&m["size_vram"]),
            // a daemon from before `usage` doesn't say
            size(&m["usage"]["ram"]),
            m["context_length"].as_u64().unwrap_or(0),
            m["queued"].as_u64().unwrap_or(0),
            // a daemon from before engines were chosen doesn't say
            m["backend"].as_str().map_or("-", engine_name),
            m["expires_at"].as_str().unwrap_or("")
        );
        if let Some(why) = m["backend_reason"].as_str() {
            println!("  {why}");
        }
    }
    Ok(())
}

/// An engine as it is shown.
fn engine_name(backend: &str) -> &str {
    match backend {
        "llama" => "llama.cpp",
        other => other,
    }
}

/// What the model of a placement view needs on each device, as the fit check
/// counts it: weights, cache, working memory and, on a GPU, the CUDA context.
async fn estimate(host: &str, view: &Value) -> Option<Vec<String>> {
    let model = view["model"].as_str()?;
    let edits = json!({ "edits": [{ "model": model, "intent": view["intent"] }] });
    let v = call(
        host,
        reqwest::Method::POST,
        "/api/aie/placement/check",
        Some(edits),
    )
    .await
    .ok()?;
    estimate_lines(&v, model)
}

fn estimate_lines(check: &Value, model: &str) -> Option<Vec<String>> {
    let mut lines = Vec::new();
    for d in check["devices"].as_array()? {
        let Some(need) = d["by_model"][model].as_u64() else {
            continue;
        };
        let name = d["name"].as_str().unwrap_or("");
        let runtime = match d["runtime"][model].as_u64() {
            Some(n) => format!(" (with {} of CUDA context)", human(n)),
            None => String::new(),
        };
        lines.push(format!("{name:<6} {:>10}{runtime}", human(need)));
    }
    let problems = check["problems"].as_array()?.iter();
    lines.extend(problems.filter_map(|p| p.as_str().map(str::to_string)));
    (!lines.is_empty()).then_some(lines)
}

async fn preset(host: &str, cmd: PresetCmd) -> Result<(), String> {
    use reqwest::Method;
    const PATH: &str = "/api/aie/presets";
    match cmd {
        PresetCmd::List => {
            let v = call(host, Method::GET, PATH, None).await?;
            print!("{}", presets_text(&v));
        }
        PresetCmd::Save {
            name,
            file,
            on_request,
        } => {
            let mut body = match &file {
                Some(p) => preset_file(p)?,
                None => json!({ "from_loaded": true }),
            };
            body["name"] = json!(name);
            if on_request {
                body["on_request"] = json!(true);
            }
            let v = call(host, Method::PUT, PATH, Some(body)).await?;
            let models = v["models"].as_array().map_or(0, Vec::len);
            let s = if models == 1 { "" } else { "s" };
            println!("saved preset {name} ({models} model{s})");
        }
        PresetCmd::Use { name } => {
            let body = json!({ "name": name });
            let v = call(host, Method::POST, "/api/aie/presets/activate", Some(body)).await?;
            print!("{}", switch_text(&v));
            all_loaded(&name, &v)?;
        }
        PresetCmd::Off => {
            let body = json!({ "name": null });
            call(host, Method::POST, "/api/aie/presets/activate", Some(body)).await?;
            println!("no preset is active; loaded models stay loaded");
        }
        PresetCmd::Rm { name } => {
            call(host, Method::DELETE, PATH, Some(json!({ "name": name }))).await?;
            println!("deleted preset {name}");
        }
    }
    Ok(())
}

/// The body to save from a preset file.
fn preset_file(path: &std::path::Path) -> Result<Value, String> {
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| at(&e))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| at(&e))?;
    let known = |k: &String| k == "models" || k == "on_request";
    match v.as_object() {
        Some(o) if o.contains_key("models") && o.keys().all(known) => Ok(v),
        _ => Err(at(
            &r#"expected {"models": [...]} and optionally "on_request""#,
        )),
    }
}

/// `GET /api/aie/presets` as text.
fn presets_text(v: &Value) -> String {
    let presets = v["presets"].as_array().map_or(&[][..], Vec::as_slice);
    let mut out = String::new();
    if presets.is_empty() {
        out += "no presets\n";
    }
    for p in presets {
        let name = p["name"].as_str().unwrap_or("");
        let mark = if v["active"] == p["name"] { "*" } else { " " };
        let on_request = if p["on_request"] == true {
            "  (on request)"
        } else {
            ""
        };
        out += &format!("{mark} {name}{on_request}\n");
        for m in p["models"].as_array().into_iter().flatten() {
            let how = if !m["intent"].is_null() {
                "  (own placement)".to_string()
            } else {
                m["n_ctx"]
                    .as_u64()
                    .map(|n| format!("  (context {n})"))
                    .unwrap_or_default()
            };
            out += &format!("    {}{how}\n", m["model"].as_str().unwrap_or(""));
        }
    }
    if let Some(to) = v["switching"].as_str() {
        out += &format!("switching to {to}\n");
    }
    out
}

/// What a switch did, a model per line.
fn switch_text(v: &Value) -> String {
    let mut out = String::new();
    for what in ["kept", "loaded", "unloaded"] {
        for m in v[what].as_array().into_iter().flatten() {
            out += &format!("{what}: {}\n", m.as_str().unwrap_or(""));
        }
    }
    for f in v["failed"].as_array().into_iter().flatten() {
        out += &format!(
            "failed: {}: {}\n",
            f["model"].as_str().unwrap_or(""),
            f["error"].as_str().unwrap_or("")
        );
    }
    out
}

/// An error when a switch left a model of the preset unloaded.
fn all_loaded(name: &str, switch: &Value) -> Result<(), String> {
    match switch["failed"].as_array().map_or(0, Vec::len) {
        0 => Ok(()),
        n => Err(format!(
            "preset {name} is active, but {n} of its models failed to load"
        )),
    }
}

async fn place(
    host: &str,
    model: &str,
    set: Option<PathBuf>,
    auto: bool,
    reload: bool,
) -> Result<(), String> {
    if set.is_some() || auto {
        let intent: Value = match &set {
            Some(p) => serde_json::from_str(
                &std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?,
            )
            .map_err(|e| format!("{}: {e}", p.display()))?,
            None => Value::Null,
        };
        let v = call(
            host,
            reqwest::Method::PUT,
            "/api/aie/placement",
            Some(json!({ "model": model, "intent": intent, "reload": reload })),
        )
        .await?;
        let applies = if v["unloaded"].as_bool() == Some(true) {
            "unloaded; applies at the next request"
        } else {
            "applies at the next load"
        };
        let name = v["model"].as_str().unwrap_or(model);
        if auto {
            println!("{name}: back to automatic placement; {applies}");
        } else {
            println!("{name}: placement saved; {applies}");
        }
        return Ok(());
    }
    let v = call(
        host,
        reqwest::Method::GET,
        &format!("/api/aie/placement?model={}", urlencode(model)),
        None,
    )
    .await?;
    let a = &v["anatomy"];
    // a speech model is one piece, with no layers to show
    let speech = a["speech"] == true;
    println!(
        "{}  ({}, {})",
        v["model"].as_str().unwrap_or(""),
        a["architecture"].as_str().unwrap_or(""),
        if speech {
            a["task"].as_str().unwrap_or("speech").to_string()
        } else if a["moe"].is_null() {
            format!("{} layers", a["layers"])
        } else {
            format!(
                "{} layers, {} experts, {} active",
                a["layers"], a["moe"]["experts"], a["moe"]["experts_used"]
            )
        }
    );
    println!(
        "placement: {}",
        match (v["intent"].is_null(), speech) {
            (true, false) => "automatic",
            (true, true) => "automatic (in RAM)",
            (false, _) => "saved intent",
        }
    );
    let loaded = &v["loaded"];
    match loaded["backend"].as_str() {
        Some(b) => println!(
            "engine: {}{}",
            engine_name(b),
            loaded["backend_reason"]
                .as_str()
                .map(|why| format!(": {why}"))
                .unwrap_or_default()
        ),
        None => println!(
            "engine: {}",
            v["intent"]["backend"]
                .as_str()
                .map_or("automatic, chosen at load", engine_name)
        ),
    }
    if loaded.is_null() {
        // a speech model's sizes leave out what its requests take, so ask
        // what the fit check counts
        if speech && let Some(lines) = estimate(host, &v).await {
            println!("\nnot loaded; it may take up to:");
            lines.iter().for_each(|l| println!("  {l}"));
            return Ok(());
        }
        println!("\nnot loaded; subsystem sizes:");
        for (s, b) in a["subsystems"].as_object().into_iter().flatten() {
            println!("  {s:<16} {:>10}", human(b.as_u64().unwrap_or(0)));
        }
        return Ok(());
    }
    println!(
        "loaded: {}{}, {}\n",
        loaded["description"].as_str().unwrap_or(""),
        match speech {
            true => String::new(),
            false => format!(", context {}", loaded["n_ctx"]),
        },
        match loaded["misplaced"].as_u64() {
            // automatic placement records where the load put things (the
            // loaded worker's mode, not the saved intent, which may be newer)
            _ if loaded["plan_measured"] == true => match loaded["unmeasured"].as_u64() {
                Some(0) | None => "placement as measured after loading".to_string(),
                Some(n) => format!(
                    "placement as measured after loading; {n} weights unmeasured, shown where llama.cpp predicted"
                ),
            },
            Some(0) => "every weight verified where planned".to_string(),
            Some(n) => format!("{n} WEIGHTS NOT WHERE PLANNED"),
            None => String::new(),
        }
    );
    for w in loaded["warnings"].as_array().into_iter().flatten() {
        println!("warning: {}", w.as_str().unwrap_or(""));
    }
    let rt = &loaded["stats"]["ram_tier"];
    if rt["bytes"].as_u64().unwrap_or(0) > 0 {
        let held = rt["held"].as_bool() == Some(true);
        let by: Vec<String> = rt["mechanisms"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|m| m["ok"].as_bool() == Some(true))
            .map(|m| {
                format!(
                    "{}{}",
                    m["name"].as_str().unwrap_or(""),
                    if m["layer"] == "os" {
                        String::new()
                    } else {
                        format!(" ({})", m["layer"].as_str().unwrap_or(""))
                    }
                )
            })
            .collect();
        println!(
            "RAM tier: {} in RAM, {} swapped: {}",
            human(rt["resident"].as_u64().unwrap_or(0)),
            human(rt["swapped"].as_u64().unwrap_or(0)),
            if !held {
                "NOT HELD, may be swapped out".to_string()
            } else if rt["held_by_os"].as_bool() == Some(true) {
                format!("held ({})", by.join(", "))
            } else {
                format!(
                    "held only by the driver ({}); no OS-level backstop",
                    by.join(", ")
                )
            }
        );
        if rt["held_by_os"].as_bool() != Some(true) {
            for m in rt["mechanisms"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|m| m["ok"].as_bool() == Some(false))
            {
                println!(
                    "  {}: {}",
                    m["name"].as_str().unwrap_or(""),
                    m["detail"].as_str().unwrap_or("")
                );
            }
            for f in rt["fixes"].as_array().into_iter().flatten() {
                println!("  fix: {}", f.as_str().unwrap_or(""));
            }
        }
    }
    // The host side's socket, only where there's a choice of sockets.
    let host = &loaded["host"];
    if host["sockets"].as_u64().unwrap_or(1) > 1 {
        let gbs = |m: &Value| -> String {
            m.as_object()
                .into_iter()
                .flatten()
                .map(|(n, b)| format!("socket {n} {}", human(b.as_u64().unwrap_or(0))))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "host: socket {} ({}), {} threads; RAM tier on {}",
            host["node"],
            if host["auto"].as_bool() == Some(true) {
                host["reason"].as_str().unwrap_or("automatic")
            } else {
                "chosen"
            },
            host["threads"],
            gbs(&host["ram_tier_by_node"])
        );
        for p in host["problems"].as_array().into_iter().flatten() {
            println!("  problem: {}", p.as_str().unwrap_or(""));
        }
    }
    println!("{:<16} where (planned, verified)", "subsystem");
    for (s, tiers) in loaded["planned"].as_object().into_iter().flatten() {
        let parts: Vec<String> = tiers
            .as_object()
            .into_iter()
            .flatten()
            .map(|(t, b)| format!("{t} {}", human(b.as_u64().unwrap_or(0))))
            .collect();
        println!("{s:<16} {}", parts.join(", "));
    }
    Ok(())
}

fn urlencode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_switch_lists_what_it_did_and_a_failed_load_is_an_error() {
        let mut v = json!({ "preset": "p", "kept": ["a"], "loaded": ["b"],
            "unloaded": ["c"], "failed": [] });
        assert_eq!(switch_text(&v), "kept: a\nloaded: b\nunloaded: c\n");
        assert_eq!(all_loaded("p", &v), Ok(()));
        v["failed"] = json!([{ "model": "d", "error": "no memory" }]);
        assert!(switch_text(&v).ends_with("failed: d: no memory\n"));
        assert!(all_loaded("p", &v).unwrap_err().contains("1 of its models"));
    }

    #[test]
    fn a_verify_report_lists_what_is_wrong_and_how_to_repair_it() {
        let report = |findings: Value, notes: Value| {
            json!([{ "model": "hf.co/o/r:Q4_K_M", "store": "/s", "quick": false,
                "complete": true, "findings": findings, "notes": notes }])
        };
        let missing = |file: &str, size: u64| {
            json!({ "problem": "missing", "file": file, "detail": "not in the store",
                "repaired": false, "size": size, "download": size })
        };
        let (text, ok) = verify_text(&report(
            json!([
                missing("M.gguf", 2 << 30),
                missing("mmproj-F16.gguf", 899283200)
            ]),
            json!([]),
        ));
        assert!(!ok);
        assert_eq!(
            text,
            "hf.co/o/r:Q4_K_M in /s\n  \
             missing: M.gguf, 2.0 GiB (not in the store)\n  \
             missing: mmproj-F16.gguf, 858 MiB (not in the store)\n  \
             total to download: 2.8 GiB\n\
             To repair (downloads 2.8 GiB), run:\n  \
             ai-engine verify hf.co/o/r:Q4_K_M --repair\n"
        );

        let mut gone = missing("M.gguf", 2 << 30);
        gone["download"] = json!(0);
        gone["unavailable"] = json!("commit abc is no longer on the Hub");
        let (text, ok) = verify_text(&report(json!([gone]), json!([])));
        assert!(!ok);
        assert!(!text.contains("--repair"), "{text}");
        assert!(
            text.contains("can't download M.gguf: commit abc is no longer on the Hub"),
            "{text}"
        );

        // a lost link is repaired without downloading
        let link = json!({ "problem": "missing", "file": "M.gguf", "detail": "its link",
            "repaired": false, "size": 0, "download": 0 });
        let (text, _) = verify_text(&report(json!([link]), json!([])));
        assert!(text.contains("To repair (nothing to download)"), "{text}");
    }

    #[test]
    fn verify_progress_finishes_every_file_and_prints_no_status() {
        let at = |status: &str, completed: u64| json!({ "status": status, "total": 100, "completed": completed });
        // the last update of each file is left out, as when the daemon drops it
        let events = [
            at("checking M.gguf", 0),
            at("downloading mmproj.gguf", 0),
            json!({ "status": "success", "reports": [] }),
        ];
        let render = |tty| {
            let mut p = PullProgress::new(tty);
            let mut out: String = events.iter().map(|e| p.event(e)).collect();
            out += &p.finish();
            out
        };
        assert_eq!(
            render(false),
            "checking M.gguf:   0.0% of 0 MiB\n\
             checking M.gguf: 100.0% of 0 MiB\n\
             downloading mmproj.gguf:   0.0% of 0 MiB\n\
             downloading mmproj.gguf: 100.0% of 0 MiB\n"
        );
        let tty = render(true);
        assert!(!tty.contains("success"), "{tty:?}");
        assert!(
            tty.ends_with("mmproj.gguf: 100.0% of 0 MiB   \n"),
            "{tty:?}"
        );
        // other streams still show their status
        let mut p = PullProgress::new(false);
        assert_eq!(p.event(&json!({ "status": "success" })), "success\n");
    }

    #[test]
    fn host_forms() {
        assert_eq!(base_url("127.0.0.1:11436"), "http://127.0.0.1:11436");
        assert_eq!(base_url(":11436"), "http://127.0.0.1:11436");
        assert_eq!(base_url("0.0.0.0:11436"), "http://127.0.0.1:11436");
        assert_eq!(base_url("[::]:11436"), "http://[::1]:11436");
        assert_eq!(base_url("http://127.0.0.1:1/"), "http://127.0.0.1:1");
        assert_eq!(base_url("mgmt-box"), "http://mgmt-box:11435");
        assert_eq!(base_url("mgmt-box:9"), "http://mgmt-box:9");
        assert_eq!(base_url("https://ai.example/"), "https://ai.example");
    }

    #[test]
    fn add_names_a_file_after_itself() {
        use std::path::Path;
        let n = |p: &str| default_add_name(Path::new(p));
        assert_eq!(n("/m/Qwen3-8B-Q4_K_M.gguf"), "Qwen3-8B-Q4_K_M");
        assert_eq!(
            n("/m/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf"),
            "Qwen3.8-Flash-Next-IQ3_S"
        );
        assert_eq!(n("/ollama/blobs/sha256-0123abcd"), "sha256-0123abcd");
        assert_eq!(n("/m/my model (v2).gguf"), "my-model--v2-");
        assert_eq!(n("/m/.gguf"), "model");
        assert_eq!(n("/m/whisper-small/"), "whisper-small");
    }

    #[test]
    fn pull_progress_off_a_terminal_prints_a_line_per_ten_percent() {
        let mut p = PullProgress::new(false);
        let mut out = String::new();
        out += &p.update("pulling manifest", None);
        // 1000 updates, as a large download produces.
        for c in 0..=1000u64 {
            out += &p.update("downloading x", Some((1000, c)));
        }
        out += &p.update("verifying", None);
        out += &p.finish();
        assert!(!out.contains('\r'), "{out}");
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 1 + 11 + 1, "{out}");
        assert_eq!(lines[1], "downloading x:   0.0% of 0 MiB");
        assert_eq!(lines[11], "downloading x: 100.0% of 0 MiB");
        assert_eq!(lines[12], "verifying");
    }

    #[test]
    fn pull_progress_restarts_its_steps_for_each_file() {
        let mut p = PullProgress::new(false);
        let mut out = String::new();
        for name in ["a", "b"] {
            for c in [0, 50, 100] {
                out += &p.update(name, Some((100, c)));
            }
        }
        assert_eq!(out.lines().count(), 6, "{out}");
    }

    #[test]
    fn pull_progress_tells_apart_files_with_the_same_status() {
        let mut p = PullProgress::new(false);
        let mut out = String::new();
        // Same name, different size; then the same file again from the start.
        for (total, c) in [
            (100, 0),
            (100, 100),
            (200, 0),
            (200, 200),
            (200, 0),
            (200, 200),
        ] {
            out += &p.update("x", Some((total, c)));
        }
        assert_eq!(
            out.lines().filter(|l| l.contains("100.0%")).count(),
            3,
            "{out}"
        );
    }

    #[test]
    fn pull_progress_shows_100_percent_when_the_last_update_was_dropped() {
        let mut p = PullProgress::new(false);
        let mut out = p.update("x", Some((100, 0)));
        out += &p.update("x", Some((100, 42)));
        out += &p.update("y", Some((100, 0)));
        assert_eq!(
            out.lines().collect::<Vec<_>>(),
            [
                "x:   0.0% of 0 MiB",
                "x:  42.0% of 0 MiB",
                "x: 100.0% of 0 MiB",
                "y:   0.0% of 0 MiB"
            ]
        );
        // An error, though, leaves the file where it was.
        assert_eq!(p.finish(), "");
    }

    #[test]
    fn pull_progress_on_a_terminal_redraws_one_line() {
        let mut p = PullProgress::new(true);
        let a = p.update("downloading x", Some((100, 10)));
        let b = p.update("downloading x", Some((100, 100)));
        assert!(a.starts_with('\r') && b.starts_with('\r'));
        assert_eq!(p.update("done", None), "\ndone\n");
        p.update("downloading y", Some((100, 10)));
        assert_eq!(p.finish(), "\n");
        assert_eq!(p.finish(), "");
    }

    #[test]
    fn pull_progress_shows_an_empty_file_as_done() {
        let mut p = PullProgress::new(false);
        assert_eq!(p.update("x", Some((0, 0))), "x: 100.0% of 0 MiB\n");
        assert_eq!(p.update("x", Some((0, 0))), "");
        assert_eq!(p.update("done", None), "done\n");
    }

    #[test]
    fn pull_progress_survives_huge_counts() {
        let mut p = PullProgress::new(false);
        let out = p.update("x", Some((u64::MAX, u64::MAX - 1)));
        assert!(out.starts_with("x:"), "{out}");
        assert_eq!(tenths(u64::MAX, u64::MAX), 10);
        assert_eq!(tenths(u64::MAX / 2, u64::MAX), 4);
    }

    #[test]
    fn stats_line_counts_tokens_per_second() {
        let done = json!({ "done": true, "eval_count": 20, "eval_duration": 500_000_000u64 });
        assert_eq!(stats_line(&done, false), "20 tokens, 40.0 tok/s");
        assert!(stats_line(&done, true).starts_with("\x1b[2m"));
        assert_eq!(stats_line(&json!({ "eval_count": 3 }), false), "3 tokens");
    }
}
