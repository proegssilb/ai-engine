//! Daemon configuration: defaults, overridden by `$AIE_HOME/config.toml`,
//! overridden by the environment.

use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Config {
    /// Where the API listens. Localhost by default; no built-in auth
    /// (features.md): put a gateway in front for anything else.
    pub listen: SocketAddr,
    /// A second address for the web UI and model management (pull, add,
    /// delete, placement, machine stats). Unset (the default), everything is
    /// on `listen`. Set, `listen` keeps only inference and model listing, so
    /// a gateway can reach it while the management address is firewalled
    /// separately (see `api::inference_router`).
    pub management_listen: Option<SocketAddr>,
    /// Everything the daemon keeps: store, placements, sockets, logs.
    pub home: PathBuf,
    /// Model store roots, one per disk (default `$AIE_HOME/store`). A model's
    /// store is its disk tier; pulls go to the first unless told otherwise.
    pub stores: Vec<PathBuf>,
    /// How long an idle model stays loaded (30 minutes by default; ollama's
    /// is 5). A request's own `keep_alive` overrides it.
    pub keep_alive: Duration,
    /// How long a preset switch waits for a model's requests before it stops
    /// it anyway.
    pub preset_drain_timeout: Duration,
    /// How long a preset is up before a request may switch away from it.
    pub preset_min_uptime: Duration,
    /// Context length when a request doesn't say.
    pub n_ctx: u32,
    /// Prompt tokens per batch.
    pub n_batch: u32,
    /// CPU threads per worker (0 = all cores).
    pub threads: i32,
    /// How long a worker may take to load and check its placement.
    pub load_timeout: Duration,
    /// Start workers with swap forbidden (systemd user scope) when possible,
    /// so the RAM tier stays in RAM without mlock.
    pub forbid_worker_swap: bool,
    /// Whether requests without a session id share one prompt cache per
    /// model copy (the default). Off, each such request starts from an
    /// empty cache. A shared deployment should turn this off, or have its
    /// gateway require a session id, so clients can't learn from
    /// `cached_tokens` how much of their prompt matched another's.
    pub anonymous_cache: bool,
    /// Requests a candle worker runs at once (continuous batching); the
    /// rest queue. Default 4; 1 serves one at a time, as llama.cpp always
    /// does (it ignores this). `AIE_MAX_BATCH` overrides the file.
    pub max_batch: usize,
    /// Token positions of KV cache a candle worker shares between its
    /// requests; 0 = `n_ctx * max_batch`. `AIE_KV_TOKENS` overrides the file.
    pub kv_tokens: u64,
    /// Whether the file or the environment sets `max_batch` or `kv_tokens`.
    /// Set, the pool they make is used as it is; otherwise candle may make
    /// it smaller than `max_batch` contexts so that a model fits.
    pub fixed_pool: bool,
    /// Prompt tokens a candle worker prefills in one model step (64 to
    /// 8192; default 1024). Longer steps prefill faster, need more GPU
    /// memory and hold up other requests' tokens for longer.
    /// `AIE_PREFILL_CHUNK_TOKENS` overrides the file.
    pub prefill_chunk_tokens: usize,
    /// Whether a candle worker tells the kernel to drop the page-cache pages
    /// of the experts it reads from disk (`posix_fadvise(DONTNEED)`). On by
    /// default, so its expert cache is not doubled by the page cache; under
    /// a memory cap that can leave memory unused, so it can be turned off.
    /// `AIE_CANDLE_DROP_PAGE_CACHE` (0 or 1) overrides the file.
    pub candle_drop_page_cache: bool,
    /// Whether the daemon keeps a routing profile per candle model (which
    /// experts the router picks) and plans with it: the most used experts
    /// stay in RAM when only some fit. On by default; off, experts are the
    /// lowest numbers first and no profile is read or written.
    /// `AIE_ROUTING_PROFILES` (0 or 1) overrides the file.
    pub routing_profiles: bool,
    /// The most tokens one picture may take on a candle worker (a token is
    /// 32x32 pixels with Qwen's vision towers): bigger pictures are scaled
    /// down. Default 4096; 0 turns image input off. `AIE_MAX_IMAGE_TOKENS`
    /// overrides the file.
    pub max_image_tokens: usize,
    /// API keys for the endpoints that change models or placements (see
    /// `api::auth`). Empty: they are open. From `api_keys` in config.toml
    /// plus `AIE_API_KEY`.
    pub api_keys: Vec<String>,
    /// Sampling defaults by model name, in ollama's option names
    /// (`[model_defaults."NAME"]`). They override the model's own.
    pub model_defaults: ModelSettings,
    /// The executable to start workers with (`<exe> worker ...`); the daemon's own by default.
    pub worker_exe: PathBuf,
}

/// The `config.toml` file; every field optional.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    listen: Option<SocketAddr>,
    management_listen: Option<SocketAddr>,
    store: Option<PathBuf>,
    stores: Option<Vec<PathBuf>>,
    keep_alive: Option<String>,
    preset_drain_timeout: Option<String>,
    preset_min_uptime: Option<String>,
    n_ctx: Option<u32>,
    n_batch: Option<u32>,
    threads: Option<i32>,
    load_timeout: Option<String>,
    forbid_worker_swap: Option<bool>,
    anonymous_cache: Option<bool>,
    max_batch: Option<usize>,
    kv_tokens: Option<u64>,
    prefill_chunk_tokens: Option<usize>,
    candle_drop_page_cache: Option<bool>,
    routing_profiles: Option<bool>,
    max_image_tokens: Option<usize>,
    api_keys: Option<Vec<String>>,
    model_defaults: Option<ModelSettings>,
}

/// `model_defaults`: each model's settings by name.
pub type ModelSettings = BTreeMap<String, BTreeMap<String, Value>>;

/// Refuse a model name that is no reference, and a setting that is unknown
/// or out of range.
fn check_model_defaults(all: &ModelSettings) -> Result<(), String> {
    for (name, settings) in all {
        let at = |e: String| format!("model_defaults.{name:?}: {e}");
        aie_store::ModelRef::parse(name).map_err(|e| at(e.to_string()))?;
        for (key, v) in settings {
            crate::sampling::check_setting(key, v).map_err(at)?;
        }
    }
    Ok(())
}

pub const DEFAULT_PORT: u16 = 11435;

impl Config {
    /// Defaults under `home`.
    pub fn new(home: PathBuf) -> Config {
        Config {
            listen: SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT)),
            management_listen: None,
            stores: vec![home.join("store")],
            home,
            keep_alive: Duration::from_secs(30 * 60),
            preset_drain_timeout: Duration::from_secs(600),
            preset_min_uptime: Duration::from_secs(30),
            n_ctx: 4096,
            n_batch: 512,
            threads: 0,
            load_timeout: Duration::from_secs(1800),
            forbid_worker_swap: true,
            anonymous_cache: true,
            max_batch: 4,
            kv_tokens: 0,
            fixed_pool: false,
            prefill_chunk_tokens: aie_worker::DEFAULT_PREFILL_CHUNK,
            candle_drop_page_cache: true,
            routing_profiles: true,
            max_image_tokens: aie_worker::DEFAULT_MAX_IMAGE_TOKENS,
            api_keys: Vec::new(),
            model_defaults: BTreeMap::new(),
            worker_exe: std::env::current_exe().unwrap_or_else(|_| PathBuf::from("ai-engine")),
        }
    }

    /// `$AIE_HOME` (default `~/.ai-engine`), its `config.toml`, then
    /// `AIE_HOST` and `AIE_MANAGEMENT_HOST`.
    pub fn load() -> Result<Config, String> {
        let home = std::env::var_os("AIE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".ai-engine")))
            .ok_or("set AIE_HOME or HOME")?;
        let mut c = Config::new(home);
        let path = c.home.join("config.toml");
        if path.exists() {
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let f: File = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            if let Some(v) = f.listen {
                c.listen = v;
            }
            if let Some(v) = f.management_listen {
                c.management_listen = Some(v);
            }
            if let Some(v) = f.store {
                c.stores = vec![v];
            }
            if let Some(v) = f.stores {
                if v.is_empty() {
                    return Err(format!("{}: stores is empty", path.display()));
                }
                c.stores = v;
            }
            if let Some(v) = f.keep_alive {
                c.keep_alive =
                    parse_duration(&v).ok_or(format!("keep_alive: bad duration {v:?}"))?;
            }
            if let Some(v) = f.n_ctx {
                c.n_ctx = v;
            }
            if let Some(v) = f.n_batch {
                c.n_batch = v;
            }
            if let Some(v) = f.threads {
                c.threads = v;
            }
            if let Some(v) = f.forbid_worker_swap {
                c.forbid_worker_swap = v;
            }
            if let Some(v) = f.anonymous_cache {
                c.anonymous_cache = v;
            }
            if let Some(v) = f.max_batch {
                c.max_batch = check_max_batch(v).map_err(|e| format!("{}: {e}", path.display()))?;
                c.fixed_pool = true;
            }
            if let Some(v) = f.kv_tokens {
                c.kv_tokens = v;
                c.fixed_pool = true;
            }
            if let Some(v) = f.prefill_chunk_tokens {
                c.prefill_chunk_tokens = aie_worker::check_prefill_chunk(v)
                    .map_err(|e| format!("{}: prefill_chunk_tokens: {e}", path.display()))?;
            }
            if let Some(v) = f.candle_drop_page_cache {
                c.candle_drop_page_cache = v;
            }
            if let Some(v) = f.routing_profiles {
                c.routing_profiles = v;
            }
            if let Some(v) = f.max_image_tokens {
                c.max_image_tokens = v;
            }
            if let Some(v) = f.api_keys {
                // a blank key would be one anybody could send
                if v.iter().any(|k| k.trim().is_empty()) {
                    return Err(format!("{}: api_keys has a blank key", path.display()));
                }
                c.api_keys = v.into_iter().map(|k| k.trim().to_string()).collect();
            }
            if let Some(v) = f.model_defaults {
                check_model_defaults(&v).map_err(|e| format!("{}: {e}", path.display()))?;
                c.model_defaults = v;
            }
            if let Some(v) = f.load_timeout {
                c.load_timeout =
                    parse_duration(&v).ok_or(format!("load_timeout: bad duration {v:?}"))?;
            }
            if let Some(v) = f.preset_drain_timeout {
                c.preset_drain_timeout = parse_duration(&v)
                    .ok_or(format!("preset_drain_timeout: bad duration {v:?}"))?;
            }
            if let Some(v) = f.preset_min_uptime {
                c.preset_min_uptime =
                    parse_duration(&v).ok_or(format!("preset_min_uptime: bad duration {v:?}"))?;
            }
        }
        if let Ok(v) = std::env::var("AIE_MAX_BATCH") {
            c.max_batch = v
                .trim()
                .parse()
                .map_err(|_| format!("AIE_MAX_BATCH: not a number: {v:?}"))
                .and_then(|n| check_max_batch(n).map_err(|e| format!("AIE_MAX_BATCH: {e}")))?;
            c.fixed_pool = true;
        }
        if let Ok(v) = std::env::var("AIE_KV_TOKENS") {
            c.kv_tokens = v
                .trim()
                .parse()
                .map_err(|_| format!("AIE_KV_TOKENS: not a number: {v:?}"))?;
            c.fixed_pool = true;
        }
        if let Ok(v) = std::env::var("AIE_PREFILL_CHUNK_TOKENS") {
            c.prefill_chunk_tokens = parse_prefill_chunk(&v)?;
        }
        if let Ok(v) = std::env::var("AIE_MAX_IMAGE_TOKENS") {
            c.max_image_tokens = v
                .trim()
                .parse()
                .map_err(|_| format!("AIE_MAX_IMAGE_TOKENS: not a number: {v:?}"))?;
        }
        for (var, field) in [
            ("AIE_CANDLE_DROP_PAGE_CACHE", &mut c.candle_drop_page_cache),
            ("AIE_ROUTING_PROFILES", &mut c.routing_profiles),
        ] {
            if let Ok(v) = std::env::var(var) {
                *field = parse_bool(&v).ok_or(format!("{var}: not 0 or 1: {v:?}"))?;
            }
        }
        if let Ok(k) = std::env::var("AIE_API_KEY")
            && !k.trim().is_empty()
        {
            c.api_keys.push(k.trim().to_string());
        }
        if let Ok(h) = std::env::var("AIE_HOST") {
            c.listen = parse_host(&h).ok_or(format!("AIE_HOST: bad address {h:?}"))?;
        }
        if let Ok(h) = std::env::var("AIE_MANAGEMENT_HOST") {
            c.management_listen = if h.trim().is_empty() {
                None
            } else {
                Some(parse_host(&h).ok_or(format!("AIE_MANAGEMENT_HOST: bad address {h:?}"))?)
            };
        }
        Ok(c)
    }
}

/// Whether two listen addresses would take the same socket: equal, or on
/// the same port with one a wildcard that covers the other (`0.0.0.0`
/// covers IPv4, `::` covers both). Port 0 picks a free port, so it never
/// clashes.
pub fn overlap(a: SocketAddr, b: SocketAddr) -> bool {
    let covers =
        |w: SocketAddr, o: SocketAddr| w.ip().is_unspecified() && (w.is_ipv6() || o.is_ipv4());
    a.port() != 0 && a.port() == b.port() && (a.ip() == b.ip() || covers(a, b) || covers(b, a))
}

/// `host:port`, `host` (default port) or `:port`.
pub fn parse_host(s: &str) -> Option<SocketAddr> {
    let s = s.trim().trim_start_matches("http://");
    if let Ok(a) = s.parse() {
        return Some(a);
    }
    if let Some(port) = s.strip_prefix(':') {
        return Some(SocketAddr::from(([127, 0, 0, 1], port.parse().ok()?)));
    }
    format!("{s}:{DEFAULT_PORT}").parse().ok()
}

/// ollama-style durations: `"5m"`, `"1h30m"`, `"90s"`, `"300"` (seconds).
pub fn parse_duration(s: &str) -> Option<Duration> {
    let s = s.trim();
    if let Ok(n) = s.parse::<f64>() {
        return (n >= 0.0).then(|| Duration::from_secs_f64(n));
    }
    let mut total = 0.0;
    let mut num = String::new();
    let mut chars = s.chars().peekable();
    let mut any = false;
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() || c == '.' {
            num.push(c);
            continue;
        }
        let unit = if c == 'm' && chars.peek() == Some(&'s') {
            chars.next();
            0.001
        } else {
            match c {
                'h' => 3600.0,
                'm' => 60.0,
                's' => 1.0,
                _ => return None,
            }
        };
        total += num.parse::<f64>().ok()? * unit;
        num.clear();
        any = true;
    }
    (any && num.is_empty()).then(|| Duration::from_secs_f64(total))
}

/// `1`, `true`, `on`, `yes` or `0`, `false`, `off`, `no` (any case).
pub fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// The most requests one batching engine may run together.
pub const MAX_BATCH_LIMIT: usize = 256;

fn parse_prefill_chunk(v: &str) -> Result<usize, String> {
    v.trim()
        .parse()
        .map_err(|_| format!("not a number: {v:?}"))
        .and_then(aie_worker::check_prefill_chunk)
        .map_err(|e| format!("AIE_PREFILL_CHUNK_TOKENS: {e}"))
}

fn check_max_batch(n: usize) -> Result<usize, String> {
    if n > MAX_BATCH_LIMIT {
        return Err(format!(
            "max_batch {n} is over the limit of {MAX_BATCH_LIMIT}"
        ));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_chunk_from_file_and_environment_text() {
        let f: File = toml::from_str("prefill_chunk_tokens = 2048").unwrap();
        assert_eq!(f.prefill_chunk_tokens, Some(2048));
        assert_eq!(Config::new("/x".into()).prefill_chunk_tokens, 1024);
        assert_eq!(parse_prefill_chunk(" 64 "), Ok(64));
        assert_eq!(parse_prefill_chunk("8192"), Ok(8192));
        for bad in ["0", "63", "8193", "-1", "big"] {
            let e = parse_prefill_chunk(bad).unwrap_err();
            assert!(e.starts_with("AIE_PREFILL_CHUNK_TOKENS"), "{e}");
        }
    }

    #[test]
    fn model_defaults_are_read_and_checked() {
        let parse = |text: &str| {
            let f: File = toml::from_str(text).map_err(|e| e.to_string())?;
            let all = f.model_defaults.unwrap_or_default();
            check_model_defaults(&all).map(|()| all)
        };
        assert!(Config::new("/x".into()).model_defaults.is_empty());
        let all = parse(
            "[model_defaults.\"hf.co/a/b:Q8_0\"]\n\
             temperature = 0.6\ntop_k = 20\ntop_p = 0.9\nmin_p = 0\nseed = -1\n\
             stop = [\"x\"]\nrepeat_penalty = 1.1\nrepeat_last_n = -1\n\
             presence_penalty = 1.5\nfrequency_penalty = -0.5\n\
             thinking_token_budget = 0\nreply_share = 0.9\n\
             shared_chunk_tokens = 256\n",
        )
        .unwrap();
        assert_eq!(all["hf.co/a/b:Q8_0"]["presence_penalty"], 1.5);
        assert_eq!(all["hf.co/a/b:Q8_0"].len(), 13);
        for bad in [
            "presence_penalti = 1",
            "presence_penalty = \"1\"",
            "presence_penalty = nan",
            "frequency_penalty = inf",
            "repeat_penalty = -1.0",
            "temperature = -0.1",
            "top_p = 1.5",
            "min_p = 2",
            "top_k = -1",
            "top_k = 1.5",
            "seed = -2",
            "repeat_last_n = 1.5",
            "stop = 3",
            "num_ctx = 4096",
            "thinking_token_budget = -1",
            "thinking_token_budget = 1.5",
            "reply_share = 1",
            "reply_share = -0.1",
            "reply_share = \"half\"",
            "shared_chunk_tokens = 63",
            "shared_chunk_tokens = 256.5",
        ] {
            let e = parse(&format!("[model_defaults.\"local/m\"]\n{bad}")).unwrap_err();
            assert!(e.contains("local/m"), "{bad}: {e}");
        }
        // a name no request could use
        assert!(parse("[model_defaults.\"qwen3\"]\ntop_k = 1").is_err());
    }

    #[test]
    fn image_tokens_are_capped_at_4096_by_default() {
        assert_eq!(Config::new("/x".into()).max_image_tokens, 4096);
        let f: File = toml::from_str("max_image_tokens = 0").unwrap();
        assert_eq!(f.max_image_tokens, Some(0));
        assert!(toml::from_str::<File>("max_image_tokens = -1").is_err());
    }

    #[test]
    fn max_batch_is_capped() {
        assert_eq!(check_max_batch(0), Ok(0));
        assert_eq!(check_max_batch(256), Ok(256));
        assert!(check_max_batch(257).unwrap_err().contains("256"));
    }

    #[test]
    fn switches_read_the_usual_spellings() {
        for t in ["1", "true", "ON", " yes "] {
            assert_eq!(parse_bool(t), Some(true), "{t}");
        }
        for f in ["0", "false", "Off", "no"] {
            assert_eq!(parse_bool(f), Some(false), "{f}");
        }
        assert_eq!(parse_bool(""), None);
        assert_eq!(parse_bool("2"), None);
        // both settings are on by default and can be named in config.toml
        let c = Config::new("/h".into());
        assert!(c.candle_drop_page_cache && c.routing_profiles);
        let f: File =
            toml::from_str("candle_drop_page_cache = false\nrouting_profiles = false").unwrap();
        assert_eq!(
            (f.candle_drop_page_cache, f.routing_profiles),
            (Some(false), Some(false))
        );
    }

    #[test]
    fn durations() {
        assert_eq!(parse_duration("5m"), Some(Duration::from_secs(300)));
        assert_eq!(parse_duration("1h30m"), Some(Duration::from_secs(5400)));
        assert_eq!(parse_duration("90"), Some(Duration::from_secs(90)));
        assert_eq!(parse_duration("250ms"), Some(Duration::from_millis(250)));
        assert_eq!(parse_duration("5x"), None);
        assert_eq!(parse_duration("5"), Some(Duration::from_secs(5)));
        assert_eq!(parse_duration("m"), None);
    }

    #[test]
    fn preset_durations_are_read_and_have_defaults() {
        let c = Config::new("/x".into());
        assert_eq!(c.preset_drain_timeout, Duration::from_secs(600));
        assert_eq!(c.preset_min_uptime, Duration::from_secs(30));
        let f: File =
            toml::from_str("preset_drain_timeout = \"1m\"\npreset_min_uptime = \"0\"").unwrap();
        assert_eq!(f.preset_drain_timeout.as_deref(), Some("1m"));
        assert_eq!(f.preset_min_uptime.as_deref(), Some("0"));
    }

    #[test]
    fn overlapping_addresses() {
        let a = |s: &str| s.parse::<SocketAddr>().unwrap();
        assert!(overlap(a("127.0.0.1:1"), a("127.0.0.1:1")));
        assert!(overlap(a("0.0.0.0:1"), a("127.0.0.1:1")));
        assert!(overlap(a("127.0.0.1:1"), a("[::]:1")));
        assert!(overlap(a("[::]:1"), a("0.0.0.0:1")));
        assert!(!overlap(a("127.0.0.1:1"), a("127.0.0.1:2")));
        assert!(!overlap(a("0.0.0.0:1"), a("0.0.0.0:2")));
        assert!(!overlap(a("127.0.0.1:1"), a("10.0.0.1:1")));
        assert!(!overlap(a("0.0.0.0:1"), a("[::1]:1")));
        assert!(overlap(a("[::1]:1"), a("[::]:1")));
        assert!(!overlap(a("127.0.0.1:0"), a("127.0.0.1:0")));
    }

    #[test]
    fn hosts() {
        assert_eq!(
            parse_host("0.0.0.0:8080"),
            Some(SocketAddr::from(([0, 0, 0, 0], 8080)))
        );
        assert_eq!(
            parse_host(":9000"),
            Some(SocketAddr::from(([127, 0, 0, 1], 9000)))
        );
        assert_eq!(
            parse_host("127.0.0.1"),
            Some(SocketAddr::from(([127, 0, 0, 1], DEFAULT_PORT)))
        );
        assert_eq!(
            parse_host("http://127.0.0.1:1"),
            Some(SocketAddr::from(([127, 0, 0, 1], 1)))
        );
    }
}
