//! Sampling defaults per model (#15).
//!
//! A field a request leaves out comes from the model: first config.toml's
//! `model_defaults`, then its registry params layer (kept in the store
//! manifest when pulled), then its GGUF `general.sampling.*` keys, then
//! llama.cpp's defaults.

use crate::Resolved;
use crate::workers::Sharing;
use aie_proto::worker::penalty_scope::Scope;
use aie_proto::worker::{PenaltyScope, Sampling};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::SystemTime;

/// Sampling for a model that sets none: llama.cpp's own defaults
/// (`common_params_sampling`), which is what #15 asks for.
pub fn default_sampling() -> Sampling {
    Sampling {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.05,
        seed: u32::MAX,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        count_scope: scope(Scope::Output(true)),
        repetition_penalty: 1.0,
        repetition_scope: scope(Scope::All(true)),
        penalties_requested: false,
    }
}

fn scope(s: Scope) -> Option<PenaltyScope> {
    Some(PenaltyScope { scope: Some(s) })
}

/// The window of a windowed penalty when nothing sets `repeat_last_n`.
const DEFAULT_LAST_N: i64 = 64;

/// ollama's old default `repeat_penalty`, which many clients send.
pub const CLIENT_REPEAT_PENALTY: f32 = 1.1;

/// Where a penalty's value came from, the strongest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Request,
    Config,
    Model,
}

/// Put a request's penalties in `out`, which has none.
///
/// Each value comes from the request, else config.toml, else the model, and
/// its scope follows from where it came from. An OpenAI field or a
/// config.toml default counts OpenAI's way (presence and frequency the
/// reply's tokens, repetition the prompt's too). An ollama option or a
/// model's own default counts the last `repeat_last_n` tokens, as does
/// everything once the request, or for config.toml's values config.toml,
/// sets `repeat_last_n`. 0 turns those off, a negative one counts all.
///
/// Presence and frequency share a scope: the stronger source's, when they
/// come from two.
fn penalties(r: &Requested, d: &ModelDefaults, out: &mut Sampling) {
    let n = r
        .repeat_last_n
        .or_else(|| d.value("repeat_last_n")?.as_i64())
        .unwrap_or(DEFAULT_LAST_N);
    // (value, source, scope) of a penalty that is on
    let penalty = |name: &str, asked: Option<f32>, off: f32, unwindowed: Scope| {
        let (value, source) = match asked {
            Some(v) => (v, Source::Request),
            None => match d.config.get(name) {
                Some(v) => (finite_f32(v)?, Source::Config),
                None => (finite_f32(d.model.get(name)?)?, Source::Model),
            },
        };
        // a repeat_penalty of 0 is ollama's "off" too
        let value = if value == 0.0 { off } else { value };
        let windowed = r.repeat_last_n.is_some()
            || match source {
                Source::Request => r.windowed,
                Source::Config => d.config.contains_key("repeat_last_n"),
                Source::Model => true,
            };
        let counted = match n {
            _ if !windowed => unwindowed,
            0 => return None,
            ..0 => Scope::All(true),
            _ => Scope::Last(u32::try_from(n).unwrap_or(u32::MAX)),
        };
        (value != off).then_some((value, source, counted))
    };
    let presence = penalty(
        "presence_penalty",
        r.presence_penalty,
        0.0,
        Scope::Output(true),
    );
    let frequency = penalty(
        "frequency_penalty",
        r.frequency_penalty,
        0.0,
        Scope::Output(true),
    );
    let repetition = penalty("repeat_penalty", r.repeat_penalty, 1.0, Scope::All(true));
    if let Some((_, _, s)) = [presence, frequency]
        .into_iter()
        .flatten()
        .min_by_key(|p| p.1)
    {
        out.count_scope = scope(s);
    }
    if let Some((v, _, s)) = repetition {
        out.repetition_penalty = v;
        out.repetition_scope = scope(s);
    }
    out.presence_penalty = presence.map_or(0.0, |p| p.0);
    out.frequency_penalty = frequency.map_or(0.0, |p| p.0);
    let asked = |p: Option<(f32, Source, Scope)>| p.filter(|p| p.1 == Source::Request);
    out.penalties_requested = asked(presence).is_some()
        || asked(frequency).is_some()
        || asked(repetition).is_some_and(|p| p.0 != CLIENT_REPEAT_PENALTY);
}

/// `stop` as a string or a list of strings. `Ok(None)` when it is absent
/// (or null), so the model's defaults apply; an explicit `[]` stays empty.
/// Anything else is an error, rather than quietly standing for "absent".
pub fn stop_list(v: Option<&Value>) -> Result<Option<Vec<String>>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(vec![s.clone()])),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| x.as_str().map(String::from))
            .collect::<Option<Vec<_>>>()
            .map(Some)
            .ok_or_else(|| "stop must be a string or a list of strings".to_string()),
        Some(_) => Err("stop must be a string or a list of strings".to_string()),
    }
}

/// Sampling fields a request set; `None` = up to the model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Requested {
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub seed: Option<u32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    /// OpenAI's `repetition_penalty`, ollama's `repeat_penalty`.
    pub repeat_penalty: Option<f32>,
    pub repeat_last_n: Option<i64>,
    /// The request's penalties count the last `repeat_last_n` tokens
    /// (ollama), not OpenAI's scopes.
    pub windowed: bool,
}

/// A model's defaults, in ollama's option names (`temperature`, `top_k`,
/// `top_p`, `min_p`, `stop`, ...).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelDefaults {
    /// The model's own: its registry params and GGUF keys.
    pub model: BTreeMap<String, Value>,
    /// config.toml's `model_defaults`, which override them.
    pub config: BTreeMap<String, Value>,
}

impl ModelDefaults {
    fn value(&self, k: &str) -> Option<&Value> {
        self.config.get(k).or_else(|| self.model.get(k))
    }

    fn f32(&self, k: &str) -> Option<f32> {
        finite_f32(self.value(k)?)
    }

    fn i32(&self, k: &str) -> Option<i32> {
        i32::try_from(self.value(k)?.as_i64()?).ok()
    }

    /// `stop` as the model gives it: one string or a list.
    pub fn stop(&self) -> Vec<String> {
        stop_list(self.value("stop"))
            .ok()
            .flatten()
            .unwrap_or_default()
    }

    /// config.toml's cap on thinking tokens (not a model's own).
    pub fn thinking_budget(&self) -> Option<u32> {
        let n = self.config.get("thinking_token_budget")?.as_u64()?;
        Some(u32::try_from(n).unwrap_or(u32::MAX))
    }

    /// The sampling a request gets: its own fields, then these, then
    /// llama.cpp's defaults ([`default_sampling`]).
    pub fn apply(&self, r: &Requested) -> Sampling {
        let base = default_sampling();
        let mut s = Sampling {
            temperature: r
                .temperature
                .or(self.f32("temperature"))
                .unwrap_or(base.temperature),
            top_k: r.top_k.or(self.i32("top_k")).unwrap_or(base.top_k),
            top_p: r.top_p.or(self.f32("top_p")).unwrap_or(base.top_p),
            min_p: r.min_p.or(self.f32("min_p")).unwrap_or(base.min_p),
            seed: r
                .seed
                .or_else(|| u32::try_from(self.value("seed")?.as_i64()?).ok())
                .unwrap_or(base.seed),
            ..base
        };
        penalties(r, self, &mut s);
        s
    }

    /// `/api/show`'s `parameters`: one `name value` line per default, names
    /// padded to 30 like ollama, strings quoted, a list as one line per item.
    pub fn ollama_text(&self) -> String {
        let mut lines = Vec::new();
        let mut all = self.model.clone();
        all.extend(self.config.clone());
        for (k, v) in &all {
            let items = match v {
                Value::Array(a) => a.clone(),
                other => vec![other.clone()],
            };
            for item in items {
                // `Value`'s Display quotes and escapes strings, as ollama does
                lines.push(format!("{k:<30} {item}"));
            }
        }
        lines.join("\n")
    }
}

/// GGUF `general.sampling.*` keys and the ollama options they stand for.
const GGUF_KEYS: &[(&str, &str)] = &[
    ("general.sampling.temp", "temperature"),
    ("general.sampling.top_k", "top_k"),
    ("general.sampling.top_p", "top_p"),
    ("general.sampling.min_p", "min_p"),
    ("general.sampling.penalty_repeat", "repeat_penalty"),
    ("general.sampling.penalty_last_n", "repeat_last_n"),
];

/// Defaults from a GGUF's metadata.
pub fn from_gguf(g: &aie_gguf::Gguf) -> BTreeMap<String, Value> {
    GGUF_KEYS
        .iter()
        .filter_map(|(key, name)| {
            let v = match g.get(key)? {
                // `as_f64` has no negative integers: repeat_last_n is -1
                aie_gguf::Value::I32(n) => f64::from(*n),
                v => v.as_f64()?,
            };
            // whole numbers print as integers (`temperature 1`, as ollama
            // does), others at f32 precision (0.95, not 0.949999988)
            let v = if v.fract() == 0.0 && v.abs() < 1e9 {
                Value::from(v as i64)
            } else {
                Value::from((v as f32).to_string().parse::<f64>().ok()?)
            };
            Some((name.to_string(), v))
        })
        .collect()
}

/// A number as a finite f32; `None` for one too large for it.
fn finite_f32(v: &Value) -> Option<f32> {
    let f = v.as_f64()? as f32;
    f.is_finite().then_some(f)
}

/// Whether a registry value has the type, and range, its option needs, so
/// that one the sampler can't use never hides a usable GGUF value. Options
/// this doesn't use pass as they are (they're only shown).
fn usable(key: &str, v: &Value) -> bool {
    match key {
        "temperature" | "top_p" | "min_p" => finite_f32(v).is_some(),
        "top_k" => v.as_i64().is_some_and(|k| i32::try_from(k).is_ok()),
        "seed" => v.as_i64().is_some_and(|k| u32::try_from(k).is_ok()),
        "stop" => matches!(stop_list(Some(v)), Ok(Some(_))),
        "repeat_penalty" => finite_f32(v).is_some_and(|p| p >= 0.0),
        "presence_penalty" | "frequency_penalty" => finite_f32(v).is_some(),
        "repeat_last_n" => v.as_i64().is_some(),
        _ => true,
    }
}

/// The settings of a model's `model_defaults` that apply when it loads, not
/// to a request.
pub fn sharing(config: &BTreeMap<String, Value>) -> Sharing {
    Sharing {
        reply_share: config.get("reply_share").and_then(finite_f32),
        chunk_tokens: config
            .get("shared_chunk_tokens")
            .and_then(|v| usize::try_from(v.as_u64()?).ok()),
    }
}

/// Whether config.toml may set `key` to `v` in a model's defaults.
pub fn check_setting(key: &str, v: &Value) -> Result<(), String> {
    let number = |ok: fn(f32) -> bool| finite_f32(v).is_some_and(ok);
    let whole = |min, max| v.as_i64().is_some_and(|n| (min..=max).contains(&n));
    let (ok, need) = match key {
        "temperature" => (number(|x| x >= 0.0), "a number, 0 or more"),
        "top_p" | "min_p" => (number(|x| (0.0..=1.0).contains(&x)), "a number from 0 to 1"),
        "top_k" => (whole(0, i32::MAX.into()), "a whole number, 0 or more"),
        // -1: a random one
        "seed" => (
            whole(-1, u32::MAX.into()),
            "a whole number from -1 to 2^32-1",
        ),
        "stop" => (
            matches!(stop_list(Some(v)), Ok(Some(_))),
            "a string or a list of strings",
        ),
        "repeat_penalty" => (number(|x| x >= 0.0), "a number, 0 or more"),
        "presence_penalty" | "frequency_penalty" => (number(|_| true), "a number"),
        "repeat_last_n" => (v.as_i64().is_some(), "a whole number"),
        "thinking_token_budget" => (whole(0, i64::MAX), "a whole number, 0 or more"),
        "reply_share" => (
            number(|x| aie_worker::check_reply_share(x).is_ok()),
            "a number from 0 to 0.9",
        ),
        "shared_chunk_tokens" => (
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .is_some_and(|n| aie_worker::check_prefill_chunk(n).is_ok()),
            "a whole number from 64 to 8192",
        ),
        _ => return Err(format!("unknown setting {key:?}")),
    };
    if ok {
        Ok(())
    } else {
        Err(format!("{key} must be {need}"))
    }
}

/// Registry params override the GGUF's keys of the same name, unless the
/// registry's value is the wrong type (then the GGUF's stands).
pub fn merge(registry: &BTreeMap<String, Value>, gguf: BTreeMap<String, Value>) -> ModelDefaults {
    let mut out = gguf;
    for (k, v) in registry {
        if usable(k, v) {
            out.insert(k.clone(), v.clone());
        }
    }
    ModelDefaults {
        model: out,
        config: BTreeMap::new(),
    }
}

/// Say which registry values [`merge`] passes over. Once per model file
/// read, not per request.
fn warn_unusable(name: &str, registry: &BTreeMap<String, Value>) {
    for (k, v) in registry {
        if !usable(k, v) {
            eprintln!("{name}: ignoring the registry's {k} = {v}: not the type it needs");
        }
    }
}

/// What identifies a file's contents without reading it: the file it
/// really is (a store path is a symlink to a blob named by its digest), its
/// inode, length, and change and modification times (ctime can't be set
/// back by hand, unlike mtime).
pub(crate) type Stamp = (Option<PathBuf>, u64, u64, i64, i64, Option<SystemTime>);
/// Defaults read from a GGUF, and the file as it was when read.
type Entry = (Stamp, BTreeMap<String, Value>);

/// Files whose defaults are kept; past this the cache starts over. Requests
/// may name any GGUF by path, so this bounds what they can make it hold.
const CACHE_FILES: usize = 256;

/// Reads each model's GGUF header once, until the file changes.
/// What tells a file's header apart from the one read before, so that a
/// re-pulled file isn't answered for by the old one.
pub(crate) fn stamp(path: &std::path::Path) -> Stamp {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok();
    (
        std::fs::canonicalize(path).ok(),
        meta.as_ref().map_or(0, |m| m.ino()),
        meta.as_ref().map_or(0, |m| m.len()),
        meta.as_ref().map_or(0, |m| m.ctime()),
        meta.as_ref().map_or(0, |m| m.ctime_nsec()),
        meta.as_ref().and_then(|m| m.modified().ok()),
    )
}

#[derive(Default)]
pub struct Cache(Mutex<HashMap<PathBuf, Entry>>);

/// A resolved model's defaults from a header the caller already read.
pub fn with_header(r: &Resolved, g: &aie_gguf::Gguf) -> ModelDefaults {
    merge(&registry(r), from_gguf(g))
}

fn registry(r: &Resolved) -> BTreeMap<String, Value> {
    r.manifest
        .as_ref()
        .map(|m| m.params.clone())
        .unwrap_or_default()
}

impl Cache {
    /// A resolved model's defaults. A header that can't be read gives none
    /// from the GGUF (the load will report the problem). The lock is never
    /// held while a header is read, and the read runs off the async
    /// threads, so a cold model doesn't hold up other requests.
    pub async fn get(&self, r: &Resolved) -> ModelDefaults {
        let registry = registry(r);
        let stamp = stamp(&r.path);
        // keyed by the file it really is, so aliases of one file share an entry
        let key = stamp.0.clone().unwrap_or_else(|| r.path.clone());
        {
            let cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((seen, d)) = cache.get(&key)
                && *seen == stamp
            {
                return merge(&registry, d.clone());
            }
        }
        let path = r.path.clone();
        let gguf = tokio::task::spawn_blocking(move || aie_gguf::Gguf::open_header(&path))
            .await
            .ok()
            .and_then(Result::ok)
            .map(|g| from_gguf(&g))
            .unwrap_or_default();
        warn_unusable(&r.name, &registry);
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= CACHE_FILES && !cache.contains_key(&key) {
            cache.clear();
        }
        cache.insert(key, (stamp, gguf.clone()));
        merge(&registry, gguf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn defaults(v: Value) -> ModelDefaults {
        ModelDefaults {
            model: serde_json::from_value(v).unwrap(),
            config: BTreeMap::new(),
        }
    }

    #[test]
    fn request_then_model_then_llama_cpp() {
        let d = defaults(json!({ "temperature": 1, "top_k": 20, "top_p": 0.95 }));
        // nothing asked: the model's own, and llama.cpp's min_p
        let s = d.apply(&Requested::default());
        assert_eq!(
            (s.temperature, s.top_k, s.top_p, s.min_p),
            (1.0, 20, 0.95, 0.05)
        );
        // asked: the request wins
        let s = d.apply(&Requested {
            temperature: Some(0.0),
            top_k: Some(5),
            seed: Some(7),
            ..Default::default()
        });
        assert_eq!((s.temperature, s.top_k, s.top_p, s.seed), (0.0, 5, 0.95, 7));
        // a model with no defaults: llama.cpp's
        let s = ModelDefaults::default().apply(&Requested::default());
        assert_eq!(
            (s.temperature, s.top_k, s.top_p, s.min_p, s.seed),
            (0.8, 40, 0.95, 0.05, u32::MAX)
        );
    }

    #[test]
    fn stop_is_a_string_or_strings_or_absent() {
        assert_eq!(stop_list(None), Ok(None));
        assert_eq!(stop_list(Some(&Value::Null)), Ok(None));
        assert_eq!(stop_list(Some(&json!("x"))), Ok(Some(vec!["x".into()])));
        assert_eq!(stop_list(Some(&json!([]))), Ok(Some(vec![])));
        assert!(stop_list(Some(&json!(5))).is_err());
        assert!(stop_list(Some(&json!([1]))).is_err());
        assert!(stop_list(Some(&json!(["a", 1]))).is_err());
    }

    #[test]
    fn registry_values_the_sampler_cant_use_keep_the_gguf_ones() {
        let gguf: BTreeMap<String, Value> =
            serde_json::from_value(json!({ "top_k": 20, "temperature": 0.6, "seed": 1 })).unwrap();
        let registry: BTreeMap<String, Value> = serde_json::from_value(
            json!({ "top_k": 3_000_000_000_u64, "temperature": 1e300, "seed": -1 }),
        )
        .unwrap();
        let d = merge(&registry, gguf);
        let s = d.apply(&Requested::default());
        assert_eq!((s.top_k, s.temperature, s.seed), (20, 0.6, 1));
    }

    #[test]
    fn a_wrongly_typed_registry_value_keeps_the_gguf_one() {
        let gguf: BTreeMap<String, Value> =
            serde_json::from_value(json!({ "temperature": 0.6 })).unwrap();
        let reg: BTreeMap<String, Value> =
            serde_json::from_value(json!({ "temperature": "0.5", "seed": 42 })).unwrap();
        let d = merge(&reg, gguf);
        let s = d.apply(&Requested::default());
        assert_eq!(s.temperature, 0.6);
        // and the model's own seed is used when the request has none
        assert_eq!(s.seed, 42);
    }

    #[test]
    fn registry_params_beat_gguf_keys() {
        let gguf: BTreeMap<String, Value> =
            serde_json::from_value(json!({ "temperature": 0.6, "top_k": 20 })).unwrap();
        let reg: BTreeMap<String, Value> =
            serde_json::from_value(json!({ "temperature": 1, "stop": ["<|im_end|>"] })).unwrap();
        let d = merge(&reg, gguf);
        assert_eq!(d.model["temperature"], json!(1));
        assert_eq!(d.model["top_k"], json!(20));
        assert_eq!(d.stop(), vec!["<|im_end|>"]);
    }

    #[test]
    fn reads_general_sampling_from_a_gguf() {
        let path = std::env::temp_dir().join(format!("aie-sampling-{}.gguf", std::process::id()));
        use aie_gguf::Value as G;
        let w = aie_gguf::write::Writer::new()
            .str("general.architecture", "llama")
            .kv("general.sampling.temp", G::F32(1.0))
            .kv("general.sampling.top_k", G::I32(20))
            .kv("general.sampling.top_p", G::F32(0.95))
            .kv("general.sampling.penalty_repeat", G::F32(1.05))
            .kv("general.sampling.penalty_last_n", G::I32(-1));
        w.write(std::fs::File::create(&path).unwrap()).unwrap();
        let g = aie_gguf::Gguf::open_header(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let d = from_gguf(&g);
        assert_eq!(
            Value::from(serde_json::Map::from_iter(d)),
            json!({ "temperature": 1, "top_k": 20, "top_p": 0.95,
                "repeat_penalty": 1.05, "repeat_last_n": -1 })
        );
    }

    fn with_config(model: Value, config: Value) -> ModelDefaults {
        ModelDefaults {
            config: serde_json::from_value(config).unwrap(),
            ..defaults(model)
        }
    }

    /// (presence, frequency, repetition, their two scopes, requested)
    fn resolved(r: &Requested, d: &ModelDefaults) -> (f32, f32, f32, Scope, Scope, bool) {
        let s = d.apply(r);
        let of = |p: Option<PenaltyScope>| p.unwrap().scope.unwrap();
        (
            s.presence_penalty,
            s.frequency_penalty,
            s.repetition_penalty,
            of(s.count_scope),
            of(s.repetition_scope),
            s.penalties_requested,
        )
    }

    const OUTPUT: Scope = Scope::Output(true);
    const ALL: Scope = Scope::All(true);
    const LAST: fn(u32) -> Scope = Scope::Last;

    fn openai() -> Requested {
        Requested::default()
    }

    fn ollama() -> Requested {
        Requested {
            windowed: true,
            ..Default::default()
        }
    }

    fn all_three(r: Requested) -> Requested {
        Requested {
            presence_penalty: Some(0.5),
            frequency_penalty: Some(0.25),
            repeat_penalty: Some(1.5),
            ..r
        }
    }

    #[test]
    fn no_penalties_unless_something_sets_them() {
        let none = (0.0, 0.0, 1.0, OUTPUT, ALL, false);
        for r in [openai(), ollama()] {
            assert_eq!(resolved(&r, &ModelDefaults::default()), none);
        }
        let d = defaults(json!({ "repeat_last_n": 10 }));
        assert_eq!(resolved(&ollama(), &d), none);
    }

    #[test]
    fn a_penaltys_scope_follows_its_source() {
        let settings =
            json!({ "presence_penalty": 1, "frequency_penalty": 2, "repeat_penalty": 1.25 });
        let none = json!({});
        // the request's own
        assert_eq!(
            resolved(&all_three(openai()), &ModelDefaults::default()),
            (0.5, 0.25, 1.5, OUTPUT, ALL, true)
        );
        assert_eq!(
            resolved(&all_three(ollama()), &ModelDefaults::default()),
            (0.5, 0.25, 1.5, LAST(64), LAST(64), true)
        );
        // the model's: its window, whichever API asks
        for r in [openai(), ollama()] {
            assert_eq!(
                resolved(&r, &defaults(settings.clone())),
                (1.0, 2.0, 1.25, LAST(64), LAST(64), false)
            );
        }
        // config.toml's: OpenAI's scopes
        for r in [openai(), ollama()] {
            assert_eq!(
                resolved(&r, &with_config(none.clone(), settings.clone())),
                (1.0, 2.0, 1.25, OUTPUT, ALL, false)
            );
        }
        // unless config.toml sets the window too
        let mut windowed = settings.clone();
        windowed["repeat_last_n"] = json!(16);
        assert_eq!(
            resolved(&openai(), &with_config(none.clone(), windowed)),
            (1.0, 2.0, 1.25, LAST(16), LAST(16), false)
        );
        // the model's window is not config.toml's
        assert_eq!(
            resolved(
                &openai(),
                &with_config(json!({ "repeat_last_n": 0 }), settings)
            ),
            (1.0, 2.0, 1.25, OUTPUT, ALL, false)
        );
    }

    #[test]
    fn request_then_config_then_model() {
        let d = with_config(
            json!({ "presence_penalty": 1, "frequency_penalty": 2, "repeat_penalty": 1.25 }),
            json!({ "presence_penalty": 3 }),
        );
        // presence from config.toml sets the shared scope over the model's
        assert_eq!(
            resolved(&openai(), &d),
            (3.0, 2.0, 1.25, OUTPUT, LAST(64), false)
        );
        // an explicit 0 or 1.0 beats every default, and counts nothing
        let off = Requested {
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            repeat_penalty: Some(1.0),
            ..openai()
        };
        assert_eq!(resolved(&off, &d), (0.0, 0.0, 1.0, OUTPUT, ALL, false));
        // ollama's repeat_penalty 0 is 1.0
        let zero = Requested {
            repeat_penalty: Some(0.0),
            ..ollama()
        };
        assert_eq!(resolved(&zero, &d).2, 1.0);
    }

    #[test]
    fn repeat_last_n_sets_the_window() {
        let model = json!({ "repeat_penalty": 1.25, "repeat_last_n": 32 });
        let config = json!({ "presence_penalty": 1 });
        let d = with_config(model, config);
        // the model's window for its own and for ollama's
        let r = Requested {
            frequency_penalty: Some(1.0),
            ..ollama()
        };
        assert_eq!(resolved(&r, &d), (1.0, 1.0, 1.25, LAST(32), LAST(32), true));
        let last = |n| Requested {
            repeat_last_n: Some(n),
            ..ollama()
        };
        // the request's applies to everything, config.toml's values too
        assert_eq!(
            resolved(&last(8), &d),
            (1.0, 0.0, 1.25, LAST(8), LAST(8), false)
        );
        assert_eq!(resolved(&last(-1), &d), (1.0, 0.0, 1.25, ALL, ALL, false));
        assert_eq!(resolved(&last(0), &d), (0.0, 0.0, 1.0, OUTPUT, ALL, false));
        assert_eq!(
            resolved(&all_three(last(0)), &d),
            (0.0, 0.0, 1.0, OUTPUT, ALL, false)
        );
        // a model's 0 turns off what counts its window, not OpenAI's fields
        let d = defaults(json!({ "repeat_penalty": 1.25, "repeat_last_n": 0 }));
        assert_eq!(resolved(&ollama(), &d).2, 1.0);
        assert_eq!(
            resolved(&all_three(openai()), &d),
            (0.5, 0.25, 1.5, OUTPUT, ALL, true)
        );
    }

    #[test]
    fn the_clients_usual_repeat_penalty_is_not_a_request_for_penalties() {
        let r = Requested {
            repeat_penalty: Some(1.1),
            ..ollama()
        };
        let s = resolved(&r, &ModelDefaults::default());
        assert_eq!((s.2, s.5), (1.1, false));
    }

    #[test]
    fn registry_params_beat_gguf_penalties() {
        let gguf: BTreeMap<String, Value> =
            serde_json::from_value(json!({ "repeat_penalty": 1.2, "repeat_last_n": 8 })).unwrap();
        let reg: BTreeMap<String, Value> =
            serde_json::from_value(json!({ "repeat_penalty": -1, "repeat_last_n": 16 })).unwrap();
        let s = resolved(&openai(), &merge(&reg, gguf));
        assert_eq!((s.2, s.4), (1.2, LAST(16)));
    }

    #[test]
    fn show_parameters_look_like_ollamas() {
        let d = defaults(json!({ "temperature": 1, "top_k": 20, "stop": ["<a>", "<b>"] }));
        assert_eq!(
            d.ollama_text(),
            [
                format!("{:<30} \"<a>\"", "stop"),
                format!("{:<30} \"<b>\"", "stop"),
                format!("{:<30} 1", "temperature"),
                format!("{:<30} 20", "top_k"),
            ]
            .join("\n")
        );
    }
}
