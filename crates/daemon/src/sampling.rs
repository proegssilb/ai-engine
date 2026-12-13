//! Sampling defaults per model (#15).
//!
//! A field a request leaves out comes from the model: first its registry
//! params layer (kept in the store manifest when pulled), then its GGUF
//! `general.sampling.*` keys, then llama.cpp's defaults.

use crate::Resolved;
use aie_proto::worker::Sampling;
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
    }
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
}

/// A model's own defaults, in ollama's option names (`temperature`, `top_k`,
/// `top_p`, `min_p`, `stop`, ...).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelDefaults(pub BTreeMap<String, Value>);

impl ModelDefaults {
    fn f32(&self, k: &str) -> Option<f32> {
        finite_f32(self.0.get(k)?)
    }

    fn i32(&self, k: &str) -> Option<i32> {
        i32::try_from(self.0.get(k)?.as_i64()?).ok()
    }

    /// `stop` as the model gives it: one string or a list.
    pub fn stop(&self) -> Vec<String> {
        stop_list(self.0.get("stop"))
            .ok()
            .flatten()
            .unwrap_or_default()
    }

    /// The sampling a request gets: its own fields, then these, then
    /// llama.cpp's defaults ([`default_sampling`]).
    pub fn apply(&self, r: &Requested) -> Sampling {
        let base = default_sampling();
        Sampling {
            temperature: r
                .temperature
                .or(self.f32("temperature"))
                .unwrap_or(base.temperature),
            top_k: r.top_k.or(self.i32("top_k")).unwrap_or(base.top_k),
            top_p: r.top_p.or(self.f32("top_p")).unwrap_or(base.top_p),
            min_p: r.min_p.or(self.f32("min_p")).unwrap_or(base.min_p),
            seed: r
                .seed
                .or_else(|| u32::try_from(self.0.get("seed")?.as_i64()?).ok())
                .unwrap_or(base.seed),
        }
    }

    /// `/api/show`'s `parameters`: one `name value` line per default, names
    /// padded to 30 like ollama, strings quoted, a list as one line per item.
    pub fn ollama_text(&self) -> String {
        let mut lines = Vec::new();
        for (k, v) in &self.0 {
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
];

/// Defaults from a GGUF's metadata.
pub fn from_gguf(g: &aie_gguf::Gguf) -> BTreeMap<String, Value> {
    GGUF_KEYS
        .iter()
        .filter_map(|(key, name)| {
            let v = g.get(key)?.as_f64()?;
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
        _ => true,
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
    ModelDefaults(out)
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
type Stamp = (Option<PathBuf>, u64, u64, i64, i64, Option<SystemTime>);
/// Defaults read from a GGUF, and the file as it was when read.
type Entry = (Stamp, BTreeMap<String, Value>);

/// Files whose defaults are kept; past this the cache starts over. Requests
/// may name any GGUF by path, so this bounds what they can make it hold.
const CACHE_FILES: usize = 256;

/// Reads each model's GGUF header once, until the file changes.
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
        use std::os::unix::fs::MetadataExt;
        let meta = std::fs::metadata(&r.path).ok();
        let stamp: Stamp = (
            std::fs::canonicalize(&r.path).ok(),
            meta.as_ref().map_or(0, |m| m.ino()),
            meta.as_ref().map_or(0, |m| m.len()),
            meta.as_ref().map_or(0, |m| m.ctime()),
            meta.as_ref().map_or(0, |m| m.ctime_nsec()),
            meta.as_ref().and_then(|m| m.modified().ok()),
        );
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
        ModelDefaults(serde_json::from_value(v).unwrap())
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
        assert_eq!(d.0["temperature"], json!(1));
        assert_eq!(d.0["top_k"], json!(20));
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
            .kv("general.sampling.top_p", G::F32(0.95));
        w.write(std::fs::File::create(&path).unwrap()).unwrap();
        let g = aie_gguf::Gguf::open_header(&path).unwrap();
        std::fs::remove_file(&path).ok();
        let d = from_gguf(&g);
        assert_eq!(
            Value::from(serde_json::Map::from_iter(d)),
            json!({ "temperature": 1, "top_k": 20, "top_p": 0.95 })
        );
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
