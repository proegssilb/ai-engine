//! Which engine runs a model ([`Backend::Auto`]), decided once, before
//! anything is loaded, by the worker: it is the only process that may open
//! the GPUs. [`settle`] is what both the load and the dry run go through, so
//! they choose alike; [`resolve`] is the rule, over facts it asks for.
//! llama.cpp is asked nothing about a model that ends on candle.

use crate::{Config, Placement, candle_backend};
use aie_plan::{Backend, Engine, Intent};

/// What the model is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    Chat,
    Embedding,
    Speech,
}

/// What [`resolve`] chose.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Resolution {
    pub engine: Engine,
    /// One sentence for the user, when the choice was the engine's to make.
    pub reason: Option<String>,
    /// A layout to load with, where the user saved no placement.
    pub layout: Option<Intent>,
    /// The KV pool candle is to make, in token positions, where one was
    /// chosen for it.
    pub kv_tokens: Option<u64>,
}

/// The choice for a model with the `saved` placement (`None`: the user saved
/// none).
///
/// - `support`: whether candle computes what the files describe.
/// - `saved_fits`: whether candle can run the saved placement as it is, and
///   with which KV pool.
/// - `layout`: a candle layout for a model with no saved placement, and its
///   KV pool.
///
/// Each is asked only when the choice depends on it.
pub(crate) fn resolve(
    saved: Option<&Intent>,
    model: Use,
    support: impl FnOnce() -> Result<(), String>,
    saved_fits: impl FnOnce(&Intent) -> Result<u64, String>,
    layout: impl FnOnce() -> Result<(Intent, u64), String>,
) -> Resolution {
    let chose = |engine, reason: Option<String>| Resolution {
        engine,
        reason,
        layout: None,
        kv_tokens: None,
    };
    match saved.map(|i| i.backend) {
        Some(Backend::Llama) => return chose(Engine::Llama, None),
        Some(Backend::Candle) => return chose(Engine::Candle, None),
        Some(Backend::Auto) | None => {}
    }
    let candle = |why: &str| chose(Engine::Candle, Some(why.into()));
    let llama = |why: String| chose(Engine::Llama, Some(why));
    match model {
        Use::Embedding => return candle("Embedding models run on candle."),
        Use::Speech => return candle("Speech-to-text models run on candle."),
        Use::Chat => {}
    }
    if let Err(why) = support() {
        return llama(format!(
            "llama.cpp, because candle can't run this model: {why}."
        ));
    }
    match saved {
        Some(intent) => match saved_fits(intent) {
            Ok(kv) => Resolution {
                kv_tokens: Some(kv),
                ..candle("candle supports this model and can run its saved placement.")
            },
            Err(why) => llama(format!(
                "llama.cpp, because candle can't run the saved placement: {why}."
            )),
        },
        None => match layout() {
            Ok((intent, kv)) => Resolution {
                layout: Some(intent),
                kv_tokens: Some(kv),
                ..candle("candle supports this model and it fits.")
            },
            Err(why) => llama(format!(
                "llama.cpp, because candle has no layout for this model here: {why}."
            )),
        },
    }
}

/// `cfg` with the engine decided: its placement names it, and the thread
/// count and KV pool are that engine's. Also the reason, when the choice was
/// the engine's.
pub(crate) fn settle(cfg: &Config) -> Result<(Config, Option<String>), String> {
    let (saved, margin) = match &cfg.placement {
        Placement::Planned { .. } => return Ok((cfg.clone(), None)),
        Placement::Intent { intent } => (Some(intent), 0),
        Placement::Auto { margin, .. } => (None, *margin),
    };
    // a speech model is a folder, with no GGUF to read
    let shards = match cfg.bundle {
        Some(_) => Err("not a GGUF file".to_string()),
        None => aie_gguf::open_shards(&cfg.model, true).map_err(|e| e.to_string()),
    };
    let shards = shards.as_deref();
    let model = match (cfg.bundle, shards) {
        (Some(_), _) => Use::Speech,
        (None, Ok([first, ..])) if aie_gguf::embeds(&first.gguf) => Use::Embedding,
        _ => Use::Chat,
    };
    let support = || aie_candle::support(shards.map_err(String::clone)?);
    // an explicit choice stands; say what `Auto` would have seen
    if model == Use::Chat
        && saved.is_some_and(|i| i.backend == Backend::Candle)
        && let Err(why) = support()
    {
        eprintln!(
            "warning: the placement asks for candle, which may not run this model as it is: {why}"
        );
    }
    let chosen = resolve(
        saved,
        model,
        support,
        |intent| candle_backend::saved_pool(cfg, shards.map_err(String::clone)?, intent),
        || candle_backend::auto_layout(cfg, shards.map_err(String::clone)?, margin),
    );
    Ok((apply(cfg, &chosen), chosen.reason))
}

/// `cfg` as the engine chosen is to load it.
fn apply(cfg: &Config, chosen: &Resolution) -> Config {
    let mut cfg = cfg.clone();
    match (&mut cfg.placement, &chosen.layout) {
        (Placement::Intent { intent }, _) => intent.backend = chosen.engine.into(),
        (placement, Some(layout)) => {
            *placement = Placement::Intent {
                intent: layout.clone(),
            }
        }
        // llama.cpp's own fit
        _ => {}
    }
    if chosen.engine == Engine::Candle {
        if cfg.candle.threads > 0 {
            cfg.context.threads = cfg.candle.threads;
        }
        if let Some(kv) = chosen.kv_tokens {
            cfg.context.kv_tokens = kv;
        }
    }
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;
    use aie_plan::Tier;

    fn saved(backend: Backend) -> Intent {
        let mut i = Intent::all_on(Tier::Ram, 128);
        i.backend = backend;
        i
    }

    /// [`resolve`] with what each question answers; `None`: it must not be
    /// asked.
    fn run(
        saved: Option<&Intent>,
        model: Use,
        support: Option<Result<(), &str>>,
        saved_fits: Option<Result<u64, &str>>,
        layout: Option<Result<u64, &str>>,
    ) -> Resolution {
        resolve(
            saved,
            model,
            || support.expect("support asked").map_err(String::from),
            |_| saved_fits.expect("saved asked").map_err(String::from),
            || {
                let kv = layout.expect("layout asked").map_err(String::from)?;
                Ok((self::saved(Backend::Candle), kv))
            },
        )
    }

    #[test]
    fn the_resolution_table() {
        use Engine::{Candle, Llama};
        // an explicit choice is used, with no question and no fallback
        for (backend, engine) in [(Backend::Llama, Llama), (Backend::Candle, Candle)] {
            for model in [Use::Chat, Use::Embedding, Use::Speech] {
                let r = run(Some(&saved(backend)), model, None, None, None);
                assert_eq!((r.engine, r.reason), (engine, None));
            }
        }
        let auto = saved(Backend::Auto);
        for placement in [None, Some(&auto)] {
            for model in [Use::Embedding, Use::Speech] {
                let r = run(placement, model, None, None, None);
                assert_eq!(r.engine, Candle);
                assert!(r.reason.is_some());
            }
            // unsupported: llama.cpp, with the reason
            let r = run(placement, Use::Chat, Some(Err("it has X")), None, None);
            assert_eq!((r.engine, r.layout, r.kv_tokens), (Llama, None, None));
            assert!(r.reason.unwrap().contains("it has X"));
        }
        // a saved placement
        let r = run(Some(&auto), Use::Chat, Some(Ok(())), Some(Ok(512)), None);
        assert_eq!((r.engine, r.kv_tokens, r.layout), (Candle, Some(512), None));
        assert!(r.reason.is_some());
        let r = run(
            Some(&auto),
            Use::Chat,
            Some(Ok(())),
            Some(Err("too big")),
            None,
        );
        assert_eq!((r.engine, r.kv_tokens), (Llama, None));
        assert!(r.reason.unwrap().contains("too big"));
        // none saved
        let r = run(None, Use::Chat, Some(Ok(())), None, Some(Ok(256)));
        assert_eq!((r.engine, r.kv_tokens), (Candle, Some(256)));
        assert!(r.layout.is_some() && r.reason.is_some());
        let r = run(None, Use::Chat, Some(Ok(())), None, Some(Err("no room")));
        assert_eq!((r.engine, r.layout), (Llama, None));
        assert!(r.reason.unwrap().contains("no room"));
    }

    #[test]
    fn each_engine_gets_its_own_threads_and_candle_its_pool() {
        let mut cfg: Config = serde_json::from_value(serde_json::json!({
            "model": "m.gguf",
            "placement": { "Auto": { "n_ctx_min": 1, "margin": 0 } },
            "pin": crate::PinOptions::default(),
            "context": crate::ContextParams::default(),
        }))
        .unwrap();
        cfg.context.threads = 3;
        cfg.candle.threads = 7;
        let chosen = |engine, layout: Option<Intent>, kv_tokens| Resolution {
            engine,
            reason: None,
            layout,
            kv_tokens,
        };
        let llama = apply(&cfg, &chosen(Engine::Llama, None, None));
        assert_eq!((llama.context.threads, llama.backend()), (3, Backend::Auto));
        let layout = saved(Backend::Candle);
        let candle = apply(&cfg, &chosen(Engine::Candle, Some(layout), Some(99)));
        assert_eq!((candle.context.threads, candle.context.kv_tokens), (7, 99));
        assert_eq!(candle.backend(), Backend::Candle);
        // a saved placement says which engine it got
        let llama = apply(
            &Config {
                placement: Placement::Intent {
                    intent: saved(Backend::Auto),
                },
                ..cfg
            },
            &chosen(Engine::Llama, None, None),
        );
        assert_eq!(
            (llama.context.threads, llama.backend()),
            (3, Backend::Llama)
        );
    }
}
