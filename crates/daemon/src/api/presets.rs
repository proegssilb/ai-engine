//! Presets API (see [`crate::presets`]).
//!
//! GET    /api/aie/presets           the presets, the active one, the last switch
//! PUT    /api/aie/presets           {name, on_request?, models | from_loaded}
//! DELETE /api/aie/presets           {name}
//! POST   /api/aie/presets/activate  {name | null}: switch, and wait for it

use super::{Body, State};
use crate::ApiError;
use crate::presets::{Entry, Preset, SwitchResult};
use axum::Json;
use serde::Deserialize;
use serde_json::{Value, json};

pub async fn list(st: State) -> Result<Json<Value>, ApiError> {
    Ok(Json(st.0.preset_status()?))
}

#[derive(Deserialize)]
pub struct PutReq {
    name: String,
    #[serde(default)]
    on_request: bool,
    models: Option<Vec<Entry>>,
    /// Take what is loaded now, each model as it is placed.
    #[serde(default)]
    from_loaded: bool,
}

pub async fn put(st: State, Body(r): Body<PutReq>) -> Result<Json<Value>, ApiError> {
    let models = match (r.models, r.from_loaded) {
        (Some(m), false) => m,
        (None, true) => st.0.loaded_entries().await,
        _ => {
            return Err(ApiError::bad_request(
                "give either `models` or `from_loaded: true`",
            ));
        }
    };
    let preset = Preset {
        on_request: r.on_request,
        models,
    };
    let preset = st.0.save_preset(&r.name, preset)?;
    let mut out = json!(preset);
    out["name"] = json!(r.name);
    Ok(Json(out))
}

#[derive(Deserialize)]
pub struct DeleteReq {
    name: String,
}

pub async fn delete(st: State, Body(r): Body<DeleteReq>) -> Result<Json<Value>, ApiError> {
    st.0.delete_preset(&r.name)?;
    Ok(Json(json!({ "deleted": r.name })))
}

pub async fn activate(st: State, Body(r): Body<Value>) -> Result<Json<SwitchResult>, ApiError> {
    // `null` deactivates, so a request without a name mustn't count as one
    let result = match r.get("name") {
        Some(Value::String(name)) => st.0.switch_preset(name.clone(), None).await?,
        Some(Value::Null) => st.0.deactivate_preset().await?,
        _ => {
            return Err(ApiError::bad_request(
                "`name` must be a preset's name, or null to deactivate",
            ));
        }
    };
    Ok(Json(result))
}
