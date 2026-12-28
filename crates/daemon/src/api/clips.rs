//! Recordings in a chat request. OpenAI writes them as `input_audio` parts,
//! ollama requests as a message's `audio` list; the worker's chat request
//! marks each with a part `{"type": "audio"}` and gets the samples beside it.
//!
//! Errors never repeat the data.

use crate::ApiError;
use aie_proto::IMAGE_BASE64;
use base64::Engine as _;
use serde_json::{Value, json};

/// The most recordings one request may hold, earlier turns' included (the
/// worker's limit too).
pub const MAX_CLIPS: usize = 16;

/// The longest recording: the model's limit.
pub const MAX_CLIP_SECONDS: u32 = 30;

fn bad(m: impl Into<String>) -> ApiError {
    ApiError::bad_request(m)
}

/// The part for a recording given as base64, until [`take`] removes its data.
pub fn from_base64(data: &str) -> Result<Value, ApiError> {
    // line breaks, as `base64` writes them
    let data: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if data.is_empty() {
        return Err(bad("a recording has no data"));
    }
    // the start is enough to tell a broken one; the rest is checked when
    // it is decoded
    // (bytes: the client's text may be anything)
    let start = &data.as_bytes()[..data.len().min(64) / 4 * 4];
    if IMAGE_BASE64.decode(start).is_err() {
        return Err(bad("a recording's data isn't valid base64"));
    }
    Ok(json!({ "type": "audio", "data": data }))
}

/// The part for OpenAI's `input_audio` object: `data` and `format`, which
/// must be `wav` or `mp3` and be what the data is.
pub fn from_input_audio(audio: &Value) -> Result<Value, ApiError> {
    let data = audio["data"]
        .as_str()
        .ok_or_else(|| bad("input_audio part without data"))?;
    let format = audio["format"].as_str();
    if !matches!(format, Some("wav" | "mp3")) {
        return Err(bad("input_audio.format must be \"wav\" or \"mp3\""));
    }
    let part = from_base64(data)?;
    let data = part["data"].as_str().unwrap_or_default();
    let start = &data.as_bytes()[..data.len().min(16) / 4 * 4];
    let start = IMAGE_BASE64.decode(start).unwrap_or_default();
    let is = match format {
        Some("wav") => start.starts_with(b"RIFF") && start.get(8..12) == Some(b"WAVE"),
        // a tag, a frame, or the zeros some writers pad the start with
        _ => start.starts_with(b"ID3") || matches!(start[..], [0xff | 0, ..]),
    };
    if !is {
        return Err(bad(format!(
            "input_audio.data isn't {} audio, as its format says",
            format.unwrap_or_default()
        )));
    }
    Ok(part)
}

/// Take the recordings' data out of a worker chat request, in order,
/// refusing too many.
pub fn take(req: &mut Value) -> Result<Vec<String>, ApiError> {
    let mut out = Vec::new();
    let messages = req["messages"].as_array_mut();
    for m in messages.into_iter().flatten() {
        let parts = m.get_mut("content").and_then(Value::as_array_mut);
        for p in parts.into_iter().flatten() {
            if p["type"] == "audio"
                && let Some(Value::String(data)) = p.as_object_mut().and_then(|p| p.remove("data"))
            {
                out.push(data);
            }
        }
    }
    if out.len() > MAX_CLIPS {
        return Err(bad(format!(
            "{} recordings in one request, earlier messages included; the most is {MAX_CLIPS}",
            out.len()
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_are_checked_against_the_data() {
        let wav = IMAGE_BASE64.encode(b"RIFF\0\0\0\0WAVEfmt ");
        let mp3 = IMAGE_BASE64.encode(b"ID3\x04\0\0\0\0\0\0\0\0");
        let part =
            |data: &str, format: &str| from_input_audio(&json!({ "data": data, "format": format }));
        assert!(part(&wav, "wav").is_ok());
        assert!(part(&mp3, "mp3").is_ok());
        for (data, format) in [
            (wav.as_str(), "mp3"),
            (mp3.as_str(), "wav"),
            (wav.as_str(), "flac"),
            (wav.as_str(), "pcm16"),
            ("", "wav"),
            ("@@@@", "wav"),
        ] {
            assert_eq!(part(data, format).unwrap_err().0, 400, "{format}");
        }
        assert_eq!(
            from_input_audio(&json!({ "data": wav })).unwrap_err().0,
            400
        );
    }

    #[test]
    fn text_that_is_not_base64_is_refused_wherever_it_is_cut() {
        for data in ["é", "aé€é€é€é€é€", &format!("{}€€", "A".repeat(62))] {
            // (no panic; what is too short to check here fails the decoder)
            let _ = from_base64(data);
            let audio = json!({ "data": data, "format": "wav" });
            assert_eq!(from_input_audio(&audio).unwrap_err().0, 400, "{data}");
        }
        let cut_later = format!("{}€", "A".repeat(15));
        let audio = json!({ "data": cut_later, "format": "wav" });
        assert_eq!(from_input_audio(&audio).unwrap_err().0, 400);
    }

    #[test]
    fn data_is_taken_in_order_and_counted() {
        let clip = |d: &str| json!({ "type": "audio", "data": d });
        let mut req = json!({ "messages": [
            { "content": [clip("a"), { "type": "text", "text": "t" }] },
            { "content": "plain" },
            { "content": [clip("b")] },
        ] });
        assert_eq!(take(&mut req).unwrap(), ["a", "b"]);
        assert_eq!(req["messages"][0]["content"][0], json!({ "type": "audio" }));
        let mut many = json!({ "messages": [{ "content": vec![clip("a"); MAX_CLIPS + 1] }] });
        assert!(take(&mut many).unwrap_err().1.contains("17 recordings"));
    }
}
