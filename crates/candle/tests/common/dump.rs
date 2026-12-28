//! Where the two engines part on one prompt: the logits of the first steps,
//! and each layer's output at the last prompt token. llama.cpp runs on the CPU,
//! and so do we unless `AIE_CANDLE_DUMP_GPU` is set (in a `cuda` build).

use super::llama_logits::{Llama, Settings, relative};
use super::{PROMPTS, forced_code};
use aie_backend::Token;
use aie_candle::{Devices, LoadOptions, Model};
use std::path::Path;

/// `AIE_CANDLE_DUMP_PROMPT` (text; the hike prompt) and
/// `AIE_CANDLE_DUMP_FORCED` (token ids, comma separated; llama.cpp's greedy)
/// choose what runs.
pub fn dump(path: &Path, steps: usize) {
    let text = std::env::var("AIE_CANDLE_DUMP_PROMPT").unwrap_or_else(|_| PROMPTS[2].into());
    let forced: Option<Vec<Token>> = std::env::var("AIE_CANDLE_DUMP_FORCED").ok().map(|list| {
        list.split(',')
            .map(|t| t.trim().parse().expect("a token id"))
            .collect()
    });
    let tokenizer = aie_tokenizer::Tokenizer::from_gguf(
        &aie_gguf::Gguf::open_header(path).expect("a GGUF file"),
    )
    .expect("the tokenizer loads");
    let prompt = tokenizer.tokenize(&text, true).unwrap();
    let llama = Llama::load(path, false);
    // with forced tokens, the logits before each of them and after the last
    let (tokens, theirs) = match forced {
        Some(mut f) => {
            f.truncate(steps.saturating_sub(1));
            f.push(0);
            let (mut tokens, logits) = llama.run(Settings::default(), &prompt, Some(&f), 0);
            tokens.pop();
            (tokens, logits)
        }
        None => llama.run(Settings::default(), &prompt, None, steps),
    };
    let their_layers = llama.layers(Settings::default(), &prompt);
    drop(llama);

    let mut options = LoadOptions {
        model_code: forced_code(),
        ..Default::default()
    };
    if std::env::var_os("AIE_CANDLE_DUMP_GPU").is_none() {
        options.devices = Devices::all_cpu();
    }
    let model = Model::load(path, &options).expect("candle loads the model");
    let mut session = model.new_session(1024);
    aie_candle::capture_layers(true);
    let mut ours = vec![model.forward_logits(&mut session, &prompt).unwrap()];
    let our_layers = aie_candle::captured_layers();
    aie_candle::capture_layers(false);
    for &t in tokens.iter().take(theirs.len() - 1) {
        ours.push(model.forward_logits(&mut session, &[t]).unwrap());
    }

    eprintln!("{text:?}: prompt {prompt:?}, forced {tokens:?}");
    eprintln!("layer outputs at the last prompt token (relative to llama.cpp): max, RMS");
    assert_eq!(our_layers.len(), their_layers.len(), "layers seen");
    for (i, (a, b)) in our_layers.iter().zip(&their_layers).enumerate() {
        let (max, rms) = relative(a, b);
        let name = match i {
            0 => "embedding".into(),
            _ => format!("layer {}", i - 1),
        };
        let top = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!("  {name:>10}: {max:.2e} {rms:.2e} (largest value {top:.1})");
    }
    for (step, (a, b)) in ours.iter().zip(&theirs).enumerate() {
        let widest = a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let (ours_top, top) = (super::argmax(a), super::argmax(b));
        eprintln!(
            "  logits, step {step}: relative {:.2e} {:.2e}, widest {widest:.3}; \
             top {top} llama.cpp, {ours_top} ours (gap in llama.cpp's {:.3})",
            relative(a, b).0,
            relative(a, b).1,
            b[top] - b[ours_top],
        );
    }
}
