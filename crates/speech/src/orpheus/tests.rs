//! Against `fixtures/goldens/orpheus` (tools/goldens/orpheus_goldens.py): a
//! tiny random SNAC with the samples the `snac` package decodes, and the codes
//! the publisher's token rule reads from a token stream. The engine is a
//! scripted one, or the chat engine on a tiny GGUF made here, with Orpheus's
//! token layout.

use super::*;
use aie_backend::EngineStats;
use aie_gguf::{GgmlType, Value, write::Writer};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

fn fixture(part: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/goldens/orpheus")
        .join(part)
}

fn goldens() -> HashMap<String, candle_core::Tensor> {
    candle_core::safetensors::load(fixture("goldens.safetensors"), &Device::Cpu).unwrap()
}

fn ints(g: &HashMap<String, candle_core::Tensor>, name: &str) -> Vec<u32> {
    let v: Vec<i32> = g[name].to_vec1().unwrap();
    v.into_iter().map(|v| v as u32).collect()
}

fn codec(part: &str) -> Codec {
    Codec::load(&fixture(part), &Device::Cpu).unwrap().0
}

fn largest_difference(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// The samples are within 1 and computed in F32 through some dozens of
/// operations, in another order than PyTorch's: a few units in the last place.
const TOLERANCE: f32 = 4e-6;

#[test]
fn the_decoder_matches_snac_from_both_files() {
    let g = goldens();
    let codes: [Vec<u32>; 3] = std::array::from_fn(|l| ints(&g, &format!("codes.{l}")));
    let want: Vec<f32> = g["samples"].to_vec1().unwrap();
    // our own loops, and candle's operations as a GPU runs them
    for (part, native) in [("bin", true), ("safetensors", true), ("bin", false)] {
        let (codec, _) = codec::build(&fixture(part), &Device::Cpu, false, native).unwrap();
        let got = codec
            .decode([&codes[0], &codes[1], &codes[2]], 0, 0, &|| false)
            .unwrap();
        let worst = largest_difference(&got, &want);
        println!("{part}, own loops {native}: off by at most {worst:e}");
        assert!(worst <= TOLERANCE, "{part}: off by {worst:e}");
    }
}

/// The fixture's codec with noise: its noise weights are zero there.
fn noisy_codec() -> &'static PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = temp("noisy");
        std::fs::copy(fixture("safetensors/config.json"), dir.join("config.json")).unwrap();
        let mut tensors =
            candle_core::safetensors::load(fixture("safetensors/model.safetensors"), &Device::Cpu)
                .unwrap();
        for (name, tensor) in &mut tensors {
            if name.ends_with(".linear.parametrizations.weight.original0") {
                *tensor = (tensor.ones_like().unwrap() * 0.3).unwrap();
            }
        }
        candle_core::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();
        dir
    })
}

fn temp(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("aie-speech-orpheus-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Some codes for `frames` frames.
fn some_codes(frames: usize) -> [Vec<u32>; 3] {
    std::array::from_fn(|l| {
        (0..frames * codec::PER_FRAME[l])
            .map(|i| ((i * 977 + l * 311 + i * i * 13) % codec::CODES) as u32)
            .collect()
    })
}

fn stream(codec: &Codec, codes: &[Vec<u32>; 3], seed: u64) -> Vec<f32> {
    let frames = codes[0].len();
    let samples = codec.frame_samples();
    let (mut out, mut emitted) = (Vec::new(), 0);
    // one frame arrives at a time, then the end
    for (available, ended) in (1..=frames).map(|n| (n, false)).chain([(frames, true)]) {
        while let Some(w) = window(emitted, available, codec.context(), ended) {
            let part: [&[u32]; 3] = std::array::from_fn(|l| {
                let n = codec::PER_FRAME[l];
                &codes[l][w.from * n..w.to * n]
            });
            let audio = codec.decode(part, w.from, seed, &|| false).unwrap();
            out.extend(&audio[(w.emit_from - w.from) * samples..(w.emit_to - w.from) * samples]);
            assert_eq!(w.emit_from, emitted);
            emitted = w.emit_to;
        }
    }
    out
}

#[test]
fn streamed_audio_is_what_decoding_everything_gives() {
    let codec = Codec::load(noisy_codec(), &Device::Cpu).unwrap().0;
    let codes = some_codes(40);
    let whole = |seed| {
        codec
            .decode([&codes[0], &codes[1], &codes[2]], 0, seed, &|| false)
            .unwrap()
    };
    let streamed = stream(&codec, &codes, 7);
    assert_eq!(streamed.len(), 40 * codec.frame_samples());
    let worst = largest_difference(&streamed, &whole(7));
    println!("streamed against whole: at most {worst:e}");
    assert!(worst <= TOLERANCE, "off by {worst:e}");
    // the noise is the seed's
    assert_eq!(whole(7), whole(7));
    assert!(largest_difference(&whole(7), &whole(8)) > 1e-3);
}

/// What a changed frame changes is what `context` says it can.
#[test]
fn a_frame_reaches_as_far_as_the_context_says() {
    let codec = codec("bin");
    let (before, after) = codec.context();
    let samples = codec.frame_samples();
    let codes = some_codes(40);
    let decode = |c: &[Vec<u32>; 3]| {
        codec
            .decode([&c[0], &c[1], &c[2]], 0, 0, &|| false)
            .unwrap()
    };
    let mut changed = codes.clone();
    for (l, level) in changed.iter_mut().enumerate() {
        let n = codec::PER_FRAME[l];
        for code in &mut level[20 * n..21 * n] {
            *code = (*code + 2048) % 4096;
        }
    }
    let (a, b) = (decode(&codes), decode(&changed));
    let differ: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
    let (first, last) = (differ[0] / samples, differ[differ.len() - 1] / samples);
    println!("context {before} and {after}; frame 20 reaches {first}..={last}");
    // a frame's `before` is how far back a change can be heard from
    assert!(first >= 20 - after && last <= 20 + before);
}

#[test]
fn every_frame_comes_out_once() {
    for context in [(0, 0), (3, 3), (5, 9)] {
        for frames in 0..50 {
            let (mut emitted, mut out) = (0, 0);
            for available in 0..=frames {
                for ended in [false, available == frames] {
                    while let Some(w) = window(emitted, available, context, ended) {
                        assert!(w.from <= w.emit_from && w.emit_to <= w.to);
                        assert_eq!(w.from, w.emit_from.saturating_sub(context.0));
                        let full = w.emit_to + context.1;
                        assert_eq!(w.to, full.min(available));
                        assert!(w.to == full || ended, "not all of its context");
                        out += w.emit_to - w.emit_from;
                        emitted = w.emit_to;
                    }
                }
            }
            assert_eq!((emitted, out), (frames, frames));
        }
    }
}

/// A code's token.
fn token(slot: usize, code: usize) -> Token {
    (frames::FIRST_CODE as usize + slot * codec::CODES + code) as Token
}

fn audio(frames: usize) -> Vec<Token> {
    (0..frames * SLOTS)
        .map(|i| token(i % SLOTS, 1 + (i * 31) % 4000))
        .collect()
}

#[test]
fn tokens_are_read_as_the_package_reads_them() {
    let g = goldens();
    let mut frames = Frames::default();
    for t in ints(&g, "stream.tokens") {
        frames.push(t as Token);
    }
    let codes = frames.codes(0, frames.len());
    for (l, got) in codes.iter().enumerate() {
        assert_eq!(*got, ints(&g, &format!("stream.codes.{l}")), "level {l}");
    }
}

#[test]
fn a_token_that_gives_no_code_is_dropped() {
    let mut frames = Frames::default();
    let good = audio(1);
    // text, not audio, an end, and the range below the second slot's
    frames.push(good[0]);
    for bad in [-1, 0, 500, 128_009, 128_256, 128_265, token(0, 5)] {
        frames.push(bad);
    }
    for &t in &good[1..] {
        frames.push(t);
    }
    assert_eq!(frames.len(), 1);
    // code 0 is a code
    let mut frames = Frames::default();
    (0..SLOTS).for_each(|s| frames.push(token(s, 0)));
    assert_eq!(frames.len(), 1);
    // past its range: its frame is left out, the next is in step
    let mut frames = Frames::default();
    let mut two = audio(2);
    two[2] = token(3, 7);
    two.iter().for_each(|&t| frames.push(t));
    assert_eq!(frames.len(), 1);
    assert_eq!(frames.codes(0, 1)[0], [1 + 7 * 31]);
}

enum Script {
    /// Writes these, then stops for the reason given.
    Writes(Vec<Token>, Stop),
    /// Writes these, then nothing until it is cancelled.
    Hangs(Vec<Token>),
    Fails,
    Refuses,
}

#[derive(Default)]
struct Seen {
    prompts: Vec<Vec<Token>>,
    samplings: Vec<Sampling>,
    /// Requests whose `done` was called.
    finished: usize,
}

struct Fake {
    script: Script,
    seen: Arc<Mutex<Seen>>,
}

impl Engine for Fake {
    fn max_batch(&self) -> usize {
        3
    }
    fn n_ctx(&self) -> u32 {
        4096
    }
    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }
    fn submit(&self, mut request: Request) -> aie_backend::Result<()> {
        let (tokens, end) = match &self.script {
            Script::Writes(t, stop) => (t.clone(), Some(Ok(*stop))),
            Script::Hangs(t) => (t.clone(), None),
            Script::Fails => (
                audio(2),
                Some(Err("the engine failed: on purpose".to_string())),
            ),
            Script::Refuses => return Err("no".to_string().into()),
        };
        let seen = self.seen.clone();
        seen.lock().unwrap().prompts.push(request.prompt.clone());
        seen.lock()
            .unwrap()
            .samplings
            .push(request.sampling.clone());
        std::thread::spawn(move || {
            let mut stop = None;
            for t in tokens {
                if !(request.on_token)(t) {
                    stop = Some(Ok(Stop::Caller));
                    break;
                }
            }
            let stop = stop.or(end).unwrap_or_else(|| {
                while !request.cancel.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Ok(Stop::Caller)
            });
            seen.lock().unwrap().finished += 1;
            (request.done)(stop.map_err(Into::into).map(|stop| Generation {
                prompt_tokens: request.prompt.len(),
                reused_tokens: 0,
                tokens: Vec::new(),
                stop,
                prefill: Duration::ZERO,
                decode: Duration::ZERO,
            }));
        });
        Ok(())
    }
}

/// Orpheus on a scripted engine, its text read byte by byte.
fn scripted(script: Script) -> (Orpheus, Arc<Mutex<Seen>>) {
    let seen = Arc::<Mutex<Seen>>::default();
    let engine = Fake {
        script,
        seen: seen.clone(),
    };
    let orpheus = Orpheus {
        engine: Arc::new(engine),
        held: None,
        tokenize: Box::new(|text| Ok(text.bytes().map(Token::from).collect())),
        codec: codec("bin"),
    };
    (orpheus, seen)
}

fn say(o: &Orpheus, text: &str, options: &SpeakOptions) -> Result<(Spoken, Vec<f32>)> {
    let mut out = Vec::new();
    let spoken = o.speak(text, options, &|| false, &mut |a| out.extend(a))?;
    assert_eq!(spoken.samples, out.len());
    Ok((spoken, out))
}

#[test]
fn an_end_token_ends_a_part_and_a_cap_cuts_it() {
    let mut tokens = audio(11);
    tokens.extend([128_258]);
    tokens.extend(audio(1));
    let (o, _) = scripted(Script::Writes(tokens, Stop::Length));
    let (spoken, out) = say(&o, "Hi.", &SpeakOptions::default()).unwrap();
    assert_eq!(out.len(), 11 * o.codec.frame_samples());
    assert_eq!(
        (spoken.parts, spoken.capped, spoken.output_tokens),
        (1, 0, 77)
    );
    assert_eq!(o.parallel(), 3);

    for (stop, capped) in [
        (Stop::Length, 1),
        (Stop::ContextFull, 1),
        (Stop::EndOfText, 0),
    ] {
        // half a frame at the end is left out
        let mut tokens = audio(3);
        tokens.truncate(17);
        let (o, _) = scripted(Script::Writes(tokens, stop));
        let (spoken, out) = say(&o, "Hi.", &SpeakOptions::default()).unwrap();
        assert_eq!(out.len(), 2 * o.codec.frame_samples());
        assert_eq!(spoken.capped, capped, "{stop:?}");
    }
    // the package's stop token
    let mut tokens = audio(1);
    tokens.push(49_158);
    let (o, _) = scripted(Script::Writes(tokens, Stop::Length));
    assert_eq!(
        say(&o, "Hi.", &SpeakOptions::default()).unwrap().0.capped,
        0
    );
}

#[test]
fn the_prompt_is_the_packages() {
    let (o, seen) = scripted(Script::Writes(audio(1), Stop::EndOfText));
    let options = SpeakOptions {
        voice: Some("LEO".into()),
        seed: 3,
    };
    say(&o, "  Well <laugh> no. ", &options).unwrap();
    let mut want = vec![128_259, 128_000];
    want.extend("leo: Well <laugh> no.".bytes().map(Token::from));
    want.extend([128_009, 128_260, 128_261, 128_257]);
    {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.prompts, [want]);
        let s = &seen.samplings[0];
        assert_eq!(
            (s.temperature, s.top_p, s.top_k, s.min_p),
            (0.6, 0.8, 0, 0.0)
        );
        assert_eq!(s.repetition_penalty, 1.3);
        assert_eq!(s.repetition_scope, PenaltyScope::All);
    }
    say(&o, "x", &SpeakOptions::default()).unwrap();
    assert_eq!(
        &seen.lock().unwrap().prompts[1][2..8],
        [116, 97, 114, 97, 58, 32]
    );
}

#[test]
fn a_long_text_is_spoken_in_parts() {
    let (o, seen) = scripted(Script::Writes(audio(2), Stop::EndOfText));
    let text = "This is a sentence of some length, to fill a part. ".repeat(12);
    let (spoken, out) = say(&o, &text, &SpeakOptions::default()).unwrap();
    let parts = text::parts(&text).len();
    assert!(parts > 1);
    assert_eq!(spoken.parts, parts);
    assert_eq!(out.len(), 2 * parts * o.codec.frame_samples());
    let seen = seen.lock().unwrap();
    assert_eq!(seen.prompts.len(), parts);
    assert_ne!(seen.samplings[0].seed, seen.samplings[1].seed);
}

#[test]
fn requests_the_model_cannot_serve_are_refused() {
    let (o, seen) = scripted(Script::Writes(audio(1), Stop::EndOfText));
    let voice = SpeakOptions {
        voice: Some("julia".into()),
        seed: 0,
    };
    for (text, options, why) in [
        ("hi", &voice, "tara, leah, jess, leo, dan, mia, zac, zoe"),
        ("...", &SpeakOptions::default(), "no text"),
        (
            &"a".repeat(MAX_INPUT_CHARS + 1),
            &SpeakOptions::default(),
            "longer than",
        ),
    ] {
        for result in [o.check(text, options), say(&o, text, options).map(drop)] {
            let Err(Error::Request(message)) = result else {
                panic!("{why}: not refused");
            };
            assert!(message.contains(why), "{message}");
        }
    }
    assert!(seen.lock().unwrap().prompts.is_empty());
    // at the real frame length the longest text could take over 15 minutes
    assert!(token_cap(text::PART_CHARS) * 2048 / SLOTS * 68 > MAX_AUDIO_SECONDS * 24_000);
}

#[test]
fn cancelling_stops_the_engines_request() {
    let (o, seen) = scripted(Script::Hangs(audio(20)));
    let cancel = AtomicBool::new(false);
    let result = o.speak(
        "Hi.",
        &SpeakOptions::default(),
        &|| cancel.load(Ordering::SeqCst),
        &mut |_| cancel.store(true, Ordering::SeqCst),
    );
    assert!(matches!(result, Err(Error::Cancelled)));
    assert_eq!(seen.lock().unwrap().finished, 1);
}

#[test]
fn a_panic_of_the_listener_stops_the_engines_request() {
    let (o, seen) = scripted(Script::Hangs(audio(20)));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        o.speak("Hi.", &SpeakOptions::default(), &|| false, &mut |_| {
            panic!("on purpose")
        })
    }));
    assert!(result.is_err());
    assert_eq!(seen.lock().unwrap().finished, 1);
}

#[test]
fn an_engine_error_is_an_error() {
    for script in [Script::Fails, Script::Refuses] {
        let (o, _) = scripted(script);
        assert!(matches!(
            say(&o, "Hi.", &SpeakOptions::default()),
            Err(Error::Backend(_))
        ));
    }
    let (o, _) = scripted(Script::Writes(vec![65, 66], Stop::EndOfText));
    assert!(matches!(
        say(&o, "Hi.", &SpeakOptions::default()),
        Err(Error::Model(_))
    ));
}

// --- the chat engine on a tiny GGUF ----------------------------------------

const WIDTH: usize = 8;
const VOCAB: usize = 128_256 + 10 + SLOTS * codec::CODES + 1;

/// GPT-2's characters for the 256 bytes.
fn byte_chars() -> Vec<String> {
    let printable = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut other = 256;
    (0..256)
        .map(|b| {
            let c = if printable(b) {
                b
            } else {
                other += 1;
                other - 1
            };
            char::from_u32(c).unwrap().to_string()
        })
        .collect()
}

/// A llama whose attention and feed-forward add nothing, so that the next
/// token depends on the last one alone: `next` lists `(last token's state,
/// candidate, logit / sqrt(WIDTH))`, with a token's state from `state`.
fn tiny_gguf(name: &str, state: &[(usize, usize)], next: &[(usize, usize, f32)]) -> PathBuf {
    let mut tokens = byte_chars();
    let mut types = vec![1i32; 256];
    for i in 256..128_000 {
        tokens.push(format!("<f{i}>"));
        types.push(1);
    }
    for i in 128_000..128_256 {
        tokens.push(match i {
            128_000 => "<|begin_of_text|>".into(),
            128_009 => "<|eot_id|>".into(),
            _ => format!("<|reserved_{i}|>"),
        });
        types.push(3);
    }
    for i in 0..VOCAB - 128_256 {
        tokens.push(format!("<custom_token_{i}>"));
        types.push(4);
    }
    // 8 and 5 are GGUF's types for strings and i32s
    let strings = |v: Vec<String>| Value::Array(8, v.into_iter().map(Value::String).collect());
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut embeddings = vec![0.0f32; VOCAB * WIDTH];
    for &(token, s) in state {
        embeddings[token * WIDTH + s] = 1.0;
    }
    let mut output = vec![0.0f32; VOCAB * WIDTH];
    for &(s, token, logit) in next {
        output[token * WIDTH + s] = logit;
    }
    let mut w = Writer::new()
        .str("general.architecture", "llama")
        .u32("llama.block_count", 1)
        .u32("llama.context_length", 8192)
        .u32("llama.embedding_length", WIDTH as u32)
        .u32("llama.feed_forward_length", WIDTH as u32)
        .u32("llama.attention.head_count", 2)
        .kv("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5))
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "llama-bpe")
        .kv("tokenizer.ggml.tokens", strings(tokens))
        .kv(
            "tokenizer.ggml.token_type",
            Value::Array(5, types.into_iter().map(Value::I32).collect()),
        )
        .kv("tokenizer.ggml.merges", strings(Vec::new()))
        .u32("tokenizer.ggml.bos_token_id", 128_000)
        .u32("tokenizer.ggml.eos_token_id", 128_009);
    let (width, vocab) = (WIDTH as u64, VOCAB as u64);
    w = w.tensor_data(
        "token_embd.weight",
        GgmlType::F32,
        &[width, vocab],
        floats(&embeddings),
    );
    for name in ["attn_norm", "ffn_norm"] {
        w = w.tensor_data(
            format!("blk.0.{name}.weight"),
            GgmlType::F32,
            &[width],
            floats(&[1.0; WIDTH]),
        );
    }
    for name in [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ] {
        w = w.tensor(
            format!("blk.0.{name}.weight"),
            GgmlType::F32,
            &[width, width],
        );
    }
    w = w.tensor_data(
        "output_norm.weight",
        GgmlType::F32,
        &[width],
        floats(&[1.0; WIDTH]),
    );
    w = w.tensor_data(
        "output.weight",
        GgmlType::F32,
        &[width, vocab],
        floats(&output),
    );
    let path = temp(name).join("model.gguf");
    w.write_file(&path).unwrap();
    path
}

/// The speech state after a token of each slot, and at the prompt's end.
const START: usize = SLOTS;
/// The codes each slot chooses from.
const CHOICES: usize = 24;

/// A model that writes frames of audio tokens, choosing each code by chance,
/// and ends the speech by chance after a frame.
fn speaking_gguf() -> &'static PathBuf {
    static MODEL: OnceLock<PathBuf> = OnceLock::new();
    MODEL.get_or_init(|| {
        let mut state = vec![(128_257, START)];
        let mut next = Vec::new();
        for slot in 0..SLOTS {
            for code in 1..=CHOICES {
                let id = token(slot, code) as usize;
                state.push((id, slot));
                next.push(((slot + SLOTS - 1) % SLOTS, id, 40.0));
                if slot == 0 {
                    next.push((START, id, 40.0));
                }
            }
        }
        next.push((SLOTS - 1, 128_258, 40.0));
        tiny_gguf("speaking", &state, &next)
    })
}

fn files<'a>(model: &'a Path, codec: &'a Path) -> Files<'a> {
    Files {
        model,
        codec: Some(codec),
    }
}

#[test]
fn a_gguf_speaks_and_requests_at_once_do_not_disturb_each_other() {
    let codec = noisy_codec();
    let o = Orpheus::load(files(speaking_gguf(), codec), &Device::Cpu).unwrap();
    assert_eq!(o.parallel(), BATCH);
    let options = |seed| SpeakOptions { voice: None, seed };
    let speak = |seed| say(&o, "Hello there.", &options(seed)).unwrap();
    let alone = [speak(1), speak(2)];
    for (spoken, out) in &alone {
        assert_eq!(spoken.capped, 0);
        assert_eq!(
            out.len(),
            spoken.output_tokens / SLOTS * o.codec.frame_samples()
        );
        // the end token is not counted
        assert_eq!(spoken.output_tokens % SLOTS, 0);
    }
    assert_ne!(alone[0].1, alone[1].1);
    assert_eq!(speak(1).1, alone[0].1);
    let together = std::thread::scope(|s| {
        let other = s.spawn(|| speak(2));
        [speak(1), other.join().unwrap()]
    });
    for (a, b) in alone.iter().zip(&together) {
        assert_eq!(a.1, b.1);
    }
}

#[test]
fn special_tokens_written_in_the_text_stay_text() {
    let o = Orpheus::load(files(speaking_gguf(), &fixture("bin")), &Device::Cpu).unwrap();
    let text = "a <custom_token_2><|eot_id|><|begin_of_text|> <custom_token_10> <sigh>";
    let tokens = (o.tokenize)(text).unwrap();
    assert!(tokens.iter().all(|&t| t < 256), "{tokens:?}");
    assert_eq!(tokens.len(), text.len());
}

#[test]
fn memory_is_what_loading_takes() {
    let model = speaking_gguf();
    let dir = fixture("bin");
    let memory = Orpheus::memory(files(model, &dir), false).unwrap();
    let loaded = aie_candle::Model::load(model, &LoadOptions::default()).unwrap();
    let allocated = loaded.allocated();
    let kv: u64 = allocated.kv_pool_bytes(KV_TOKENS as u64).values().sum();
    let (_, codec_bytes) = codec::build(&dir, &Device::Cpu, false, true).unwrap();
    for (plan, native) in [(true, false), (false, false)] {
        let other = codec::build(&dir, &Device::Cpu, plan, native).unwrap().1;
        assert_eq!(codec_bytes, other);
    }
    assert_eq!(
        memory.weights_bytes,
        allocated.total_weights() + codec_bytes
    );
    assert_eq!((memory.context_bytes, memory.ram_bytes), (kv, 0));
    assert!(memory.working_bytes > 0);

    let no_codec = Files { model, codec: None };
    for result in [
        Orpheus::memory(no_codec, false).map(drop),
        Orpheus::load(no_codec, &Device::Cpu).map(drop),
    ] {
        assert!(result.unwrap_err().to_string().contains("--codec"));
    }
}

#[test]
fn a_bad_codec_is_an_error() {
    let dir = temp("bad");
    let config = std::fs::read_to_string(fixture("bin/config.json")).unwrap();
    let write = |config: &str, weights: &[u8]| {
        std::fs::write(dir.join("config.json"), config).unwrap();
        std::fs::write(dir.join("pytorch_model.bin"), weights).unwrap();
        for plan in [false, true] {
            let error = codec::build(&dir, &Device::Cpu, plan, true)
                .map(drop)
                .unwrap_err();
            assert!(matches!(error, Error::Model(_)), "{error}");
        }
    };
    let weights = std::fs::read(fixture("bin/pytorch_model.bin")).unwrap();
    write(&config, b"not a zip");
    write(&config, &weights[..weights.len() / 2]);
    write(&config.replace("24000", "44100"), &weights);
    write(
        &config.replace("\"decoder_dim\": 8", "\"decoder_dim\": 16"),
        &weights,
    );
    write(
        &config.replace("\"depthwise\": true", "\"depthwise\": false"),
        &weights,
    );
    write("{}", &weights);
}

/// The repetition penalty reaches the audio tokens, which are user-defined
/// tokens: the engine leaves those alone unless told to sample as vLLM does.
#[test]
fn the_penalty_takes_audio_tokens_when_sampling_as_vllm() {
    let (x, y) = (token(0, 1), token(0, 2));
    let (x_at, y_at) = (x as usize, y as usize);
    let model = tiny_gguf(
        "penalty",
        &[(128_257, 0), (x_at, 0), (y_at, 0)],
        &[(0, x_at, 40.0), (0, y_at, 39.0)],
    );
    for (sample_as_vllm, want) in [(false, [x, x, x]), (true, [x, y, x])] {
        let options = LoadOptions {
            sample_as_vllm,
            ..LoadOptions::default()
        };
        let model = aie_candle::Model::load(&model, &options).unwrap();
        let mut session = model.new_session(64);
        let mut sampling = Sampling::greedy();
        sampling.repetition_penalty = 1.3;
        let out =
            aie_backend::Session::generate(&mut session, &[128_257], 3, &sampling, &mut |_| true)
                .unwrap();
        assert_eq!(out.tokens, want, "as vLLM: {sample_as_vllm}");
    }
}
