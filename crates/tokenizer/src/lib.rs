//! Tokenize in Rust from a GGUF's own vocabulary, matching llama.cpp.
//!
//! Today llama.cpp tokenizes for the worker. A second engine needs the same
//! token ids for the same text, or the model sees a different prompt. This
//! crate rebuilds llama.cpp's tokenizer from the GGUF metadata
//! (`tokenizer.ggml.*`) on the Hugging Face `tokenizers` crate, and follows
//! llama.cpp's rules where the two differ: which tokens are special, how
//! special tokens are split out of the text, and what a token renders as.
//!
//! Nothing here is per model: the vocabulary, merges, scores, token types
//! and special tokens all come from the file. Two things limit which files
//! it takes. The tokenizer kind (`tokenizer.ggml.model`): byte-level BPE
//! (`"gpt2"`: Qwen, SmolLM, Llama 3 and most recent families),
//! SentencePiece (`"llama"`: Llama 2, Gemma 1 to 3) and Gemma 4's BPE over
//! characters (`"gemma4"`), each as llama.cpp runs it. And, for BPE, the pre-tokenizer, one table entry per family
//! ([`pre_tokenizer`]). Anything else is refused with a reason when the
//! tokenizer is built, never tokenized differently.
//!
//! The rules followed are those of llama.cpp's `src/llama-vocab.cpp` at the
//! vendored revision; the tests check them against llama.cpp's own
//! tokenizer test files and, with a real model, against llama.cpp itself.

#![forbid(unsafe_code)]

use aie_backend::{Error, Result, Token};
use aie_gguf::{Gguf, Value};
use std::collections::{HashMap, HashSet};
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{PreTokenizerWrapper, SplitDelimiterBehavior};

/// Qwen 2's pre-tokenizer, as llama.cpp writes it (`LLAMA_VOCAB_PRE_TYPE_QWEN2`):
/// the regex from Qwen's `tokenizer.json` with the case-insensitive group
/// spelled out.
const QWEN2_SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen 3.5's pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_QWEN35`), which llama.cpp
/// also uses for Qwen 4: Qwen 2's, except that combining marks (`\p{M}`) stay
/// in the run of letters.
const QWEN35_SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The pre-tokenizer for a `tokenizer.ggml.pre` value: the regexes llama.cpp
/// splits text with before BPE, applied in order (llama.cpp's
/// `regex_exprs`). One entry per family: adding a family is adding its
/// `pre` names and regexes from llama.cpp's table here, plus a vocabulary
/// test from `vendor/llama.cpp/models`.
fn pre_tokenizer(pre: &str) -> Option<PreTok> {
    let plain = |splits| PreTok {
        splits,
        ignore_merges: false,
        add_bos: false,
    };
    match pre {
        "qwen2" | "deepseek-r1-qwen" => Some(plain(&[QWEN2_SPLIT])),
        // Flint: three regexes in llama.cpp's order (llama-vocab.cpp's
        // `LLAMA_VOCAB_PRE_TYPE_FLINT`)
        "flint" => Some(plain(FLINT_SPLITS)),
        "qwen35" => Some(plain(&[QWEN35_SPLIT])),
        // Qwen 3.5's split, but llama.cpp also turns on `ignore_merges`
        "qwen4" => Some(PreTok {
            splits: &[QWEN35_SPLIT],
            ignore_merges: true,
            add_bos: false,
        }),
        "gpt-2" => Some(plain(&[GPT2_SPLIT])),
        // digits one by one, then GPT-2's split
        "smollm" => Some(plain(&[r"\p{N}", GPT2_SPLIT])),
        // Llama 3: a word that is a token as a whole is that token, whatever
        // the merges say (llama.cpp's `ignore_merges`), and BOS is added
        // unless the file says otherwise. The names are the ones llama.cpp
        // maps to `LLAMA_VOCAB_PRE_TYPE_LLAMA3` with those same flags
        // (`lfm2` also does, but turns off space cleaning, so isn't here).
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
        | "jina-v5-nano" => Some(PreTok {
            splits: &[LLAMA3_SPLIT],
            ignore_merges: true,
            add_bos: true,
        }),
        _ => None,
    }
}

/// What a `tokenizer.ggml.pre` name stands for.
struct PreTok {
    /// The regexes to split with, in order.
    splits: &'static [&'static str],
    /// Look a whole pre-tokenized word up in the vocabulary before merging.
    ignore_merges: bool,
    /// Add BOS when the file doesn't say (`tokenizer.ggml.add_bos_token`).
    add_bos: bool,
}

/// Llama 3's pre-tokenizer, as llama.cpp writes it (`LLAMA_VOCAB_PRE_TYPE_LLAMA3`).
const LLAMA3_SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// GPT-2's pre-tokenizer, as llama.cpp writes it (`LLAMA_VOCAB_PRE_TYPE_GPT2`).
const GPT2_SPLIT: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)";

/// Flint's pre-tokenizer, as llama.cpp writes it
/// (`LLAMA_VOCAB_PRE_TYPE_FLINT`): runs of one to three digits, then CJK and
/// kana runs, then words.
const FLINT_SPLITS: &[&str] = &[
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// The pre-tokenizer names [`pre_tokenizer`] knows, for error messages.
const KNOWN_PRE: &str = "\"qwen2\", \"deepseek-r1-qwen\", \"qwen35\", \"qwen4\", \"flint\", \
     \"gpt-2\", \"smollm\", \"llama-bpe\" (and its aliases)";

/// SentencePiece's stand-in for a space ("▁", U+2581).
const SPM_SPACE: &str = "\u{2581}";

/// Token attributes, as llama.cpp's `llama_token_attr` bits.
#[allow(dead_code)] // UNUSED is kept to mirror llama.cpp's table
mod attr {
    pub const UNKNOWN: u32 = 1 << 0;
    pub const UNUSED: u32 = 1 << 1;
    pub const NORMAL: u32 = 1 << 2;
    pub const CONTROL: u32 = 1 << 3;
    pub const USER_DEFINED: u32 = 1 << 4;
    pub const BYTE: u32 = 1 << 5;
}

/// A GGUF token type (`tokenizer.ggml.token_type`) as attribute bits, as
/// llama.cpp maps them.
fn attr_of_type(ty: u64) -> u32 {
    match ty {
        1 => attr::NORMAL,
        2 => attr::UNKNOWN,
        3 => attr::CONTROL,
        4 => attr::USER_DEFINED,
        5 => attr::UNUSED,
        6 => attr::BYTE,
        _ => 0,
    }
}

/// End-of-generation markers llama.cpp finds by their text and always treats
/// as control tokens, whatever the file says.
const EOG_TEXTS: &[&str] = &[
    "<|eot_id|>",
    "<|eot|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
    "<|ifm|im_end|>",
];

/// Special tokens llama.cpp finds by their text when the file doesn't name
/// them: the metadata key, and the texts that make a token that one. A token
/// found this way becomes a control token.
const DETECTED: &[(&str, &[&str])] = &[
    (
        "tokenizer.ggml.eot_token_id",
        &[
            "<|eot_id|>",
            "<|im_end|>",
            "<|end|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<EOT>",
            "_<EOT>",
            "[EOT]",
            "<｜end▁of▁sentence｜>",
            "<end_of_utterance>",
        ],
    ),
    ("tokenizer.ggml.eom_token_id", &["<|eom_id|>"]),
    (
        "tokenizer.ggml.fim_pre_token_id",
        &[
            "<|fim_prefix|>",
            "<fim-prefix>",
            "<fim_prefix>",
            "<｜fim▁begin｜>",
            "<PRE>",
            "▁<PRE>",
            "<|code_prefix|>",
            "<|prefix|>",
            "<|plamo:fim_prefix|>",
        ],
    ),
    (
        "tokenizer.ggml.fim_suf_token_id",
        &[
            "<|fim_suffix|>",
            "<fim-suffix>",
            "<fim_suffix>",
            "<｜fim▁hole｜>",
            "<SUF>",
            "▁<SUF>",
            "<|code_suffix|>",
            "<|suffix|>",
            "<|plamo:fim_suffix|>",
        ],
    ),
    (
        "tokenizer.ggml.fim_mid_token_id",
        &[
            "<|fim_middle|>",
            "<fim-middle>",
            "<fim_middle>",
            "<｜fim▁end｜>",
            "<MID>",
            "▁<MID>",
            "<|code_middle|>",
            "<|middle|>",
            "<|plamo:fim_middle|>",
        ],
    ),
    (
        "tokenizer.ggml.fim_pad_token_id",
        &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
    ),
    (
        "tokenizer.ggml.fim_rep_token_id",
        &[
            "<|fim_repo|>",
            "<|repo_name|>",
            "<fim-repo>",
            "<REPO>",
            "<reponame>",
        ],
    ),
    (
        "tokenizer.ggml.fim_sep_token_id",
        &["<|file_sep|>", "<|plamo:file_separator|>"],
    ),
];

/// Tokens llama.cpp always renders, as user-defined tokens (gpt-oss's chat
/// markers).
const ALWAYS_RENDERED: &[&str] = &["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// llama.cpp's corrections to the file's token types, in its order
/// (`llama_vocab::impl::load`, after the token list is read): tokens it
/// detects by text become control tokens, gpt-oss's markers become
/// user-defined, `<|end|>` stops being special next to `<|return|>` and
/// `<|call|>`, and `</s>` is ordinary text in vocabularies that use it as
/// such.
///
/// Where several texts of one detected kind are in a vocabulary, llama.cpp
/// marks whichever its hash map lists first; this marks them all. Real
/// vocabularies hold one of each.
fn correct_attrs(g: &Gguf, texts: &[String], attrs: &mut [u32]) {
    let ids: HashMap<&str, usize> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i))
        .collect();
    for (key, names) in DETECTED {
        if g.get_u64(key).is_some() {
            continue;
        }
        for name in *names {
            if let Some(&i) = ids.get(name) {
                attrs[i] |= attr::CONTROL;
            }
        }
    }
    for name in EOG_TEXTS {
        if let Some(&i) = ids.get(name) {
            attrs[i] |= attr::CONTROL;
        }
    }
    for name in ALWAYS_RENDERED {
        if let Some(&i) = ids.get(name) {
            attrs[i] = attr::USER_DEFINED;
        }
    }
    let has = |t: &str| ids.contains_key(t);
    let call = has("<|call|>") || has("<|calls|>");
    if let Some(&end) = ids.get("<|end|>")
        && ((has("<|return|>") && call) || (call && has("<|flush|>")))
    {
        attrs[end] = attr::USER_DEFINED;
    }
    let eos_text = g
        .get_u64("tokenizer.ggml.eos_token_id")
        .and_then(|i| texts.get(usize::try_from(i).ok()?))
        .map(String::as_str);
    let normal_s = has("<rfl:parameter name=\"")
        || has("<|tool_response>")
        || eos_text == Some("<|plamo:eos|>");
    if normal_s && let Some(&s) = ids.get("</s>") {
        attrs[s] = attr::NORMAL;
    }
}

/// The tokens that end generation, as llama.cpp collects them
/// (`llama_vocab::impl::load`): the pad, repo and separator tokens of
/// fill-in-the-middle, every token whose text is in [`EOG_TEXTS`], and the
/// EOS, EOT and EOM tokens, whether the file names them or they are found by
/// text. Then its two corrections: `<|end|>` is not one next to
/// `<|return|>` and `<|call|>`, and `</s>` is not one in vocabularies that
/// use it as ordinary text.
fn eog_ids(g: &Gguf, texts: &[String], eos: Option<Token>) -> HashSet<Token> {
    let ids: HashMap<&str, Token> = texts
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i as Token))
        .collect();
    let mut eog = HashSet::new();
    eog.extend(eos);
    for name in EOG_TEXTS {
        eog.extend(ids.get(name).copied());
    }
    // Flint's two chat markers end generation as well (llama-vocab.cpp)
    if g.get_str("tokenizer.ggml.pre") == Some("flint") {
        for name in ["<|user|>", "<|observation|>"] {
            eog.extend(ids.get(name).copied());
        }
    }
    // the ids the file names, else the tokens found by their text
    for key in [
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
        "tokenizer.ggml.fim_pad_token_id",
        "tokenizer.ggml.fim_rep_token_id",
        "tokenizer.ggml.fim_sep_token_id",
    ] {
        match g.get_u64(key) {
            Some(i) => eog.extend(
                Token::try_from(i)
                    .ok()
                    .filter(|&t| (t as usize) < texts.len()),
            ),
            None => {
                let names = DETECTED
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map_or(&[][..], |d| d.1);
                for name in names {
                    eog.extend(ids.get(name).copied());
                }
            }
        }
    }
    let has = |t: &str| ids.contains_key(t);
    let call = has("<|call|>") || has("<|calls|>");
    if let Some(&end) = ids.get("<|end|>")
        && ((has("<|return|>") && call) || (call && has("<|flush|>")))
    {
        eog.remove(&end);
    }
    let eos_text = eos.and_then(|t| texts.get(t as usize)).map(String::as_str);
    let normal_s = has("<rfl:parameter name=\"")
        || has("<|tool_response>")
        || eos_text == Some("<|plamo:eos|>");
    if normal_s && let Some(&s) = ids.get("</s>") {
        eog.remove(&s);
    }
    eog
}

/// Every token's text and attribute bits, with llama.cpp's corrections.
fn token_table(g: &Gguf) -> Result<(Vec<String>, Vec<u32>)> {
    let mut texts: Vec<String> = g
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| err("the model has no token list (tokenizer.ggml.tokens)"))?
        .iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect::<Option<_>>()
        .ok_or_else(|| err("tokenizer.ggml.tokens holds something other than text"))?;
    if texts.is_empty() || Token::try_from(texts.len()).is_err() {
        return Err(err(format!("a vocabulary of {} tokens", texts.len())));
    }
    // llama.cpp names an empty token by its id
    for (i, t) in texts.iter_mut().enumerate() {
        if t.is_empty() {
            *t = format!("[EMPTY_{i}]");
        }
    }
    let mut attrs = match g.get("tokenizer.ggml.token_type").and_then(Value::as_array) {
        None => vec![attr::NORMAL; texts.len()],
        Some(types) if types.len() == texts.len() => types
            .iter()
            .map(|v| v.as_u64().map_or(0, attr_of_type))
            .collect(),
        Some(types) => {
            return Err(err(format!(
                "{} token types for {} tokens",
                types.len(),
                texts.len()
            )));
        }
    };
    correct_attrs(g, &texts, &mut attrs);
    Ok((texts, attrs))
}

/// The texts of the model's special tokens (control, unknown and
/// user-defined, such as `<|im_end|>` or `<think>`): what text from a client
/// must not be read as. Whitespace-only ones (Gemma's runs of newlines) are
/// left out: they're ordinary text. Works for tokenizers [`Tokenizer`]
/// doesn't support too.
pub fn markup_texts(g: &Gguf) -> Result<Vec<String>> {
    let (texts, attrs) = token_table(g)?;
    Ok(texts
        .into_iter()
        .zip(attrs)
        .filter(|(t, a)| is_markup(t, *a))
        .map(|(t, _)| t)
        .collect())
}

/// Whether a token is special: what [`markup_texts`] lists.
fn is_markup(text: &str, attrs: u32) -> bool {
    attrs & SPECIAL != 0 && !text.chars().all(|c| c.is_whitespace() || c == '\u{2581}')
}

/// The attributes of tokens split out of text whole.
const SPECIAL: u32 = attr::CONTROL | attr::USER_DEFINED | attr::UNKNOWN;

/// Whether the text `start..end` runs across one of `breaks` (sorted): a
/// break at `p` is between bytes `p - 1` and `p`, and a token that holds
/// byte `p - 1` and started before `p` counts as across it.
fn crosses(breaks: &[usize], start: usize, end: usize) -> bool {
    let i = breaks.partition_point(|&p| p <= start);
    breaks.get(i).is_some_and(|&p| p <= end)
}

/// A tokenizer built from one GGUF's metadata.
pub struct Tokenizer {
    /// How text between special tokens becomes tokens.
    kind: Kind,
    /// Token texts by id, as the file has them.
    texts: Vec<String>,
    /// Attribute bits by id ([`attr`]).
    attrs: Vec<u32>,
    /// Tokens split out of text first (control, user-defined and unknown),
    /// longest text first, as llama.cpp orders them.
    specials: Vec<Token>,
    bos: Option<Token>,
    eos: Option<Token>,
    add_bos: bool,
    add_eos: bool,
    /// Tokens that end generation (llama.cpp's `special_eog_ids`).
    eog: HashSet<Token>,
    suppressed: Vec<Token>,
}

/// The two tokenizer kinds.
enum Kind {
    /// Byte-level BPE with the pre-tokenizer, and no special tokens: those
    /// are split out first, by llama.cpp's rules.
    Bpe(Box<tokenizers::Tokenizer>),
    /// SentencePiece, as llama.cpp runs it.
    Spm(Box<Spm>),
    /// Gemma 4: BPE over characters (not bytes), spaces written "▁", text
    /// cut only between runs of newlines and the rest, and byte tokens for
    /// what the vocabulary lacks.
    Gemma4(Box<tokenizers::Tokenizer>),
}

fn err(msg: impl Into<String>) -> Error {
    Error(msg.into())
}

fn get_bool(g: &Gguf, key: &str) -> Option<bool> {
    match g.get(key) {
        Some(Value::Bool(b)) => Some(*b),
        _ => None,
    }
}

impl Tokenizer {
    /// Build the tokenizer a GGUF describes. Refuses, with the reason, a
    /// tokenizer it doesn't support rather than tokenizing differently from
    /// llama.cpp.
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let model = g
            .get_str("tokenizer.ggml.model")
            .ok_or_else(|| err("the model has no tokenizer (tokenizer.ggml.model)"))?;
        let (spm, gemma4) = match model {
            "gpt2" => (false, false),
            "llama" => (true, false),
            "gemma4" => (false, true),
            _ => {
                return Err(err(format!(
                    "tokenizer type {model:?} isn't supported yet (only byte-level BPE, \
                     \"gpt2\", SentencePiece, \"llama\", and \"gemma4\")"
                )));
            }
        };
        for key in [
            "tokenizer.ggml.normalizer.nfc",
            "tokenizer.ggml.normalizer.lowercase",
            "tokenizer.ggml.normalizer.strip_accents",
        ] {
            if get_bool(g, key) == Some(true) {
                return Err(err(format!("{key} isn't supported yet")));
            }
        }
        // llama.cpp strips spaces after Phi-3's special tokens, picked by
        // the model's name whatever the tokenizer kind; that isn't done here
        let name = g.get_str("general.name").unwrap_or("").to_lowercase();
        if name.contains("phi-3") || name.contains("phi3") {
            return Err(err("Phi-3's tokenizer isn't supported yet"));
        }

        let (texts, attrs) = token_table(g)?;

        // llama.cpp refuses (asserts on) a text listed twice, so this does too
        let mut ids: HashMap<String, Token> = HashMap::with_capacity(texts.len());
        for (id, t) in texts.iter().enumerate() {
            if ids.insert(t.clone(), id as Token).is_some() {
                return Err(err(format!("token {t:?} is in the vocabulary twice")));
            }
        }

        let kind = if spm {
            Kind::Spm(Box::new(Spm::from_gguf(g, ids)?))
        } else if gemma4 {
            let bpe = bpe_model(g, ids, false, true)?;
            Kind::Gemma4(Box::new(tokenizers::Tokenizer::new(bpe)))
        } else {
            Kind::Bpe(Box::new(bpe_from_gguf(g, ids)?))
        };

        let mut specials: Vec<Token> = (0..texts.len())
            .filter(|&i| attrs[i] & SPECIAL != 0)
            .filter(|&i| !texts[i].is_empty())
            .map(|i| i as Token)
            .collect();
        // longest first, as llama.cpp. Its sort leaves the order of equal
        // lengths unspecified; this keeps id order. The two differ only for
        // equal-length specials that overlap in the text ("ab" and "ba" in
        // "aba"), which real vocabularies don't have: the parity test checks
        // every special token of a real one against llama.cpp.
        specials.sort_by_key(|&t| std::cmp::Reverse(texts[t as usize].len()));

        let id = |key: &str, default: Option<Token>| -> Result<Option<Token>> {
            match g.get_u64(key) {
                None => Ok(default.filter(|&t| (t as usize) < texts.len())),
                Some(v) if (v as usize) < texts.len() => Ok(Some(v as Token)),
                Some(v) => Err(err(format!("{key} = {v} is outside the vocabulary"))),
            }
        };
        // llama.cpp's defaults: SentencePiece vocabularies put BOS at 1 and
        // EOS at 2 and add BOS; BPE ones name theirs and add neither
        let bos = id("tokenizer.ggml.bos_token_id", spm.then_some(1))?;
        let eos = id("tokenizer.ggml.eos_token_id", spm.then_some(2))?;
        // (some BPE pre-tokenizers, Llama 3's, add BOS by default)
        let pre_adds_bos = !spm
            && g.get_str("tokenizer.ggml.pre")
                .and_then(pre_tokenizer)
                .is_some_and(|p| p.add_bos);
        // llama.cpp turns BOS on for Gemma 4 whatever the file says
        let add_bos =
            gemma4 || get_bool(g, "tokenizer.ggml.add_bos_token").unwrap_or(spm || pre_adds_bos);
        let add_eos = get_bool(g, "tokenizer.ggml.add_eos_token").unwrap_or(false);
        if add_bos && bos.is_none() {
            return Err(err("the model asks for a BOS token but names none"));
        }
        if add_eos && eos.is_none() {
            return Err(err("the model asks for an EOS token but names none"));
        }

        let eog = eog_ids(g, &texts, eos);
        let suppressed = g
            .get("tokenizer.ggml.suppress_tokens")
            .and_then(Value::as_array)
            .unwrap_or_default()
            .iter()
            .filter_map(|v| Token::try_from(v.as_u64()?).ok())
            .collect();

        Ok(Tokenizer {
            kind,
            texts,
            attrs,
            specials,
            bos,
            eos,
            add_bos,
            add_eos,
            eog,
            suppressed,
        })
    }

    /// Tokens the file says are never to be chosen
    /// (`tokenizer.ggml.suppress_tokens`), as llama.cpp applies them.
    pub fn suppressed(&self) -> &[Token] {
        &self.suppressed
    }

    /// Whether `t` ends generation: llama.cpp's `llama_vocab_is_eog`. The set
    /// is the EOS, EOT and EOM tokens the file names, the fill-in-the-middle
    /// pad, repo and separator tokens, and every token whose text is one of
    /// the markers in `EOG_TEXTS`.
    pub fn is_eog(&self, t: Token) -> bool {
        self.eog.contains(&t)
    }

    /// Whether `t` is a special token of the model (control, unknown or
    /// user-defined, such as `<|im_end|>`, `<think>` or `<tool_call>`), as
    /// [`markup_texts`] has them.
    pub fn is_special(&self, t: Token) -> bool {
        usize::try_from(t)
            .ok()
            .and_then(|i| Some(is_markup(self.texts.get(i)?, self.attrs[i])))
            .unwrap_or(false)
    }

    /// How many tokens the vocabulary has.
    pub fn n_vocab(&self) -> usize {
        self.texts.len()
    }

    /// Text to tokens, as llama.cpp's `llama_tokenize` with `add_special`
    /// and `parse_special` both set to `special`: with it, BOS/EOS are added
    /// as the model asks and control tokens written in the text are read as
    /// themselves. User-defined tokens (Qwen 3's `<think>`) are always read
    /// as themselves, as in llama.cpp and Hugging Face.
    pub fn tokenize(&self, text: &str, special: bool) -> Result<Vec<Token>> {
        self.encode(text, special, &[])
    }

    /// `tokenize(text, true)` for text that holds a client's words among a
    /// template's markup: no special token, user-defined ones included, is
    /// read across any of `breaks` (sorted byte offsets). A break inside
    /// each special token's name in the client's part leaves it plain text,
    /// while the template's own are still read.
    pub fn tokenize_guarded(&self, text: &str, breaks: &[usize]) -> Result<Vec<Token>> {
        self.encode(text, true, breaks)
    }

    fn encode(&self, text: &str, special: bool, breaks: &[usize]) -> Result<Vec<Token>> {
        let mut out = Vec::new();
        if special && self.add_bos {
            out.extend(self.bos);
        }
        let frags = self.partition(text, special, breaks);
        match &self.kind {
            Kind::Gemma4(bpe) => {
                for frag in frags {
                    let s = match frag {
                        Fragment::Token(t) => {
                            out.push(t);
                            continue;
                        }
                        Fragment::Text(s) => s,
                    };
                    let base = s.as_ptr() as usize - text.as_ptr() as usize;
                    // nothing is merged across a break
                    let mut cuts: Vec<usize> = breaks
                        .iter()
                        .filter_map(|&p| p.checked_sub(base))
                        .filter(|&p| p > 0 && p < s.len() && s.is_char_boundary(p))
                        .collect();
                    cuts.push(s.len());
                    let mut from = 0;
                    for to in cuts {
                        gemma4_encode(bpe, &s[from..to], &mut out)?;
                        from = to;
                    }
                }
            }
            Kind::Bpe(bpe) => {
                for frag in frags {
                    match frag {
                        Fragment::Token(t) => out.push(t),
                        Fragment::Text(s) => {
                            let enc = bpe
                                .encode(s, false)
                                .map_err(|e| err(format!("tokenizing: {e}")))?;
                            out.extend(enc.get_ids().iter().map(|&i| i as Token));
                        }
                    }
                }
            }
            Kind::Spm(spm) => {
                // a space goes in front of the text, and (unless the scheme
                // is "first") again after each special token
                let mut prepend = spm.add_space_prefix;
                for frag in frags {
                    match frag {
                        Fragment::Token(t) => {
                            out.push(t);
                            prepend = spm.add_space_prefix && !spm.prepend_first;
                        }
                        Fragment::Text(s) => {
                            let base = s.as_ptr() as usize - text.as_ptr() as usize;
                            let mut spaced = s.replace(' ', SPM_SPACE);
                            let mut prefix = 0;
                            if prepend && (!spm.prepend_first || !spaced.starts_with(SPM_SPACE)) {
                                spaced.insert_str(0, SPM_SPACE);
                                prefix = SPM_SPACE.len();
                            }
                            // the breaks inside this stretch, where they are
                            // once its spaces are "▁"
                            let (mut at, mut spaces) = (0, 0);
                            let local: Vec<usize> = breaks
                                .iter()
                                .filter(|&&p| p > base && p <= base + s.len())
                                .map(|&p| {
                                    let p = p - base;
                                    spaces +=
                                        s.as_bytes()[at..p].iter().filter(|&&b| b == b' ').count();
                                    at = p;
                                    prefix + p + spaces * (SPM_SPACE.len() - 1)
                                })
                                .collect();
                            // never merge the client's words into a special
                            let refused = |t: Token, start: usize, end: usize| {
                                self.attrs[t as usize] & SPECIAL != 0 && crosses(&local, start, end)
                            };
                            spm.encode(&spaced, &refused, &mut out)?;
                            prepend = false;
                        }
                    }
                }
            }
        }
        if special && self.add_eos {
            out.extend(self.eos);
        }
        Ok(out)
    }

    /// Split special tokens out of `text`, as llama.cpp's
    /// `tokenizer_st_partition`: each special token in turn, longest first,
    /// is cut out of every stretch of text not yet cut. Control and unknown
    /// tokens only when `parse_special`.
    fn partition<'t>(
        &self,
        text: &'t str,
        parse_special: bool,
        breaks: &[usize],
    ) -> Vec<Fragment<'t>> {
        let mut frags = if text.is_empty() {
            Vec::new()
        } else {
            vec![Fragment::Text(text)]
        };
        for &t in &self.specials {
            let a = self.attrs[t as usize];
            if !parse_special && a & (attr::CONTROL | attr::UNKNOWN) != 0 {
                continue;
            }
            let needle = self.texts[t as usize].as_str();
            if !frags
                .iter()
                .any(|f| matches!(f, Fragment::Text(s) if s.contains(needle)))
            {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 2);
            for f in frags {
                let Fragment::Text(mut rest) = f else {
                    next.push(f);
                    continue;
                };
                let mut from = 0;
                while let Some(found) = rest[from..].find(needle) {
                    let at = from + found;
                    let start = rest.as_ptr() as usize - text.as_ptr() as usize + at;
                    if crosses(breaks, start, start + needle.len()) {
                        from = at + needle.chars().next().map_or(1, char::len_utf8);
                        continue;
                    }
                    from = 0;
                    if at > 0 {
                        next.push(Fragment::Text(&rest[..at]));
                    }
                    next.push(Fragment::Token(t));
                    rest = &rest[at + needle.len()..];
                }
                if !rest.is_empty() {
                    next.push(Fragment::Text(rest));
                }
            }
            frags = next;
        }
        frags
    }

    /// One token's bytes, as llama.cpp's `llama_token_to_piece` with no
    /// stripping: control and unknown tokens give nothing unless `special`;
    /// control, unknown and user-defined tokens render as their text;
    /// ordinary tokens are decoded (byte-level BPE's characters back to
    /// bytes, SentencePiece's "▁" back to a space); byte tokens (`<0x0A>`)
    /// give their byte. An id outside the vocabulary gives nothing.
    pub fn piece(&self, t: Token, special: bool) -> Vec<u8> {
        let Some(i) = usize::try_from(t).ok().filter(|&i| i < self.texts.len()) else {
            return Vec::new();
        };
        let a = self.attrs[i];
        let text = &self.texts[i];
        if !special && a & (attr::CONTROL | attr::UNKNOWN) != 0 {
            return Vec::new();
        }
        if a & (attr::CONTROL | attr::UNKNOWN | attr::USER_DEFINED) != 0 {
            return text.as_bytes().to_vec();
        }
        if a & attr::NORMAL != 0 {
            return match self.kind {
                Kind::Bpe(_) => decode_byte_level(text),
                Kind::Spm(_) | Kind::Gemma4(_) => text.replace(SPM_SPACE, " ").into_bytes(),
            };
        }
        if a & attr::BYTE != 0 {
            // `<0xXX>`: the byte, read as llama.cpp's `token_to_byte` does
            // (characters 3 and 4 as hex, 0 if they aren't)
            let hex = text.get(3..5).unwrap_or("");
            return vec![u8::from_str_radix(hex, 16).unwrap_or(0)];
        }
        // unused and undefined tokens render as nothing
        Vec::new()
    }
}

/// The byte-level BPE model and pre-tokenizer a GGUF describes.
fn bpe_from_gguf(g: &Gguf, ids: HashMap<String, Token>) -> Result<tokenizers::Tokenizer> {
    let pre = g.get_str("tokenizer.ggml.pre").unwrap_or("default");
    let pre_tok = pre_tokenizer(pre).ok_or_else(|| {
        err(format!(
            "pre-tokenizer {pre:?} isn't supported yet (only {KNOWN_PRE})"
        ))
    })?;
    let bpe = bpe_model(g, ids, pre_tok.ignore_merges, false)?;
    let mut steps = pre_tok
        .splits
        .iter()
        .map(|re| {
            Split::new(
                SplitPattern::Regex((*re).into()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map(PreTokenizerWrapper::Split)
            .map_err(|e| err(format!("the pre-tokenizer regex: {e}")))
        })
        .collect::<Result<Vec<_>>>()?;
    steps.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
        false, false, false,
    )));
    let mut tok = tokenizers::Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(steps))));
    Ok(tok)
}

/// One stretch of Gemma 4 text (no special tokens in it) onto `out`: a run of
/// newlines that is a token is that token, and everything else is merged from
/// characters.
fn gemma4_encode(bpe: &tokenizers::Tokenizer, text: &str, out: &mut Vec<Token>) -> Result<()> {
    let spaced = text.replace(' ', SPM_SPACE);
    let mut rest = spaced.as_str();
    while let Some(first) = rest.chars().next() {
        let newlines = first == '\n';
        let end = rest.find(|c| (c == '\n') != newlines).unwrap_or(rest.len());
        let (run, after) = rest.split_at(end);
        rest = after;
        if newlines && let Some(t) = bpe.token_to_id(run) {
            out.push(t as Token);
            continue;
        }
        let enc = bpe
            .encode(run, false)
            .map_err(|e| err(format!("tokenizing: {e}")))?;
        out.extend(enc.get_ids().iter().map(|&i| i as Token));
    }
    Ok(())
}

/// The vocabulary and merges as the `tokenizers` crate's BPE.
fn bpe_model(
    g: &Gguf,
    ids: HashMap<String, Token>,
    ignore_merges: bool,
    byte_fallback: bool,
) -> Result<BPE> {
    // llama.cpp puts a "▁" in front of a BPE vocabulary's text with this
    // scheme; that isn't done here
    if g.get_str("tokenizer.ggml.metaspace.prepend_scheme") == Some("first") {
        return Err(err(
            "the metaspace prepend scheme \"first\" isn't supported yet for BPE",
        ));
    }
    let merges: Vec<(String, String)> = g
        .get("tokenizer.ggml.merges")
        .and_then(Value::as_array)
        .ok_or_else(|| err("the model has no BPE merges (tokenizer.ggml.merges)"))?
        .iter()
        .map(|v| {
            let m = v.as_str()?;
            // "a b", split as llama.cpp does: at the first space after
            // the first character, so a left token that is itself a
            // space survives; no space gives an empty pair
            // (bytes, as llama.cpp's strchr: the first character may be
            // several bytes long, and a space is never inside one)
            let at = m
                .as_bytes()
                .iter()
                .skip(1)
                .position(|&b| b == b' ')
                .map(|p| p + 1);
            Some(match at {
                Some(at) => (m[..at].to_string(), m[at + 1..].to_string()),
                None => (String::new(), String::new()),
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| err("tokenizer.ggml.merges holds something other than text"))?
        .into_iter()
        // a pair with an empty side can never apply (llama.cpp keeps it
        // and never uses it); the BPE builder would refuse it
        .filter(|(a, b)| !a.is_empty() && !b.is_empty())
        .collect();

    let mut vocab = Vocab::default();
    vocab.extend(ids.into_iter().map(|(t, id)| (t, id as u32)));
    BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(ignore_merges)
        .byte_fallback(byte_fallback)
        .build()
        .map_err(|e| err(format!("building the BPE model: {e}")))
}

/// A SentencePiece vocabulary, tokenized as llama.cpp's
/// `llm_tokenizer_spm_session`: start from single characters and keep
/// merging the neighbouring pair whose joined text is the highest-scoring
/// token; what never becomes a token is spelled out in byte tokens.
struct Spm {
    /// Every token by its text, special ones included (llama.cpp merges
    /// into any of them).
    ids: HashMap<String, Token>,
    /// Scores by id (`tokenizer.ggml.scores`; all 0 when absent).
    scores: Vec<f32>,
    /// The token for each byte: `<0xXX>`, or else the byte's own text.
    bytes: [Option<Token>; 256],
    /// Put a "▁" in front of the text (`tokenizer.ggml.add_space_prefix`,
    /// default on).
    add_space_prefix: bool,
    /// Only at the very start, and not if the text starts with one
    /// (`tokenizer.ggml.metaspace.prepend_scheme = "first"`).
    prepend_first: bool,
}

/// A run of the text being merged: `start..start + len` in bytes, in a
/// linked list of the runs still standing. `len` 0 marks one merged away.
#[derive(Clone, Copy)]
struct Sym {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// A candidate merge of neighbours `left` and `right`, whose joined text is
/// `size` bytes and a token scoring `score`.
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}

impl Ord for Bigram {
    /// llama.cpp's queue order: the higher score first, then the leftmost.
    /// Scores compare as C++ floats do (0.0 equals -0.0).
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        let by_score = if self.score == o.score {
            std::cmp::Ordering::Equal
        } else {
            self.score.total_cmp(&o.score)
        };
        by_score.then(o.left.cmp(&self.left))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Bigram {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}

impl Eq for Bigram {}

impl Spm {
    fn from_gguf(g: &Gguf, ids: HashMap<String, Token>) -> Result<Spm> {
        let n = ids.len();
        let scores = match g.get("tokenizer.ggml.scores").and_then(Value::as_array) {
            None => vec![0.0; n],
            Some(s) if s.len() >= n => s[..n]
                .iter()
                .map(|v| match *v {
                    Value::F32(f) => Some(f),
                    Value::I32(i) => Some(i as f32),
                    _ => None,
                })
                .collect::<Option<_>>()
                .ok_or_else(|| err("tokenizer.ggml.scores holds something other than f32/i32"))?,
            Some(s) => {
                return Err(err(format!("{} token scores for {n} tokens", s.len())));
            }
        };
        let mut bytes = [None; 256];
        for (b, slot) in bytes.iter_mut().enumerate() {
            *slot = ids.get(&format!("<0x{b:02X}>")).copied().or_else(|| {
                // the byte's own text, which only an ASCII byte has as a
                // string on its own. Not for 0: llama.cpp looks it up as a C
                // string, "", which is never a token
                let c = char::from(u8::try_from(b).ok()?);
                (0 < b && b < 0x80).then(|| ids.get(c.encode_utf8(&mut [0; 4]) as &str).copied())?
            });
        }
        let prepend_first = match g.get_str("tokenizer.ggml.metaspace.prepend_scheme") {
            None | Some("never" | "always") => false,
            Some("first") => true,
            Some(s) => return Err(err(format!("unknown metaspace prepend scheme {s:?}"))),
        };
        Ok(Spm {
            ids,
            scores,
            bytes,
            add_space_prefix: get_bool(g, "tokenizer.ggml.add_space_prefix").unwrap_or(true),
            prepend_first,
        })
    }

    /// Tokenize `text` (spaces already "▁") onto `out`.
    fn encode(
        &self,
        text: &str,
        refused: &dyn Fn(Token, usize, usize) -> bool,
        out: &mut Vec<Token>,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let starts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let mut syms: Vec<Sym> = starts
            .iter()
            .enumerate()
            .map(|(k, &start)| Sym {
                start,
                len: starts.get(k + 1).unwrap_or(&text.len()) - start,
                prev: k.checked_sub(1),
                next: (k + 1 < starts.len()).then_some(k + 1),
            })
            .collect();

        let mut queue = std::collections::BinaryHeap::new();
        let push = |queue: &mut std::collections::BinaryHeap<Bigram>,
                    syms: &[Sym],
                    left: Option<usize>,
                    right: Option<usize>| {
            let (Some(l), Some(r)) = (left, right) else {
                return;
            };
            let (a, b) = (syms[l], syms[r]);
            let joined = &text[a.start..b.start + b.len];
            if let Some(&t) = self.ids.get(joined)
                && !refused(t, a.start, b.start + b.len)
            {
                queue.push(Bigram {
                    score: self.scores[t as usize],
                    left: l,
                    right: r,
                    size: joined.len(),
                });
            }
        };
        for k in 1..syms.len() {
            push(&mut queue, &syms, Some(k - 1), Some(k));
        }
        while let Some(bg) = queue.pop() {
            let (l, r) = (syms[bg.left], syms[bg.right]);
            // skip a pair one of whose sides has since merged
            if l.len == 0 || r.len == 0 || l.len + r.len != bg.size {
                continue;
            }
            syms[bg.left].len += r.len;
            syms[bg.right].len = 0;
            syms[bg.left].next = r.next;
            if let Some(n) = r.next {
                syms[n].prev = Some(bg.left);
            }
            push(&mut queue, &syms, l.prev, Some(bg.left));
            push(&mut queue, &syms, Some(bg.left), r.next);
        }

        let mut at = Some(0);
        while let Some(k) = at {
            let s = syms[k];
            let piece = &text[s.start..s.start + s.len];
            match self.ids.get(piece) {
                Some(&t) if !refused(t, s.start, s.start + s.len) => out.push(t),
                // a character that isn't a token: its bytes
                _ => {
                    for b in piece.bytes() {
                        let t = self.bytes[b as usize].ok_or_else(|| {
                            err(format!("the vocabulary has no token for byte 0x{b:02X}"))
                        })?;
                        out.push(t);
                    }
                }
            }
            at = s.next;
        }
        Ok(())
    }
}

/// A stretch of input: text still to be BPE-tokenized, or a special token
/// already cut out.
#[derive(Debug, PartialEq)]
enum Fragment<'t> {
    Text(&'t str),
    Token(Token),
}

/// GPT-2's byte-to-character table, reversed: byte-level BPE writes each
/// byte as a printable character; this gives the byte back.
fn char_to_byte(c: char) -> Option<u8> {
    let c = c as u32;
    let printable = |b: u32| {
        (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b)
    };
    if c <= 0xff && printable(c) {
        return Some(c as u8);
    }
    // the other bytes, in order, map to 256, 257, ...
    let n = c.checked_sub(256)?;
    (0u32..=0xff)
        .filter(|&b| !printable(b))
        .nth(n as usize)
        .map(|b| b as u8)
}

/// A byte-level BPE token's text back to its bytes, as llama.cpp's
/// `llama_decode_text`, including its marker for a character that isn't in
/// the table.
fn decode_byte_level(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    for c in text.chars() {
        match char_to_byte(c) {
            Some(b) => out.push(b),
            None => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(b"[UNK_BYTE_0x");
                for b in c.encode_utf8(&mut buf).bytes() {
                    out.extend_from_slice(format!("{b:02x}").as_bytes());
                }
                out.extend_from_slice(text.as_bytes());
                out.push(b']');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use aie_gguf::write::Writer;
    use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

    /// A tiny byte-level vocabulary: the given tokens (text, type), merges,
    /// and the Qwen settings.
    fn vocab(tokens: &[(&str, i32)], merges: &[&str]) -> Gguf {
        let w = Writer::new()
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen2")
            .kv(
                "tokenizer.ggml.tokens",
                Value::Array(
                    8,
                    tokens.iter().map(|t| Value::String(t.0.into())).collect(),
                ),
            )
            .kv(
                "tokenizer.ggml.token_type",
                Value::Array(5, tokens.iter().map(|t| Value::I32(t.1)).collect()),
            )
            .kv(
                "tokenizer.ggml.merges",
                Value::Array(
                    8,
                    merges.iter().map(|m| Value::String((*m).into())).collect(),
                ),
            );
        let mut bytes = Vec::new();
        w.write(&mut bytes).unwrap();
        Gguf::from_reader(&bytes[..]).unwrap()
    }

    /// The pieces a pre-tokenizer's regexes cut `text` into.
    fn split(pre: &str, text: &str) -> Vec<String> {
        let mut s = PreTokenizedString::from(text);
        for re in pre_tokenizer(pre).unwrap().splits {
            Split::new(
                SplitPattern::Regex((*re).into()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap()
            .pre_tokenize(&mut s)
            .unwrap();
        }
        s.get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(piece, _, _)| piece.to_string())
            .collect()
    }

    #[test]
    fn special_tokens_are_the_control_and_user_defined_ones() {
        // Qwen's GGUFs type `<think>` and `<tool_call>` as user-defined (4)
        let g = vocab(
            &[
                ("a", 1),
                ("<|im_start|>", 3),
                ("<think>", 4),
                ("<tool_call>", 4),
                ("\n\n", 4),
            ],
            &[],
        );
        let t = Tokenizer::from_gguf(&g).unwrap();
        let special: Vec<bool> = (0..6).map(|i| t.is_special(i)).collect();
        assert_eq!(special, [false, true, true, true, false, false]);
        assert!(!t.is_special(-1));
    }

    #[test]
    fn qwen35_and_qwen4_split_as_llama_cpp() {
        let cases: &[(&str, &[&str])] = &[
            // digits one by one; a space before one stands alone
            ("abc123 45", &["abc", "1", "2", "3", " ", "4", "5"]),
            // contractions, in either case
            (
                "I'm sure they'LL can't",
                &["I", "'m", " sure", " they", "'LL", " can", "'t"],
            ),
            // CJK is letters; a punctuation mark leads the letters after it
            ("你好，世界！v2", &["你好", "，世界", "！v", "2"]),
            (
                "Hello, world!!  (x_y)",
                &["Hello", ",", " world", "!!", " ", " (", "x", "_y", ")"],
            ),
            // newlines, and runs of spaces
            (
                "a  \n\n  b   \r\nc   ",
                &["a", "  \n\n", " ", " b", "   \r\n", "c", "   "],
            ),
            // combining marks stay with their letters (Qwen 2 splits them off)
            ("cafe\u{301} नमस्ते", &["cafe\u{301}", " नमस्ते"]),
        ];
        for pre in ["qwen35", "qwen4"] {
            for (text, want) in cases {
                assert_eq!(split(pre, text), *want, "{pre}: {text:?}");
            }
        }
        assert!(!pre_tokenizer("qwen35").unwrap().ignore_merges);
        assert!(pre_tokenizer("qwen4").unwrap().ignore_merges);
    }

    #[test]
    fn flint_splits_as_llama_cpp() {
        // digits in runs of up to three, CJK and kana in their own runs,
        // then GPT-2-like words with contractions
        let cases: &[(&str, &[&str])] = &[
            ("1234567", &["123", "456", "7"]),
            ("a12bc", &["a", "12", "bc"]),
            ("你好世界，好", &["你好世界", "，", "好"]),
            ("日本語と english", &["日本語と", " english"]),
            ("I'm sure they'LL", &["I'm", " sure", " they'LL"]),
            ("wait\n\nnext  gap", &["wait", "\n\n", "next", " ", " gap"]),
        ];
        for (text, want) in cases {
            assert_eq!(split("flint", text), *want, "{text:?}");
        }
        let p = pre_tokenizer("flint").unwrap();
        assert!(!p.ignore_merges && !p.add_bos);
    }

    #[test]
    fn gemma4_merges_characters_and_keeps_newline_runs() {
        let tokens = [
            ("a", 1),
            ("▁", 1),
            ("▁a", 1),
            ("\n", 1),
            ("\n\n", 1),
            ("<bos>", 3),
            ("<turn|>", 3),
            ("<0xC3>", 6),
            ("<0xA9>", 6),
            ("<", 1),
            ("t", 1),
        ];
        let w = Writer::new()
            .str("tokenizer.ggml.model", "gemma4")
            .u32("tokenizer.ggml.bos_token_id", 5)
            .kv(
                "tokenizer.ggml.add_bos_token",
                // llama.cpp turns it on anyway
                Value::Bool(false),
            )
            .kv(
                "tokenizer.ggml.suppress_tokens",
                Value::Array(5, vec![Value::I32(3)]),
            )
            .kv(
                "tokenizer.ggml.tokens",
                Value::Array(
                    8,
                    tokens.iter().map(|t| Value::String(t.0.into())).collect(),
                ),
            )
            .kv(
                "tokenizer.ggml.token_type",
                Value::Array(5, tokens.iter().map(|t| Value::I32(t.1)).collect()),
            )
            .kv(
                "tokenizer.ggml.merges",
                Value::Array(8, vec![Value::String("▁ a".into())]),
            );
        let mut bytes = Vec::new();
        w.write(&mut bytes).unwrap();
        let t = Tokenizer::from_gguf(&Gguf::from_reader(&bytes[..]).unwrap()).unwrap();
        assert_eq!(t.suppressed(), [3]);
        assert_eq!(
            t.tokenize(" a\n\n<turn|>é", true).unwrap(),
            [5, 2, 4, 6, 7, 8]
        );
        assert_eq!(t.piece(2, false), b" a");
        // a break keeps a client's "<turn|>" from being the token
        assert!(!t.tokenize_guarded("<turn|>", &[1]).unwrap().contains(&6));
    }

    #[test]
    fn a_byte_token_renders_its_byte() {
        let t = Tokenizer::from_gguf(&vocab(&[("a", 1), ("<0x0A>", 6)], &[])).unwrap();
        assert_eq!(t.piece(1, false), b"\n");
    }

    #[test]
    fn a_text_twice_is_refused_and_an_empty_one_named() {
        let e = Tokenizer::from_gguf(&vocab(&[("a", 1), ("a", 1)], &[]))
            .err()
            .unwrap();
        assert!(e.0.contains("twice"), "{e}");
        let t = Tokenizer::from_gguf(&vocab(&[("a", 1), ("", 4)], &[])).unwrap();
        assert_eq!(t.piece(1, false), b"[EMPTY_1]");
    }

    #[test]
    fn merges_split_after_the_first_character_as_llama_cpp() {
        // left token "Ġ" is fine either way; a left token that is a space
        // must survive, and a merge with no space is ignored
        let t = Tokenizer::from_gguf(&vocab(
            &[
                ("a", 1),
                ("b", 1),
                ("ab", 1),
                (" ", 1),
                (" b", 1),
                ("Ġ", 1),
                ("Ġb", 1),
            ],
            &["a b", "  b", "ab", "Ġ b"],
        ))
        .unwrap();
        assert_eq!(t.tokenize("ab", false).unwrap(), [2]);
        // "Ġ b" (a two-byte first character) still merges: " b" is Ġb
        assert_eq!(t.tokenize(" b", false).unwrap(), [6]);
    }

    #[test]
    fn what_llama_cpp_does_differently_is_refused() {
        // Phi-3 strips spaces after its special tokens, whatever the kind
        let mut bytes = Vec::new();
        Writer::new()
            .str("general.name", "My-Phi3-Merge")
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "qwen2")
            .write(&mut bytes)
            .unwrap();
        let e = Tokenizer::from_gguf(&Gguf::from_reader(&bytes[..]).unwrap())
            .err()
            .unwrap();
        assert!(e.0.contains("Phi-3"), "{e}");
        // BPE with a "▁" put in front
        let mut bytes = Vec::new();
        Writer::new()
            .str("tokenizer.ggml.model", "gpt2")
            .str("tokenizer.ggml.pre", "gpt-2")
            .str("tokenizer.ggml.metaspace.prepend_scheme", "first")
            .kv(
                "tokenizer.ggml.tokens",
                Value::Array(8, vec![Value::String("a".into())]),
            )
            .kv("tokenizer.ggml.merges", Value::Array(8, vec![]))
            .write(&mut bytes)
            .unwrap();
        let e = Tokenizer::from_gguf(&Gguf::from_reader(&bytes[..]).unwrap())
            .err()
            .unwrap();
        assert!(e.0.contains("prepend scheme"), "{e}");
    }

    #[test]
    fn detected_specials_follow_the_metadata() {
        // `<|fim_prefix|>` typed user-defined becomes control when the file
        // names no FIM prefix token, as in llama.cpp
        let g = vocab(&[("a", 1), ("<|fim_prefix|>", 4)], &[]);
        let t = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(t.piece(1, false), b"");
        // so it is read as itself only when special tokens are asked for
        assert!(!t.tokenize("<|fim_prefix|>", false).unwrap().contains(&1));
        assert_eq!(t.tokenize("<|fim_prefix|>", true).unwrap(), [1]);
    }

    #[test]
    fn the_byte_table_round_trips() {
        // 'Ġ' (U+0120) is the space, 'Ċ' (U+010A) the newline
        assert_eq!(char_to_byte('Ġ'), Some(b' '));
        assert_eq!(char_to_byte('Ċ'), Some(b'\n'));
        assert_eq!(char_to_byte('a'), Some(b'a'));
        assert_eq!(char_to_byte('\u{0}'), None);
        let mut seen = [false; 256];
        for c in (0x21u32..0x200).filter_map(char::from_u32) {
            if let Some(b) = char_to_byte(c) {
                assert!(!seen[b as usize], "byte {b} twice");
                seen[b as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s), "every byte has a character");
    }

    #[test]
    fn an_unknown_character_is_marked_as_llama_cpp_does() {
        assert_eq!(
            decode_byte_level("€"),
            b"[UNK_BYTE_0xe282ac\xe2\x82\xac]".to_vec()
        );
    }
}
