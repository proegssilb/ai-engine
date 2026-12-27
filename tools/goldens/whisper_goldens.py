"""Goldens for crates/speech (see regenerate_whisper.sh).

Writes into the output directory:
  config.json, generation_config.json, tokenizer.json, model.safetensors
      a tiny random multilingual Whisper, as transformers saves it
  model.goldens.safetensors
      mel features (openai-whisper), encoder output, stepwise decoder logits
      and cross-attention (transformers)
  logic.json, rules.safetensors
      what openai-whisper's own functions do: logit filters, DTW, word
      splitting and timing, the window loop, and whole transcriptions of the
      tiny model
"""

import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer as HfTokenizer
from tokenizers import AddedToken, decoders, models, pre_tokenizers
from transformers import WhisperConfig, WhisperForConditionalGeneration

import tiktoken
import whisper
import whisper.decoding as wd
import whisper.timing as wm
import whisper.tokenizer as wt
from whisper.audio import log_mel_spectrogram

# `whisper.transcribe` the attribute is the function; this is the module
wtr = sys.modules["whisper.transcribe"]

out = Path(sys.argv[1])
torch.manual_seed(1)
torch.set_num_threads(1)

N_CTX_AUDIO, N_CTX_TEXT, D, MELS = 100, 64, 16, 80
FRAMES = 2 * N_CTX_AUDIO


def signal(n):
    """The test audio; crates/speech/src/whisper/tests.rs has the same formula."""
    i = np.arange(n, dtype=np.int64)
    loud = 1 + (i // 8000) % 3
    x = (loud * ((i * 37) % 200 - 100)) / 800.0 + ((i * i * 7) % 1009 - 504) / 4096.0
    return x.astype(np.float32)


# ---- the tokenizer -------------------------------------------------------

def byte_chars():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


CHARS = byte_chars()


def as_chars(text):
    return "".join(CHARS[b] for b in text.encode())


vocab = {c: i for i, c in enumerate(CHARS.values())}
merges = []


def merge(a, b):
    a, b = as_chars(a), as_chars(b)
    merges.append((a, b))
    vocab.setdefault(a + b, len(vocab))


for a, b in [(" ", "t"), ("h", "e"), (" t", "he"), ("i", "n"), ("in", "g"),
             (" ", "a"), ("o", "n"), ("e", "r"), (" ", "w"), (" w", "or"),
             ("o", "r"), (" wor", "d"), ("<", "<"), (">", ">"), ("-", "-"),
             (" ", "-"), (" ", "'")]:
    if a == " w" and b == "or":
        merge("o", "r")
    merge(a, b)

# "♪" from its three bytes, so that the suppressed symbols include a token
a, b, c = (CHARS[x] for x in "♪".encode())
for pair in [(a, b), (a + b, c)]:
    merges.append(pair)
    vocab.setdefault("".join(pair), len(vocab))

LANGS = list(wt.LANGUAGES)[:99]
base = len(vocab)
SPECIALS = (["<|endoftext|>", "<|startoftranscript|>"]
            + [f"<|{c}|>" for c in LANGS]
            + ["<|translate|>", "<|transcribe|>", "<|startoflm|>",
               "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>"])
TIMES = [f"<|{i * 0.02:.2f}|>" for i in range(1501)]
VOCAB = base + len(SPECIALS) + len(TIMES)

hf = HfTokenizer(models.BPE(vocab=vocab, merges=merges))
hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
hf.decoder = decoders.ByteLevel()
# as older Hugging Face files: no timestamp tokens listed
hf.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in SPECIALS])
(out / "tokenizer.json").write_text(hf.to_str())

# the same vocabulary for openai-whisper's Tokenizer
rev = {v: k for k, v in CHARS.items()}
ranks = {bytes(rev[c] for c in tok): i for tok, i in vocab.items()}
oa_specials = [s.replace("nocaptions", "nospeech") for s in SPECIALS] + TIMES
encoding = tiktoken.Encoding(
    name="tiny", explicit_n_vocab=VOCAB,
    pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    mergeable_ranks=ranks,
    special_tokens={s: base + i for i, s in enumerate(oa_specials)},
)


def get_tokenizer(multilingual=True, *, num_languages=99, language=None, task=None):
    return wt.Tokenizer(encoding=encoding, num_languages=99,
                        language=wt.TO_LANGUAGE_CODE.get(language, language) or "en",
                        task=task or "transcribe")


tok = get_tokenizer()
TS, EOT = tok.timestamp_begin, tok.eot
wtr.get_tokenizer = get_tokenizer
wd.get_tokenizer = get_tokenizer
# windows of the tiny model's size
wtr.N_FRAMES, wtr.N_SAMPLES = FRAMES, FRAMES * 160
wd.CHUNK_LENGTH = FRAMES // 100

# ---- the model -----------------------------------------------------------

config = WhisperConfig(
    vocab_size=VOCAB, num_mel_bins=MELS, d_model=D,
    encoder_layers=2, decoder_layers=2,
    encoder_attention_heads=4, decoder_attention_heads=4,
    encoder_ffn_dim=4 * D, decoder_ffn_dim=4 * D,
    max_source_positions=N_CTX_AUDIO, max_target_positions=N_CTX_TEXT,
    pad_token_id=EOT, bos_token_id=EOT, eos_token_id=EOT,
    decoder_start_token_id=tok.sot, init_std=0.3,
    suppress_tokens=None, begin_suppress_tokens=None,
)
config._attn_implementation = "eager"
model = WhisperForConditionalGeneration(config).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "embed_positions" not in name:
            p.copy_(torch.randn_like(p) * (0.3 if p.ndim > 1 else 0.1))
            if name.endswith("layer_norm.weight"):
                p.add_(1.0)
    model.proj_out.weight = model.model.decoder.embed_tokens.weight
model.save_pretrained(out, safe_serialization=True)
for f in out.iterdir():
    f.chmod(0o644)
# only the keys the engine reads, so the file does not churn
(out / "config.json").write_text(json.dumps({
    k: v for k, v in config.to_dict().items()
    if k in ("model_type", "activation_function", "scale_embedding", "vocab_size",
             "num_mel_bins", "d_model", "encoder_layers", "decoder_layers",
             "encoder_attention_heads", "decoder_attention_heads",
             "encoder_ffn_dim", "decoder_ffn_dim", "max_source_positions",
             "max_target_positions")}, indent=1))
ALIGNMENT = [[0, 1], [1, 0], [1, 2]]
SUPPRESS = sorted(set(tok.non_speech_tokens))
(out / "generation_config.json").write_text(json.dumps({
    "alignment_heads": ALIGNMENT, "is_multilingual": True,
    "suppress_tokens": SUPPRESS, "begin_suppress_tokens": [220, EOT],
    "lang_to_id": {f"<|{c}|>": encoding.encode_single_token(f"<|{c}|>") for c in LANGS},
}))
# begin_suppress_tokens: openai's SuppressBlank, in this vocabulary
blank = tok.encode(" ") + [EOT]
gen = json.loads((out / "generation_config.json").read_text())
gen["begin_suppress_tokens"] = blank
(out / "generation_config.json").write_text(json.dumps(gen))

# ---- tensors -------------------------------------------------------------

audio = signal(24000)
mel80 = log_mel_spectrogram(torch.from_numpy(audio), 80)
mel128 = log_mel_spectrogram(torch.from_numpy(audio), 128)
window = torch.zeros(1, MELS, FRAMES)
window[:, :, : mel80.shape[1]] = mel80[:, :FRAMES]
ids = [tok.sot, tok.sot + 1, tok.transcribe, TS, 5, 260, 70, TS + 40]
with torch.no_grad():
    enc = model.model.encoder(window).last_hidden_state
    logits, cross, past = [], [], None
    for step in [ids[:3]] + [[t] for t in ids[3:]]:
        o = model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([step]),
                  past_key_values=past, use_cache=True, output_attentions=True)
        past = o.past_key_values
        logits.append(o.logits[0])
        cross.append(torch.stack([c[0] for c in o.cross_attentions]))
save_file({
    "mel80": mel80.contiguous(), "mel128": mel128.contiguous(),
    "encoder": enc[0].contiguous(),
    "ids": torch.tensor(ids), "logits": torch.cat(logits).contiguous(),
    # layers x heads x tokens x positions
    "cross": torch.cat(cross, dim=2).contiguous(),
    "filters80": whisper.audio.mel_filters("cpu", 80).contiguous(),
}, out / "model.goldens.safetensors")

# ---- logic ---------------------------------------------------------------

rng = random.Random(7)
logic = {"base": base, "languages": list(wt.LANGUAGES.items()),
         "aliases": wt.TO_LANGUAGE_CODE, "non_speech": SUPPRESS}
logic["encode"] = [[t, tok.encode(t)] for t in [
    " the word", "<<>>", " -- on a ♪♪♪", "こんにちは、世界", " héllo  there\n'ing"]]

# logit filters on a few logit vectors
gen_t = torch.Generator().manual_seed(3)
vectors = torch.randn(4, VOCAB, generator=gen_t) * 2
vectors[1, TS:] += 6.0   # timestamps likely
vectors[2, :TS] += 6.0   # text likely
vectors[3, TS:] -= 3.0
T = lambda i: TS + i
histories = [[], [T(0)], [T(0), 5], [T(0), 5, 6, T(20)], [T(0), 5, T(20), T(20)],
             [T(0), 5, T(20), T(20), 7], [5], [5, 6], [T(3), T(3)],
             [T(0), 9, T(50), T(52), 8, T(60)], [5, T(1400)], [T(1500), 5]]
rule_cases, outputs = [], []
for h, history in enumerate(histories):
    for v in range(4):
        task = types.SimpleNamespace()
        begin = 3
        x = vectors[v : v + 1].clone()
        tokens = torch.tensor([[tok.sot, tok.sot + 1, tok.transcribe] + history])
        for f in [wd.SuppressBlank(tok, begin),
                  wd.SuppressTokens(SUPPRESS + [tok.transcribe, tok.translate, tok.sot,
                                                tok.sot_prev, tok.sot_lm, tok.no_speech]),
                  wd.ApplyTimestampRules(tok, begin, 50)]:
            f.apply(x, tokens)
        rule_cases.append({"logits": v, "sampled": history})
        outputs.append(torch.isinf(x[0]).to(torch.uint8))
logic["rules"] = rule_cases
save_file({"vectors": vectors.contiguous(), "suppressed": torch.stack(outputs)},
          out / "rules.safetensors")

# median filter and DTW
logic["median"] = []
for n in [1, 3, 4, 9, 20]:
    row = [rng.randint(-50, 50) / 8 for _ in range(n)]
    logic["median"].append([row, wm.median_filter(torch.tensor([row]), 7)[0].tolist()])
logic["dtw"] = []
for n, m in [(1, 1), (1, 6), (5, 1), (4, 9), (7, 7), (12, 30), (6, 3)] + [
        (rng.randint(2, 9), rng.randint(1, 4)) for _ in range(20)]:
    # a coarse grid, so that ties happen
    x = [[rng.randint(-3, 3) / 2 for _ in range(m)] for _ in range(n)]
    i, j = wm.dtw_cpu(np.array(x, dtype=np.float64))
    logic["dtw"].append({"x": x, "path": [[int(a), int(b)] for a, b in zip(i, j)]})

# word splitting
pieces = [" the", " word", "ing", ".", ",", " (", ")", "'", "¿", " -", " \"", "。",
          "こん", "é", " 42", "!", " ", "\n", "〜", "a"]


def random_text():
    return "".join(rng.choice(pieces) for _ in range(rng.randint(1, 9)))


logic["split"] = []
for k in range(60):
    language = ["en", "ja", "fr", "zh"][k % 4]
    ids_ = tok.encode(random_text())
    if k % 5 == 0 and len(ids_) > 1:
        ids_ = ids_[: rng.randint(1, len(ids_))]   # may cut a character
    words, groups = get_tokenizer(language=language).split_to_word_tokens(ids_ + [EOT])
    logic["split"].append({"language": language, "tokens": ids_ + [EOT],
                           "words": words, "groups": groups})

# word timing around a given alignment
real_find = wm.find_alignment


def random_alignment(tokenizer, text_tokens):
    words, groups = tokenizer.split_to_word_tokens(text_tokens + [EOT])
    at, timings = 0, []
    for word, group in zip(words[:-1], groups[:-1]):
        start = at + rng.choice([0, 0, 0, 5, 40])
        at = start + rng.choice([0, 1, 4, 5, 8, 10, 15, 60, 120])
        timings.append(wm.WordTiming(word, group, start / 50, at / 50,
                                     rng.randint(0, 64) / 64))
    return timings


def dump_timing(t):
    return {"word": t.word, "tokens": t.tokens, "start": float(t.start),
            "end": float(t.end), "probability": t.probability}


logic["words"] = []
for k in range(80):
    seek = rng.choice([0, 150, 3000])
    segments, all_text, at = [], [], 0.0
    for _ in range(rng.randint(1, 3)):
        text = tok.encode(random_text())
        start = seek / 100 + at
        at += rng.randint(1, 300) / 50
        segments.append({"seek": seek, "start": start, "end": seek / 100 + at,
                         "tokens": [TS] + text + [TS + 1]})
        all_text += text
    alignment = random_alignment(tok, all_text)
    case = {"segments": json.loads(json.dumps(segments)),
            "alignment": [dump_timing(t) for t in alignment],
            "last_speech": rng.choice([0.0, seek / 100, seek / 100 + 1.0])}
    wm.find_alignment = lambda *a, **kw: alignment
    wm.add_word_timestamps(segments=segments, model=None, tokenizer=tok, mel=None,
                           num_frames=FRAMES, last_speech_timestamp=case["last_speech"])
    case["out"] = [{"start": s["start"], "end": s["end"],
                    "words": [dict(w, start=float(w["start"]), end=float(w["end"]),
                                   probability=float(w["probability"]))
                              for w in s["words"]]} for s in segments]
    logic["words"].append(case)


# the window loop, with scripted decodings
def script_tokens():
    kind = rng.random()
    pieces_ = [" the word", " on", "ing.", " a ♪", " "]
    text = lambda: tok.encode(rng.choice(pieces_ + [""]))
    # between two timestamps the model's rules always put some text
    said = lambda: tok.encode(rng.choice(pieces_))
    if kind < 0.1:
        return []
    if kind < 0.2:
        return text()
    if kind < 0.3:
        return [TS] + said() + [TS + rng.randint(1, 99)]   # one, ending in a time
    if kind < 0.35:
        return [TS] + text()
    if kind < 0.4:
        return [TS] * 1 + [5] * 40 + [TS + rng.randint(10, 99)]   # repetitive
    t, out_ = rng.randint(0, 3), []
    for _ in range(rng.randint(1, 4)):
        end = t + rng.randint(1, 25)
        out_ += [TS + t] + said() + [TS + end]
        t = end + rng.choice([0, 0, 3])
    if rng.random() < 0.5:
        out_ += [TS + t] + text()   # unfinished
    return out_


class Scripted:
    """What transcribe() needs of a model."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.is_multilingual, self.num_languages = True, 99
        self.dims = types.SimpleNamespace(n_mels=80, n_audio_ctx=N_CTX_AUDIO,
                                          n_text_ctx=N_CTX_TEXT)
        self.calls = []

    def decode(self, mel, options):
        answer = {
            "tokens": script_tokens(),
            "avg_logprob": rng.choice([-0.2, -0.2, -0.5, -1.5]),
            "no_speech_prob": rng.choice([0.1, 0.1, 0.1, 0.9]),
        }
        self.calls.append(dict(answer, temperature=options.temperature,
                               prompt=list(options.prompt or [])))
        return wd.DecodingResult(
            audio_features=None, language="en", tokens=answer["tokens"],
            avg_logprob=answer["avg_logprob"], no_speech_prob=answer["no_speech_prob"],
            temperature=options.temperature,
            compression_ratio=whisper.utils.compression_ratio(
                tok.decode(answer["tokens"]).strip()))


def dump_segments(segments):
    keys = ["id", "seek", "start", "end", "text", "tokens", "temperature",
            "avg_logprob", "no_speech_prob"]
    return [dict({k: s[k] for k in keys},
                 words=[dict(w, start=float(w["start"]), end=float(w["end"]),
                             probability=float(w["probability"]))
                        for w in s.get("words", [])]) for s in segments]


logic["loop"] = []
for k in range(40):
    scripted = Scripted()
    samples = rng.choice([100, 20000, 32000, 80000, 140000])
    prompt = rng.choice([None, None, "the word on"])
    words = k % 3 == 0
    alignments = []

    def scripted_alignment(model, tokenizer, text_tokens, mel, num_frames, **kw):
        a = random_alignment(tokenizer, text_tokens) if text_tokens else []
        alignments.append([dump_timing(t) for t in a])
        return a

    wm.find_alignment = scripted_alignment
    result = wtr.transcribe(scripted, signal(samples), language="en", fp16=False,
                            initial_prompt=prompt, word_timestamps=words)
    logic["loop"].append({"samples": samples, "prompt": prompt, "word_times": words,
                          "calls": scripted.calls, "alignments": alignments,
                          "text": result["text"],
                          "segments": dump_segments(result["segments"])})
wm.find_alignment = real_find


# whole greedy transcriptions of the tiny model by openai-whisper
def openai_model():
    dims = whisper.model.ModelDimensions(
        n_mels=MELS, n_audio_ctx=N_CTX_AUDIO, n_audio_state=D, n_audio_head=4,
        n_audio_layer=2, n_vocab=VOCAB, n_text_ctx=N_CTX_TEXT, n_text_state=D,
        n_text_head=4, n_text_layer=2)
    m = whisper.model.Whisper(dims).eval()
    names = [("layers.", "blocks."), ("self_attn_layer_norm", "attn_ln"),
             ("self_attn", "attn"), ("encoder_attn_layer_norm", "cross_attn_ln"),
             ("encoder_attn", "cross_attn"), ("q_proj", "query"), ("k_proj", "key"),
             ("v_proj", "value"), ("out_proj", "out"), ("fc1", "mlp.0"),
             ("fc2", "mlp.2"), ("final_layer_norm", "mlp_ln"),
             ("encoder.layer_norm", "encoder.ln_post"),
             ("decoder.layer_norm", "decoder.ln"),
             ("embed_tokens", "token_embedding"),
             ("embed_positions.weight", "positional_embedding")]
    state = {}
    for k, v in model.model.state_dict().items():
        for a, b in names:
            k = k.replace(a, b)
        state[k] = v
    m.load_state_dict(state)
    heads = torch.zeros(2, 4, dtype=torch.bool)
    for layer, head in ALIGNMENT:
        heads[layer, head] = True
    m.alignment_heads = heads.to_sparse()
    return m


class Tiny(whisper.model.Whisper):
    is_multilingual = True
    num_languages = 99


oa = openai_model()
oa.__class__ = Tiny
logic["transcribe"] = []
for samples, language, task, prompt, words in [
    (24000, "en", "transcribe", None, False),
    (24000, None, "transcribe", None, True),
    (80000, "de", "translate", None, False),
    (80000, "en", "transcribe", "the word on", True),
    (100000, "ja", "transcribe", None, True),
]:
    result = wtr.transcribe(oa, signal(samples), language=language, task=task,
                            initial_prompt=prompt, word_timestamps=words,
                            temperature=0.0, fp16=False)
    logic["transcribe"].append({
        "samples": samples, "language": language, "task": task, "prompt": prompt,
        "word_times": words, "detected": result["language"], "text": result["text"],
        "segments": dump_segments(result["segments"])})
    print(samples, result["language"], len(result["segments"]),
          [len(s["tokens"]) for s in result["segments"]],
          sum(len(s.get("words", [])) for s in result["segments"]))

(out / "logic.json").write_text(json.dumps(logic, separators=(",", ":"), ensure_ascii=False))
for f in out.iterdir():
    f.chmod(0o644)
