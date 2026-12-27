"""Goldens for crates/speech's Parakeet (see regenerate_parakeet.sh).

Writes into the output directory:
  config.json, tokenizer.json, processor_config.json, model.safetensors
      a tiny random ParakeetForTDT, as transformers saves it, with the real
      v3's choices (no biases, no input scaling)
  model.goldens.safetensors, decoded.json
      features (and the same in F64), subsampling, every layer, projection, step logits, tokens and
      durations of one greedy generation; the processor's timestamps and text
  biased/
      a second tiny encoder with biases, input scaling and an odd head_dim,
      with its projected output
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models
from transformers.audio_utils import mel_filter_bank
from transformers import (ParakeetEncoderConfig, ParakeetFeatureExtractor, ParakeetForTDT,
                          ParakeetProcessor, ParakeetTDTConfig, ParakeetTokenizer)

out = Path(sys.argv[1])
torch.set_num_threads(1)

MELS, SAMPLES = 16, 81920  # 512 mel frames: a multiple of 8, so one is masked


def signal(n):
    """The test audio; crates/speech/src/parakeet/tests.rs has the same formula."""
    i = np.arange(n, dtype=np.int64)
    loud = 1 + (i // 8000) % 3
    x = (loud * ((i * 37) % 200 - 100)) / 800.0 + ((i * i * 7) % 1009 - 504) / 4096.0
    return x.astype(np.float32)


# ---- the tokenizer: SentencePiece-like, with byte fallback ----------------

SPECIALS = ["<unk>", "<s>", "<pad>"]
PIECES = ["▁the", "▁a", "▁on", "▁word", "ing", "er", "s", "t", ".", "?", "!", ",", "'",
          "-", "▁", "▁and", "é", "▁ne", "xt", "▁¿", "。", "▁so"]
BYTES = [f"<0x{b:02X}>" for b in "ü€".encode()]
TOKENS = SPECIALS + PIECES + BYTES + ["<blank>"]
BLANK = len(TOKENS) - 1
PAD = 2

tok = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(TOKENS)}, merges=[],
                           unk_token="<unk>", byte_fallback=True))
tok.decoder = decoders.Sequence([
    decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
    decoders.Strip(" ", 1, 0),
])
tok.add_special_tokens(SPECIALS + ["<blank>"])

# ---- the models ------------------------------------------------------------


def build(seed, biased, head_scale, proj=1.0, dec=1.0):
    torch.manual_seed(seed)
    encoder = ParakeetEncoderConfig(
        hidden_size=18 if biased else 16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=32, conv_kernel_size=5, subsampling_conv_channels=6,
        num_mel_bins=MELS, attention_bias=biased, convolution_bias=biased,
        scale_input=biased)
    config = ParakeetTDTConfig(
        vocab_size=len(TOKENS), decoder_hidden_size=16, num_decoder_layers=2,
        blank_token_id=BLANK, pad_token_id=PAD, encoder_config=encoder)
    config._attn_implementation = "eager"
    model = ParakeetForTDT(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.randn_like(p) * (0.4 if p.ndim > 1 else 0.2))
            if "norm" in name and name.endswith("weight") and p.ndim == 1:
                p.add_(1.0)
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(torch.randn_like(b) * 0.3)
            elif name.endswith("running_var"):
                b.copy_(torch.rand_like(b) * 2 + 0.2)
        model.joint.head.weight.mul_(head_scale)
        model.encoder_projector.weight.mul_(proj)
        model.decoder.decoder_projector.weight.mul_(dec)
        # a lone byte of a character would only make noise
        model.joint.head.bias[len(TOKENS) - 1 - len(BYTES):BLANK] -= 100.0
        # generate() takes the argmax over tokens and durations together: keep
        # the durations under every token, which leaves their own order alone
        model.joint.head.bias[len(TOKENS):] -= 300.0
    model.generation_config.decoder_start_token_id = BLANK
    model.generation_config.pad_token_id = PAD
    return model


def save(model, target):
    model.save_pretrained(target, safe_serialization=True)
    (target / "generation_config.json").unlink(missing_ok=True)


extractor = ParakeetFeatureExtractor(feature_size=MELS)
tokenizer = ParakeetTokenizer(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>")
processor = ParakeetProcessor(extractor, tokenizer)
audio = signal(SAMPLES)
inputs = processor(audio, sampling_rate=16000)


def run(model):
    seen = {"logits": []}
    hooks = [
        model.encoder.subsampling.register_forward_hook(
            lambda m, a, o: seen.__setitem__("subsampling", o[0].clone())),
        model.encoder_projector.register_forward_hook(
            lambda m, a, o: seen.__setitem__("projected", o[0].clone())),
        model.joint.register_forward_hook(
            lambda m, a, o: seen["logits"].append(o.reshape(-1).clone())),
    ]
    for i, layer in enumerate(model.encoder.layers):
        hooks.append(layer.register_forward_hook(
            lambda m, a, o, i=i: seen.__setitem__(f"layer{i}", o[0].clone())))
    with torch.no_grad():
        got = model.generate(**inputs)
    for h in hooks:
        h.remove()
    seen["sequences"], seen["durations"] = got.sequences[0], got.durations[0]
    seen["logits"] = torch.stack(seen["logits"])
    return seen


def calibrate(model, rounds):
    """Takes each output's mean off its bias, so that the few frames of a
    random model don't all say the same thing, then favours the blank."""
    live = [i for i in range(len(TOKENS)) if i < BLANK - len(BYTES) or i == BLANK]
    for _ in range(rounds):
        mean = run(model)["logits"].mean(0)
        with torch.no_grad():
            model.joint.head.bias[live] -= mean[live] - mean[live].mean()
            durations = mean[len(TOKENS):]
            model.joint.head.bias[len(TOKENS):] -= durations - durations.mean()
            model.joint.head.bias[BLANK] += 1.0
    with torch.no_grad():
        for i, piece in enumerate(TOKENS):
            if piece.startswith("▁") or piece in (".", "?", "!"):
                model.joint.head.bias[i] += 0.7


def varied(seen):
    """Blanks, tokens, every duration, several sentences."""
    seq, dur = seen["sequences"].tolist()[1:], seen["durations"].tolist()[1:]
    if max(seq) >= len(TOKENS):
        return False
    said = [(t, d) for t, d in zip(seq, dur) if t != BLANK]
    text = tokenizer.decode(seen["sequences"], skip_special_tokens=True)
    on_frame, at = {}, 0
    for t, d in zip(seq, dur):
        if t != BLANK:
            on_frame[at] = on_frame.get(at, 0) + 1
        at += d
    logits = seen["logits"]
    margins = []
    for part in (logits[:, : len(TOKENS)], logits[:, len(TOKENS):]):
        top = part.topk(2).values
        margins.append((top[:, 0] - top[:, 1]).min().item())
    punctuation = {TOKENS.index(c) for c in ".,?!"}
    return (20 <= len(said) <= 90 and len({t for t, _ in said}) >= 9 and len(seq) - len(said) >= 4
            and set(dur) == {0, 1, 2, 3, 4}
            and 2 <= max(on_frame.values(), default=0) < 10 and min(margins) > 2e-3
            and sum(text.count(c) for c in ".?!。") >= 3
            and len(text.split()) >= 8 and "\ufffd" not in text
            and any(t in punctuation for t, _ in said[1:]))


# the first seed whose random model says something worth testing
for seed in range(2000):
    model = build(seed, False, 1.5, 3.0, 0.5)
    calibrate(model, 2)
    seen = run(model)
    if varied(seen):
        break
else:
    raise SystemExit("no seed gives a varied transcript")
print("seed", seed)


def exact_features():
    """The extractor's steps in F64 (it works in F32), over the valid frames."""
    emphasised = audio.copy()
    emphasised[1:] = audio[1:] - np.float32(0.97) * audio[:-1]
    padded = np.concatenate([np.zeros(256), emphasised, np.zeros(256)])
    window = np.zeros(512)
    window[56:456] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)
    frames = SAMPLES // 160
    power = np.array([np.abs(np.fft.rfft(padded[t * 160 : t * 160 + 512] * window)) ** 2
                      for t in range(frames)])
    filters = mel_filter_bank(257, MELS, 0.0, 8000, 16000, norm="slaney",
                              mel_scale="slaney", dtype=np.float32)
    logs = np.log(power @ filters.astype(np.float64) + 2.0**-24)
    normalised = (logs - logs.mean(0)) / (logs.std(0, ddof=1) + 1e-5)
    return torch.from_numpy(normalised.astype(np.float32)).contiguous()


def reference_decode(ids, durations):
    text, stamps = processor.decode(torch.tensor([ids]), durations=torch.tensor([durations]),
                                    skip_special_tokens=True)
    return {"text": text[0],
            "timestamps": [[s["token"], s["start"], s["end"]] for s in stamps[0]]}


def scripted():
    """Sequences the random model won't say: characters split over byte
    tokens, punctuation first and after a lone word start, specials."""
    t = TOKENS.index
    split = [t(x) for x in TOKENS if x.startswith("<0x")]
    cases = [
        [t("▁the"), t("▁")] + split[:2] + [t("s"), BLANK, t("."), t("▁")] + split[2:]
        + [t("?")],
        [t("."), t("▁a"), PAD, t("'"), t("s"), t("▁"), t("-"), t("▁¿"), t("!"), t("<unk>"),
         t("▁so"), t(","), t("▁"), t("▁"), t("é"), t("。")],
        [t("▁"), t("▁word"), t("ing"), t(".")],
    ]
    out_ = []
    for ids in cases:
        ids = [BLANK] + ids
        durations = [0] + [(3 * i + 1) % 5 for i in range(len(ids) - 1)]
        out_.append(dict(reference_decode(ids, durations), ids=ids, durations=durations))
    return out_


out.mkdir(parents=True, exist_ok=True)
save(model, out)
with tempfile.TemporaryDirectory() as tmp:
    processor.save_pretrained(tmp)
    for name in ("tokenizer.json", "processor_config.json"):
        shutil.copy(Path(tmp) / name, out / name)

decoded = reference_decode(seen["sequences"].tolist(), seen["durations"].tolist())
decoded["scripted"] = scripted()
(out / "decoded.json").write_text(json.dumps(decoded, ensure_ascii=False, separators=(",", ":")))
tensors = {k: v.contiguous() for k, v in seen.items()}
tensors["features"] = inputs["input_features"][0].contiguous()
tensors["features64"] = exact_features()
save_file(tensors, out / "model.goldens.safetensors")
print(repr(decoded["text"]))
for case in decoded["scripted"]:
    print(repr(case["text"]), [x[0] for x in case["timestamps"]])

biased = build(1, True, 1.0)
save(biased, out / "biased")
shutil.copy(out / "tokenizer.json", out / "biased" / "tokenizer.json")
with torch.no_grad():
    enc = biased.get_audio_features(**inputs)
save_file({"projected": enc.pooler_output[0].contiguous()},
          out / "biased" / "model.goldens.safetensors")
for f in out.rglob("*"):
    f.chmod(0o755 if f.is_dir() else 0o644)
