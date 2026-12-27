#!/usr/bin/env python3
"""Goldens for crates/speech/src/phonon (see regenerate_phonon.sh).

Builds a tiny random Phonon checkpoint in the publisher's layout and runs it
through reference implementations in PyTorch:

* the flow LM and flow head: transformers'
  GradiumPhononTTSForConditionalGeneration, loaded from that checkpoint with
  transformers' own key conversion;
* the Mimi decoder: pocket-tts 4.0.1's modules (same tensor names), with its
  GELU set to erf as Phonon's config says;
* the tokenizer: the `tokenizers` library.

The frame loop of `end_to_end` is a transcription of Ollama's `DecodeSpeech`
(mlxrunner/model/phonon/model.go) with ptts' 20 ms fade-in.

Usage: phonon_goldens.py OUT_DIR POCKET_TTS_WHEEL_UNPACKED
"""

import json
import math
import sys
import tempfile
import types
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

out = Path(sys.argv[1])
pocket = Path(sys.argv[2]) / "pocket_tts"
# the modules alone: the package's __init__ imports the whole runtime
for name, path in [("pocket_tts", pocket), ("pocket_tts.modules", pocket / "modules"),
                   ("pocket_tts.models", pocket / "models"), ("pocket_tts.utils", pocket / "utils")]:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module

import pocket_tts.modules.transformer as pocket_transformer  # noqa: E402
from pocket_tts.models.mimi import MimiModel  # noqa: E402
from pocket_tts.modules.dummy_quantizer import DummyQuantizer  # noqa: E402
from pocket_tts.modules.seanet import SEANetDecoder, SEANetEncoder  # noqa: E402
from pocket_tts.modules.stateful_module import increment_steps, init_states  # noqa: E402
import transformers  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(1)

D, HEADS, LAYERS, FFN = 16, 2, 2, 32
FLOW_DIM, FLOW_DEPTH, LATENT = 16, 2, 4
MIMI_DIM, FILTERS, RATIOS, CONTEXT, UPSAMPLE = 16, 2, [6, 5, 4], 20, 16
SPEAKERS_DIM, DURATION_DIM, FREQS = 4, 8, 4

# --- tokenizer -------------------------------------------------------------
pieces = [["<unk>", 0.0]] + [[f"<0x{i:02X}>", -9.0] for i in range(256)] + [["▁", -3.0]]
for i, p in enumerate("▁hello ▁there ▁this ▁is ▁a ▁test ▁one ▁two ▁the ▁and ing er lo he . , ! ?".split()):
    pieces.append([p, -2.0 - i * 0.05])
for i, c in enumerate("abcdefghijklmnopqrstuvwxyzHTIO0123456789é'"):
    pieces.append([c, -5.0 - i * 0.01])
tokenizer_json = {
    "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
    "normalizer": {"type": "Prepend", "prepend": "▁"},
    "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "never", "split": True},
    "post_processor": None, "decoder": None,
    "model": {"type": "Unigram", "unk_id": 0, "vocab": pieces, "byte_fallback": True},
}
TEXT_ROWS = len(pieces) + 1


def randn(*shape, std=None):
    std = std if std is not None else 1.0 / math.sqrt(shape[-1])
    return torch.randn(*shape) * std


# --- checkpoint ------------------------------------------------------------
w = {}


def linear(name, out_d, in_d, bias=False):
    w[f"{name}.weight"] = randn(out_d, in_d)
    if bias:
        w[f"{name}.bias"] = randn(out_d, std=0.1)


def norm(name, d):
    w[f"{name}.weight"] = 1.0 + randn(d, std=0.2)
    w[f"{name}.bias"] = randn(d, std=0.1)


def transformer_weights(prefix, d, ffn, layers, scale):
    for i in range(layers):
        p = f"{prefix}.layers.{i}"
        norm(f"{p}.norm1", d)
        norm(f"{p}.norm2", d)
        linear(f"{p}.self_attn.in_proj", 3 * d, d)
        linear(f"{p}.self_attn.out_proj", d, d)
        linear(f"{p}.linear1", ffn, d)
        linear(f"{p}.linear2", d, ffn)
        if scale:
            w[f"{p}.layer_scale_1.scale"] = 0.5 + randn(d, std=0.1)
            w[f"{p}.layer_scale_2.scale"] = 0.5 + randn(d, std=0.1)


c = "flow_lm.condition_provider.conditioners"
w[f"{c}.transcript_in_segment.embed.weight"] = randn(TEXT_ROWS, D, std=0.5)
linear(f"{c}.speaker_wavs.output_proj", D, MIMI_DIM)
w[f"{c}.num_speakers.embed.weight"] = randn(32, SPEAKERS_DIM, std=1.0)
linear(f"{c}.num_speakers.output_proj", D, SPEAKERS_DIM)
linear(f"{c}.duration_delta.output_proj", D, DURATION_DIM)
linear("flow_lm.input_linear", D, LATENT)
w["flow_lm.bos_emb"] = randn(LATENT, std=1.0)
w["flow_lm.emb_mean"] = randn(LATENT, std=0.3)
w["flow_lm.emb_std"] = 0.5 + torch.rand(LATENT)
norm("flow_lm.out_norm", D)
linear("flow_lm.out_eos", 1, D, bias=True)
transformer_weights("flow_lm.transformer", D, FFN, LAYERS, False)
f = "flow_lm.flow_net"
linear(f"{f}.cond_embed", FLOW_DIM, D, bias=True)
linear(f"{f}.input_proj", FLOW_DIM, LATENT, bias=True)
for i in range(2):
    p = f"{f}.time_embed.{i}"
    w[f"{p}.freqs"] = torch.exp(-math.log(10000) * torch.arange(FREQS) / FREQS)
    linear(f"{p}.mlp.0", FLOW_DIM, 2 * FREQS, bias=True)
    linear(f"{p}.mlp.2", FLOW_DIM, FLOW_DIM, bias=True)
    w[f"{p}.mlp.3.alpha"] = 1.0 + randn(FLOW_DIM, std=0.2)
for i in range(FLOW_DEPTH):
    p = f"{f}.res_blocks.{i}"
    norm(f"{p}.in_ln", FLOW_DIM)
    linear(f"{p}.mlp.0", FLOW_DIM, FLOW_DIM, bias=True)
    linear(f"{p}.mlp.2", FLOW_DIM, FLOW_DIM, bias=True)
    linear(f"{p}.adaLN_modulation.1", 3 * FLOW_DIM, FLOW_DIM, bias=True)
linear(f"{f}.final_layer.linear", LATENT, FLOW_DIM, bias=True)
linear(f"{f}.final_layer.adaLN_modulation.1", 2 * FLOW_DIM, FLOW_DIM, bias=True)


def build_mimi():
    seanet = dict(channels=1, dimension=MIMI_DIM, n_filters=FILTERS, n_residual_layers=1, ratios=RATIOS,
                  kernel_size=7, last_kernel_size=3, residual_kernel_size=3, dilation_base=2,
                  pad_mode="constant", compress=2)
    transformer = dict(input_dimension=MIMI_DIM, output_dimensions=(MIMI_DIM,), d_model=MIMI_DIM, num_heads=HEADS,
                       num_layers=2, layer_scale=0.01, context=CONTEXT, max_period=10000.0, dim_feedforward=FFN)
    return MimiModel(
        SEANetEncoder(**seanet), SEANetDecoder(**seanet), DummyQuantizer(LATENT, MIMI_DIM),
        frame_rate=12.5, encoder_frame_rate=200.0, sample_rate=24000, channels=1, inner_dim=LATENT,
        outer_dim=MIMI_DIM, encoder_transformer=pocket_transformer.ProjectedTransformer(**transformer),
        decoder_transformer=pocket_transformer.ProjectedTransformer(**transformer)).eval()


# Phonon's GELU is the exact one; pocket-tts hardcodes the tanh approximation
exact_gelu = types.SimpleNamespace(gelu=lambda x, approximate=None: torch.nn.functional.gelu(x))
pocket_transformer.F = exact_gelu

mimi = build_mimi()
# what pocket-tts' stamp_state_names does
for name, module in mimi.named_modules():
    module._module_absolute_name = name
decoder_parts = ("decoder.", "decoder_transformer.", "quantizer.", "upsample.")
for name, t in mimi.state_dict().items():
    if not name.startswith(decoder_parts):
        continue
    if name.endswith("layer_scale_1.scale") or name.endswith("layer_scale_2.scale"):
        t = 0.5 + randn(*t.shape, std=0.1)
    elif name.endswith("norm1.weight") or name.endswith("norm2.weight"):
        t = 1.0 + randn(*t.shape, std=0.2)
    elif name.endswith("bias"):
        t = randn(*t.shape, std=0.05)
    else:
        fan = t.numel() // t.shape[0] if t.dim() > 1 else t.numel()
        t = torch.randn(t.shape) / math.sqrt(fan)
        if "convtr" in name:
            t = t * 2
    w[f"mimi.{name}"] = t.contiguous()
missing, unexpected = mimi.load_state_dict(
    {k[5:]: v for k, v in w.items() if k.startswith("mimi.")}, strict=False)
assert not unexpected, unexpected
assert not [m for m in missing if m.startswith(decoder_parts)], missing

# --- transformers' flow model, from the same file --------------------------
hf_config = transformers.GradiumPhononTTSConfig(
    vocab_size=TEXT_ROWS, hidden_size=D, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
    intermediate_size=FFN, latent_dim=LATENT, audio_prompt_dim=MIMI_DIM, num_speakers_embedding_dim=SPEAKERS_DIM,
    duration_delta_embedding_dim=DURATION_DIM, pad_token_id=0,
    flow_head_config=dict(hidden_size=FLOW_DIM, num_hidden_layers=FLOW_DEPTH, latent_dim=LATENT,
                          condition_dim=D, frequency_embedding_size=2 * FREQS),
    attn_implementation="eager")
with tempfile.TemporaryDirectory() as tmp:
    hf_config.save_pretrained(tmp)
    save_file(w, f"{tmp}/model.safetensors", metadata={"format": "pt"})
    model, info = transformers.GradiumPhononTTSForConditionalGeneration.from_pretrained(
        tmp, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
model.eval()
bad = [k for k in info["missing_keys"] if "loss_weighting" not in k and "latent_stats" not in k]
assert not bad, bad

PROMPT, BOS, LATENT_ID = 5, 4, 6
voices = {"default": randn(1, MIMI_DIM, 7, std=0.5), "Zoë": randn(1, MIMI_DIM, 11, std=0.5)}
tokenizer = Tokenizer.from_str(json.dumps(tokenizer_json))
g = {}


def denormalize(latents):
    return latents * w["flow_lm.emb_std"] + w["flow_lm.emb_mean"]


def prompt_forward(voice, ids):
    """Voice, text and the BOS position; hidden states after the final norm."""
    wavs = voices[voice].transpose(1, 2)
    input_ids = torch.tensor([[PROMPT] * wavs.shape[1] + ids + [BOS]])
    # the voice and text ids must not be taken for the placeholders
    assert not {PROMPT, BOS, LATENT_ID} & set(ids)
    return model(input_ids=input_ids, audio_prompt_latents=wavs, use_cache=True)


def step(latent, cache):
    return model(input_ids=torch.tensor([[LATENT_ID]]), audio_latents=latent[None], cache=cache, use_cache=True)


@torch.no_grad()
def flow_goldens():
    ids = tokenizer.encode("Hello there.").ids
    g["flow.tokens"] = torch.tensor(ids, dtype=torch.int32)
    noise = randn(6, LATENT, std=0.6)
    g["flow.noise"] = noise
    o = prompt_forward("default", ids)
    frames = voices["default"].shape[2]
    g["flow.voice_prompt"] = model.model.audio_prompt_proj(voices["default"].transpose(1, 2))[0]
    g["flow.voice_states"] = o.last_hidden_state[0, :frames]
    g["flow.text_states"] = o.last_hidden_state[0, frames:-1]
    states, logits, latents = [], [], []
    cache = o.cache
    for i in range(len(noise)):
        h = o.last_hidden_state[:, -1]
        latent = model.sample_latent(h, noise[i:i + 1], 1)
        states.append(h[0])
        logits.append(model.eos_head(h)[0])
        latents.append(latent[0])
        o = step(latent, cache)
        cache = o.cache
    g["flow.states"] = torch.stack(states)
    g["flow.eos"] = torch.cat(logits)
    g["flow.latents"] = torch.stack(latents)


def decode(groups):
    """pocket-tts' streaming Mimi decoder over groups of [frames, latent]."""
    frames = sum(len(x) for x in groups)
    state = init_states(mimi, batch_size=1, sequence_length=frames * UPSAMPLE + CONTEXT)
    audio = []
    for x in groups:
        audio.append(mimi.decode_from_latent(x[None], state)[0, 0])
        increment_steps(mimi, state, len(x) * UPSAMPLE)
    return audio


@torch.no_grad()
def mimi_goldens():
    latents = randn(11, LATENT, std=1.0)
    g["mimi.latents"] = latents
    streamed = torch.cat(decode([latents[:1], latents[1:9], latents[9:]]))
    whole = torch.cat(decode([latents]))
    assert (streamed - whole).abs().max() < 1e-5
    g["mimi.streamed"] = streamed
    g["mimi.whole"] = whole


@torch.no_grad()
def greedy_logits(voice, ids, n):
    o = prompt_forward(voice, ids)
    cache = o.cache
    logits, latents = [], []
    for _ in range(n):
        h = o.last_hidden_state[:, -1]
        latent = model.sample_latent(h, torch.zeros(1, LATENT), 1)
        logits.append(model.eos_head(h).item())
        latents.append(latent[0])
        o = step(latent, cache)
        cache = o.cache
    return logits, latents


@torch.no_grad()
def end_to_end():
    """Temperature 0, one group of sentences: what `speak` must produce."""
    text = "Hello there, this is a test."
    words = len(text.split())
    tail = 3 if words <= 4 else 1
    ids = tokenizer.encode(text).ids
    budget = math.ceil((len(ids) / 3 + 2) * 12.5)
    # a random model rarely raises its logit late, so try end-of-speech layers
    # until one signals clearly in the third group of audio or later
    for attempt in range(200):
        _, latents = greedy_logits("Zoë", ids, budget) if attempt == 0 else (None, latents)
        if attempt:
            w["flow_lm.out_eos.weight"] = randn(1, D, std=1.0)
            model.eos_head.weight.copy_(w["flow_lm.out_eos.weight"])
        logits, latents = greedy_logits("Zoë", ids, budget)
        clear = [i for i in range(10, budget - 4) if logits[i] - max(logits[:i]) > 1e-2]
        if clear:
            first = clear[0]
            # midway between the signalling frame's logit and every one before it
            threshold = (logits[first] + max(logits[:first])) / 2
            break
    else:
        raise SystemExit("no clear end-of-speech frame; change the seed")
    stop = min(budget, first + 1 + tail)
    groups, at = [], 0
    while at < stop:
        n = 1 if at == 0 else 8
        groups.append(denormalize(torch.stack(latents[at:min(at + n, stop)])))
        at += n
    audio = torch.cat(decode(groups))
    fade = 480
    ramp = 0.5 - 0.5 * torch.cos(math.pi * torch.arange(fade) / fade)
    audio[:fade] *= ramp
    g["e2e.tokens"] = torch.tensor(ids, dtype=torch.int32)
    g["e2e.frames"] = torch.tensor([stop], dtype=torch.int32)
    g["e2e.audio"] = audio
    return threshold, text


mimi_goldens()
threshold, e2e_text = end_to_end()
flow_goldens()

# --- the Unigram tokenizer against the `tokenizers` library -----------------
texts = ["Hello there.", " hello  there", "This is a test, the one and two!", "helloing theer?",
         "café 👋 naïve", "日本", "a", "123.456", "Zyx Qq"]
cases = [{"text": t, "ids": tokenizer.encode(t).ids} for t in texts]

# --- the files -------------------------------------------------------------
config = {
    "model_type": "gradium_phonon_tts",
    "architectures": ["GradiumPhononTTSForConditionalGeneration"],
    "flow_lm": {"d_model": D, "num_heads": HEADS, "num_layers": LAYERS, "dim_feedforward": FFN,
                "max_period": 10000.0, "n_bins": TEXT_ROWS - 1, "lut_dim": D, "flow_dim": FLOW_DIM,
                "flow_depth": FLOW_DEPTH, "ldim": LATENT, "gelu": "erf", "time_rms_norm": "rms"},
    "mimi": {"channels": 1, "sample_rate": 24000, "frame_rate": 12.5, "dimension": MIMI_DIM,
             "quantizer_dimension": LATENT, "quantizer_output_dimension": MIMI_DIM, "n_filters": FILTERS,
             "n_residual_layers": 1, "ratios": RATIOS, "kernel_size": 7, "last_kernel_size": 3,
             "residual_kernel_size": 3, "dilation_base": 2, "compress": 2, "transformer_d_model": MIMI_DIM,
             "transformer_num_heads": HEADS, "transformer_num_layers": 2, "transformer_layer_scale": 0.01,
             "transformer_context": CONTEXT, "transformer_max_period": 10000.0,
             "transformer_dim_feedforward": FFN, "gelu": "erf"},
    "lsd_decode_steps": 1,
    "eos_threshold": threshold,
    "temp": 0.7,
    "conditioners": [
        {"type": "lut", "name": "num_speakers",
         "lut": {"n_bins": 31, "dim": SPEAKERS_DIM, "tokenizer": "noop", "possible_values": ["0", "1", "2"]}},
        {"type": "continuous", "name": "duration_delta",
         "continuous": {"dim": DURATION_DIM, "scale_factor": 1000.0, "max_period": 10000.0}},
    ],
    "fuser": {"sum": ["num_speakers", "duration_delta"], "prepend": ["transcript_in_segment", "speaker_wavs"]},
}
(out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
(out / "generation_config.json").write_text(json.dumps({"temperature": 0.7}) + "\n")
(out / "tokenizer.json").write_text(json.dumps(tokenizer_json, ensure_ascii=False) + "\n")
(out / "e2e.json").write_text(json.dumps({"text": e2e_text, "voice": "zoe"}) + "\n")
(out / "tokenizer_cases.json").write_text(json.dumps(cases, ensure_ascii=False) + "\n")
# BF16 as published; the flow weights above are what transformers read, so
# keep F32 to compare like with like
save_file(w, str(out / "model.safetensors"))
(out / "voices").mkdir(exist_ok=True)
save_file({"speaker_wavs": voices["default"].contiguous()}, str(out / "default-voice.safetensors"))
save_file({"speaker_wavs": voices["Zoë"].contiguous()}, str(out / "voices" / "Zoë.safetensors"))
save_file({k: v.contiguous() for k, v in g.items()}, str(out / "goldens.safetensors"))
