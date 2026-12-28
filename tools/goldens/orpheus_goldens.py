#!/usr/bin/env python3
"""Goldens for crates/speech/src/orpheus (see regenerate_orpheus.sh).

* A tiny random SNAC from the `snac` 1.2.1 package, with its noise weights
  zero so that its output is one thing, saved with the older weight norm names
  as `pytorch_model.bin` and with the newer ones as `model.safetensors`; some
  codes and the samples `SNAC.decode` makes of them.
* A token stream with the codes and frame layout that the rule of
  `orpheus_tts/decoder.py` (orpheus-speech 0.1.0, Apache-2.0) gives, written
  out here: that package is not run. The stream has no token on which
  crates/speech differs from it (code 0, and codes past 4095).

Usage: orpheus_goldens.py OUT_DIR SNAC_WHEEL_UNPACKED
"""

import json
import random
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file

out = Path(sys.argv[1])
sys.path.append(sys.argv[2])
# einops is only used to encode and by the attention this SNAC has none of
einops = types.ModuleType("einops")
einops.rearrange = einops.pack = einops.unpack = None
sys.modules.setdefault("einops", einops)

# torch 2.16 on a newer Python has no `jit.script`; it changes no result
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f: f

from snac import SNAC  # noqa: E402

torch.manual_seed(0)
torch.set_num_threads(1)
random.seed(0)

# an odd rate, so that the transposed convolution's output padding is used
config = dict(sampling_rate=24000, encoder_dim=2, encoder_rates=[2, 3], decoder_dim=8,
              decoder_rates=[3, 2], attn_window_size=None, codebook_size=4096,
              codebook_dim=2, vq_strides=[4, 2, 1], noise=True, depthwise=True)
model = SNAC(**config).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if name.startswith("encoder."):
            continue
        if name.endswith("original1") or "codebook" in name:
            p.copy_(torch.randn_like(p))
        elif name.endswith("original0"):
            p.copy_(torch.zeros_like(p) if ".linear." in name else 0.4 + 0.4 * torch.rand_like(p))
        elif name.endswith("alpha"):
            p.copy_(0.5 + torch.rand_like(p))
        else:
            p.copy_(0.1 * torch.randn_like(p))

# the decoder and what decoding reads of the quantizer
state = {k: v.clone().contiguous() for k, v in model.state_dict().items()
         if k.startswith(("decoder.", "quantizer.")) and ".in_proj." not in k}
older = {k.replace("parametrizations.weight.original0", "weight_g")
          .replace("parametrizations.weight.original1", "weight_v"): v
         for k, v in state.items()}
torch.save(older, out / "bin" / "pytorch_model.bin")
save_file(state, out / "safetensors" / "model.safetensors")
for kind in ("bin", "safetensors"):
    (out / kind / "config.json").write_text(json.dumps(config, indent=2) + "\n")

FRAMES = 40
codes = [torch.randint(0, 4096, (1, FRAMES * n)) for n in (1, 2, 4)]
with torch.inference_mode():
    samples = model.decode(codes).flatten().contiguous()
goldens = {f"codes.{i}": c.flatten().to(torch.int32).contiguous() for i, c in enumerate(codes)}
goldens["samples"] = samples

# --- the token rule ----------------------------------------------------------
stream, kept, count = [], [], 0
while len(kept) < 12 * 7 + 3:
    slot = count % 7
    draw = random.random()
    if draw < 0.08:
        token = random.randrange(0, 128000)  # text
    elif draw < 0.14:
        token = 128256 + random.randrange(0, 10)  # not audio
    elif draw < 0.20 and slot:
        token = 128256 + 10 + random.randrange(0, slot * 4096)  # an earlier slot's
    else:
        token = 128256 + 10 + slot * 4096 + random.randrange(1, 4096)
    stream.append(token)
    # turn_token_into_id and tokens_decoder
    if token >= 128256:
        code = token - 128256 - 10 - (count % 7) * 4096
        if code > 0:
            assert code < 4096
            kept.append(code)
            count += 1
# convert_to_audio's layout, over every whole frame
levels = [[], [], []]
for j in range(len(kept) // 7):
    f = kept[7 * j:7 * j + 7]
    levels[0] += [f[0]]
    levels[1] += [f[1], f[4]]
    levels[2] += [f[2], f[3], f[5], f[6]]
goldens["stream.tokens"] = torch.tensor(stream, dtype=torch.int32)
for i, level in enumerate(levels):
    goldens[f"stream.codes.{i}"] = torch.tensor(level, dtype=torch.int32)
save_file(goldens, out / "goldens.safetensors")
print(f"{len(samples)} samples, peak {samples.abs().max():.3f}, mean {samples.abs().mean():.3f}; {len(stream)} tokens")
