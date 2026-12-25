#!/usr/bin/env python3
"""Goldens for crates/image: what transformers' Qwen-VL image processor does.

    python dump_vision_goldens.py <out-dir>

Writes smart_resize.txt (lines of: height width factor min max new_h new_w),
and pictures: `source-*.png` and, for each, `resized-*.png` as the processor
resizes them (torchvision antialiased bicubic on bytes).
"""
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.v2 import functional as tvF
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

lines = []
sizes = [1, 5, 16, 31, 32, 33, 48, 80, 100, 112, 500, 640, 1023, 1024, 1080, 1920, 4000, 9999]
for h in sizes:
    for w in sizes:
        for factor, lo, hi in [(32, 8 * 1024, 4096 * 1024), (8, 512, 4096 * 64), (32, 65536, 16777216), (32, 8 * 1024, 64 * 1024)]:
            if max(h, w) / min(h, w) > 200:
                continue
            nh, nw = smart_resize(h, w, factor, lo, hi)
            lines.append(f"{h} {w} {factor} {lo} {hi} {nh} {nw}")
(out / "smart_resize.txt").write_text("\n".join(lines) + "\n")


def picture(width, height, kind):
    gen = torch.Generator().manual_seed(width * 1000 + height)
    if kind == "noise":
        t = torch.randint(0, 256, (3, height, width), generator=gen)
    else:  # hard black and white edges over a gradient: the worst case for a bicubic filter
        y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        t = torch.stack([(x * 255) // width, (y * 255) // height, (((x // 5) + (y // 7)) % 2) * 255])
    return t.to(torch.uint8)


def save(t, path):
    Image.fromarray(t.permute(1, 2, 0).numpy(), "RGB").save(path, optimize=True)


# the pixel limits of each case are repeated in tests/transformers.rs
for name, (w, h), (lo, hi), kind in [
    ("down", (97, 61), (512, 1024), "edges"),
    ("up", (23, 37), (4096, 8192), "edges"),
    ("noise", (75, 50), (512, 3072), "noise"),
]:
    src = picture(w, h, kind)
    nh, nw = smart_resize(h, w, 8, lo, hi)
    print(name, f"{w}x{h} -> {nw}x{nh}")
    save(src, out / f"source-{name}.png")
    save(tvF.resize(src, [nh, nw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True), out / f"resized-{name}.png")
