#!/usr/bin/env python3
"""Build the tiny vision tower and record what transformers computes with it.

    python make_tiny_vision.py <hf-dir> <goldens.safetensors>

Writes <hf-dir> (a checkpoint holding only the vision tensors, for
`convert_tiny.py <hf-dir> <out.gguf> --mmproj`) and the goldens: for a few
pictures, the preprocessed input, every block's output and the merged result,
all from `Qwen4MoeVisionModel` on the CPU in float32. Everything is seeded.
"""
import json
import sys
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import Qwen4MoeConfig
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

from make_tiny import SEED, randomize

# Two blocks, two heads of 16 (4 rotary frequencies), patches of 4 pixels
# merged 2x2, a 4x4 grid of position embeddings and tiny-qwen4's width out.
VISION = dict(
    depth=2,
    hidden_size=32,
    intermediate_size=48,
    num_heads=2,
    out_hidden_size=32,
    num_position_embeddings=16,
    patch_size=4,
    spatial_merge_size=2,
)
# (height, width) in pixels, multiples of 8 so nothing is resized. Against the
# 4x4 position grid: larger both ways and not square; as high, wider; flatter
# (2 patches) and much wider.
PICTURES = [(48, 32), (16, 32), (8, 72)]
MIN_PIXELS, MAX_PIXELS = 8 * 64, 4096 * 64


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    cfg = Qwen4MoeConfig(text_config=dict(hidden_size=32, rms_norm_eps=1e-6), vision_config=VISION)
    cfg.vision_config._attn_implementation = "eager"
    model = Qwen4MoeVisionModel(cfg.vision_config)
    randomize(model, SEED)
    model.eval()

    src.mkdir(parents=True, exist_ok=True)
    cfg.architectures = ["Qwen4MoeForConditionalGeneration"]
    (src / "config.json").write_text(cfg.to_json_string(use_diff=False))
    (src / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
    state = {f"model.visual.{k}": v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(src / "model.safetensors"), metadata={"format": "pt"})

    processor = Qwen2VLImageProcessor(
        patch_size=VISION["patch_size"],
        merge_size=VISION["spatial_merge_size"],
        temporal_patch_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS},
    )
    tensors = {}
    gen = torch.Generator().manual_seed(SEED)
    for n, (h, w) in enumerate(PICTURES):
        rgb = torch.randint(0, 256, (3, h, w), generator=gen, dtype=torch.uint8)
        inputs = processor(images=rgb, return_tensors="pt", input_data_format="channels_first")
        pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
        assert grid.tolist() == [[1, h // 4, w // 4]], grid

        blocks = []
        hooks = [b.register_forward_hook(lambda _m, _a, out: blocks.append(out)) for b in model.blocks]
        with torch.no_grad():
            out = model(pixels, grid_thw=grid).pooler_output
        for hook in hooks:
            hook.remove()

        tensors[f"{n}.rgb"] = rgb.permute(1, 2, 0).contiguous()
        tensors[f"{n}.pixel_values"] = pixels.float().contiguous()
        for i, block in enumerate(blocks):
            tensors[f"{n}.block.{i}"] = block.reshape(pixels.shape[0], -1).float().contiguous()
        tensors[f"{n}.out"] = out.float().contiguous()

    meta = {"transformers": transformers.__version__, "torch": torch.__version__, "pictures": str(len(PICTURES))}
    save_file(tensors, str(dst), metadata=meta)
    print(f"{dst}: {len(tensors)} tensors, {dst.stat().st_size} bytes")


if __name__ == "__main__":
    main()
