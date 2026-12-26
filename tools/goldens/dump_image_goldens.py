#!/usr/bin/env python3
"""Goldens for the tiny Qwen4 text model with two pictures in the prompt.

    python dump_image_goldens.py <tiny-qwen4 hf-dir> <out.safetensors>

The vision tower is not run: a picture's embeddings are seeded noise, put
where the `<|image_pad|>` tokens are (`inputs_embeds`), with the placeholder
ids left for PLE (`ple_input_ids`) and the M-RoPE position ids of the model's
own `get_rope_index`. A prefill, then N_DECODE forced single-token steps on
the model's cache. Names are listed in README.md.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

import transformers
from transformers import DynamicCache

import dump_goldens as base

N_DECODE = 6
IDS_SEED = 1
EMBED_SEED = 2
# (rows, cols) after merging: not square, one wider and one taller
GRIDS = [(3, 5), (4, 2)]
# text before the first picture, between them, and after the second
TEXT = [14, 5, 6]
EOS_AT = 5
# the per-layer tensors the Rust block tests compare
LAYER_TENSORS = ("in", "attn_hc.pre", "mlp_hc.pre", "mixer.out", "moe.out", "ple.out", "indexer.topk")


def prompt(cfg, eos: int):
    """The token ids, and each picture's first index."""
    text_cfg = cfg.text_config
    excluded = base.special_ids(cfg)
    allowed = torch.tensor([i for i in range(text_cfg.vocab_size) if i not in excluded and i != eos])
    gen = torch.Generator().manual_seed(IDS_SEED)

    def text(n):
        return allowed[torch.randint(0, len(allowed), (n,), generator=gen)].tolist()

    ids, starts = [], []
    for n, (rows, cols) in zip(TEXT, GRIDS):
        ids += text(n)
        ids.append(cfg.vision_start_token_id)
        starts.append(len(ids))
        ids += [cfg.image_token_id] * (rows * cols)
        ids.append(cfg.vision_end_token_id)
    ids += text(TEXT[-1])
    ids[EOS_AT] = eos
    return ids, starts, text(N_DECODE)


def rope_tables() -> dict[str, torch.Tensor]:
    """The production model's rotation sizes, which the tiny one is too small
    for (its two rotated pairs never use the width): cosines and sines of a
    few [t, h, w] positions."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    cfg = Qwen4MoeTextConfig(
        head_dim=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    positions = torch.tensor([[7, 7, 7], [7, 9, 40], [100, 163, 101], [2000, 2001, 2063]])
    cos, sin = m.Qwen4MoeTextRotaryEmbedding(cfg)(torch.zeros(1), positions.T[:, None])
    # (the two halves of each row are the same)
    half = cos.shape[-1] // 2
    return {
        "rope.positions": positions,
        "rope.cos": cos[0, :, :half].float().contiguous(),
        "rope.sin": sin[0, :, :half].float().contiguous(),
    }


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
        src, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    cfg = model.config
    eos = base.eos_id(cfg.text_config)

    from transformers.models.qwen4_moe import modeling_qwen4_moe as m4

    seen = base.guard_indexer_ties(m4)
    rec = base.Recorder()
    text = base.hook_qwen4(model, rec)

    prompt_ids, starts, decode_ids = prompt(cfg, eos)
    n_prompt = len(prompt_ids)
    ids = torch.tensor(prompt_ids + decode_ids)[None]
    merge = cfg.vision_config.spatial_merge_size
    grids = torch.tensor([[1, r * merge, c * merge] for r, c in GRIDS])
    gen = torch.Generator().manual_seed(EMBED_SEED)
    pictures = [torch.randn(r * c, cfg.text_config.hidden_size, generator=gen) * 0.5 for r, c in GRIDS]

    kinds = (ids == cfg.image_token_id).long()
    positions, delta = model.model.get_rope_index(ids[:, :n_prompt], kinds[:, :n_prompt], image_grid_thw=grids)
    # as compute_3d_position_ids does for the tokens after the prompt
    later = torch.arange(n_prompt, ids.shape[1]) + delta.item()
    positions = torch.cat([positions, later.view(1, 1, -1).expand(3, 1, -1)], dim=2)

    with torch.no_grad():
        embeds = text.embed_tokens(ids).clone()
        for start, picture in zip(starts, pictures):
            embeds[0, start : start + len(picture)] = picture

        def run(from_, to, cache, at=positions):
            out = text(
                inputs_embeds=embeds[:, from_:to],
                position_ids=at[:, :, from_:to],
                ple_input_ids=ids[:, from_:to],
                cache=cache,
                use_cache=cache is not None,
            )
            return model.lm_head(out.last_hidden_state)

        # reference without a cache, through the model's own image path: it
        # must agree with the runs below, built by hand
        full = model.model(
            input_ids=ids,
            mm_encoder_outputs={"image": SimpleNamespace(pooler_output=pictures)},
            image_grid_thw=grids,
            mm_token_type_ids=kinds,
            use_cache=False,
        )
        full = model.lm_head(full.last_hidden_state)[0]

        # without M-RoPE the pictures give other logits: the positions matter
        plain = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)
        flat = run(0, ids.shape[1], None, plain)[0]
        print(f"plain positions instead of M-RoPE: logits differ by up to {(flat - full).abs().max():.3f}")
        seen.clear()

        rec.enabled = True
        rec.prefix = "prefill."
        cache = DynamicCache(config=cfg.text_config)
        logits = run(0, n_prompt, cache)
        rec.put("logits", logits)
        worst = (logits[0] - full[:n_prompt]).abs().max().item()
        for step in range(N_DECODE):
            at = n_prompt + step
            rec.prefix = f"decode.{step}."
            logits = run(at, at + 1, cache)
            rec.put("logits", logits)
            worst = max(worst, (logits[0, 0] - full[at]).abs().max().item())

    print(f"by hand and cached vs the model's image path uncached, worst abs diff: {worst:.2e}")
    assert worst < 1e-3
    gap = base.min_cutoff_gap(seen)
    print(f"indexer: smallest gap at the selection cut-off: {gap:.3e}")
    assert gap > 1e-3, "tied indexer scores at the cut-off: change IDS_SEED or EMBED_SEED"

    def wanted(name: str) -> bool:
        tail = name.split("layer.", 1)
        return name.endswith("logits") and "router" not in name or (
            len(tail) == 2 and tail[1].split(".", 1)[1] in LAYER_TENSORS
        )

    tensors = {k: v for k, v in rec.out.items() if wanted(k)}
    tensors.update(rope_tables())
    tensors["input_ids.prefill"] = ids[0, :n_prompt].clone()
    tensors["input_ids.decode"] = ids[0, n_prompt:].clone()
    tensors["position_ids"] = positions[:, 0].contiguous()
    for i, (start, (rows, cols), picture) in enumerate(zip(starts, GRIDS, pictures)):
        tensors[f"image.{i}.span"] = torch.tensor([start, rows, cols])
        tensors[f"image.{i}.embeddings"] = picture.contiguous()
    tensors["config.vocab"] = torch.tensor([cfg.text_config.vocab_size])
    meta = {
        "model": "tiny-qwen4",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": "float32",
    }
    save_file(dict(sorted(tensors.items())), str(dst), metadata=meta)
    print(f"{dst}: {len(tensors)} tensors, {dst.stat().st_size} bytes")


if __name__ == "__main__":
    main()
