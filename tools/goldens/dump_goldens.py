#!/usr/bin/env python3
"""Run a tiny checkpoint through Hugging Face transformers and save goldens.

    python dump_goldens.py {qwen3|qwen4|muse-glimmer} <hf-dir> <out.safetensors>

A prefill of N_PREFILL tokens, then N_DECODE single-token steps on the
model's own cache, all float32 on CPU, eager attention. Per-layer
intermediates are captured with forward hooks. Every tensor drops the batch
dimension. Names are listed in README.md. Prefill tensors are named
`prefill.<name>`, decode tensors `decode.<step>.<name>`, with `<name>` as
below; the first dimension is the token axis (1 for a decode step).
"""
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

import transformers

N_PREFILL = 44
N_DECODE = 4
# 4242 (the previous seed) makes the cached and uncached runs disagree once the
# vision ids are excluded (an indexer near-tie); 1 has a top-k gap of 6.4e-2.
IDS_SEED = 1


def special_ids(config) -> set[int]:
    """Every id that is not an ordinary text token: the leading specials of
    the toy tokenizer (0..2) and any vision id the config carries."""
    out = set(range(3))
    for key in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        v = getattr(config, key, None)
        if v is not None:
            out.add(int(v))
    return out


def token_ids(vocab: int, eos: int, excluded: set[int]) -> torch.Tensor:
    """The fixed test sequence: random ordinary text ids (never a special or
    vision id), with an end-of-text id in the middle of the prefill so the
    n-gram hash has a boundary to reset on."""
    allowed = torch.tensor([i for i in range(vocab) if i not in excluded and i != eos])
    gen = torch.Generator().manual_seed(IDS_SEED)
    pick = torch.randint(0, len(allowed), (N_PREFILL + N_DECODE,), generator=gen)
    ids = allowed[pick]
    ids[20] = eos
    return ids


class Recorder:
    """Collects hook outputs under the current prefix."""

    def __init__(self):
        self.prefix = ""
        self.enabled = False
        self.out: dict[str, torch.Tensor] = {}

    def put(self, name: str, t: torch.Tensor, batched: bool = True) -> None:
        if not self.enabled:
            return
        t = t.detach()
        if t.is_floating_point():
            t = t.float()
        elif t.dtype != torch.int64:
            t = t.to(torch.int64)
        # drop the batch dimension (always 1); the MoE internals have none
        if batched and t.dim() >= 2 and t.shape[0] == 1:
            t = t[0]
        self.out[self.prefix + name] = t.contiguous().clone()

    def hook(self, name: str, pick=lambda o: o, batched: bool = True):
        def fn(_module, _args, output):
            self.put(name, pick(output), batched)

        return fn


def first(o):
    return o[0] if isinstance(o, tuple) else o


def hook_qwen3(model, rec: Recorder):
    text = model.model
    text.embed_tokens.register_forward_hook(rec.hook("embed.out"))
    for i, layer in enumerate(text.layers):
        layer.register_forward_pre_hook(
            lambda m, a, kw, i=i: rec.put(f"layer.{i}.in", kw["hidden_states"] if "hidden_states" in kw else a[0]),
            with_kwargs=True,
        )
        layer.register_forward_hook(rec.hook(f"layer.{i}.out", first))
        layer.self_attn.register_forward_hook(rec.hook(f"layer.{i}.mixer.out", first))
        layer.mlp.register_forward_hook(rec.hook(f"layer.{i}.mlp.out"))
    text.norm.register_forward_hook(rec.hook("final.norm"))
    return text


def hook_qwen4(model, rec: Recorder):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    text = next(x for x in model.modules() if isinstance(x, m.Qwen4MoeTextModel))
    text.embed_tokens.register_forward_hook(rec.hook("embed.out"))
    for i, layer in enumerate(text.layers):
        layer.register_forward_pre_hook(
            lambda mod, a, kw, i=i: rec.put(f"layer.{i}.in", kw["hidden_states"] if "hidden_states" in kw else a[0]),
            with_kwargs=True,
        )
        layer.register_forward_hook(rec.hook(f"layer.{i}.out", first))
        for tag, hc in (("attn_hc", layer.attn_hyper_connection), ("mlp_hc", layer.mlp_hyper_connection)):
            # forward returns (mixed input, residual streams, injection weights)
            hc.register_forward_hook(rec.hook(f"layer.{i}.{tag}.pre", lambda o: o[0]))
            hc.register_forward_hook(rec.hook(f"layer.{i}.{tag}.in", lambda o: o[1]))
            hc.register_forward_hook(rec.hook(f"layer.{i}.{tag}.inject_w", lambda o: o[2]))
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        mixer.register_forward_hook(rec.hook(f"layer.{i}.mixer.out", first))
        if layer.layer_type != "linear_attention":
            layer.self_attn.indexer.register_forward_hook(rec.hook(f"layer.{i}.indexer.topk"))
        moe = layer.mlp
        moe.register_forward_hook(rec.hook(f"layer.{i}.moe.out"))
        moe.gate.register_forward_hook(rec.hook(f"layer.{i}.moe.router_logits", lambda o: o[0], batched=False))
        moe.gate.register_forward_hook(rec.hook(f"layer.{i}.moe.topk_weights", lambda o: o[1], batched=False))
        moe.gate.register_forward_hook(rec.hook(f"layer.{i}.moe.topk_idx", lambda o: o[2], batched=False))
        moe.experts.register_forward_hook(rec.hook(f"layer.{i}.moe.experts.out", batched=False))
        moe.shared_expert.register_forward_hook(rec.hook(f"layer.{i}.moe.shared.raw", batched=False))
        moe.shared_expert_gate.register_forward_hook(rec.hook(f"layer.{i}.moe.shared.gate_logit", batched=False))
        if layer.ple is not None:
            layer.ple.register_forward_hook(rec.hook(f"layer.{i}.ple.out"))
            layer.ple.ple_embedding.register_forward_hook(rec.hook(f"layer.{i}.ple.ngram_emb"))
    text.hyper_connection_mixer.register_forward_hook(rec.hook("final.mix"))
    return text


def hook_muse_glimmer(model, rec: Recorder):
    text = model.model.language_model
    # the weightless norm is part of the embedding module's output
    text.embed_tokens.register_forward_hook(rec.hook("embed.out"))
    for i, layer in enumerate(text.layers):
        layer.register_forward_pre_hook(
            lambda m, a, kw, i=i: rec.put(f"layer.{i}.in", kw["hidden_states"] if "hidden_states" in kw else a[0]),
            with_kwargs=True,
        )
        layer.register_forward_hook(rec.hook(f"layer.{i}.out", first))
        layer.self_attn.register_forward_hook(rec.hook(f"layer.{i}.mixer.out", first))
        layer.mlp.register_forward_hook(rec.hook(f"layer.{i}.mlp.out"))
    text.norm.register_forward_hook(rec.hook("final.norm"))
    return text


def config_tensors(kind: str, model) -> dict[str, torch.Tensor]:
    """The Hugging Face config facts the GGUF has to agree with, as int64
    tensors named `config.*` (layer indices 0-based, as in the GGUF)."""
    def i(*v):
        return torch.tensor(list(v), dtype=torch.int64)

    if kind == "qwen3":
        c = model.config
        return {
            "config.n_layer": i(c.num_hidden_layers),
            "config.hidden": i(c.hidden_size),
            "config.n_head": i(c.num_attention_heads),
            "config.n_head_kv": i(c.num_key_value_heads),
            "config.head_dim": i(c.head_dim),
            "config.ffn": i(c.intermediate_size),
            "config.vocab": i(c.vocab_size),
        }
    if kind == "muse-glimmer":
        c = model.config.text_config
        return {
            "config.n_layer": i(c.num_hidden_layers),
            "config.hidden": i(c.hidden_size),
            "config.n_head": i(c.num_attention_heads),
            "config.n_head_kv": i(c.num_key_value_heads),
            "config.head_dim": i(c.head_dim),
            "config.ffn": i(c.intermediate_size),
            "config.vocab": i(c.vocab_size),
            "config.sliding_window": i(c.sliding_window),
            "config.sliding_layers": i(*[int(t == "sliding_attention") for t in c.layer_types]),
            "config.rope_layers": i(*[int(bool(t)) for t in c.layer_rope_theta]),
        }
    c = model.config.text_config
    return {
        "config.n_layer": i(c.num_hidden_layers),
        "config.hidden": i(c.hidden_size),
        "config.n_head": i(c.num_attention_heads),
        "config.n_head_kv": i(c.num_key_value_heads),
        "config.head_dim": i(c.head_dim),
        "config.vocab": i(c.vocab_size),
        "config.recurrent_layers": i(*[int(t == "linear_attention") for t in c.layer_types]),
        "config.hc_count": i(c.hc_count),
        "config.hc_lowrank": i(c.hc_lowrank),
        "config.ple_layers": i(*[x - 1 for x in c.ple_layer_ids]),
        "config.ple_ngram_size": i(c.ngram_size),
        "config.ple_heads_per_ngram": i(c.heads_per_ngram),
        "config.n_expert": i(c.num_experts),
        "config.n_expert_used": i(c.num_experts_per_tok),
        "config.expert_ffn": i(c.moe_intermediate_size),
        "config.shared_ffn": i(c.shared_expert_intermediate_size),
        "config.ssm_conv_kernel": i(c.linear_conv_kernel_dim),
        "config.ssm_state": i(c.linear_key_head_dim),
        "config.ssm_groups": i(c.linear_num_key_heads),
        "config.ssm_heads": i(c.linear_num_value_heads),
        "config.indexer_heads": i(c.indexer_n_heads),
        "config.indexer_dim": i(c.indexer_head_dim),
        "config.indexer_top_k": i(c.indexer_budget),
        "config.compress_ratio": i(c.indexer_compress_ratio),
        "config.eos_token_id": i(eos_id(c)),
        # llama.cpp's graph always gates the DeltaNet norm with a sigmoid
        "config.output_gate_sigmoid": i(int((c.output_gate_type or c.hidden_act) == "sigmoid")),
    }


def eos_id(c) -> int:
    e = c.eos_token_id
    return e[0] if isinstance(e, list) else e


def guard_indexer_ties(m):
    """Record every group-score row the QSA indexer ranks, so main() can check
    the selection is unambiguous. The scores are sums of ReLUs, so a row can
    hold several exact zeros; if the cut-off falls inside them, which of the
    tied groups is kept is a coin toss (torch and ggml break ties differently)
    and the fixture would test the tie-break rather than the model."""
    seen = []
    orig = m.select_topk_indices

    def patched(scores, budget, deterministic=False):
        seen.append((scores.detach().clone(), budget))
        return orig(scores, budget, deterministic)

    m.select_topk_indices = patched
    return seen


def min_cutoff_gap(seen) -> float:
    gap = float("inf")
    for scores, budget in seen:
        for row in scores.reshape(-1, scores.shape[-1]):
            vals = row[torch.isfinite(row)].sort(descending=True).values
            if vals.numel() > budget:
                gap = min(gap, (vals[budget - 1] - vals[budget]).item())
    return gap


def cache_states(model_text, cache, rec: Recorder, kind: str):
    """Recurrent and convolution state of the DeltaNet layers after a step."""
    if kind != "qwen4":
        return
    for i, layer in enumerate(model_text.layers):
        if layer.layer_type != "linear_attention":
            continue
        cl = cache.layers[i]
        # state 0 is the DeltaNet's; the PLE layer keeps its own convolution
        # and n-gram context in states 1 and 2 (not recorded)
        rec.put(f"layer.{i}.state.recurrent", cl.recurrent_states[0])
        rec.put(f"layer.{i}.state.conv", cl.conv_states[0])


def main() -> None:
    kind, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    torch.manual_seed(0)
    torch.set_num_threads(1)
    if kind == "qwen3":
        model = transformers.Qwen3ForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation="eager")
        eos = model.config.eos_token_id
        vocab = model.config.vocab_size
        excluded = special_ids(model.config)
    elif kind == "muse-glimmer":
        model = transformers.MuseGlimmerForConditionalGeneration.from_pretrained(
            src, dtype=torch.float32, attn_implementation="eager"
        )
        eos = model.config.text_config.eos_token_id
        vocab = model.config.text_config.vocab_size
        excluded = special_ids(model.config)
    elif kind == "qwen4":
        model = transformers.Qwen4MoeForConditionalGeneration.from_pretrained(
            src, dtype=torch.float32, attn_implementation="eager"
        )
        eos = model.config.text_config.eos_token_id
        vocab = model.config.text_config.vocab_size
        excluded = special_ids(model.config)
    else:
        sys.exit(f"unknown model kind {kind!r}")
    model.eval()

    rec = Recorder()
    seen = None
    if kind == "qwen4":
        from transformers.models.qwen4_moe import modeling_qwen4_moe as m4

        seen = guard_indexer_ties(m4)
    hooks = {"qwen3": hook_qwen3, "qwen4": hook_qwen4, "muse-glimmer": hook_muse_glimmer}
    text = hooks[kind](model, rec)
    ids = token_ids(vocab, eos, excluded)
    bad = sorted(set(ids.tolist()) & (excluded - {eos}))
    assert not bad, f"special/vision ids in the input ids: {bad}"
    assert (ids == eos).nonzero().flatten().tolist() == [20], "eos must appear only at position 20"

    with torch.no_grad():
        # reference without a cache: the cached runs must agree with it
        full = model(input_ids=ids[None], use_cache=False).logits[0]

        rec.enabled = True
        rec.prefix = "prefill."
        out = model(input_ids=ids[None, :N_PREFILL], use_cache=True)
        cache = out.cache
        rec.put("logits", out.logits)
        cache_states(text, cache, rec, kind)
        worst = (out.logits[0] - full[:N_PREFILL]).abs().max().item()
        for step in range(N_DECODE):
            pos = N_PREFILL + step
            rec.prefix = f"decode.{step}."
            out = model(input_ids=ids[None, pos : pos + 1], cache=cache, use_cache=True)
            rec.put("logits", out.logits)
            cache_states(text, cache, rec, kind)
            worst = max(worst, (out.logits[0, 0] - full[pos]).abs().max().item())
    print(f"cached vs uncached logits, worst abs diff: {worst:.2e}")
    assert worst < 1e-3, "transformers disagrees with itself between cached and uncached runs"
    if seen is not None:
        gap = min_cutoff_gap(seen)
        print(f"indexer: smallest gap at the selection cut-off: {gap:.3e}")
        assert gap > 1e-3, "tied indexer scores at the cut-off: change the seed in make_tiny.py"

    tensors = dict(sorted(rec.out.items()))
    tensors.update(config_tensors(kind, model))
    tensors["input_ids.prefill"] = ids[:N_PREFILL].clone()
    tensors["input_ids.decode"] = ids[N_PREFILL:].clone()
    tensors = dict(sorted(tensors.items()))
    meta = {
        "model": f"tiny-{kind}",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "n_prefill": str(N_PREFILL),
        "n_decode": str(N_DECODE),
        "eos_token_id": str(eos),
        "dtype": "float32",
    }
    save_file(tensors, str(dst), metadata=dict(sorted(meta.items())))
    size = dst.stat().st_size
    print(f"{dst}: {len(tensors)} tensors, {size} bytes")


if __name__ == "__main__":
    main()
