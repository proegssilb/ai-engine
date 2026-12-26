#!/usr/bin/env python3
"""Build the tiny random models the golden tests use, as Hugging Face checkpoints.

    python make_tiny.py [--out DIR]

Writes DIR/tiny-qwen3, DIR/tiny-qwen4 and DIR/tiny-muse-glimmer (config.json,
model.safetensors, tokenizer.json, tokenizer_config.json, generation_config.json). Everything is
seeded: the same transformers and torch give the same bytes.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

SEED = 20260101
EOS_TOKEN = "<|endoftext|>"
SPECIALS = [EOS_TOKEN, "<|im_start|>", "<|im_end|>"]
VOCAB = 512

CORPUS = """\
The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.
fn fibonacci(n: u64) -> u64 { if n < 2 { n } else { fibonacci(n - 1) + fibonacci(n - 2) } }
def add(a, b):\n    return a + b\n\nprint(add(1, 2))
The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome.
Three things to check before a long hike: water, boots, and a map of the trail.
Hello, world! How are you today? I am fine, thank you. 0123456789 3.14159 2.71828
Mixture of experts models route each token to a few experts and add a shared expert.
Linear attention keeps a fixed size state instead of a growing cache of keys and values.
Hyper connections keep several residual streams and mix them before every block.
""" * 3


def build_tokenizer(out: Path) -> int:
    """A tiny byte-level BPE with the Qwen 2 pre-tokenizer. Returns its size."""
    tok = Tokenizer(models.BPE(byte_fallback=False))
    qwen2_regex = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(qwen2_regex), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator([CORPUS], trainer)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": EOS_TOKEN,
                "pad_token": EOS_TOKEN,
                "model_max_length": 4096,
                "clean_up_tokenization_spaces": False,
                "added_tokens_decoder": {
                    str(tok.token_to_id(t)): {
                        "content": t,
                        "special": True,
                        "lstrip": False,
                        "rstrip": False,
                        "normalized": False,
                        "single_word": False,
                    }
                    for t in SPECIALS
                },
            },
            indent=2,
        )
    )
    return tok.get_vocab_size()


def randomize(model: torch.nn.Module, seed: int) -> None:
    """Replace every float parameter with seeded noise that keeps activations O(1)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log"):
                p.copy_(torch.log(torch.empty_like(p).uniform_(0.5, 8.0, generator=gen)))
            elif name.endswith("dt_bias"):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
            elif p.dim() <= 1:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.1)
            elif name.endswith("lm_head.weight"):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)  # sharper logits
            elif "embed" in name:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.5)
            else:
                fan_in = p.shape[-1]
                p.copy_(torch.randn(p.shape, generator=gen) / math.sqrt(fan_in))


def write_generation_config(path: Path, eos: int) -> None:
    (path / "generation_config.json").write_text(
        json.dumps({"eos_token_id": eos, "do_sample": False}, indent=2)
    )


def make_qwen3(out: Path, vocab: int, eos: int) -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        tie_word_embeddings=False,
        eos_token_id=eos,
        pad_token_id=eos,
        bos_token_id=None,
    )
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(cfg)
    randomize(model, SEED)
    model.eval()
    model.save_pretrained(out, safe_serialization=True)
    write_generation_config(out, eos)


def make_qwen4(out: Path, vocab: int, eos: int) -> None:
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    # Tiny, but the ratios that matter are the production ones: 2 KV heads per
    # 4 query heads, one KV-group size, 3 linear-attention layers per
    # full-attention layer, 2 key heads per 4 value heads, 4 hyper-connection
    # streams, a quarter of the head dimension rotated.
    text = dict(
        vocab_size=vocab,
        hidden_size=32,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["indexed_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        # llama.cpp's qwen4exp graph hard-codes a sigmoid output gate on the
        # DeltaNet norm (the converter does not write the key), so the
        # reference must use it too. The HF default is hidden_act (silu).
        output_gate_type="sigmoid",
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        hc_count=4,
        hc_lowrank=8,
        # one-indexed: layer 2, the second layer (0-indexed 1) as in production
        ple_layer_ids=[2],
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=40,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        seed=1234,
        # sparse selection is exercised: 8 tokens (2 groups of 4) of 40+
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
        eos_token_id=eos,
        pad_token_id=eos,
        bos_token_id=None,
        tie_word_embeddings=False,
    )
    vision = dict(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        out_hidden_size=32,
        num_position_embeddings=16,
        patch_size=16,
    )
    cfg = Qwen4MoeConfig(
        text_config=text,
        vision_config=vision,
        tie_word_embeddings=False,
        # the vision tokens, moved into the toy vocabulary (the converter records one)
        image_token_id=vocab - 3,
        video_token_id=vocab - 2,
        vision_start_token_id=vocab - 5,
        vision_end_token_id=vocab - 4,
    )
    torch.manual_seed(SEED)
    model = Qwen4MoeForConditionalGeneration(cfg)
    randomize(model, SEED)
    model.eval()
    model.save_pretrained(out, safe_serialization=True)
    write_generation_config(out, eos)


def make_muse_glimmer(out: Path, vocab: int, eos: int) -> None:
    from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

    # Five layers, so there are both kinds: by transformers' default every
    # fourth, counted back from the last, is global and has no RoPE (layers 0
    # and 4 here) and the others slide, over a window far shorter than the
    # prompt. 2 KV heads for 4 query heads.
    text = dict(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=8,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        qk_scale_factor=3.87,
        # large enough, against the cap, that the softcap bends the logits
        output_multiplier=0.7,
        final_logit_softcapping=5.0,
        eos_token_id=eos,
        pad_token_id=eos,
        bos_token_id=None,
        tie_word_embeddings=False,
    )
    # the config class builds a full-size vision tower otherwise; the text
    # conversion drops it
    vision = dict(
        num_hidden_layers=1,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        patch_size=14,
        pos_emb_height=4,
        pos_emb_width=4,
    )
    cfg = MuseGlimmerConfig(
        text_config=text,
        vision_config=vision,
        out_hidden_size=32,
        projector_hidden_size=32,
        tie_word_embeddings=False,
        image_token_id=vocab - 3,
        video_token_id=vocab - 2,
    )
    torch.manual_seed(SEED)
    model = MuseGlimmerForConditionalGeneration(cfg)
    randomize(model, SEED)
    # the final norm's weight is used as it is (the layers' are `1 + weight`)
    with torch.no_grad():
        norm = model.model.language_model.norm.weight
        norm.add_(1.0)
    model.eval()
    model.save_pretrained(out, safe_serialization=True)
    write_generation_config(out, eos)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "work")
    args = ap.parse_args()
    models = (
        ("tiny-qwen3", make_qwen3),
        ("tiny-qwen4", make_qwen4),
        ("tiny-muse-glimmer", make_muse_glimmer),
    )
    for name, make in models:
        d = args.out / name
        d.mkdir(parents=True, exist_ok=True)
        vocab = build_tokenizer(d)
        eos = json.loads((d / "tokenizer.json").read_text())["added_tokens"][0]["id"]
        make(d, vocab, eos)
        size = sum(f.stat().st_size for f in d.glob("*.safetensors"))
        print(f"{name}: vocab {vocab}, eos {eos}, {size} bytes of weights in {d}")


if __name__ == "__main__":
    main()
