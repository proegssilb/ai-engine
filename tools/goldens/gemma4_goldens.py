#!/usr/bin/env python3
"""Build the tiny random Gemma 4 (`gemma4_unified`, text) and its goldens.

    python gemma4_goldens.py <work-dir> <fixtures-dir>

Writes `tiny-gemma4.gguf` (the vendored llama.cpp converter, f32) and
`tiny-gemma4.goldens.safetensors` (transformers, float32, eager attention).
The shapes differ between the two layer kinds as they do in the real models:
full layers have wider heads, fewer KV heads, no `v_proj` of their own,
proportional RoPE; sliding layers rotate the whole head.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

import transformers
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration

from make_tiny import CORPUS, randomize

SEED = 20260401
WINDOW = 8
N_PREFILL = 44  # several windows
N_DECODE = 4
SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>"]
MARKS = ["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>",
         "<|tool_response>", "<|think|>", "<|\"|>"]
SUPPRESSED = [3]


def build_tokenizer(out: Path) -> int:
    """A toy of Gemma 4's kind of BPE: "▁" for spaces, byte tokens."""
    tok = Tokenizer(models.BPE(byte_fallback=True))
    tok.normalizer = normalizers.Replace(" ", "▁")
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"\n+"), behavior="isolated")
    tok.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    )
    bytes_ = [f"<0x{b:02X}>" for b in range(256)]
    trainer = trainers.BpeTrainer(
        vocab_size=len(SPECIALS) + len(bytes_) + 200,
        special_tokens=SPECIALS + bytes_,
        show_progress=False,
    )
    tok.train_from_iterator([CORPUS], trainer)
    # train_from_iterator made the byte tokens special: they are ordinary here
    spec = json.loads(tok.to_str())
    spec["added_tokens"] = [t for t in spec["added_tokens"] if t["content"] in SPECIALS]
    tok = Tokenizer.from_str(json.dumps(spec))
    tok.add_special_tokens(MARKS)
    out.mkdir(parents=True, exist_ok=True)
    tok.save(str(out / "tokenizer.json"))
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>",
        "additional_special_tokens": MARKS,
        "model_max_length": 4096,
        "clean_up_tokenization_spaces": False,
    }))
    return tok.get_vocab_size(with_added_tokens=True)


def make(out: Path) -> None:
    vocab = build_tokenizer(out)
    text = dict(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=4,
        layer_types=["sliding_attention", "full_attention"] * 2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        sliding_window=WINDOW,
        final_logit_softcapping=2.0,
        max_position_embeddings=512,
        eos_token_id=1,
        bos_token_id=2,
        pad_token_id=0,
    )
    cfg = Gemma4UnifiedConfig(
        text_config=text,
        vision_config=dict(mm_embed_dim=16, output_proj_dims=16, mm_posemb_size=8),
        audio_config=dict(audio_embed_dim=16),
        tie_word_embeddings=True,
        image_token_id=vocab - 1, boi_token_id=vocab - 1, eoi_token_id=vocab - 1,
        audio_token_id=vocab - 1, boa_token_id=vocab - 1, eoa_token_index=vocab - 1,
        video_token_id=vocab - 1,
    )
    torch.manual_seed(SEED)
    model = Gemma4UnifiedForConditionalGeneration(cfg)
    randomize(model, SEED)
    with torch.no_grad():
        for name, b in model.named_buffers():
            if name.endswith("layer_scalar"):
                b.fill_(0.6 + 0.2 * int(name.split(".layers.")[1].split(".")[0]))
        # (tied, and randomized as an embedding)
        model.get_input_embeddings().weight.mul_(0.5)
    model.save_pretrained(out, safe_serialization=True)
    (out / "generation_config.json").write_text(
        json.dumps({"eos_token_id": 1, "do_sample": False, "suppress_tokens": SUPPRESSED})
    )


def dump(src: Path, dst: Path) -> None:
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        src, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    text = model.model.language_model
    c = model.config.text_config
    out: dict[str, torch.Tensor] = {}
    prefix = [""]

    def keep(name):
        def fn(_m, _a, output):
            t = output[0] if isinstance(output, tuple) else output
            out[prefix[0] + name] = t.detach().float()[0].contiguous().clone()

        return fn

    for i, layer in enumerate(text.layers):
        layer.register_forward_pre_hook(
            lambda m, a, kw, i=i: keep(f"layer.{i}.in")(m, a, kw.get("hidden_states", a[0] if a else None)),
            with_kwargs=True,
        )
        layer.self_attn.register_forward_hook(keep(f"layer.{i}.mixer.out"))
        layer.mlp.register_forward_pre_hook(lambda m, a, i=i: keep(f"layer.{i}.mlp.in")(m, a, a[0]))
        layer.mlp.register_forward_hook(keep(f"layer.{i}.mlp.out"))

    gen = torch.Generator().manual_seed(1)
    # ordinary text ids: past the specials, before the marks
    ids = torch.randint(4, c.vocab_size - len(MARKS), (N_PREFILL + N_DECODE,), generator=gen)
    with torch.no_grad():
        full = model(input_ids=ids[None], use_cache=False).logits[0]
        prefix[0] = "prefill."
        o = model(input_ids=ids[None, :N_PREFILL], use_cache=True)
        cache = o.past_key_values
        out["prefill.logits"] = o.logits[0].clone()
        worst = (o.logits[0] - full[:N_PREFILL]).abs().max().item()
        for step in range(N_DECODE):
            pos = N_PREFILL + step
            prefix[0] = f"decode.{step}."
            o = model(input_ids=ids[None, pos : pos + 1], past_key_values=cache, use_cache=True)
            out[f"decode.{step}.logits"] = o.logits[0].clone()
            worst = max(worst, (o.logits[0, 0] - full[pos]).abs().max().item())
    print(f"cached vs uncached logits, worst abs diff: {worst:.2e}")
    assert worst < 1e-3
    out["config.vocab"] = torch.tensor([c.vocab_size])
    out["input_ids.prefill"] = ids[:N_PREFILL].clone()
    out["input_ids.decode"] = ids[N_PREFILL:].clone()
    meta = {"model": "tiny-gemma4", "transformers": transformers.__version__, "torch": torch.__version__}
    save_file(dict(sorted(out.items())), str(dst), metadata=meta)


def main() -> None:
    work, fixtures = Path(sys.argv[1]) / "tiny-gemma4", Path(sys.argv[2])
    torch.set_num_threads(1)
    make(work)
    here = Path(__file__).parent
    subprocess.run(
        [sys.executable, here / "convert_tiny.py", work, fixtures / "tiny-gemma4.gguf"], check=True
    )
    dump(work, fixtures / "tiny-gemma4.goldens.safetensors")


if __name__ == "__main__":
    main()
