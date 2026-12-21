#!/usr/bin/env python3
"""Run the vendored llama.cpp converter on a tiny checkpoint.

    python convert_tiny.py <hf-dir> <out.gguf> [extra converter flags]

This is `vendor/llama.cpp/convert_hf_to_gguf.py <dir> --outtype f32 --outfile
<out>` with one change: the converter recognises a BPE pre-tokenizer by
hashing how a probe text tokenizes, and a 512-token toy vocabulary hashes to
nothing it knows. Here the pre-tokenizer is declared to be "qwen2" (the toy
tokenizer does use the Qwen 2 split regex). Nothing under vendor/ is changed.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "vendor" / "llama.cpp"
sys.path.insert(0, str(ROOT))

import convert_hf_to_gguf  # noqa: E402
from conversion.base import TextModel  # noqa: E402

TextModel.get_vocab_base_pre = lambda self, tokenizer: "qwen2"

if __name__ == "__main__":
    src, out, *extra = sys.argv[1:]
    sys.argv = ["convert_hf_to_gguf.py", src, "--outtype", "f32", "--outfile", out, *extra]
    convert_hf_to_gguf.main()
