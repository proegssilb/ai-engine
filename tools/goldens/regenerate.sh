#!/usr/bin/env bash
# Rebuild fixtures/goldens/ from scratch: tiny random HF models -> GGUF
# (vendored llama.cpp converter) and transformers goldens.
#
#   tools/goldens/regenerate.sh
#
# GOLDENS_VENV   where the Python environment lives (default ~/.cache/aie-goldens-venv)
# GOLDENS_WORK   scratch directory for the HF checkpoints (default tools/goldens/work)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
venv="${GOLDENS_VENV:-$HOME/.cache/aie-goldens-venv}"
work="${GOLDENS_WORK:-$here/work}"
out="$root/fixtures/goldens"

git -C "$root" submodule update --init vendor/llama.cpp
if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
    "$venv/bin/pip" install --quiet --upgrade pip
    "$venv/bin/pip" install --quiet -r "$here/requirements.txt"
fi
py="$venv/bin/python"

mkdir -p "$out" "$work"
"$py" "$here/make_tiny.py" --out "$work"
"$py" "$here/convert_tiny.py" "$work/tiny-qwen3" "$out/tiny-qwen3.gguf"
# the toy checkpoint has no multi-token-prediction head
"$py" "$here/convert_tiny.py" "$work/tiny-qwen4" "$out/tiny-qwen4.gguf" --no-mtp
"$py" "$here/convert_tiny.py" "$work/tiny-muse-glimmer" "$out/tiny-muse-glimmer.gguf"
"$py" "$here/dump_goldens.py" muse-glimmer "$work/tiny-muse-glimmer" "$out/tiny-muse-glimmer.goldens.safetensors"
"$py" "$here/dump_goldens.py" qwen3 "$work/tiny-qwen3" "$out/tiny-qwen3.goldens.safetensors"
"$py" "$here/dump_goldens.py" qwen4 "$work/tiny-qwen4" "$out/tiny-qwen4.goldens.safetensors"
"$py" "$here/dump_image_goldens.py" "$work/tiny-qwen4" "$out/tiny-qwen4-image.goldens.safetensors"

# image input: the vision tower, and what the image processor does
"$py" "$here/make_tiny_vision.py" "$work/tiny-qwen4-vision" "$out/tiny-qwen4-vision.goldens.safetensors"
"$py" "$here/convert_tiny.py" "$work/tiny-qwen4-vision" "$out/tiny-qwen4-mmproj.gguf" --mmproj
"$py" "$here/dump_vision_goldens.py" "$root/crates/image/tests/data"

chmod 644 "$out"/*
ls -l "$out"
for f in "$out"/*; do
    size=$(stat -c %s "$f")
    if [ "$size" -gt 5000000 ]; then
        echo "error: $f is $size bytes, over the 5 MB cap: shrink the models" >&2
        exit 1
    fi
done
