#!/usr/bin/env bash
# Rebuild fixtures/goldens/parakeet/ for crates/speech: a tiny random
# ParakeetForTDT (the model directory itself) and transformers' outputs for
# it. Dev-only; CI needs no Python.
#
# GOLDENS_VENV   the Python environment (default ~/venvs/voice)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
venv="${GOLDENS_VENV:-$HOME/venvs/voice}"
out="$root/fixtures/goldens/parakeet"

if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
    "$venv/bin/pip" install --quiet --upgrade pip
    "$venv/bin/pip" install --quiet -r "$here/requirements-whisper.txt"
fi
mkdir -p "$out"
"$venv/bin/python" -I "$here/parakeet_goldens.py" "$out"
du -cb "$out" | tail -1
