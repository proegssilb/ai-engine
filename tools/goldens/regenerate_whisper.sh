#!/usr/bin/env bash
# Rebuild fixtures/goldens/whisper/ for crates/speech: a tiny random Whisper
# (the model directory itself), transformers' outputs for it, and what
# openai-whisper's own functions do with hand-made inputs. Dev-only; CI needs
# no Python.
#
# GOLDENS_VENV   the Python environment (default ~/venvs/voice)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
venv="${GOLDENS_VENV:-$HOME/venvs/voice}"
out="$root/fixtures/goldens/whisper"

if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
    "$venv/bin/pip" install --quiet --upgrade pip
    "$venv/bin/pip" install --quiet -r "$here/requirements-whisper.txt"
    # its own requirements would replace the pinned packages
    "$venv/bin/pip" install --quiet --no-deps openai-whisper==20250625
fi
mkdir -p "$out"
"$venv/bin/python" -I "$here/whisper_goldens.py" "$out"
du -cb "$out"/* | tail -1
