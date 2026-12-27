#!/usr/bin/env bash
# Rebuild fixtures/goldens/phonon/ for crates/speech: a tiny random Phonon
# checkpoint (the model directory itself) and reference outputs for it. Dev-only;
# CI needs no Python.
#
# GOLDENS_VENV   the Python environment (default ~/venvs/voice), with
#                requirements-whisper.txt installed
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
venv="${GOLDENS_VENV:-$HOME/venvs/voice}"
out="$root/fixtures/goldens/phonon"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# pocket-tts' modules only, without its dependencies
"$venv/bin/pip" download --quiet --no-deps pocket-tts==4.0.1 -d "$tmp/wheel"
python3 -I -m zipfile -e "$tmp"/wheel/pocket_tts-4.0.1-*.whl "$tmp/pocket"
mkdir -p "$out"
"$venv/bin/python" -I "$here/phonon_goldens.py" "$out" "$tmp/pocket"
du -cb "$out"/* "$out"/voices/* | tail -1
