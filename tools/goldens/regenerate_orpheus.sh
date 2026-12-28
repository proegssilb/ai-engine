#!/usr/bin/env bash
# Rebuild fixtures/goldens/orpheus/ for crates/speech: a tiny random SNAC codec
# (as pytorch_model.bin and as model.safetensors) with the samples the `snac`
# package decodes from some codes, and a token stream with the codes the
# publisher's token rule reads from it. Dev-only; CI needs no Python.
#
# GOLDENS_VENV   the Python environment (default ~/venvs/voice), with
#                requirements.txt's torch and safetensors
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
venv="${GOLDENS_VENV:-$HOME/venvs/voice}"
out="$root/fixtures/goldens/orpheus"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# snac's modules only, without its dependencies
"$venv/bin/pip" download --quiet --no-deps snac==1.2.1 -d "$tmp/wheel"
python3 -I -m zipfile -e "$tmp"/wheel/snac-1.2.1-*.whl "$tmp/snac"
mkdir -p "$out/bin" "$out/safetensors"
"$venv/bin/python" -I "$here/orpheus_goldens.py" "$out" "$tmp/snac"
du -cb "$out"/*/* "$out"/*.safetensors | tail -1
