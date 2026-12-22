#!/usr/bin/env bash
# Lint the code behind the `cuda` feature, including tests, without a GPU.
#
# NVIDIA publishes nvcc and the headers as conda packages (about 70 MB, plain
# tarballs; conda itself isn't needed), so the kernels are really compiled to
# PTX, with no apt source, driver or GPU. Nothing is linked or run.
#
# Scope: aie-kernels and aie-candle. aie-worker and ai-engine are left out:
# their `cuda` feature also turns on aie-llama's, which compiles all of
# llama.cpp with CUDA.
#
# Needs x86-64 Linux, curl, bzip2, the pinned submodule, and what a
# CPU build of llama.cpp needs (aie-candle's tests depend on aie-llama).
# The toolkit goes in $CUDA_CHECK_DIR (default target/cuda-toolkit).
set -euo pipefail
cd "$(dirname "$0")/../.."

dir=$(realpath -m "${CUDA_CHECK_DIR:-target/cuda-toolkit}")
root=$dir/root
channel=https://conda.anaconda.org/nvidia/label/cuda-12.4.1/linux-64

# 12.4 targets the V100 (compute_70). It needs gcc 13 or older: set
# NVCC_CCBIN=g++-13 where the default is newer.
pins='8342cc8ca1d82923bf46ee42f6f61e53b7b0f16cc5189573259ab9a655b78997  cuda-nvcc-12.4.131-0.tar.bz2
1cd8b5e46d89bef1c618fc58e7540dd113eee2e5d409554795d808b4fe6e2e2c  cuda-cudart-dev-12.4.127-0.tar.bz2
0818bede93df28b2ab7993b591f73f6e00a680145011a4a4ad8c3fb10f0c9df2  cuda-cccl-12.4.127-0.tar.bz2'

if [ "$(cat "$dir/pins" 2>/dev/null)" != "$pins" ]; then
  rm -rf "$dir"
  mkdir -p "$root"
  while read -r sum file; do
    curl -fsSL --retry 3 -o "$dir/$file" "$channel/$file"
    echo "$sum  $dir/$file" | sha256sum --check --quiet
    tar -xjf "$dir/$file" -C "$root"
    rm "$dir/$file"
  done <<<"$pins"
  printf '%s' "$pins" >"$dir/pins"
fi

export PATH="$root/bin:$PATH" CUDA_ROOT="$root" CUDA_PATH="$root"
export CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP:-70}"
nvcc --version

cargo clippy -p aie-kernels -p aie-candle --all-targets \
  --features aie-kernels/cuda,aie-candle/cuda -- -D warnings
