#!/usr/bin/env bash
# CUDA checks for the candle backend (phase 2c-2) on a GPU machine.
#
# Built for the test VM: 2x V100-class 32 GB (sm_70), CUDA 12.4, driver 550.
# Production uses GPU 0 heavily, so anything large runs on GPU 1 alone
# (CUDA_VISIBLE_DEVICES=1) unless you pass ALLOW_GPU0=1.
#
# Usage:
#   DENSE_MODEL=/models/Qwen3-0.6B-Q8_0.gguf \
#   MOE_MODEL=/models/Qwen3-30B-A3B-Q4_K_M.gguf \
#   scripts/vm-candle-cuda.sh [build] [dense] [moe] [split] [hybrid]
# With no step named, all five run (a step whose model variable is not set
# is skipped, and says so).
#
# Steps:
#   build  CUDA build of the bench example (and the ai-engine binary with
#          BUILD_CLI=1), plus the unit tests that need a GPU
#   dense  DENSE_MODEL whole on one GPU, our own code; greedy parity vs the CPU
#   moe    MOE_MODEL whole on GPU 1: upstream code, then our own code (fused
#          expert kernel); each with parity vs our own code on the CPU
#   split  MOE_MODEL (or DENSE_MODEL if no MOE_MODEL) with its layers split
#          over both GPUs, our own code. Needs ALLOW_GPU0=1.
#   hybrid MOE_MODEL with attention, dense parts and KV on GPU 1 and the
#          routers and experts in RAM (llama.cpp's -ot exps=CPU), our own
#          code; parity vs the CPU. The comparison to make is against
#          llama.cpp with the same placement.
#
# Env knobs:
#   CARGO_TARGET_DIR   where cargo builds (default: ./target)
#   CUDA_COMPUTE_CAP   70 (V100). candle's kernel build reads this; without
#                      it candle asks nvidia-smi, which also works on the VM.
#   ALLOW_GPU0=1       let large models use GPU 0 (production's GPU)
#   DENSE_GPU          GPU for the dense step (default: 0 for a model under
#                      3 GiB, else 1)
#   PROMPT (64), GEN (32), ROUNDS (2), PARITY (16), THREADS (8)
set -euo pipefail

cd "$(dirname "$0")/.."
export CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP:-70}
export CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES:-70} # llama.cpp's build, for BUILD_CLI=1
PROMPT=${PROMPT:-64}
GEN=${GEN:-32}
ROUNDS=${ROUNDS:-2}
PARITY=${PARITY:-16}
THREADS=${THREADS:-8}
TARGET=${CARGO_TARGET_DIR:-target}
BENCH="$TARGET/release/examples/bench"
STEPS=${*:-build dense moe split hybrid}

smi() { # memory used per GPU, before and after a run
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader || true
}

# run NAME VISIBLE_DEVICES MODEL bench-args...
run() {
  local name=$1 visible=$2 model=$3
  shift 3
  echo
  echo "=== $name (CUDA_VISIBLE_DEVICES=$visible) ==="
  echo "--- GPU memory before"; smi
  CUDA_VISIBLE_DEVICES=$visible RAYON_NUM_THREADS=$THREADS CANDLE_NUM_THREADS=$THREADS \
    "$BENCH" "$model" --prompt-tokens "$PROMPT" --gen "$GEN" --rounds "$ROUNDS" \
    --threads "$THREADS" --parity "$PARITY" "$@"
  echo "--- GPU memory after (the process has exited)"; smi
}

has() { [[ " $STEPS " == *" $1 "* ]]; }

if has build; then
  echo "=== build (CUDA_COMPUTE_CAP=$CUDA_COMPUTE_CAP) ==="
  cargo build --release --features cuda -p aie-candle --example bench
  # the unit tests that need a GPU (memory query); GPU 1 only
  CUDA_VISIBLE_DEVICES=1 cargo test --release --features cuda -p aie-candle --lib gpu
  # the whole candle test suite with the cuda feature (CPU stand-in devices)
  CUDA_VISIBLE_DEVICES=1 cargo test --release --features cuda -p aie-candle -p aie-worker
  if [[ ${BUILD_CLI:-0} == 1 ]]; then
    cargo build --release --features cuda -p ai-engine
  fi
fi

if has dense; then
  if [[ -z ${DENSE_MODEL:-} ]]; then
    echo "dense: DENSE_MODEL not set, skipped"
  else
    size=$(stat -c %s "$DENSE_MODEL")
    gpu=${DENSE_GPU:-$([[ $size -lt 3221225472 ]] && echo 0 || echo 1)}
    if [[ $gpu == 0 && $size -ge 3221225472 && ${ALLOW_GPU0:-0} != 1 ]]; then
      echo "dense: a large model on GPU 0 needs ALLOW_GPU0=1; using GPU 1"
      gpu=1
    fi
    # one GPU visible, so it is cuda:0 for the process
    run "dense, whole on GPU $gpu, own code" "$gpu" "$DENSE_MODEL" \
      --device cuda:0 --model-code own
    run "dense, whole on GPU $gpu, default code" "$gpu" "$DENSE_MODEL" --device cuda:0
  fi
fi

if has moe; then
  if [[ -z ${MOE_MODEL:-} ]]; then
    echo "moe: MOE_MODEL not set, skipped"
  else
    gpu=1 # large: GPU 1 only
    run "qwen3moe, whole on GPU $gpu, upstream code" "$gpu" "$MOE_MODEL" \
      --device cuda:0 --model-code upstream
    run "qwen3moe, whole on GPU $gpu, own code (fused experts)" "$gpu" "$MOE_MODEL" \
      --device cuda:0 --model-code own
  fi
fi

if has split; then
  model=${MOE_MODEL:-${DENSE_MODEL:-}}
  if [[ -z $model ]]; then
    echo "split: no model set, skipped"
  elif [[ ${ALLOW_GPU0:-0} != 1 ]]; then
    echo "split: uses GPU 0 (production's GPU): set ALLOW_GPU0=1 to run it"
  else
    run "layers split over GPU 0 and GPU 1, own code" "0,1" "$model" --split-gpus
  fi
fi

if has hybrid; then
  if [[ -z ${MOE_MODEL:-} ]]; then
    echo "hybrid: MOE_MODEL not set, skipped"
  else
    # one GPU visible (GPU 1), so it is cuda:0 for the process; 3 rounds
    ROUNDS=3 PARITY=16 run "qwen3moe, attention on GPU 1, experts in RAM, own code" 1 "$MOE_MODEL" \
      --device cuda:0 --experts cpu --model-code own
  fi
fi
