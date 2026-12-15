#!/usr/bin/env bash
# Throughput of the candle backend's continuous batching (phase 3d) against
# llama.cpp's queue, on a private daemon.
#
# It starts nothing system-wide: one `ai-engine serve` of its own, on a spare
# port, with a data dir under /tmp, stopped when the script ends. The
# production service on :11435 is not touched.
#
# Usage:
#   scripts/vm-candle-batch.sh /path/to/ai-engine /path/to/model.gguf
#   CUDA_VISIBLE_DEVICES=1 scripts/vm-candle-batch.sh target/release/ai-engine model.gguf
#
# What it does:
#   1. `serve` on 127.0.0.1:$PORT with AIE_MAX_BATCH=$MAX_BATCH (default 8)
#   2. `add` the model to the temporary store, `place --set` an intent with
#      "backend": "candle" (all weights in RAM; the candle build with the
#      `cuda` feature can place on GPUs: pass your own intent in INTENT_JSON)
#   3. N concurrent streaming POST /api/generate for N in $CANDLE_NS
#      (default "1 2 4 8"): total tokens/s over the wall time, and each
#      request's own tokens/s (its tokens over its own time, prefill included)
#   4. the same intent without "backend" (llama.cpp, which queues: one request
#      at a time) for N in $LLAMA_NS (default "1 4")
#
# The candle backend needs the token embeddings in RAM: with your own
# INTENT_JSON, set "embeddings": "Ram" (next to your GPU layer placement)
# or every candle request fails.
#
# The temp dir (data dir, logs) is NOT under /tmp, which can be a RAM tmpfs.
# `ai-engine add` hard-links the model into the store when the store is on
# the model's disk (and only copies it otherwise), so the default WORK_DIR is
# the directory of the model file: no copy of the model is made. If WORK_DIR
# is on another disk, the script says so and how big the copy will be.
#
# Env knobs:
#   WORK_DIR         where the temp dir is made (default: the model's
#                    directory; keep it on the model's disk, off any tmpfs)
#   PORT             daemon port (default 11446; 11435 and 11436, the production
#                    service's listeners, are refused)
#   CUDA_VISIBLE_DEVICES  default empty = CPU only. Set it for a GPU run, with
#                    INTENT_JSON placing layers on the GPU.
#   MAX_BATCH        requests the candle worker runs at once (default 8)
#   KV_TOKENS        KV pool in tokens (default 0 = n_ctx * MAX_BATCH)
#   N_CTX (2048), THREADS (0 = all cores), GEN (64 tokens per request),
#   PROMPT (a short sentence; each request gets a different suffix so the
#   prompts differ), INTENT_JSON (path of an intent file, see the README;
#   its backend is set by the script), KEEP=1 (keep the temp dir; candle worker logs are in candle-logs/),
#   CANDLE_NS, LLAMA_NS.
# Needs python3 (standard library only).
set -euo pipefail

BIN=${1:?usage: $0 /path/to/ai-engine /path/to/model.gguf}
MODEL=${2:?usage: $0 /path/to/ai-engine /path/to/model.gguf}
PORT=${PORT:-11446}
case "$PORT" in
  11435 | 11436) echo "port $PORT is the production service's" >&2; exit 1 ;;
esac
MAX_BATCH=${MAX_BATCH:-8}
KV_TOKENS=${KV_TOKENS:-0}
N_CTX=${N_CTX:-2048}
THREADS=${THREADS:-0}
GEN=${GEN:-64}
PROMPT=${PROMPT:-"Write a short story about a lighthouse keeper who finds a message in a bottle."}
CANDLE_NS=${CANDLE_NS:-"1 2 4 8"}
LLAMA_NS=${LLAMA_NS:-"1 4"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-}

WORK_DIR=${WORK_DIR:-$(dirname "$MODEL")}
mkdir -p "$WORK_DIR"
WORK=$(mktemp -d "$WORK_DIR/.aie-batch-bench.XXXXXX")
if [ "$(stat -c %d "$MODEL")" != "$(stat -c %d "$WORK")" ]; then
  echo "warning: $WORK is not on the model's disk, so \`add\` will COPY the model" \
    "($(du -h --apparent-size "$MODEL" | cut -f1)) into it; set WORK_DIR to a directory on the model's disk to hard-link instead" >&2
fi
export AIE_HOME="$WORK/home"
export AIE_HOST="127.0.0.1:$PORT"
export AIE_MAX_BATCH="$MAX_BATCH"
export AIE_KV_TOKENS="$KV_TOKENS"
unset AIE_MANAGEMENT_HOST AIE_API_KEY
mkdir -p "$AIE_HOME"
printf 'n_ctx = %s\nthreads = %s\nkeep_alive = "1h"\n' "$N_CTX" "$THREADS" > "$AIE_HOME/config.toml"

DAEMON_PID=""
cleanup() {
  [ -z "$DAEMON_PID" ] || kill "$DAEMON_PID" 2>/dev/null || true
  [ -z "$DAEMON_PID" ] || wait "$DAEMON_PID" 2>/dev/null || true
  if [ "${KEEP:-0}" = 1 ]; then echo "kept $WORK"; else rm -rf "$WORK"; fi
}
trap cleanup EXIT

"$BIN" serve > "$WORK/daemon.log" 2>&1 &
DAEMON_PID=$!
for _ in $(seq 100); do
  curl -fs "http://$AIE_HOST/api/version" >/dev/null 2>&1 && break
  kill -0 "$DAEMON_PID" 2>/dev/null || { cat "$WORK/daemon.log" >&2; exit 1; }
  sleep 0.2
done

"$BIN" add "$MODEL" --name bench >/dev/null
NAME=local/bench

# intent for a backend ("candle" or "" for llama.cpp)
set_backend() {
  python3 -I - "$1" "${INTENT_JSON:-}" "$N_CTX" > "$WORK/intent.json" <<'PY'
import json, sys
backend, path, n_ctx = sys.argv[1:4]
if path:
    intent = json.load(open(path))
else:
    intent = {"n_ctx": int(n_ctx), "layers": [{"tier": "Ram", "amount": "Rest"}],
              "subsystems": {}, "embeddings": None, "output": None,
              "expert_cache_bytes": 0, "allow_repack": False}
if backend:
    intent["backend"] = backend
else:
    intent.pop("backend", None)
print(json.dumps(intent))
PY
  "$BIN" place "$NAME" --set "$WORK/intent.json" --reload >/dev/null
}

# bench LABEL N...: N concurrent streams for each N, after one warm-up
bench() {
  local label=$1
  shift
  echo
  echo "=== $label ==="
  python3 -I - "http://$AIE_HOST" "$NAME" "$GEN" "$PROMPT" "$@" <<'PY' || echo "(the $label half failed; continuing)"
import json, sys, threading, time, urllib.request

base, model, gen, prompt = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ns = [int(n) for n in sys.argv[5:]]

def one(i, out):
    body = json.dumps({"model": model, "prompt": f"{prompt} (take {i})", "stream": True,
                       "options": {"num_predict": gen, "temperature": 0}}).encode()
    req = urllib.request.Request(base + "/api/generate", body, {"Content-Type": "application/json"})
    t0 = time.time()
    tokens = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            ev = json.loads(line)
            if ev.get("done"):
                tokens = ev.get("eval_count", tokens)
            elif ev.get("response"):
                tokens += 1  # a fallback: one chunk is about one token
    out[i] = (tokens, time.time() - t0)

def guarded(i, out, errs):
    try:
        one(i, out)
    except Exception as e:  # keep going: report below
        errs.append(f"request {i}: {e!r}")

def run(n):
    out = {}
    ts = [threading.Thread(target=guarded, args=(i, out, errs)) for i in range(n)]
    t0 = time.time()
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out, time.time() - t0

errs = []
run(1)  # load the model, warm up
if errs:
    print("warm-up failed:", *errs, sep="\n  ")
    errs.clear()
print(f"{'N':>3} {'wall s':>8} {'total tok':>9} {'aggregate tok/s':>16} {'per-request tok/s (min..max)':>30}")
for n in ns:
    out, wall = run(n)
    if errs:
        print(f"{n:>3} {len(errs)} of {n} requests failed:", *errs[:3], sep="\n  ")
        errs.clear()
    if not out:
        continue
    total = sum(t for t, _ in out.values())
    rates = [t / s for t, s in out.values() if s > 0]
    print(f"{n:>3} {wall:>8.2f} {total:>9} {total / wall:>16.1f} {min(rates):>14.1f} ..{max(rates):>7.1f}")
PY
}

set_backend candle || echo "(placing the candle intent failed; continuing)"
# shellcheck disable=SC2086
bench "candle, max_batch=$MAX_BATCH (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}')" $CANDLE_NS
# The reload below rewrites the model's worker log, so keep the candle half first.
mkdir -p "$WORK/candle-logs"
cp "$AIE_HOME"/logs/*.log "$WORK/candle-logs/" 2>/dev/null || true
set_backend ""
# shellcheck disable=SC2086
bench "llama.cpp (one request at a time, the rest queue)" $LLAMA_NS
