#!/usr/bin/env python3
"""Preset switching on one real GPU: scripts/vm-presets.py BINARY MODEL_A MODEL_B
Runs its own daemon (own AIE_HOME, port 11499) that sees GPU 1 only, and stops
only that daemon. MODEL_x: absolute paths of small GGUF chat models."""
import json, os, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request

exe, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
PORT, URL = 11499, "http://127.0.0.1:11499"
bad = []

def check(ok, what):
    print(("ok    " if ok else "FAIL  ") + what, flush=True)
    if not ok: bad.append(what)

def call(method, path, body=None, timeout=300):
    r = urllib.request.Request(URL + path, method=method, data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f: return f.status, json.loads(f.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")

def smi(q):
    out = subprocess.run(["nvidia-smi", "-i", "1", *q], capture_output=True, text=True, check=True).stdout
    return [l.split(", ") for l in out.strip().splitlines() if l.strip()]

def gpu_used(): return int(smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])[0][0])
def gpu_procs(): return {int(p): int(m) for p, m in smi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])}

def entry(model, tier, n_ctx=2048):
    return {"model": model, "intent": {"n_ctx": n_ctx, "layers": [{"tier": tier, "amount": "Rest"}], "subsystems": {},
            "embeddings": None, "output": None, "expert_cache_bytes": 0, "allow_repack": False, "backend": "candle"}}

def save(name, models, on_request=False):
    code, v = call("PUT", "/api/aie/presets", {"name": name, "on_request": on_request, "models": models})
    if code != 200: sys.exit(f"saving {name}: {code} {v}")

def chat(model, n=8, ask="Count from one to ten."):
    return call("POST", "/api/chat", {"model": model, "stream": False, "think": False, "options": {"num_predict": n, "temperature": 0},
                "messages": [{"role": "user", "content": ask}]})

def ps(): return {m["name"]: m for m in call("GET", "/api/ps")[1]["models"]}

def use(name, want=200):
    t = time.time(); code, v = call("POST", "/api/aie/presets/activate", {"name": name})
    print(f"      use {name}: {code} in {time.time()-t:.1f} s: {json.dumps(v)[:400]}")
    check(code == want, f"use {name} answers {want}")
    return v

def on_gpu(*models):
    now = ps()
    check(all((now[m]["size_vram"] > 0) == (m in models) for m in now), f"on the GPU: exactly {[os.path.basename(m) for m in models]}")
    api = sum(m["size_vram"] for m in now.values()) / 2**20
    mine = sum(mib for pid, mib in gpu_procs().items() if pid not in before)
    check(abs(api - mine) <= 2, f"/api/ps says {api:.0f} MiB of GPU memory, nvidia-smi {mine}")

class Steady:
    """Short requests to a model all the time: its longest wait and errors."""
    def __init__(s, model): s.model, s.stop, s.worst, s.n, s.errors = model, False, 0, 0, []; s.t = threading.Thread(target=s.run); s.t.start()
    def run(s):
        while not s.stop:
            t = time.time(); code, v = chat(s.model, 4); s.worst = max(s.worst, time.time() - t); s.n += 1
            if code != 200: s.errors.append((code, v))
    def end(s, name):
        s.stop = True; s.t.join()
        check(s.n > 0 and not s.errors, f"{name}: {s.n} requests during the switch, none failed {s.errors[:2]}")
        print(f"      {name}: longest answer {s.worst:.2f} s")

before = gpu_procs(); used0 = gpu_used()
print(f"GPU 1 before: {used0} MiB, processes {before}")
if used0 > 2000: sys.exit("GPU 1 is in use: not starting")
home = tempfile.mkdtemp(prefix="aie-presets-gpu1-")
open(f"{home}/config.toml", "w").write('preset_min_uptime = "0s"\nmax_batch = 2\n')
env = {k: v for k, v in os.environ.items() if not k.startswith("AIE_")}
env.update(AIE_HOME=home, AIE_HOST=f"127.0.0.1:{PORT}", CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1")
log = open(f"{home}/daemon.log", "w")
d = subprocess.Popen([exe, "serve"], env=env, stdout=log, stderr=log)
try:
    for _ in range(100):
        try: call("GET", "/api/version"); break
        except OSError: time.sleep(0.1)
    G = {"Gpu": 0}
    save("ab-ram", [entry(A, G), entry(B, "Ram")])
    save("ba-ram", [entry(A, "Ram"), entry(B, G)])
    save("both", [entry(A, G), entry(B, G)])
    save("huge", [entry(A, G, 40_000_000), entry(B, G)])
    v = use("ab-ram"); check(sorted(v["loaded"]) == sorted([A, B]), "both loaded"); on_gpu(A)
    ref = {m: chat(m, 32)[1]["message"]["content"] for m in (A, B)}
    print("      A says:", ref[A][:80].replace("\n", " ")); print("      B says:", ref[B][:80].replace("\n", " "))

    print("-- swap GPU and RAM under steady requests to both")
    s = [Steady(A), Steady(B)]; time.sleep(1); use("ba-ram"); s[0].end("A"); s[1].end("B"); on_gpu(B)
    print("-- bring A to the GPU: B's process stays")
    n = ps()[B]["expires_at"]; pids = set(gpu_procs()); sb = Steady(B); v = use("both"); sb.end("B")
    check(v["kept"] == [B] and pids <= set(gpu_procs()), "B kept, same process"); on_gpu(A, B)
    check(n.startswith("9999"), "a preset's model never expires")
    for m in (A, B): check(len(chat(m, 32)[1]["message"]["content"]) > 0, "answers after the moves")

    print("-- a preset that can't fit is refused and changes nothing")
    pids = set(gpu_procs()); v = use("huge", 507); print("     ", v.get("error", "")[:300])
    check(pids == set(gpu_procs()) and call("GET", "/api/aie/presets")[1]["active"] == "both", "nothing changed")

    print("-- a request switches presets while a long reply runs")
    save("only-a", [entry(A, G)]); save("only-b", [entry(B, G)], True); use("only-a"); on_gpu(A)
    long = {}
    t = threading.Thread(target=lambda: long.update(r=chat(A, 1800, "Count from 1 to 500, one number per line, and leave none out."))); t.start(); time.sleep(0.5)
    t0 = time.time(); code, _ = chat(B); took = time.time() - t0; busy = t.is_alive(); t.join()
    check(code == 200 and busy, f"B answered after {took:.1f} s, while A's reply was still running: {busy}")
    check(long["r"][0] == 200 and long["r"][1].get("done"), f"A's reply finished: {long['r'][1].get('eval_count')} tokens")
    for _ in range(100):
        if call("GET", "/api/aie/presets")[1]["active"] == "only-b": break
        time.sleep(0.1)
    on_gpu(B); check(list(ps()) == [B], "only B is left")
finally:
    d.terminate()
    try: d.wait(60)
    except subprocess.TimeoutExpired: d.kill(); d.wait()
time.sleep(1); after = gpu_used()
check(abs(after - used0) <= 5, f"GPU 1 after: {after} MiB, before {used0}")
print(f"log: {home}/daemon.log"); print("FAILED: " + "; ".join(bad) if bad else "ALL PASSED"); sys.exit(bool(bad))
