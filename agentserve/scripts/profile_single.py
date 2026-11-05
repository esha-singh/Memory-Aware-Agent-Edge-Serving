#!/usr/bin/env python3
"""
Single-request profile: cold start vs steady state, prefill and decode speed vs prompt length, K=1.
Restarts the llama container (so the first request is cold), then sends one request at a time.
Usage: profile_single.py --out results/profile [--env-file .env]
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = "http://localhost:18080"
FILLER = ("The quick brown fox jumps over the lazy dog near the quiet river bank while "
          "autumn leaves drift slowly across the cobblestone path toward the old mill. ")


def post(path, body, timeout=600):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def restart(env_file):
    server = Path(os.environ.get("AGENTSERVE_SERVER_DIR") or HERE.parents[1] / "server")
    cmd = ["docker", "compose", "-f", str(server / "docker-compose.yml"), "--env-file", str(server / ".env")]
    if env_file:
        cmd += ["--env-file", str(server / env_file)]
    t0 = time.time()
    subprocess.run(cmd + ["up", "-d", "--force-recreate", "llama"], check=True, capture_output=True)
    for _ in range(120):
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            return time.time() - t0
        except Exception:
            time.sleep(0.5)
    sys.exit("server did not come up")


def prompt_of(n_tokens, tok_per_char):
    chars = int(n_tokens / tok_per_char)
    return (FILLER * (chars // len(FILLER) + 1))[:chars] + "\nRespond briefly."


def one(prompt, n_predict, slot=0):
    t0 = time.time()
    j = post("/completion", {"prompt": prompt, "n_predict": n_predict, "id_slot": slot,
                             "cache_prompt": False, "temperature": 0.7, "ignore_eos": True})
    t = j["timings"]
    return dict(wall_s=time.time() - t0, prompt_tokens=t["prompt_n"] + t.get("cache_n", 0),
                gen_tokens=t["predicted_n"], prefill_ms=t["prompt_ms"], decode_ms=t["predicted_ms"],
                prefill_tok_s=t["prompt_n"] / (t["prompt_ms"] / 1000) if t["prompt_ms"] else None,
                decode_tok_s=t["predicted_n"] / (t["predicted_ms"] / 1000) if t["predicted_ms"] else None)


def main(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    startup_s = restart(a.env_file)
    rows.append(dict(phase="startup", health_after_s=round(startup_s, 1)))
    print(f"server healthy {startup_s:.1f}s after restart")
    tpc = len(post("/tokenize", {"content": FILLER * 20})["tokens"]) / len(FILLER * 20)
    # cold: very first request after restart
    r = one(prompt_of(300, tpc), 100); r["phase"] = "cold_first_request"; rows.append(r)
    print(f"cold   300 tok prompt, 100 gen: wall {r['wall_s']:.2f}s prefill {r['prefill_tok_s']:.0f} tok/s decode {r['decode_tok_s']:.0f} tok/s")
    # warm: repeat the same shape 3 times
    for i in range(3):
        r = one(prompt_of(300, tpc), 100); r["phase"] = f"warm_{i}"; rows.append(r)
        print(f"warm   300 tok prompt, 100 gen: wall {r['wall_s']:.2f}s prefill {r['prefill_tok_s']:.0f} tok/s decode {r['decode_tok_s']:.0f} tok/s")
    # prefill vs prompt length, decode fixed at 64
    for n in a.lengths:
        r = one(prompt_of(n, tpc), 64); r["phase"] = f"len_{n}"; rows.append(r)
        print(f"len {n:5d} tok prompt: prefill {r['prefill_ms']:.0f} ms ({r['prefill_tok_s']:.0f} tok/s) decode {r['decode_tok_s']:.0f} tok/s")
    # decode vs output length, prompt fixed at 300
    for g in (32, 128, 512):
        r = one(prompt_of(300, tpc), g); r["phase"] = f"gen_{g}"; rows.append(r)
        print(f"gen {g:4d} tok: decode {r['decode_tok_s']:.0f} tok/s wall {r['wall_s']:.2f}s")
    with open(out / "profile.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print("written", out / "profile.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--env-file", default=None)
    p.add_argument("--lengths", type=int, nargs="+", default=[64, 256, 1024, 2048, 3500])
    main(p.parse_args())
