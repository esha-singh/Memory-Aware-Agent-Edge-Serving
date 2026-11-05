#!/usr/bin/env python3
"""
Comparability gate for a new machine (AGENTS.md, host comparability rule).

  drift_gate.py NEW_SET [--ref results/sec55_host2/cacheon] [--tol 0.20]

Compares the balanced-mix 20/min seed 1 hold and release cells of NEW_SET with the reference set:
the task schedule (type, steps, initial context of every task, in order) must be identical, and the
median per-request decode and prefill speeds within --tol. Prints both and exits 0 on pass, 1 on fail.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path


def load(d):
    ev = [json.loads(l) for l in open(d / "events.jsonl")]
    sched = [(e["arch"], e["steps"], e["initial_ctx"]) for e in ev if e["ev"] == "task_submit"]
    ok = [e for e in ev if e["ev"] == "done" and not e["error"] and not e.get("orphan") and e["gen_ms"] > 0]
    dec = st.median(e["gen_tokens"] / (e["gen_ms"] / 1000) for e in ok)
    pre = st.median((e["prompt_tokens"] - e["cached_tokens"]) / (e["prompt_ms"] / 1000)
                    for e in ok if e["prompt_ms"] > 0 and e["prompt_tokens"] > e["cached_tokens"])
    prefill = sum(e["prompt_tokens"] - e["cached_tokens"] for e in ok)
    done = sum(1 for e in ev if e["ev"] == "task_done" and e["outcome"] == "done")
    return sched, dec, pre, prefill, done


ap = argparse.ArgumentParser()
ap.add_argument("new")
ap.add_argument("--ref", default="results/sec55_host2/cacheon")
ap.add_argument("--tol", type=float, default=0.20)
a = ap.parse_args()
ok = True
for mode in ("hold", "release"):
    name = f"K4_r20_dev_{mode}_s1"
    rd, nd = Path(a.ref) / name, Path(a.new) / name
    if not (nd / "meta.json").exists() or "wall_s" not in json.loads((nd / "meta.json").read_text()):
        print(f"{mode}: new cell missing or unfinished"); ok = False; continue
    rs, rdec, rpre, rpf, rdone = load(rd)
    ns, ndec, npre, npf, ndone = load(nd)
    same = rs == ns
    ddec, dpre = ndec / rdec - 1, npre / rpre - 1
    passed = same and abs(ddec) <= a.tol and abs(dpre) <= a.tol
    ok &= passed
    print(f"{mode}: schedule {'identical' if same else 'DIFFERENT'} ({len(ns)} tasks), "
          f"decode p50 {rdec:.1f} -> {ndec:.1f} tok/s ({ddec:+.0%}), prefill p50 {rpre:.0f} -> {npre:.0f} tok/s ({dpre:+.0%}), "
          f"prefill tokens {rpf} -> {npf}, completions {rdone} -> {ndone}: {'pass' if passed else 'FAIL'}")
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
