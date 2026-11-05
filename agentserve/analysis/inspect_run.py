#!/usr/bin/env python3
"""Quick health check of one run: outcomes per archetype, errors, speeds, queueing, memory, KV."""
import collections
import json
import statistics as st
import sys
from pathlib import Path

run = Path(sys.argv[1])
ev = [json.loads(l) for l in open(run / "events.jsonl")]
sm = [json.loads(l) for l in open(run / "samples.jsonl")]
meta = json.loads((run / "meta.json").read_text())

tasks = [e for e in ev if e["ev"] == "task_done"]
reqs = [e for e in ev if e["ev"] == "done"]
disp = [e for e in ev if e["ev"] == "dispatch"]
ok = [r for r in reqs if not r["error"]]

print(f"wall {meta.get('wall_s', 0):.0f}s  K={meta['K']} rate={meta['rate']} mix={meta['mix']} mode={meta['mode']}")
print("tasks by (arch, outcome):")
for (a, o), n in sorted(collections.Counter((t["arch"], t["outcome"]) for t in tasks).items()):
    print(f"  {a:20s} {o:8s} {n}")
print(f"requests {len(reqs)}, errors {len(reqs) - len(ok)}: {collections.Counter(r['error'] for r in reqs if r['error'])}")
print(f"hit output cap {sum(r['gen_tokens'] >= r.get('max_tokens', 1 << 30) for r in ok)}, "
      f"orphan requests (task already gone) {sum(r.get('orphan', False) for r in reqs)}")
if ok:
    print(f"decode tok/s per request p50 {st.median(r['gen_tokens'] / (r['gen_ms'] / 1000) for r in ok if r['gen_ms']):.1f}")
    pre = [(r["prompt_tokens"] - r["cached_tokens"]) / (r["prompt_ms"] / 1000) for r in ok if r["prompt_ms"] > 0]
    if pre:
        print(f"prefill tok/s p50 {st.median(pre):.0f}")
    print(f"prefix cache fraction {sum(r['cached_tokens'] for r in ok) / max(1, sum(r['prompt_tokens'] for r in ok)):.2f}")
    print(f"max prompt tokens seen {max(r['prompt_tokens'] for r in ok)}")
q = [d["queue_s"] for d in disp]
print(f"queue_s p50 {st.median(q):.2f} p99 {sorted(q)[int(0.99 * (len(q) - 1))]:.2f} max {max(q):.2f}")
for k in ("mem_bytes", "mem_rss_bytes", "kv_cache_tokens", "kv_held_tokens", "qlen"):
    v = [s[k] for s in sm if s.get(k) is not None]
    if v:
        print(f"{k:16s} min {min(v):>12} max {max(v):>12}")
held = sum(s.get("kv_held_tokens", 0) for s in sm); tot = sum(s.get("kv_cache_tokens", 0) for s in sm)
print(f"idle-KV fraction {held / tot:.3f}" if tot else "no KV samples")
