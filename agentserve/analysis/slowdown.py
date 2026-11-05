#!/usr/bin/env python3
"""Per-archetype median task duration in a light run vs loaded runs. Usage: slowdown.py <light_run> <run>..."""
import json
import statistics as st
import sys
from collections import defaultdict


def p50(d):
    g = defaultdict(list)
    for line in open(d + "/events.jsonl"):
        e = json.loads(line)
        if e["ev"] == "task_done" and e["outcome"] == "done":
            g[e["arch"]].append(e["dur_s"])
    return {k: st.median(v) for k, v in g.items()}


light, runs = sys.argv[1], sys.argv[2:]
a = p50(light)
names = [r.rstrip("/").split("/")[-1] for r in runs]
print(f"{'archetype':20s} {'light':>8s}  " + "  ".join(f"{n[:12]:>12s}" for n in names))
for k in sorted(a):
    row = [p50(r).get(k, float("nan")) for r in runs]
    print(f"{k:20s} {a[k]:7.1f}s  " + "  ".join(f"{v:11.1f}s" for v in row)
          + f"   slowdown vs light: " + " ".join(f"{v / a[k]:.1f}x" for v in row))
