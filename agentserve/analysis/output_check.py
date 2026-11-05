#!/usr/bin/env python3
"""
Output-length invariance check: generated tokens per request, by archetype, across runs.
Gains must not come from shorter outputs. Usage: output_check.py <run_dir>... (e.g. a hold cell and its release twin)
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def per_arch(run: Path):
    arch_of = {}
    gens = defaultdict(list)
    for line in open(run / "events.jsonl"):
        e = json.loads(line)
        if e["ev"] == "task_submit":
            arch_of[e["task"]] = e["arch"]
        elif e["ev"] == "done" and not e["error"] and not e.get("orphan"):
            gens[arch_of[e["task"]]].append(e["gen_tokens"])
    return {a: (len(v), st.mean(v), st.median(v)) for a, v in gens.items()}


runs = [Path(r) for r in sys.argv[1:]]
stats = [per_arch(r) for r in runs]
archs = sorted({a for s in stats for a in s})
print(f"{'archetype':20s} " + "  ".join(f"{r.name[:22]:>22s}" for r in runs))
print(f"{'':20s} " + "  ".join(f"{'n / mean / median':>22s}" for _ in runs))
for a in archs:
    cells = []
    for s in stats:
        n, m, md = s.get(a, (0, float("nan"), float("nan")))
        cells.append(f"{n:4d} / {m:6.1f} / {md:5.0f}")
    print(f"{a:20s} " + "  ".join(f"{c:>22s}" for c in cells))
