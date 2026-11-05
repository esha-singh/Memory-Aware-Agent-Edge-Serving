#!/usr/bin/env python3
"""Cell-by-cell hold vs release comparison. Usage: compare_modes.py <hold_sweep_dir> <release_sweep_dir>"""
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path


def cell(d: Path) -> dict | None:
    if not (d / "meta.json").exists() or '"wall_s"' not in (d / "meta.json").read_text():
        return None
    ev = [json.loads(l) for l in open(d / "events.jsonl")]
    sm = [json.loads(l) for l in open(d / "samples.jsonl")]
    wall = json.loads((d / "meta.json").read_text())["wall_s"]
    tasks = [e for e in ev if e["ev"] == "task_done"]
    ok = [e for e in ev if e["ev"] == "done" and not e["error"] and not e.get("orphan")]
    out = Counter(t["outcome"] for t in tasks)
    pre_tok = sum(e["prompt_tokens"] - e["cached_tokens"] for e in ok)
    return dict(
        done=out["done"], timeout=out["timeout"], wall=int(wall),
        p50=st.median(t["dur_s"] for t in tasks if t["outcome"] == "done"),
        reqs=len(ok),
        cache=sum(e["cached_tokens"] for e in ok) / max(1, sum(e["prompt_tokens"] for e in ok)),
        prefill_tok=pre_tok, gen_tok=sum(e["gen_tokens"] for e in ok),
        prefill_s=sum(e["prompt_ms"] for e in ok) / 1000, gen_s=sum(e["gen_ms"] for e in ok) / 1000,
        inflight=st.mean(s["inflight"] for s in sm), held=st.mean(s["held_slots"] for s in sm),
        idle_kv=sum(s.get("kv_held_tokens", 0) for s in sm) / max(1, sum(s.get("kv_cache_tokens", 0) for s in sm)),
    )


if __name__ == "__main__":
    hold_dir, rel_dir = Path(sys.argv[1]), Path(sys.argv[2])
    print(f"{'cell':9s} {'mode':7s} {'done':>4s} {'tmo':>4s} {'p50 s':>6s} {'reqs':>5s} {'cache':>6s} "
          f"{'prefill tok':>11s} {'prefill s':>9s} {'gen s':>6s} {'inflt':>5s} {'held':>5s} {'idleKV':>6s}")
    for h in sorted(hold_dir.iterdir()):
        if not h.is_dir() or not h.name.startswith("K"):
            continue
        r = rel_dir / h.name.replace("hold", "release")
        for mode, d in (("hold", h), ("release", r)):
            c = cell(d)
            if c is None:
                print(f"{h.name[:7]:9s} {mode:7s} (not finished)"); continue
            print(f"{h.name[:7]:9s} {mode:7s} {c['done']:4d} {c['timeout']:4d} {c['p50']:6.1f} {c['reqs']:5d} {c['cache']:6.2f} "
                  f"{c['prefill_tok']:11d} {c['prefill_s']:9.0f} {c['gen_s']:6.0f} {c['inflight']:5.2f} {c['held']:5.2f} {c['idle_kv']:6.2f}")
