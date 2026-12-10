#!/usr/bin/env python3
"""
Check that the online scorer (agentserve/score.py) gives the offline score (analysis/rescore.py)
on recorded cells: replays each cell's events.jsonl row by row through OnlineScorer and compares
every epoch with rescore.score_cell, at the layout speeds rescore.py uses for that set.

  check_online_score.py [results/stage1_4x4k results/stage1_8x32k ...]

Prints, per set, the cells checked, the share of epochs that match exactly, the largest epoch
difference and the largest run-total difference. Exit status 1 if a run total differs by more
than 1 percent.
"""
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "analysis"))
import rescore  # noqa: E402
from agentserve.score import OnlineScorer  # noqa: E402


def finished(cell):
    m = os.path.join(cell, "meta.json")
    return os.path.exists(m) and json.load(open(m)).get("wall_s")


def main(sets):
    bad = False
    for s in sets:
        cells = [c for c in sorted(glob.glob(os.path.join(s, "*"))) if os.path.isdir(c) and finished(c)]
        if not cells:
            continue
        pf, dc = rescore.layout_speeds(cells)
        n_ep = n_eq = 0
        worst_ep = worst_tot = 0.0
        for c in cells:
            ev = rescore.load(c)
            off = rescore.score_cell(ev, pf, dc)["epochs"]
            sc = OnlineScorer(pf, dc)
            for e in ev:
                sc.feed(e)
            on = [sc.epoch(k)["reward"] for k in range(len(off))]
            for a, b in zip(on, off):
                n_ep += 1
                n_eq += abs(a - b) < 1e-6
                worst_ep = max(worst_ep, abs(a - b))
            tot_on, tot_off = sum(on), sum(off)
            rel = abs(tot_on - tot_off) / max(1.0, abs(tot_off))
            worst_tot = max(worst_tot, rel)
            bad |= rel > 0.01
        print(f"{s}: {len(cells)} cells, prefill {pf:.0f} tok/s, decode {dc:.1f} tok/s; "
              f"{n_eq}/{n_ep} epochs identical, largest epoch difference {worst_ep:.2f}, "
              f"largest run-total difference {100 * worst_tot:.3f}%")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or [str(HERE / "results" / "stage1_4x4k"), str(HERE / "results" / "stage1_8x32k"),
                                     str(HERE / "results" / "stage1_followup")]))
