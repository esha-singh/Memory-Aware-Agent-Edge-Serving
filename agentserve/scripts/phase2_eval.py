#!/usr/bin/env python3
"""
Score Phase 2 cells against the baseline grid with the evaluation score at the frozen layout speeds
(workloads/score_speeds.json), and apply the success rule of the report (Appendix I).

  phase2_eval.py PHASE2_SET [PHASE2_SET ...] [--baseline results/stage1_4x4k results/stage1_8x32k] [--seeds 1]

For each workload with a Phase 2 cell: the controller's score; the best fixed setting in hindsight;
the best single setting (the one whose largest normalised gap over the four 4x4k workloads is
smallest, as in the report); release; hold. Then the success test per workload: within 10 percent
of the best fixed score (10 percent of its absolute value), and above the best single setting on
drifting and flaky-tools. Baseline scores are means over the given seeds.

Starvation (the third part of the rule): a task type is starved if its median slowdown exceeds 3
in more than a fifth of the epochs in which tasks of that type finished or timed out. Printed as
the worst type's share of such epochs, for the Phase 2 cell and for the best fixed setting.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "analysis"))
import rescore  # noqa: E402
sys.path.insert(0, str(HERE))
from agentserve.score import OnlineScorer  # noqa: E402


def starvation(ev, pf, dc):
    """Worst task type's share of its epochs with median slowdown above 3, and that type."""
    sc = OnlineScorer(pf, dc)
    for e in ev:
        sc.feed(e)
    over, n = defaultdict(int), defaultdict(int)
    for k in range(sc.last_epoch() + 1):
        for arch, med in sc.epoch(k)["slowdown_by_type"].items():
            n[arch] += 1
            over[arch] += med > 3
    if not n:
        return 0.0, None
    worst = max(n, key=lambda a: over[a] / n[a])
    return over[worst] / n[worst], worst

LAYOUT = {"4x4k": "4x4k", "8x32k": "8x32k"}
FOURK = ["bursty-chat", "drifting", "flaky-tools", "overload"]
MUST_BEAT_SINGLE = ["drifting", "flaky-tools"]


def cells(d):
    for c in sorted(glob.glob(os.path.join(d, "*"))):
        m = os.path.join(c, "meta.json")
        if os.path.isdir(c) and os.path.exists(m):
            meta = json.load(open(m))
            if meta.get("wall_s"):
                yield c, meta


def main(a):
    speeds = json.loads((HERE / "workloads" / "score_speeds.json").read_text())

    def score(c, meta):
        sp = speeds[meta["mix_layout"]]
        ev = rescore.load(c)
        r = rescore.score_cell(ev, sp["prefill_tps"], sp["decode_tps"])
        r["starve"] = starvation(ev, sp["prefill_tps"], sp["decode_tps"])
        return r

    base = defaultdict(lambda: defaultdict(list))     # mix -> cfg -> [R]
    base_starve = defaultdict(dict)                   # mix -> cfg -> worst-type share (last seed read)
    for d in a.baseline:
        for c, meta in cells(d):
            if meta.get("mode") == "threshold" and meta["seed"] in a.seeds:
                r = score(c, meta)
                k = meta["policy"].replace("threshold_", "")
                base[meta["mix"]][k].append(r["R"])
                base_starve[meta["mix"]][k] = r["starve"][0]
    mean = {m: {k: sum(v) / len(v) for k, v in d.items()} for m, d in base.items()}

    def gap(m, k):
        d = mean[m]
        hi, lo = max(d.values()), min(d.values())
        return (hi - d[k]) / (hi - lo) if hi > lo else 0.0

    cfgs = set.intersection(*(set(mean[m]) for m in FOURK if m in mean))
    single = min(cfgs, key=lambda k: max(gap(m, k) for m in FOURK if m in mean))

    rows = []
    for d in a.phase2:
        for c, meta in cells(d):
            m = meta["mix"]
            if m not in mean:
                continue
            r = score(c, meta)
            best_k = max(mean[m], key=mean[m].get)
            best = mean[m][best_k]
            within = r["R"] >= best - 0.10 * abs(best)
            beats = r["R"] > mean[m].get(single, float("-inf"))
            ctrl = [json.loads(l) for l in open(os.path.join(c, "events.jsonl")) if '"ev": "ctrl"' in l]
            use = defaultdict(int)
            for e in ctrl:
                use[e["arm_name"]] += 1
            rows.append(dict(cell=os.path.basename(c), mix=m, seed=meta["seed"], policy=meta["policy"], R=r["R"],
                             best_fixed=(best_k, round(best)), best_single=(single, round(mean[m].get(single, float("nan")))),
                             release=round(mean[m].get("t0_l0_anone", float("nan"))),
                             hold=round(mean[m].get("tinf_l0_anone", float("nan"))),
                             gap_to_best_pct=round(100 * (best - r["R"]) / abs(best), 1) if best else None,
                             within_10pct=within, beats_single=beats if m in MUST_BEAT_SINGLE else None,
                             decisions=len(ctrl), arm_use=dict(use),
                             starved_share=round(r["starve"][0], 2), starved_type=r["starve"][1],
                             starved=r["starve"][0] > 0.2,
                             best_fixed_starved_share=round(base_starve[m].get(best_k, float("nan")), 2),
                             overhead_ms_max=round(max((e["overhead_ms"] for e in ctrl), default=0), 2),
                             types={k: dict(done=v["done"], timeout=v["timeout"], slow_med=v["slow_med"])
                                    for k, v in r["types"].items()}))
    for x in rows:
        print(f"{x['cell']}: score {x['R']} | best fixed {x['best_fixed'][0]} {x['best_fixed'][1]} | "
              f"best single {x['best_single'][0]} {x['best_single'][1]} | release {x['release']} | hold {x['hold']} | "
              f"{x['gap_to_best_pct']}% below best fixed | within 10%: {x['within_10pct']} | "
              f"beats best single: {x['beats_single']} | starved share {x['starved_share']} ({x['starved_type']}; "
              f"best fixed {x['best_fixed_starved_share']}) | {x['decisions']} decisions {x['arm_use']}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(best_single=single, seeds=a.seeds, rows=rows), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase2", nargs="+")
    p.add_argument("--baseline", nargs="+", default=[str(HERE / "results" / "stage1_4x4k"), str(HERE / "results" / "stage1_8x32k"),
                                                          str(HERE / "results" / "stage1_followup")])
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--json", default=None)
    main(p.parse_args())
