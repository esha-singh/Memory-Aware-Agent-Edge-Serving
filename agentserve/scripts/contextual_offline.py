#!/usr/bin/env python3
"""
Offline test of a contextual policy: can signals visible during a run pick the right setting on
a workload the model has never seen?

  contextual_offline.py [--arms small|all] [--context release|t1_l1_a2] [--out results/contextual_offline_s1.json]

Data: the seed 1 grid, 15 fixed settings per workload on one shared schedule. Each task gets the
per-task bandit's value (scripts/adaptivity_analysis.py) and is grouped by submit time into the
five fifths of the 600 s arrival window, so every (workload, fifth) row has one value per setting.

Context of a fifth, measured on one reference run (--context, default release) over the window
before the decision: the previous fifth, or the first 60 s for the first fifth.
  arrivals per minute, agent share of arrivals, mean announced tool delay, tool failures per tool
  call, agents submitted but not yet started at the decision, mean queue wait of dispatched steps.
In a live run the controller sees these on its own run, under whatever setting is in force; using
one reference run is the simplification of this test.

Target (--target): each setting's value minus the row mean, scaled by the row's spread across
settings (row) or by the workload's mean absolute advantage (workload), so workloads of different
scale weigh alike. The row scaling inflates fifths where all values are small.

Models, fitted on five workloads and tested on the sixth (leave one workload out):
  ridge   one linear model per setting, on standardised features
  knn     mean target of the 3 nearest training rows
  once    ridge on the first fifth's context only, one setting kept for the whole run
Baselines on the held-out workload: the best fixed setting in hindsight (the report's oracle),
the best single setting of the five training workloads (what one would deploy without context),
release, and the segment oracle (best setting in each fifth, which ignores carry-over).

Values are task values, not the report's score: they rank settings alike (rank agreement 0.80 to
0.97, 0.52 on bursty-chat) but on another scale. Switching between fifths in a live run carries
over queues the logs never show, so the test checks whether the signal is there, not the score.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import adaptivity_analysis as aa  # noqa: E402

MIXES = ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]
SMALL = ["t0_l0_anone", "t0_l1_a2", "t1_l1_a2", "t3_l1_a2", "t10_l1_a2", "t3_l0_anone", "tinf_l0_anone"]
FEATS = ["arrivals_per_min", "agent_share", "tool_delay_s", "tool_fail_rate", "agents_not_started", "queue_wait_s"]


def context(T, s):
    ev, t0 = T["ev"], T["t0"]
    seg = aa.ARRIVAL_S / aa.N_SEG
    lo, hi = (t0, t0 + 60.0) if s == 0 else (t0 + (s - 1) * seg, t0 + s * seg)
    win = [e for e in ev if lo <= e["t"] < hi]
    sub = [e for e in win if e["ev"] == "task_submit"]
    tools = [e for e in win if e["ev"] == "tool_start"]
    fails = [e for e in win if e["ev"] == "tool_fail"]
    disp = [e for e in win if e["ev"] == "dispatch"]
    return [
        len(sub) / ((hi - lo) / 60.0),
        np.mean([e.get("kind") == "agent" for e in sub]) if sub else 0.0,
        np.mean([e["delay"] for e in tools]) if tools else 0.0,
        len(fails) / max(1, len(tools)),
        float(aa.admission_wait(ev, t0, hi)),
        np.mean([e["queue_s"] for e in disp]) if disp else 0.0,
    ]


def load(arms, ref):
    speeds = json.loads((aa.HERE / "workloads" / "score_speeds.json").read_text())
    import glob
    import os
    rows = []          # (mix, fifth, x, values[arm])
    for mix in MIXES:
        T = {}
        cells = [c for d in ["stage1_4x4k", "stage1_8x32k", "stage1_followup"]
                 for c in glob.glob(str(aa.HERE / "results" / d / f"*_{mix}_threshold_s1_*"))]
        if True:   # one sorted pass over all grid sets, in run-name order (kNN breaks ties by row order)
            for c in sorted(cells, key=os.path.basename):
                meta = json.load(open(os.path.join(c, "meta.json")))
                if not meta.get("wall_s"):
                    continue
                pol = meta["policy"].replace("threshold_", "")
                if pol in arms or pol == ref:
                    sp = speeds[meta["mix_layout"]]
                    T[pol] = aa.task_values(c, sp["prefill_tps"], sp["decode_tps"])
        for s in range(aa.N_SEG):
            vals = {p: sum(v for k, v in T[p]["val"].items() if T[p]["seg"][k] == s) for p in arms}
            rows.append((mix, s, context(T[ref], s), vals))
    return rows


def ridge_fit(X, Y, lam=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y)


def main(a):
    arms = SMALL if a.arms == "small" else [f"t{t}_l{l}_a{x}" for t in ["0", "1", "3", "10", "inf"]
                                            for l, x in [("0", "none"), ("1", "none"), ("1", "2")]
                                            if not (l == "0" and x == "2")]
    arms = [p for p in arms if not p.endswith("_l0_a2")]
    rows = load(arms, a.context)
    X = np.array([r[2] for r in rows], float)
    V = np.array([[r[3][p] for p in arms] for r in rows], float)
    if a.target == "row":
        Y = (V - V.mean(1, keepdims=True)) / (V.std(1, keepdims=True) + 1.0)
    else:   # per workload: the row's advantage over its mean, on the workload's scale
        Y = V - V.mean(1, keepdims=True)
        for m in MIXES:
            i = np.array([r[0] == m for r in rows])
            Y[i] /= (np.abs(Y[i]).mean() + 1.0)
    mix_of = np.array([r[0] for r in rows])
    fifth = np.array([r[1] for r in rows])
    out, verdict = {}, []
    print(f"arms ({len(arms)}): {', '.join(arms)}; context from the {a.context} run; target scaled per {a.target}")
    print(f"{'held out':13s} {'oracle/fifth':>12s} {'best fixed':>18s} {'train single':>20s} {'release':>8s} "
          f"{'ridge':>8s} {'knn':>8s} {'once':>18s}   ridge picks")
    for m in MIXES:
        te, tr = mix_of == m, mix_of != m
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X - mu) / sd
        W = ridge_fit(Z[tr], Y[tr], a.ridge)
        pred = np.hstack([Z, np.ones((len(Z), 1))]) @ W
        # knn
        D = ((Z[te][:, None, :] - Z[tr][None, :, :]) ** 2).sum(-1)
        nn = np.argsort(D, 1)[:, :3]
        pk = Y[tr][nn].mean(1)
        # pick once from the first fifth
        first = te & (fifth == 0)
        once_arm = int(np.argmax(pred[first][0]))
        Vt = V[te]
        tot = Vt.sum(0)
        best = int(np.argmax(tot))
        single = int(np.argmax(Y[tr].sum(0)))
        rel = arms.index("t0_l0_anone")
        r_ridge = sum(Vt[i, int(np.argmax(pred[te][i]))] for i in range(len(Vt)))
        r_knn = sum(Vt[i, int(np.argmax(pk[i]))] for i in range(len(Vt)))
        r_once = tot[once_arm]
        orc = Vt.max(1).sum()
        picks = [arms[int(np.argmax(pred[te][i]))] for i in range(len(Vt))]
        mark = tot[best] - 0.1 * abs(tot[best])
        print(f"{m:13s} {orc:12.0f} {tot[best]:9.0f} {arms[best]:>8.8s} {tot[single]:9.0f} {arms[single]:>10.10s} "
              f"{tot[rel]:8.0f} {r_ridge:8.0f} {r_knn:8.0f} {r_once:8.0f} {arms[once_arm]:>9.9s}   {' '.join(p.replace('_anone', '').replace('_a2', 'a2') for p in picks)}")
        verdict.append((m, r_ridge >= mark, r_knn >= mark, r_once >= mark, r_ridge > tot[single], r_knn > tot[single]))
        out[m] = dict(oracle_per_fifth=orc, best_fixed=[arms[best], tot[best]], train_single=[arms[single], tot[single]],
                      release=tot[rel], ridge=r_ridge, knn=r_knn, once=[arms[once_arm], r_once], ridge_picks=picks,
                      mark_10pct=mark)
    print("\nwithin 10% of best fixed (ridge / knn / once), beats the training single setting (ridge / knn):")
    for m, a1, a2, a3, b1, b2 in verdict:
        print(f"  {m:13s} {'Y' if a1 else '-'} {'Y' if a2 else '-'} {'Y' if a3 else '-'}   {'Y' if b1 else '-'} {'Y' if b2 else '-'}")
    print(f"  totals: ridge {sum(v[1] for v in verdict)}/6, knn {sum(v[2] for v in verdict)}/6, once {sum(v[3] for v in verdict)}/6")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(arms=arms, context=a.context, features=FEATS, results=out), indent=1, default=float) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arms", choices=["small", "all"], default="small")
    p.add_argument("--context", default="t0_l0_anone")
    p.add_argument("--ridge", type=float, default=3.0)
    p.add_argument("--target", choices=["row", "workload"], default="row")
    p.add_argument("--out", default=str(HERE / "results" / "contextual_offline_s1.json"))
    main(p.parse_args())
