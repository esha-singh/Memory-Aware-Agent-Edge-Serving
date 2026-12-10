#!/usr/bin/env python3
"""
Fit the backlog potential of Phase 2's reward shaping: V(s) = w . backlog(s), the score still to
come from backlog state s, with the features of OnlineScorer.backlog (agentserve/score.py).

  fit_value.py [--sets results/stage1_4x4k ...] [--seeds 1] [--ridge 1.0] [--out workloads/value_weights.json]

Each recorded Baseline 2 cell is replayed through OnlineScorer. At every epoch boundary k the
features are read and the target is the cell's score from epoch k to the end (rescore.py at the
frozen speeds). Ridge regression without an intercept, so V(empty system) = 0 and the shaping of
a run sums to zero. One weight vector per layout.

Checks printed per workload: whether the arrival-window score plus V at the end of the arrival
window ranks the fixed settings like their run totals (rank correlation), both with weights
fitted on all workloads of the layout and with the workload left out of the fit.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "analysis"))
import rescore  # noqa: E402
from agentserve.score import BACKLOG_FEATURES, OnlineScorer  # noqa: E402


def replay(cell, pf, dc, timeout_s):
    ev = rescore.load(cell)
    off = rescore.score_cell(ev, pf, dc)
    ep = np.array(off["epochs"], float)
    sc = OnlineScorer(pf, dc)
    F, k = [], 0
    t_last_submit = max(e["t"] for e in ev if e["ev"] == "task_submit")
    for e in ev:
        if sc.t0 is not None:
            while k <= len(ep) and e["t"] >= sc.t0 + k * sc.epoch_s:
                F.append(sc.backlog(sc.t0 + k * sc.epoch_s, timeout_s))
                k += 1
        sc.feed(e)
    while k <= len(ep):
        F.append(sc.backlog(sc.t0 + k * sc.epoch_s, timeout_s))
        k += 1
    rem = np.concatenate([np.cumsum(ep[::-1])[::-1], [0.0]])
    n_arr = int((t_last_submit - sc.t0) // sc.epoch_s) + 1
    return off["R"], ep, np.array(F, float), rem, n_arr


def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(a):
    speeds = json.loads((HERE / "workloads" / "score_speeds.json").read_text())
    data = defaultdict(lambda: defaultdict(dict))     # layout -> mix -> setting -> replay
    for d in a.sets:
        for c in sorted(glob.glob(os.path.join(d, "*"))):
            m = os.path.join(c, "meta.json")
            if not os.path.exists(m):
                continue
            meta = json.load(open(m))
            if meta.get("mode") != "threshold" or not meta.get("wall_s") or meta["seed"] not in a.seeds:
                continue
            sp = speeds[meta["mix_layout"]]
            data[meta["mix_layout"]][meta["mix"]][meta["policy"].replace("threshold_", "")] = \
                replay(c, sp["prefill_tps"], sp["decode_tps"], meta.get("task_timeout", 900))
    out = {"_note": "Backlog potential of Phase 2 reward shaping, fitted by scripts/fit_value.py on the "
                    f"seed {a.seeds} Baseline 2 grid at the frozen score speeds; V(s) = w . features(s), "
                    "the score still to come from backlog state s.", "features": BACKLOG_FEATURES}
    for lay, mixes in sorted(data.items()):
        def fit(names):
            X = np.vstack([r[2] for m in names for r in mixes[m].values()])
            y = np.concatenate([r[3] for m in names for r in mixes[m].values()])
            return ridge(X, y, a.ridge)
        w = fit(list(mixes))
        X = np.vstack([r[2] for m in mixes for r in mixes[m].values()])
        y = np.concatenate([r[3] for m in mixes for r in mixes[m].values()])
        r2 = 1 - ((y - X @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"{lay}: weights " + ", ".join(f"{f} {x:.1f}" for f, x in zip(BACKLOG_FEATURES, w)) + f"; R^2 {r2:.2f}")
        out[lay] = dict(weights=[round(float(x), 3) for x in w], r2=round(float(r2), 3),
                        cells=sum(len(v) for v in mixes.values()))
        for m in sorted(mixes):
            keys = sorted(mixes[m])
            tot = [mixes[m][k][0] for k in keys]
            res = []
            for tag, wv in [("all", w)] + ([("left out", fit([x for x in mixes if x != m]))] if len(mixes) > 1 else []):
                raw, shaped = [], []
                for k in keys:
                    R, ep, F, rem, n = mixes[m][k]
                    raw.append(ep[:n].sum())
                    shaped.append(ep[:n].sum() + F[n] @ wv - F[0] @ wv)
                res.append(f"{tag}: rho {rank_corr(shaped, tot):.2f} picks {keys[int(np.argmax(shaped))]}")
            raw_rho = rank_corr(raw, tot)
            print(f"  {m:13s} best {keys[int(np.argmax(tot))]:12s} unshaped rho {raw_rho:.2f} picks "
                  f"{keys[int(np.argmax(raw))]:12s} | " + " | ".join(res))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sets", nargs="+", default=[str(HERE / "results" / "stage1_4x4k"), str(HERE / "results" / "stage1_8x32k"),
                                                        str(HERE / "results" / "stage1_followup")])
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--ridge", type=float, default=1.0)
    p.add_argument("--out", default=None)
    main(p.parse_args())
