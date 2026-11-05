#!/usr/bin/env python3
"""
Epoch rewards of one cell, or the stage 1 table of a sweep directory.

  epochs.py results/stage1/K4_r20_drifting_threshold_s1_t3          per-epoch rows and the total
  epochs.py results/stage1 [--min-seeds 3]                           per (mix, policy): mean reward over
                                                                     seeds, best fixed per mix, and the
                                                                     regret of every policy on every mix
The regret table is the stage 1 result: if the best policy differs by mix and every single policy
has large regret on some mix, no fixed configuration serves all workloads.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentserve.reward import EPOCH_S, epoch_outcomes, run_reward  # noqa: E402


def events_of(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "events.jsonl").open()]


def one(run: Path):
    ev = events_of(run)
    meta = json.loads((run / "meta.json").read_text())
    eps = pd.DataFrame(epoch_outcomes(ev)).drop(columns=["slowdown_by_type"])
    pd.set_option("display.width", 200)
    print(f"{run.name}: policy={meta.get('policy')} mix={meta['mix']} rate={meta['rate']} epoch={EPOCH_S:g}s")
    print(eps.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    tot = run_reward(ev)
    print("total:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tot.items()})


def table(root: Path, min_seeds: int = 1):
    """min_seeds: keep only (mix, policy) pairs with at least this many seeds, for the three-seed table."""
    rows = []
    for r in sorted(root.iterdir()):
        if not (r / "meta.json").exists():
            continue
        meta = json.loads((r / "meta.json").read_text())
        if "wall_s" not in meta:
            continue
        tot = run_reward(events_of(r))
        rows.append(dict(mix=meta["mix"], policy=meta.get("policy"), seed=meta["seed"], rate=meta["rate"], **tot))
    df = pd.DataFrame(rows)
    if df.empty:
        print("no finished cells under", root); return
    g = df.groupby(["mix", "policy"]).agg(reward=("reward", "mean"), reward_sd=("reward", "std"),
                                          steps=("steps", "mean"), chat_ok=("chat_ok", "mean"),
                                          timeouts=("timeouts", "mean"), slowdown=("slowdown_max", "mean"),
                                          seeds=("seed", "nunique")).reset_index()
    if min_seeds > 1:
        g = g[g.seeds >= min_seeds].reset_index(drop=True)
        if g.empty:
            print(f"no (mix, policy) pair with {min_seeds} seeds under", root); return
    best = g.loc[g.groupby("mix").reward.idxmax()].set_index("mix").reward
    g["regret"] = g.apply(lambda r: best[r.mix] - r.reward, axis=1)
    g["regret_pct"] = g.apply(lambda r: 100 * (best[r.mix] - r.reward) / abs(best[r.mix]) if best[r.mix] else float("nan"), axis=1)
    pd.set_option("display.width", 220)
    print(g.sort_values(["mix", "reward"], ascending=[True, False]).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\nbest fixed policy per mix:")
    print(g.loc[g.groupby("mix").reward.idxmax()][["mix", "policy", "reward"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print("\nworst regret of each policy over all mixes (a single configuration for every workload):")
    w = g.groupby("policy").regret_pct.max().sort_values()
    print(w.to_string(float_format=lambda x: f"{x:.1f}%"))
    out = root / ("stage1_table.csv" if min_seeds <= 1 else f"stage1_table_{min_seeds}seeds.csv")
    g.to_csv(out, index=False)
    print("\nwrote", out)


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    ms = int(sys.argv[sys.argv.index("--min-seeds") + 1]) if "--min-seeds" in sys.argv else 1
    p = Path(args[0])
    one(p) if (p / "meta.json").exists() else table(p, ms)
