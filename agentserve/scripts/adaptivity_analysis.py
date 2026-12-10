#!/usr/bin/env python3
"""
What kind of adaptivity do the six workloads need? An offline analysis of the seed 1 grid.

  adaptivity_analysis.py [--out results/adaptivity_s1.json]

Every fixed setting of a workload ran the same task schedule, so the runs can be compared task
by task. Each task is given the value the per-task bandit credits (agentserve/controller.py):
agent steps done, or 1 for a chat answered within 15 s, -5 if it timed out, -max(0, slowdown - 3).
Tasks are grouped by submit time into the five fifths of the 600 s arrival window, the segment
boundaries of drifting and overload.

Printed per workload:
  - the rank agreement between task-value totals and the report's score (rescore.py), as a check
    that the task values measure the same thing
  - best fixed setting by task value
  - segment oracle: in each fifth, the best setting for the tasks submitted then, summed. This
    ignores carry-over (a setting's queue spills into the next fifth), so it is an optimistic bound
  - which setting wins each fifth and by how much over the best fixed setting there
  - signals per fifth, from the best fixed setting's run: arrivals per minute, agent share,
    agents waiting for admission at the end of the fifth, and how many of the fifth's tasks
    timed out under release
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
from agentserve.score import CHAT_TARGET_S, OnlineScorer  # noqa: E402

N_SEG, ARRIVAL_S = 5, 600.0


def task_values(cell, pf, dc):
    ev = rescore.load(cell)
    sc = OnlineScorer(pf, dc)
    sub, agent, steps, val, out = {}, {}, defaultdict(int), {}, {}
    for e in ev:
        sc.feed(e)
        x = e["ev"]
        if x == "task_submit":
            sub[e["task"]] = e["t"]
            agent[e["task"]] = e.get("kind") == "agent"
        elif x == "done" and not e.get("error") and not e.get("orphan") and agent.get(e.get("task")):
            steps[e["task"]] += 1
        elif x == "task_done" and e["task"] in sub:
            busy = max(0.0, e["dur_s"] - e.get("tool_wait_s", 0.0))
            ideal = sc._ideal(e["task"])
            sd = busy / ideal if ideal > 0 else 0.0
            if agent[e["task"]]:
                v = float(e.get("steps_done", steps[e["task"]]))
            else:
                v = 1.0 if e["outcome"] == "done" and busy <= CHAT_TARGET_S else 0.0
            to = e["outcome"] != "done"
            val[e["task"]] = v - 5.0 * to - max(0.0, sd - 3.0)
            out[e["task"]] = to
    t0 = min(sub.values())
    seg = {k: min(N_SEG - 1, int((t - t0) // (ARRIVAL_S / N_SEG))) for k, t in sub.items()}
    return dict(sub=sub, agent=agent, val=val, timeout=out, seg=seg, t0=t0, ev=ev)


def admission_wait(ev, t0, t):
    """Agents submitted by time t whose first step had not been dispatched by t."""
    first = {}
    subm = {}
    for e in ev:
        if e["ev"] == "task_submit" and e.get("kind") == "agent":
            subm[e["task"]] = e["t"]
        elif e["ev"] == "dispatch" and e.get("step") == 0 and e["task"] in subm and e["task"] not in first:
            first[e["task"]] = e["t"]
    return sum(1 for k, ts in subm.items() if ts <= t and first.get(k, 1e30) > t)


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(a):
    speeds = json.loads((HERE / "workloads" / "score_speeds.json").read_text())
    cells = defaultdict(dict)
    grid = [c for d in ["stage1_4x4k", "stage1_8x32k", "stage1_followup"] for c in glob.glob(str(HERE / "results" / d / "*"))]
    if True:   # one sorted pass over all grid sets, in run-name order
        for c in sorted(grid, key=os.path.basename):
            m = os.path.join(c, "meta.json")
            if not os.path.exists(m):
                continue
            meta = json.load(open(m))
            if meta.get("mode") != "threshold" or not meta.get("wall_s") or meta["seed"] != 1:
                continue
            cells[meta["mix"]][meta["policy"].replace("threshold_", "")] = (c, meta)
    # the chosen gate at seed 1, for reference
    gate = {}
    for c in glob.glob(str(HERE / "results" / "phase2_r3" / "*_gate_s1")) + glob.glob(str(HERE / "results" / "phase2_r3" / "*_gfx_x1_cg10_s1")):
        meta = json.load(open(c + "/meta.json"))
        if meta.get("wall_s") and "ducb" not in c:
            gate[meta["mix"]] = (c, meta)
    report = {}
    for mix in ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]:
        if mix not in cells:
            continue
        sp = speeds[next(iter(cells[mix].values()))[1]["mix_layout"]]
        T, R = {}, {}
        for pol, (c, meta) in sorted(cells[mix].items()):
            T[pol] = task_values(c, sp["prefill_tps"], sp["decode_tps"])
            R[pol] = rescore.score_cell(T[pol]["ev"], sp["prefill_tps"], sp["decode_tps"])["R"]
        if mix in gate:
            T["GATE"] = task_values(gate[mix][0], sp["prefill_tps"], sp["decode_tps"])
            R["GATE"] = rescore.score_cell(T["GATE"]["ev"], sp["prefill_tps"], sp["decode_tps"])["R"]
        pols = [p for p in T if p != "GATE"]
        seg_v = {p: [sum(v for k, v in T[p]["val"].items() if T[p]["seg"][k] == s) for s in range(N_SEG)] for p in T}
        tot = {p: sum(seg_v[p]) for p in T}
        best = max(pols, key=lambda p: tot[p])
        best_R = max(pols, key=lambda p: R[p])
        rho = rank_corr([tot[p] for p in pols], [R[p] for p in pols])
        win = [max(pols, key=lambda p: seg_v[p][s]) for s in range(N_SEG)]
        oracle = sum(seg_v[win[s]][s] for s in range(N_SEG))
        print(f"\n== {mix}  ({len(pols)} settings)  rank agreement task value vs score: {rho:.2f}")
        print(f"   best fixed by score: {best_R} ({R[best_R]}); by task value: {best} ({tot[best]:.0f})")
        print(f"   segment oracle {oracle:.0f}  vs best fixed {tot[best]:.0f}: gain {oracle - tot[best]:.0f} "
              f"({100 * (oracle - tot[best]) / abs(tot[best]):.0f}% of |best fixed|)")
        if "GATE" in T:
            print(f"   gate: task value {tot['GATE']:.0f}, score {R['GATE']}")
        # the same oracle on the report's own score: epochs grouped by when the score lands, the five
        # fifths of the arrival window plus the drain as a sixth segment
        EP = {p: np.array(rescore.score_cell(T[p]["ev"], sp["prefill_tps"], sp["decode_tps"])["epochs"], float) for p in pols}
        n_arr_ep = int(ARRIVAL_S // 30) // N_SEG
        def segs(x):
            return [x[i * n_arr_ep:(i + 1) * n_arr_ep].sum() for i in range(N_SEG)] + [x[N_SEG * n_arr_ep:].sum()]
        SE = {p: segs(EP[p]) for p in pols}
        ewin = [max(pols, key=lambda p: SE[p][i]) for i in range(N_SEG + 1)]
        eor = sum(SE[ewin[i]][i] for i in range(N_SEG + 1))
        print(f"   score oracle (by landing time) {eor:.0f} vs best fixed {R[best_R]}: gain {eor - R[best_R]:.0f}; "
              f"share of score in the drain under best fixed {SE[best_R][-1] / R[best_R]:.2f}")
        print("   score winners per fifth + drain: " + ", ".join(ewin))
        # signals from the best fixed setting's run and from release
        bt = T[best]
        rel = T.get("t0_l0_anone") or T.get("t0_l0")
        print("   fifth | winner        gain over best fixed | arrivals/min  agent share  agents waiting at end  release timeouts (share)")
        rows = []
        for s in range(N_SEG):
            ks = [k for k in bt["sub"] if bt["seg"][k] == s]
            n = len(ks)
            ag = sum(bt["agent"][k] for k in ks) / max(1, n)
            t_end = bt["t0"] + (s + 1) * ARRIVAL_S / N_SEG
            wait = admission_wait(bt["ev"], bt["t0"], t_end)
            rto = (sum(rel["timeout"].get(k, False) for k in ks) / max(1, n)) if rel else float("nan")
            g = seg_v[win[s]][s] - seg_v[best][s]
            print(f"   {s + 1}     | {win[s]:13s} {g:8.0f}            | {n / (ARRIVAL_S / N_SEG / 60):8.1f}   {ag:8.2f}   {wait:12d}            {rto:8.2f}")
            rows.append(dict(fifth=s + 1, winner=win[s], gain=round(g, 1), arrivals_per_min=round(n / 2, 1),
                             agent_share=round(ag, 2), agents_waiting_end=wait, release_timeout_share=round(rto, 2),
                             seg_values={p: round(seg_v[p][s], 1) for p in T}))
        report[mix] = dict(score_oracle=eor, score_winners=ewin, rank_agreement=rho, best_fixed_score=[best_R, R[best_R]], best_fixed_value=[best, tot[best]],
                           segment_oracle=oracle, gate_value=tot.get("GATE"), gate_score=R.get("GATE"), fifths=rows,
                           totals={p: round(tot[p], 1) for p in T}, scores=R)
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        print("\nwrote", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(HERE / "results" / "adaptivity_s1.json"))
    main(p.parse_args())
