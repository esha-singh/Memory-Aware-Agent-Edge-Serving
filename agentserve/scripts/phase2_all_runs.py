"""Score every Phase 2 run, and the baseline runs it is compared with, at the frozen speeds.

Usage (from agentserve/):  ../.venv/bin/python scripts/phase2_all_runs.py
Writes results/phase2_all_runs.json: one row per run directory, finished or not. A run that
stopped or failed is listed with its status and is never scored as if complete."""
import glob
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "analysis"))
import rescore  # noqa: E402

SETS = ["stage1_4x4k", "stage1_8x32k", "baseline_s23", "phase2_pilot", "phase2_r2", "phase2_r3",
        "phase2_seeds", "phase2_agentix", "phase2_pertype", "phase2_long", "phase2_taskcredit",
        "phase2_realworld"]
CHAT = {"short-chat", "long-chat", "multi-turn-chat", "burst-chat"}
# Grid cells recorded after the Phase 1 report (seeds 2 and 3, and the 30th 8x32k cell) ship as their own set,
# results/stage1_followup, so that the Phase 1 figures still see exactly the cells they were made from. Here
# they are listed under the grid set of their layout, as they were when Phase 2 was analysed.
FOLLOWUP = {"stage1_4x4k": "K4_*", "stage1_8x32k": "K8_*"}


def status(name, meta):
    for tag in (".stopped", ".failed"):
        if tag in name:
            return name[name.index(tag) + 1:].split(".")[0].split("_")[0]
    return "complete" if meta.get("wall_s") else "unfinished"


def ctrl_summary(ev):
    rows = [e for e in ev if e.get("ev") == "ctrl"]
    if not rows:
        return None
    picks = {}
    for e in rows:
        a = e.get("arm_name", str(e.get("arm")))
        picks[a] = picks.get(a, 0) + 1
    over = [e.get("overhead_ms", 0) for e in rows]
    return dict(n=len(rows), picks=picks, overhead_ms_max=round(max(over), 2))


def main():
    sp = json.loads((HERE / "workloads" / "score_speeds.json").read_text())
    out = []
    for s in SETS:
        cells = glob.glob(str(HERE / "results" / s / "*"))
        if s in FOLLOWUP:
            cells += glob.glob(str(HERE / "results" / "stage1_followup" / FOLLOWUP[s]))
        for c in sorted(cells, key=os.path.basename):
            m = os.path.join(c, "meta.json")
            if not os.path.isdir(c) or not os.path.exists(m):
                continue
            meta = json.load(open(m))
            name = os.path.basename(c)
            row = dict(set=s, run=name, mix=meta.get("mix"), seed=meta.get("seed"),
                       mode=meta.get("mode"), policy=meta.get("policy"),
                       duration=meta.get("duration"), status=status(name, meta))
            if row["status"] == "complete":
                ev = rescore.load(c)
                lay = sp[meta["mix_layout"]]
                r = rescore.score_cell(ev, lay["prefill_tps"], lay["decode_tps"])
                T = r["types"]
                row.update(
                    R=r["R"], slow_pen=r["slow_pen"],
                    tasks=sum(d["n"] for d in T.values()),
                    chat_n=sum(d["n"] for a, d in T.items() if a in CHAT),
                    chat_ok=sum(d["chat_ok"] for a, d in T.items() if a in CHAT),
                    chat_to=sum(d["timeout"] for a, d in T.items() if a in CHAT),
                    agent_n=sum(d["n"] for a, d in T.items() if a not in CHAT),
                    agent_done=sum(d["done"] for a, d in T.items() if a not in CHAT),
                    agent_to=sum(d["timeout"] for a, d in T.items() if a not in CHAT),
                    steps=sum(d["steps_done"] for a, d in T.items() if a not in CHAT),
                    types=T, ctrl=ctrl_summary(ev))
            out.append(row)
    p = HERE / "results" / "phase2_all_runs.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} runs, {sum(r['status'] == 'complete' for r in out)} complete -> {p}")


if __name__ == "__main__":
    main()
