#!/usr/bin/env python3
"""
Stage 1, step 2: from the finished seed-1 grid, pick the three best configurations per
workload by the pre-registered epoch reward, add hold (tau inf) and release (tau 0), and run those
five at the extra seeds into the same set directory. sweep.py skips cells that already exist, so
seed 1 is never rerun.

  stage1_followup.py results/stage1_4x4k results/stage1_8x32k --seeds 2 3 [--dry-run]

Writes <set>/stage1_followup_plan.json with the selection and the seed-1 rewards it was based on.
Layout flags come from the cells' own meta (K, slots, rate); the server env file is .env.xl for
8x32k cells, none otherwise.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agentserve.reward import run_reward  # noqa: E402

HOLD = (float("inf"), 0.0, None)
RELEASE = (0.0, 0.0, None)


def knob_str(v, kind):
    if kind == "thr":
        return "inf" if v == float("inf") else f"{v:g}"
    if kind == "lane":
        return f"{v:g}"
    return "none" if v in (None, "none") else str(v)


def finished_cells(root: Path):
    for r in sorted(root.iterdir()):
        m = r / "meta.json"
        if not m.exists():
            continue
        meta = json.loads(m.read_text())
        if "wall_s" in meta:
            yield r, meta


def select(root: Path, top: int):
    by_mix = {}
    layout = {}
    for r, meta in finished_cells(root):
        if meta["seed"] != 1 or meta["mode"] != "threshold":
            continue
        ev = [json.loads(l) for l in (r / "events.jsonl").open()]
        rew = run_reward(ev)["reward"]
        cfg = (float(meta["threshold"]), float(meta["lane_share"]), meta.get("admit_limit"))
        by_mix.setdefault(meta["mix"], {})[cfg] = rew
        layout[meta["mix"]] = dict(K=meta["K"], slots=meta["slots"], rate=meta["rate"], mix_layout=meta.get("mix_layout"))
    plan = {}
    for mix, cfgs in sorted(by_mix.items()):
        ranked = sorted(cfgs.items(), key=lambda kv: kv[1], reverse=True)
        chosen = [c for c, _ in ranked[:top]]
        for extra in (HOLD, RELEASE):
            if extra not in chosen:
                chosen.append(extra)
        plan[mix] = dict(layout=layout[mix], n_seed1_configs=len(cfgs),
                         ranking=[dict(threshold=knob_str(c[0], "thr"), lane_share=knob_str(c[1], "lane"),
                                       admit_limit=knob_str(c[2], "adm"), reward=round(v, 2)) for c, v in ranked],
                         chosen=[dict(threshold=knob_str(c[0], "thr"), lane_share=knob_str(c[1], "lane"),
                                      admit_limit=knob_str(c[2], "adm"), seed1_reward=round(cfgs.get(c, float("nan")), 2))
                                 for c in chosen])
    return plan


def main(a):
    py = sys.executable
    for root in map(Path, a.sets):
        plan = select(root, a.top)
        (root / "stage1_followup_plan.json").write_text(json.dumps(plan, indent=1))
        for mix, p in plan.items():
            print(f"{root.name} {mix}: {p['n_seed1_configs']} seed-1 configs; chosen", [(c['threshold'], c['lane_share'], c['admit_limit']) for c in p["chosen"]])
            if p["n_seed1_configs"] < a.expect and not a.allow_partial:
                sys.exit(f"{root}/{mix}: only {p['n_seed1_configs']} of {a.expect} seed-1 configurations finished; refusing to select from a partial grid (use --allow-partial to override)")
        for mix, p in plan.items():
            lay = p["layout"]
            env = ["--env-file", ".env.xl"] if lay.get("mix_layout") == "8x32k" or lay["slots"] == 8 else []
            for c in p["chosen"]:
                cmd = [py, str(HERE / "sweep.py"), "--backend", a.backend, "--slots", str(lay["slots"]), "--K", str(lay["K"]),
                       "--rate", f"{lay['rate']:g}", "--mix", mix, "--mode", "threshold",
                       "--threshold", c["threshold"], "--lane-share", c["lane_share"], "--admit-limit", c["admit_limit"],
                       "--seeds", *map(str, a.seeds), "--duration", str(a.duration), "--task-timeout", str(a.task_timeout),
                       "--out", str(root), "--note", a.note, *env]
                if a.restart:
                    cmd.append("--restart")
                print(" ".join(cmd))
                if not a.dry_run:
                    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--expect", type=int, default=15, help="seed-1 configurations expected per mix")
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--backend", default="llama")
    ap.add_argument("--duration", type=float, default=600)
    ap.add_argument("--task-timeout", type=float, default=900)
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--note", default="stage 1 three-seed follow-up: top 3 per workload plus hold and release")
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
