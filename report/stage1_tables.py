#!/usr/bin/env python3
"""
Stage 1 table for the report, from whatever cells have finished.

  stage1_tables.py [--results ROOT] [--sets stage1_4x4k stage1_8x32k] [--seeds 1]

Reads every finished cell of the named sets, scores it with the pre-registered epoch reward, and
writes, per set:
  report/stage1_<set>_s<seeds>.tex   a tabular: one row per configuration, one column per workload,
                                     reward summed over the run (mean over the given seeds), best per
                                     workload in bold, last column the configuration's worst regret
  report/stage1_<set>_s<seeds>.md    the same table in Markdown
and report/stage1_status.json with the headline numbers (cells, best per workload, worst regret of
the best single configuration, regret of hold and release). The Markdown block between
<!-- stage1:<set>:start --> and <!-- stage1:<set>:end --> in PHASE1_REPORT.md is replaced if present.
The PDF picks the .tex up through \\input. Rerun after every batch of cells; nothing is hand-edited.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agentserve"))
from agentserve.reward import run_reward  # noqa: E402

TAUS = ["0", "1", "3", "10", "inf"]
LANES = [("0", "none"), ("1", "none"), ("1", "2")]


def knob(meta):
    t = meta["threshold"]
    t = "inf" if t in (float("inf"), "inf", "Infinity") or (isinstance(t, float) and math.isinf(t)) else f"{float(t):g}"
    lane = f"{float(meta['lane_share']):g}"
    adm = meta.get("admit_limit")
    adm = "none" if adm in (None, "none") else str(adm)
    return t, lane, adm


def label(cfg):
    t, lane, adm = cfg
    tau = r"$\infty$" if t == "inf" else t
    base = f"$\\tau$={tau}, $\\lambda$={lane}, $a$={adm}"
    if cfg == ("inf", "0", "none"):
        return base + " (hold)"
    if cfg == ("0", "0", "none"):
        return base + " (release)"
    return base


def label_md(cfg):
    t, lane, adm = cfg
    tau = "∞" if t == "inf" else t
    base = f"τ={tau}, λ={lane}, a={adm}"
    if cfg == ("inf", "0", "none"):
        return base + " (hold)"
    if cfg == ("0", "0", "none"):
        return base + " (release)"
    return base


def load(root: Path, seeds):
    cells = {}  # (mix, cfg) -> list of rewards
    n = 0
    if not root.exists():
        return cells, 0
    for r in sorted(root.iterdir()):
        m = r / "meta.json"
        if not m.exists():
            continue
        meta = json.loads(m.read_text())
        if "wall_s" not in meta or meta["mode"] != "threshold" or meta["seed"] not in seeds:
            continue
        ev = [json.loads(l) for l in (r / "events.jsonl").open()]
        cells.setdefault((meta["mix"], knob(meta)), []).append(run_reward(ev)["reward"])
        n += 1
    return cells, n


def build(set_name, root, seeds, out_dir, md_report):
    cells, n = load(root, seeds)
    if not cells:
        print(f"{set_name}: no finished cells"); return None
    mixes = sorted({m for m, _ in cells})
    cfgs = [(t, l, a) for (l, a) in LANES for t in TAUS]
    cfgs = [c for c in cfgs if any((m, c) in cells for m in mixes)]
    mean = {k: sum(v) / len(v) for k, v in cells.items()}
    best = {m: max(mean[(m, c)] for c in cfgs if (m, c) in mean) for m in mixes}

    def regret_pct(m, c):
        if (m, c) not in mean or not best[m]:
            return None
        return 100 * (best[m] - mean[(m, c)]) / abs(best[m])

    worst = {}
    for c in cfgs:
        rs = [regret_pct(m, c) for m in mixes]
        worst[c] = None if any(r is None for r in rs) else max(rs)
    # --- tex
    col = "@{}l" + "r" * len(mixes) + "r@{}"
    lines = [f"\\begin{{tabular}}{{{col}}}", "\\toprule",
             "configuration & " + " & ".join(mixes) + " & worst regret \\\\", "\\midrule"]
    for c in cfgs:
        row = [label(c)]
        for m in mixes:
            v = mean.get((m, c))
            if v is None:
                row.append("--")
            else:
                s = f"{v:,.0f}".replace(",", "\\,")
                row.append(f"\\textbf{{{s}}}" if v == best[m] else s)
        w = worst[c]
        row.append("--" if w is None else (f"{w:.0f}\\%" if w < 1000 else f"{w/1000:.1f}k\\%"))
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex = "\n".join(lines) + "\n"
    (out_dir / f"stage1_{set_name}_s{''.join(map(str, seeds))}.tex").write_text(tex)
    # --- md
    md = ["| configuration | " + " | ".join(mixes) + " | worst regret |", "| --- | " + " | ".join("---:" for _ in mixes) + " | ---: |"]
    for c in cfgs:
        row = [label_md(c)]
        for m in mixes:
            v = mean.get((m, c))
            row.append("—" if v is None else (f"**{v:,.0f}**" if v == best[m] else f"{v:,.0f}"))
        w = worst[c]
        row.append("—" if w is None else (f"{w:.0f}%" if w < 1000 else f"{w/1000:.1f}k%"))
        md.append("| " + " | ".join(row) + " |")
    md_text = "\n".join(md) + "\n"
    (out_dir / f"stage1_{set_name}_s{''.join(map(str, seeds))}.md").write_text(md_text)
    if md_report.exists():
        s = md_report.read_text()
        a, b = f"<!-- stage1:{set_name}:start -->", f"<!-- stage1:{set_name}:end -->"
        if a in s and b in s:
            pre, rest = s.split(a, 1); _, post = rest.split(b, 1)
            md_report.write_text(pre + a + "\n" + md_text + b + post)
    # --- status
    complete = [c for c in cfgs if all((m, c) in mean for m in mixes)]
    single = min(complete, key=lambda c: worst[c]) if complete else None
    status = dict(set=set_name, seeds=seeds, cells=n, mixes=mixes, configurations=len(cfgs),
                  best={m: dict(cfg=label_md(max(cfgs, key=lambda c: mean.get((m, c), -1e18))), reward=round(best[m], 1)) for m in mixes},
                  hold_regret_pct={m: (None if regret_pct(m, ("inf", "0", "none")) is None else round(regret_pct(m, ("inf", "0", "none")), 1)) for m in mixes},
                  release_regret_pct={m: (None if regret_pct(m, ("0", "0", "none")) is None else round(regret_pct(m, ("0", "0", "none")), 1)) for m in mixes},
                  best_single=None if single is None else dict(cfg=label_md(single), worst_regret_pct=round(worst[single], 1)))
    print(json.dumps(status, indent=1))
    return status


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE.parent / "agentserve" / "results"))
    ap.add_argument("--sets", nargs="+", default=["stage1_4x4k", "stage1_8x32k"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    out = {}
    for s in a.sets:
        st = build(s, Path(a.results) / s, a.seeds, HERE, HERE.parent / "PHASE1_REPORT.md")
        if st:
            out[s] = st
    (HERE / "stage1_status.json").write_text(json.dumps(out, indent=1))
