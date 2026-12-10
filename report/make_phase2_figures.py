"""
Phase 2 figures, in the style of the Phase 1 figures (make_figures_v2.py).

    python report/make_phase2_figures.py                     # every figure, into report/figures_phase2/
    python report/make_phase2_figures.py --only fig_seeds    # one figure

Every number is read from agentserve/results: the recorded runs (data/unpack_results.sh) and the summaries
made by agentserve/scripts/phase2_all_runs.py, phase2_latency.py and adaptivity_analysis.py (also shipped in
data/results/phase2_summaries.tar.gz). Style: release orange, hold blue, the agent-limit settings in a violet
ramp by tau, the gate and the learning controllers aqua; seeds as hollow circles; curves with three seeds show
the mean and a band of one standard error. Scores are shown relative to the best fixed setting of each
workload, (score - best) / |best|: 0 is the best fixed setting, higher is better, and the success rule asks
for at least -10%.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="repository root")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "figures_phase2"))
ap.add_argument("--only", nargs="*")
args = ap.parse_args()
ROOT = Path(args.root)
AS = ROOT / "agentserve"
RES = AS / "results"
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(AS / "analysis"))
import rescore  # noqa: E402

SPEEDS = json.loads((AS / "workloads" / "score_speeds.json").read_text())

# ----------------------------------------------------------------------------- style (Phase 1)
INK, INK3 = "#000000", "#555555"
GRID, AXIS, SURF = "#e6e5e1", "#b8b7b2", "#ffffff"
REL, OURS, OFF, PASS = "#eb6834", "#1baf7a", "#a8a7a1", "#e3f4ec"
HOLD = "#2a78d6"                       # hold: the Phase 1 report's blue
FAIL = "#c8452c"
DRAIN, ARRIV = "#fffbeb", "#fbe7a7"     # pastel yellows: drain shading, arrivals
# release orange and hold blue as in Phase 1; the agent-limit settings (lambda 1, a 2) in a violet ramp by tau
ARM_COLOR = {"t0_l0_anone": REL, "t0_l1_a2": "#cdbdf1", "t1_l1_a2": "#9b7fe0",
             "t3_l1_a2": "#6a4ac2", "t10_l1_a2": "#3e2683"}
ARM_LABEL = {"t0_l0_anone": "release (FIFO)", "t0_l1_a2": r"$\tau$0 $\lambda$1 a2",
             "t1_l1_a2": r"$\tau$1 $\lambda$1 a2", "t3_l1_a2": r"$\tau$3 $\lambda$1 a2",
             "t10_l1_a2": r"$\tau$10 $\lambda$1 a2", "tinf_l0_anone": "hold",
             "t3_l0_anone": r"$\tau$3 $\lambda$0"}
ORDER = ["t0_l0_anone", "t0_l1_a2", "t1_l1_a2", "t3_l1_a2", "t10_l1_a2"]

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",   # Times-like, matches the report body
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5, "legend.handlelength": 1.2,
    "legend.handleheight": 0.8, "legend.borderaxespad": 0.2, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round", "text.color": INK, "axes.labelcolor": INK,
})
COL = 3.35    # column width of the two-column report (7 in text, 0.33 in gap)
FULL = 7.0


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("  wrote", name)


def t0_of(ev):
    return next((e["t"] for e in ev if e.get("ev") == "schedule"), min(e["t"] for e in ev if "t" in e))


def epochs(cell):
    ev = rescore.load(str(cell))
    lay = json.loads((Path(cell) / "meta.json").read_text())["mix_layout"]
    sp = SPEEDS[lay]
    return rescore.score_cell(ev, sp["prefill_tps"], sp["decode_tps"])["epochs"], ev


def ringed(ax, xs, ys, size=9):
    """Individual seeds: small hollow circles, as in the main results figure."""
    ax.scatter(xs, ys, s=size * 1.25, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=5)


# ----------------------------------------------------------------------------- data for fig_seeds / Table 2
def three_seed_scores():
    runs = json.loads((RES / "phase2_all_runs.json").read_text())
    vals = collections.defaultdict(dict)
    for r in runs:
        if r["status"] != "complete":
            continue
        if r["set"] in ("stage1_4x4k", "stage1_8x32k", "baseline_s23"):
            k = r["policy"].replace("threshold_", "")
        elif r["set"] == "phase2_seeds" or (r["set"] == "phase2_r3" and "ducb" not in r["run"]
                                             and r["run"].endswith(("_gate_s1", "gfx_x1_cg10_s1"))):
            k = "gate"
        else:
            continue
        vals[(r["mix"], k)].setdefault(r["seed"], r["R"])
    return {key: v for key, v in vals.items() if len(v) == 3}


MIX = ["flaky-tools", "drifting", "long-horizon", "gaming-trap", "overload", "bursty-chat"]


def relative_table():
    v3 = three_seed_scores()
    out = {}
    for m in MIX:
        means = {k: sum(s.values()) / 3 for (mm, k), s in v3.items() if mm == m}
        fixed = {k: x for k, x in means.items() if k != "gate"}
        bk = max(fixed, key=fixed.get)
        b = fixed[bk]
        rel = lambda x: 100 * (x - b) / abs(b)  # noqa: E731
        out[m] = dict(best=bk, best_score=b,
                      pol={k: (rel(means[k]), [rel(s) for s in v3[(m, k)].values()]) for k in means})
    return out


def pc(v):
    return "0" if abs(v) < 0.5 else f"{v:+.0f}%".replace("-", "\u2212")


def fig_seeds():
    """Main result: gate, FIFO and the best single setting relative to each workload's best fixed setting."""
    T = relative_table()
    pols = [("gate", "deadline gate (ours)", OURS), ("t0_l0_anone", "release (FIFO)", REL),
            ("t1_l1_a2", r"best single setting ($\tau$1 $\lambda$1 a2)", ARM_COLOR["t1_l1_a2"])]
    LO, HI = -100, 92
    h, gap = 0.25, 0.03
    fig, ax = plt.subplots(figsize=(FULL, 3.25))
    ax.axvspan(-10, 0, color=PASS, lw=0, zorder=0)
    ax.axvline(0, color=INK, lw=1.0, zorder=1)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    verdict = {}
    print("fig_seeds: workload, best fixed, gate / FIFO / best single (% vs best fixed)")
    for g, m in enumerate(MIX):
        row = T[m]
        print(f"  {m:13s} {row['best']:14s} {row['best_score']:8.0f}  " +
              "  ".join(f"{k}={row['pol'][k][0]:+.0f}%" for k, _, _ in pols if k in row["pol"]))
        for i, (k, lab, c) in enumerate(pols):
            y = g + (i - 1) * (h + gap)
            mean, seeds = row["pol"][k]
            ax.text(HI + 15, y, pc(mean) if abs(mean) >= 0.5 else "0", fontsize=6.8, va="center", ha="right",
                    color={"gate": "#13895e", "t0_l0_anone": "#c4501f"}.get(k, ARM_COLOR["t3_l1_a2"]), fontweight="bold",
                    clip_on=False)
            if abs(mean) < 0.5:          # this policy is the best fixed setting itself
                ax.plot([0, 0], [y - h / 2, y + h / 2], color=c, lw=3.2, solid_capstyle="butt", zorder=3)
                ax.text(1.5, y, "is the best fixed", fontsize=6.6, color=INK3, va="center", ha="left")
                continue
            clipped = mean < LO
            ax.barh(y, max(mean, LO), h, color=c, lw=0, zorder=2, label=lab if g == 0 else None)
            if clipped:                  # run off the left edge: arrow and the true value, no seeds
                ax.fill([LO, LO - 5, LO], [y - h / 2, y, y + h / 2], color=c, lw=0, zorder=3, clip_on=False)
                continue
            ins = [v for v in seeds if LO <= v <= HI]
            ax.scatter(ins, [y] * len(ins), s=11, facecolor="white", edgecolor=INK, lw=0.7, zorder=5)
        gate = row["pol"]["gate"][0]
        verdict[m] = gate >= -10
    ax.set_yticks(range(len(MIX)))
    ax.set_yticklabels([""] * len(MIX))
    for g, m in enumerate(MIX):
        ax.text(LO - 9, g - 0.12, m, fontsize=8, fontweight="bold", ha="right", va="center", clip_on=False)
        note = "best fixed: " + ARM_LABEL[T[m]["best"]].replace(" (FIFO)", "")
        if m == "bursty-chat":
            note += r", score $-54$"
        ax.text(LO - 9, g + 0.2, note, fontsize=6.8, color=INK3, ha="right", va="center", clip_on=False)
        ok = verdict[m]
        ax.text(HI + 21, g, "pass" if ok else "fail", fontsize=7.5, fontweight="bold", va="center", ha="left",
                color="#137a55" if ok else FAIL, clip_on=False)
    ax.text(HI + 15, -0.75, "mean", fontsize=7, color=INK3, va="center", ha="right", clip_on=False)
    ax.text(HI + 21, -0.75, "gate", fontsize=7, color=INK3, va="center", ha="left", clip_on=False)
    ax.set_ylim(len(MIX) - 0.5, -0.95)
    ax.set_xlim(LO - 6, HI)
    ticks = [-100, -80, -60, -40, -20, 0, 20, 40, 60, 80]
    ax.set_xticks(ticks)
    ax.set_xticklabels([pc(t) for t in ticks])
    ax.text(1.5, -0.75, "best fixed setting", fontsize=7, ha="left", va="center", color=INK)
    ax.text(-11, -0.75, "within 10%: pass", fontsize=6.8, ha="right", va="center", color="#137a55")
    ax.set_xlabel("score relative to the best fixed setting of each workload (higher is better)")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, columnspacing=1.6, handletextpad=0.5)
    save(fig, "fig_seeds")


# ----------------------------------------------------------------------------- Figure 4: delayed cost
def fig_delayed():
    """Cumulative score on drifting. Release and the limit: mean and standard error over seeds 1-3; hold: seed 1."""
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    ax.axvspan(10, 30, color=DRAIN, lw=0, zorder=0)
    ends = []
    for tag, lab, col, seeds in [("t0_l0", "release (FIFO)", REL, (1, 2, 3)),
                                 ("t1_l1_a2", r"$\tau$1 $\lambda$1 a2 (limit 2)", ARM_COLOR["t1_l1_a2"], (1, 2, 3)),
                                 ("tinf_l0", "hold (seed 1)", HOLD, (1,))]:
        rows = []
        for sd in seeds:
            p = cell_path("drifting", tag, sd) if tag != "tinf_l0" else RES / "stage1_4x4k" / "K4_r20_drifting_threshold_s1_tinf_l0"
            E, _ = epochs(p)
            c, cum = 0, []
            for e in E:
                c += e
                cum.append(c / 1000)
            rows.append(cum)
        m, se = mean_se(rows)
        xs = [0.5 * (i + 1) for i in range(len(m))]
        band(ax, xs, m, se, col, lw=1.6 if len(seeds) > 1 else 1.3)
        ends.append((xs[-1], m[-1], lab, col))
        print(f"  delayed {tag}: n={len(seeds)} final {m[-1]*1000:.0f} +- {se[-1]*1000:.0f}, at 10 min {m[19]*1000:.0f}")
    for x, y, lab, col in ends:
        ax.text(x + 0.4, y, lab, color=col, fontsize=7, va="center", ha="left", fontweight="bold")
    ax.text(10.4, ax.get_ylim()[0] * 0.92, "arrivals end,\ndrain", fontsize=6.8, color=INK3, va="bottom")
    ax.axhline(0, color=AXIS, lw=0.7)
    ax.set_xlim(0, max(e[0] for e in ends) + 0.2)
    ax.set_xlabel("minutes")
    ax.set_ylabel("cumulative score (thousands)")
    ax.set_title("Limit 2 leads until held-back agents time out")
    save(fig, "fig_delayed")


# ----------------------------------------------------------------------------- Figure 5: workday
def ctrl_segments(ev, t0):
    ctrl = [e for e in ev if e.get("ev") == "ctrl"]
    end = (max(e["t"] for e in ev if "t" in e) - t0) / 60
    segs = []
    for a, b in zip(ctrl, ctrl[1:] + [None]):
        x0 = (a["t"] - t0) / 60
        x1 = (b["t"] - t0) / 60 if b else end
        segs.append((x0, x1, a["arm_name"]))
    return segs, end


def fig_workday(seed=1):
    W = RES / "phase2_realworld"
    runs = [("release", "release (FIFO)", REL), ("t3_l1_a2", r"$\tau$3 $\lambda$1 a2 (fixed)", ARM_COLOR["t3_l1_a2"]),
            ("linucb", "LinUCB (ours)", OURS)]
    fig, axs = plt.subplots(3, 1, figsize=(COL, 3.25), sharex=True,
                            gridspec_kw={"height_ratios": [0.8, 0.3, 1.35], "hspace": 0.62})
    E_l, ev_l = epochs(W / f"K4_r20_workday_linucb_s{seed}")
    t0 = t0_of(ev_l)
    sub = [(e["t"] - t0) / 60 for e in ev_l if e.get("ev") == "task_submit"]
    n = [0] * 24
    for s in sub:
        if s < 120:
            n[int(s // 5)] += 1
    axs[0].stairs([v / 5 for v in n], [5 * i for i in range(25)], fill=True, color=ARRIV, lw=0)
    axs[0].stairs([v / 5 for v in n], [5 * i for i in range(25)], color="#e8c766", lw=0.8)
    axs[0].set_ylabel("arrivals\nper min")
    axs[0].set_title("(a) One real day of traffic, compressed to 2 h", fontsize=8)
    segs, end = ctrl_segments(ev_l, t0)
    for x0, x1, arm in segs:
        axs[1].add_patch(Rectangle((x0, 0), x1 - x0, 1, color=ARM_COLOR[arm], lw=0))
    axs[1].set_ylim(0, 1)
    axs[1].set_yticks([])
    axs[1].grid(False)
    axs[1].spines["left"].set_visible(False)
    axs[1].set_title("(b) Setting chosen by LinUCB", fontsize=8)
    axs[1].legend(handles=[Patch(color=ARM_COLOR[a], label=ARM_LABEL[a].replace(" (FIFO)", "")) for a in ORDER],
                  loc="upper left", bbox_to_anchor=(0, -0.05), ncol=5, fontsize=6.3, columnspacing=0.7,
                  handlelength=0.9, handletextpad=0.3)
    # (c) score per 10 min
    blk = 20
    print("  workday seed", seed)
    for tag, lab, col in runs:
        E, _ = epochs(W / f"K4_r20_workday_{tag}_s{seed}")
        y = [sum(E[i:i + blk]) / 1000 for i in range(0, len(E), blk)]
        xs = [10 * i + 5 for i in range(len(y))]
        axs[2].plot(xs, y, color=col, marker="o", ms=3, mec="white", mew=0.6, label=lab, zorder=3)
        print(f"    {tag}: total {sum(E):.0f}")
    axs[2].axhline(0, color=AXIS, lw=0.7)
    axs[2].axvspan(120, end, color=DRAIN, lw=0, zorder=0)
    axs[2].set_ylabel("score per 10 min\n(thousands)")
    axs[2].set_xlabel("minutes (arrivals end at 120)")
    axs[2].set_title("(c) Score per 10 minutes (higher is better)", fontsize=8, pad=4)
    axs[2].legend(loc="lower left", fontsize=6.8)
    axs[2].set_xlim(0, end)
    save(fig, "fig_workday")


# ----------------------------------------------------------------------------- Appendix: long drifting arms
def fig_long(seed=1):
    """Settings chosen over 2 h drifting: DUCB with window-score credit, DUCB and LinUCB with per-task credit."""
    L = RES / "phase2_long"
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.85), sharey=True, gridspec_kw={"wspace": 0.07})
    for ax, (tag, title) in zip(axs, [("bandit_epoch", "(a) DUCB, window score"),
                                      ("bandit_taskcredit", "(b) DUCB, per-task credit"),
                                      ("linucb", "(c) LinUCB, per-task credit")]):
        ev = rescore.load(str(L / f"K4_r20_drifting_{tag}_s{seed}"))
        t0 = t0_of(ev)
        segs, end = ctrl_segments(ev, t0)
        for x0, x1, arm in segs:
            y = ORDER.index(arm)
            ax.add_patch(Rectangle((x0, y - 0.34), x1 - x0, 0.68, color=ARM_COLOR[arm], lw=0))
        ax.axvline(120, color=INK3, lw=0.7, ls=(0, (3, 2)))
        ax.text(118, -0.62, "arrivals end", fontsize=6.5, color=INK3, va="bottom", ha="right")
        ax.set_xlim(0, end)
        ax.set_ylim(4.6, -0.6)
        ax.set_xticks([0, 30, 60, 90, 120])
        ax.set_title(title, pad=12)
        ax.set_xlabel("minutes")
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x")
        n = collections.Counter(arm for _, _, arm in segs)
        print(f"  long {tag} s{seed}: {len(segs)} decisions, release chosen {n['t0_l0_anone']}")
    axs[0].set_yticks(range(len(ORDER)))
    axs[0].set_yticklabels([ARM_LABEL[a] for a in ORDER])
    save(fig, "fig_long")


def fig_phase1():
    """Phase 1 grid, seed 1: chat p95, agents timed out and peak KV in use against tau, three families."""
    g = json.loads((RES / "phase1_grid_latency.json").read_text())
    taus = ["0", "1", "3", "10", "inf"]
    fams = [("_l0", r"$\lambda$0, no limit", REL), ("_l1", r"$\lambda$1, no limit", "#d0559a"),
            ("_l1_a2", r"$\lambda$1, agent limit $a$=2", ARM_COLOR["t3_l1_a2"])]
    rows = [("drifting", "drifting (4\u00d74k)", 4 * 4096), ("long-horizon", "long-horizon (8\u00d732k)", 8 * 32768)]
    cols = ["(a) Chat p95 completion time (s)", "(b) Agents timed out", "(c) Peak KV in use (% of slots)"]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.0), sharex=True, gridspec_kw={"hspace": 0.42, "wspace": 0.3})
    for i, (mix, lab, cap) in enumerate(rows):
        for suf, name, col in fams:
            cs = [g.get(f"{mix}|t{t}{suf}") for t in taus]
            ys = [[c["chat_p95"] for c in cs], [c["agent_to"] for c in cs],
                  [None if c.get("peak_kv_tokens") is None else 100 * c["peak_kv_tokens"] / cap for c in cs]]
            for j in range(3):
                xs = [k for k, y in enumerate(ys[j]) if y is not None]
                axes[i, j].plot(xs, [ys[j][k] for k in xs], color=col, marker="o", ms=4, mec="white", mew=0.7,
                                label=name if (i, j) == (0, 0) else None, zorder=3)
        axes[i, 0].text(-0.42, 0.5, lab, transform=axes[i, 0].transAxes, rotation=90, ha="center", va="center",
                        fontsize=8, fontweight="bold")
        for j in range(3):
            axes[i, j].set_ylim(0, None)
            if i == 0:
                axes[i, j].set_title(cols[j])
    for ax in axes[1]:
        ax.set_xticks(range(len(taus)))
        ax.set_xticklabels(["0\n(release)", "1", "3", "10", "\u221e\n(hold)"])
        ax.set_xlabel(r"retention threshold $\tau$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.08, 0.97), ncol=3,
               columnspacing=1.6, handletextpad=0.5)
    save(fig, "fig_phase1")


def fig_learning():
    """Learning Variant at three seeds: score relative to release (FIFO) at the same seed, 2 h drifting and workday."""
    runs = json.loads((RES / "phase2_all_runs.json").read_text())
    sc = collections.defaultdict(dict)
    for r in runs:
        if r["status"] != "complete" or r["set"] not in ("phase2_long", "phase2_realworld"):
            continue
        tag = r["run"].replace("K4_r20_drifting_", "").replace("K4_r20_workday_", "").rsplit("_s", 1)[0]
        sc[(r["mix"], tag)][r["seed"]] = r["R"]
    panels = [("drifting", "(a) 2 h drifting",
               [("linucb", "LinUCB", OURS), ("bandit_taskcredit", "DUCB", "#7fd3b4"),
                ("t1_l1_a2", r"$\tau$1 $\lambda$1 a2", ARM_COLOR["t1_l1_a2"])]),
              ("workday", "(b) Workday (real traffic)",
               [("linucb", "LinUCB", OURS), ("t3_l1_a2", r"$\tau$3 $\lambda$1 a2",
                                                ARM_COLOR["t3_l1_a2"])])]
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.0), sharey=True,
                            gridspec_kw={"width_ratios": [3, 2], "wspace": 0.08})
    for ax, (mix, title, pols) in zip(axs, panels):
        means = []
        rel = sc[(mix, "release")]
        ax.axhline(0, color=REL, lw=1.4, zorder=1)
        if mix == "drifting":
            ax.axhspan(-10, 0, color=PASS, lw=0, zorder=0)
        for i, (tag, lab, col) in enumerate(pols):
            v = sc[(mix, tag)]
            ys = [100 * (v[s] - rel[s]) / abs(rel[s]) for s in (1, 2, 3)]
            m = 100 * (sum(v.values()) - sum(rel.values())) / abs(sum(rel.values()))   # % of the three-seed means
            ax.bar(i, m, 0.62, color=col, lw=0, zorder=2)
            ringed(ax, [i] * 3, ys)
            means.append(m)
            print(f"  learning {mix} {tag}: per seed " + ", ".join(f"{y:+.1f}%" for y in ys) + f", mean {m:+.1f}%")
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels([f"{p[1]}\n{pc(m)}" for p, m in zip(pols, means)], fontsize=6.8)
        ax.set_xlim(-0.6, len(pols) - 0.4)
        ax.set_title(title, fontsize=8)
    axs[0].text(-0.55, 2, "release (FIFO)", color=REL, fontsize=6.5, va="bottom", fontweight="bold")
    axs[0].set_ylim(-95, 100)
    ticks = [-80, -40, 0, 40, 80]
    axs[0].set_yticks(ticks)
    axs[0].set_yticklabels([pc(t) for t in ticks])
    axs[0].set_ylabel("score vs. release, same seed")
    save(fig, "fig_learning")


# ----------------------------------------------------------------------------- helpers for multi-seed curves
def cell_path(mix, pol, seed):
    """Run directory of a baseline (pol 't0_l0' release, 't1_l1_a2') or the chosen gate ('gate') at a seed."""
    K = "K8_r10" if mix in ("long-horizon", "gaming-trap") else "K4_r20"
    lay = "stage1_8x32k" if K == "K8_r10" else "stage1_4x4k"
    if pol == "gate":
        c = [RES / "phase2_seeds" / f"{K}_{mix}_gate_s{seed}", RES / "phase2_r3" / f"{K}_{mix}_gfx_x1_cg10_s{seed}",
             RES / "phase2_r3" / f"{K}_{mix}_gate_s{seed}"]
    else:
        c = [RES / lay / f"{K}_{mix}_threshold_s{seed}_{pol}", RES / "stage1_followup" / f"{K}_{mix}_threshold_s{seed}_{pol}",
             RES / "baseline_s23" / f"{K}_{mix}_threshold_{pol}_s{seed}"]
    for p in c:
        if (p / "events.jsonl").exists():
            return p
    raise FileNotFoundError(f"{mix} {pol} s{seed}")


def mean_se(rows):
    """Pointwise mean and standard error over seeds (rows padded to equal length with their last value)."""
    n = max(len(r) for r in rows)
    rows = [list(r) + [r[-1]] * (n - len(r)) for r in rows]
    m = [sum(c) / len(c) for c in zip(*rows)]
    se = [(sum((x - mu) ** 2 for x in c) / (len(c) - 1)) ** 0.5 / len(c) ** 0.5 if len(c) > 1 else 0
          for c, mu in zip(zip(*rows), m)]
    return m, se


def band(ax, xs, m, se, color, label=None, lw=1.6, alpha=0.22):
    ax.fill_between(xs, [a - b for a, b in zip(m, se)], [a + b for a, b in zip(m, se)], color=color, alpha=alpha,
                    lw=0, zorder=2)
    ax.plot(xs, m, color=color, lw=lw, label=label, zorder=3)


def agent_counts(cell, step=10.0):
    """Agents running (started, not ended) and waiting for admission (submitted, not started), every step s."""
    ev = [json.loads(l) for l in open(Path(cell) / "events.jsonl")]
    t0 = t0_of(ev)
    agents, start, end = set(), {}, {}
    for e in ev:
        k = e.get("ev")
        if k == "task_submit" and e.get("kind") == "agent":
            agents.add(e["task"]); start.setdefault(e["task"], None); end[e["task"]] = None
            e_sub = e["t"] - t0
            start[e["task"]] = [e_sub, None]
        elif k == "dispatch" and e.get("task") in agents and start[e["task"]][1] is None:
            start[e["task"]][1] = e["t"] - t0
        elif k == "task_done" and e.get("task") in agents:
            end[e["task"]] = e["t"] - t0
    T = max(v for v in end.values() if v is not None)
    xs = [i * step for i in range(int(T // step) + 1)]
    run, wait = [], []
    for x in xs:
        r = w = 0
        for a in agents:
            sub, st_ = start[a]
            en = end[a] if end[a] is not None else T
            if sub <= x < en:
                if st_ is not None and st_ <= x:
                    r += 1
                else:
                    w += 1
        run.append(r); wait.append(w)
    return xs, run, wait


POL3 = [("t0_l0", "release (FIFO)", REL), ("t1_l1_a2", r"$\tau$1 $\lambda$1 a2 (best single)", ARM_COLOR["t1_l1_a2"]),
        ("gate", "deadline gate (ours)", OURS)]


def fig_admitted():
    """How the gate admits agents: running and waiting agents over time, mean +- SE over three seeds."""
    mixes = ["flaky-tools", "drifting", "overload"]
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 3.3), sharex=True, gridspec_kw={"hspace": 0.38, "wspace": 0.22})
    for j, mix in enumerate(mixes):
        for pol, lab, col in POL3:
            R_, W_ = [], []
            for sd in (1, 2, 3):
                xs, r, w = agent_counts(cell_path(mix, pol, sd))
                R_.append(r); W_.append(w)
            n = max(len(r) for r in R_)
            xm = [10 * i / 60 for i in range(n)]
            m, se = mean_se(R_)
            band(axs[0, j], xm, m, se, col, label=lab if j == 0 else None)
            m, se = mean_se(W_)
            band(axs[1, j], xm, m, se, col)
            print(f"  admitted {mix} {pol}: peak running {max(mean_se(R_)[0]):.1f}, peak waiting {max(mean_se(W_)[0]):.1f}")
        for i in (0, 1):
            axs[i, j].axvspan(10, 30, color=DRAIN, lw=0, zorder=0)
            axs[i, j].set_xlim(0, 25)
        axs[0, j].set_yscale("log")
        axs[0, j].set_ylim(1, 150)
        axs[0, j].set_yticks([1, 2, 5, 10, 20, 50, 100])
        axs[0, j].set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
        axs[0, j].minorticks_off()
        axs[1, j].set_ylim(0, None)
        axs[0, j].set_title(f"({'abc'[j]}) {mix}")
        axs[1, j].set_xlabel("minutes (arrivals end at 10)")
    axs[0, 0].set_ylabel("agents started,\nnot finished (log)")
    axs[1, 0].set_ylabel("agents not\nyet started")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.06, 0.975), ncol=3,
               columnspacing=1.6, handletextpad=0.5)
    save(fig, "fig_admitted")


def fig_longcum():
    """Cumulative score over 2 h drifting, mean +- SE over three seeds."""
    L = RES / "phase2_long"
    pols = [("release", "release (FIFO)", REL), ("linucb", "LinUCB, per-task credit", OURS),
            ("bandit_taskcredit", "DUCB, per-task credit", "#7fd3b4"),
            ("t1_l1_a2", r"$\tau$1 $\lambda$1 a2 (best single)", ARM_COLOR["t1_l1_a2"])]
    fig, ax = plt.subplots(figsize=(5.0, 2.4))
    ax.axvspan(120, 160, color=DRAIN, lw=0, zorder=0)
    ends = []
    for tag, lab, col in pols:
        rows = []
        for sd in (1, 2, 3):
            E, _ = epochs(L / f"K4_r20_drifting_{tag}_s{sd}")
            c, cum = 0, []
            for e in E:
                c += e
                cum.append(c / 1000)
            rows.append(cum)
        m, se = mean_se(rows)
        xs = [0.5 * (i + 1) for i in range(len(m))]
        band(ax, xs, m, se, col)
        ends.append((xs[-1], m[-1], lab, col))
        print(f"  longcum {tag}: final mean {m[-1]*1000:.0f} +- {se[-1]*1000:.0f}")
    placed = []
    for x, y, lab, col in sorted(ends, key=lambda e: -e[1]):      # top to bottom, keep labels 7k apart
        if placed and placed[-1] - y < 7:
            y = placed[-1] - 7
        placed.append(y)
        ax.text(x + 1, y, lab, color=col, fontsize=7, va="center", ha="left", fontweight="bold")
    ax.axhline(0, color=AXIS, lw=0.7)
    ax.text(121, -3, "arrivals end,\ndrain", fontsize=6.8, color=INK3, va="top")
    ax.set_xlim(0, max(e[0] for e in ends) + 0.5)
    ax.set_xlabel("minutes")
    ax.set_ylabel("cumulative score (thousands)")
    ax.set_title("2 h drifting: cumulative score, mean and standard error over three seeds")
    save(fig, "fig_longcum")


def fig_grid():
    """Phase 1 grid at seed 1, rescored: each setting relative to the best fixed setting of each workload."""
    runs = json.loads((RES / "phase2_all_runs.json").read_text())
    S1 = {}
    for r in runs:
        if r["set"].startswith("stage1") and r["seed"] == 1 and r["status"] == "complete":
            S1[(r["mix"], r["policy"].replace("threshold_", ""))] = r["R"]
    mixes = ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]
    taus = ["0", "1", "3", "10", "inf"]
    fams = [("_l0_anone", r"$\lambda$0"), ("_l1_anone", r"$\lambda$1"), ("_l1_a2", r"$\lambda$1 a2")]
    rows = [(f"t{t}{suf}", (r"$\tau$" + ("∞" if t == "inf" else t) + " " + fl)) for suf, fl in fams for t in taus]
    rows[0] = (rows[0][0], rows[0][1] + " (release)")
    rows[4] = (rows[4][0], rows[4][1] + " (hold)")
    import matplotlib.colors as mc
    cmap = mc.LinearSegmentedColormap.from_list("gap", ["#bfeadb", "#fdf6dc", "#fbe0b8", "#f5b9a2", "#e98f78"])
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    ax.grid(False)
    for j, m in enumerate(mixes):
        best = max(S1[(m, k)] for k, _ in rows)
        for i, (k, _) in enumerate(rows):
            v = 100 * (S1[(m, k)] - best) / abs(best)
            ax.add_patch(Rectangle((j, i), 1, 1, color=cmap(min(1.0, -v / 300)), lw=0))
            txt = "best" if abs(v) < 0.5 else ("−" + f"{abs(v):,.0f}%")
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=6.5,
                    fontweight="bold" if abs(v) < 0.5 else "normal")
    for i, (k, _) in enumerate(rows):
        if k == "t1_l1_a2":
            ax.add_patch(Rectangle((0, i), len(mixes), 1, fill=False, ec=ARM_COLOR["t3_l1_a2"], lw=1.4, zorder=5))
    for y in (5, 10):
        ax.axhline(y, color="white", lw=2.5)
    ax.set_xlim(0, len(mixes)); ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + 0.5 for j in range(len(mixes))]); ax.set_xticklabels(mixes, rotation=0, fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(rows))]); ax.set_yticklabels([r[1] for r in rows], fontsize=7)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0, len(rows) + 0.6, "Each cell: score relative to the best setting of that workload (seed 1). "
            "Boxed row: the best single setting.\nDarker red is worse, and the colour saturates at −300%.", fontsize=6.8, color=INK3, va="top")
    save(fig, "fig_grid")


def fig_adapt():
    """Segment oracle: best setting in each fifth of the arrival window, and its gain over the best fixed setting."""
    A = json.loads((RES / "adaptivity_s1.json").read_text())
    mixes = ["flaky-tools", "bursty-chat", "overload", "gaming-trap", "drifting", "long-horizon"]
    def short(k):
        t, l, a = k.split("_")
        t = "∞" if t == "tinf" else t[1:]
        return (r"$\tau$" + t + r" $\lambda$" + l[1:] + ("" if a == "anone" else " a2")) if k != "t0_l0_anone" else "release"
    def colour(k):
        if k == "t0_l0_anone":
            return REL
        if k.endswith("_a2"):
            return ARM_COLOR.get(k, ARM_COLOR["t10_l1_a2"]) if k in ARM_COLOR else "#3e2683"
        return "#f4b9d6" if "_l1_" in k else "#f8c9b4"
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    ax.grid(False)
    for i, m in enumerate(mixes):
        for f in A[m]["fifths"]:
            j = f["fifth"] - 1
            k = f["winner"]
            c = colour(k)
            ax.add_patch(Rectangle((j + 0.04, i + 0.08), 0.92, 0.84, color=c, lw=0))
            dark = k in ("t3_l1_a2", "t10_l1_a2", "t0_l0_anone") or (k.endswith("_a2") and k not in ARM_COLOR)
            ax.text(j + 0.5, i + 0.5, short(k), ha="center", va="center", fontsize=6.4,
                    color="white" if dark else INK)
        bf = A[m]["best_fixed_value"][1]; so = A[m]["segment_oracle"]
        g = 100 * (so - bf) / abs(bf)
        ax.text(5.15, i + 0.5, f"+{g:.0f}%", va="center", ha="left", fontsize=7, fontweight="bold")
    ax.text(5.15, -0.25, "gain", va="center", ha="left", fontsize=6.8, color=INK3)
    ax.set_xlim(0, 5.6); ax.set_ylim(len(mixes), -0.5)
    ax.set_xticks([j + 0.5 for j in range(5)]); ax.set_xticklabels([f"fifth {j+1}" for j in range(5)], fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks([i + 0.5 for i in range(len(mixes))]); ax.set_yticklabels(mixes, fontsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "fig_adapt")


def fig_latency():
    """Completion time per workload, p50 (filled) to p95 (open), chats and agents, three-seed means."""
    L = json.loads((RES / "phase2_latency.json").read_text())
    mixes = ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]
    pols = [("release", "release (FIFO)", REL), ("t1_l1_a2", r"$\tau$1 $\lambda$1 a2", ARM_COLOR["t1_l1_a2"]),
            ("gate", "deadline gate (ours)", OURS)]
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.7), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (kind, title) in zip(axs, [("chat", "(a) Chats: completion time"), ("agent", "(b) Agents: completion time")]):
        ax.grid(axis="y", visible=False); ax.grid(axis="x")
        for i, m in enumerate(mixes):
            for j, (p, lab, col) in enumerate(pols):
                y = i + (j - 1) * 0.24
                v = [L.get(f"{m}|{p}|{s}") for s in (1, 2, 3)]
                p50 = [x[f"{kind}_p50"] for x in v if x and x.get(f"{kind}_p50") is not None]
                p95 = [x[f"{kind}_p95"] for x in v if x and x.get(f"{kind}_p95") is not None]
                if not p50:
                    ax.text(5, y, "no agent finished", fontsize=6, color=INK3, va="center")
                    continue
                a, b = sum(p50) / len(p50), sum(p95) / len(p95)
                ax.plot([a, b], [y, y], color=col, lw=2.0, zorder=2, solid_capstyle="butt")
                ax.scatter([a], [y], s=16, color=col, zorder=3, lw=0, label=lab if i == 0 else None)
                ax.scatter([b], [y], s=16, facecolor="white", edgecolor=col, lw=1.2, zorder=3)
        ax.axvline(900, color=INK3, lw=0.7, ls=(0, (3, 2)))
        ax.text(895, -0.62, "timeout", fontsize=6.5, color=INK3, ha="right", va="bottom")
        ax.set_xlim(0, 960)
        ax.set_title(title)
        ax.set_xlabel("seconds, p50 (filled) to p95 (open), three-seed mean")
    axs[0].set_yticks(range(len(mixes))); axs[0].set_yticklabels(mixes)
    axs[0].set_ylim(len(mixes) - 0.5, -0.7)
    axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, columnspacing=1.6, handletextpad=0.4)
    save(fig, "fig_latency")


if __name__ == "__main__":
    for f in (fig_seeds, fig_delayed, fig_workday, fig_long, fig_phase1, fig_learning, fig_admitted, fig_longcum, fig_grid, fig_adapt, fig_latency):
        if not args.only or f.__name__ in args.only:
            f()
