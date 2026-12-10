"""
Figures for the restructured Phase 1 report (phase1_v2.tex), regenerated from the raw cells.

    python report/make_figures_v2.py [--results agentserve/results] [--out report/figures_v2]

Every number drawn here is read from agentserve/results/<set>/<cell>/{events,samples,meta}.
The script also prints the numbers quoted in the report text, so text and figures share one source.
Style: one categorical order (hold blue, release orange, third setting aqua), recessive grid,
seeds as ringed dots behind the median bar or line, direct labels where they do not collide.
"""
import argparse
import collections
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agentserve" / "analysis"))
import rescore  # noqa: E402  corrected stage 1 scoring (Appendix D)

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(HERE.parent / "agentserve" / "results"))
ap.add_argument("--out", default=str(HERE / "figures_v2"))
ap.add_argument("--only", nargs="*", default=None, help="figure function names to run")
args = ap.parse_args()
R = Path(args.results)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- style
INK, INK2, INK3 = "#000000", "#000000", "#000000"   # all text black, as in the paper body
GRID, AXIS, SURF = "#e6e5e1", "#b8b7b2", "#ffffff"
HOLD, REL, THIRD, OFF = "#2a78d6", "#eb6834", "#1baf7a", "#a9cbf2"   # OFF: hold with cache off, a faded hold
BLUE_RAMP = ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

from matplotlib import font_manager as _fm
for _f in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf", "lmroman10-bolditalic.otf"):
    _p = Path("/usr/share/texmf/fonts/opentype/public/lm") / _f
    if _p.exists():
        _fm.fontManager.addfont(str(_p))
plt.rcParams.update({
    "font.family": ["Latin Modern Roman", "DejaVu Serif"], "mathtext.fontset": "cm", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 6, "axes.labelsize": 8.5, "axes.labelcolor": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8, "legend.handlelength": 1.2,
    "legend.handleheight": 0.8, "legend.borderaxespad": 0.2, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42,
    "text.color": INK, "axes.facecolor": SURF, "figure.facecolor": SURF, "lines.linewidth": 1.8,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
})
W1 = 6.5   # full text width in inches


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  wrote {name}")


def note(ax, text, x=0.0, y=1.0, **kw):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=7.5, color=INK3, va="bottom", ha="left", **kw)


# ----------------------------------------------------------------------------- loading
_cache = {}


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def med(v):
    v = [x for x in v if x == x]
    return st.median(v) if v else float("nan")


def cell(run):
    run = Path(run)
    if run in _cache:
        return _cache[run]
    ev = [json.loads(l) for l in open(run / "events.jsonl")]
    sm = [json.loads(l) for l in open(run / "samples.jsonl")]
    meta = json.loads((run / "meta.json").read_text())
    tasks = [e for e in ev if e["ev"] == "task_done"]
    reqs = [e for e in ev if e["ev"] == "done" and not e.get("error")]
    disp = [e for e in ev if e["ev"] == "dispatch"]
    t0 = next((e["t"] for e in ev if e["ev"] == "schedule"), min(e["t"] for e in ev))
    oc = collections.Counter(t["outcome"] for t in tasks)
    by_arch = collections.defaultdict(collections.Counter)
    dur_arch = collections.defaultdict(list)
    for t in tasks:
        by_arch[t["arch"]][t["outcome"]] += 1
        if t["outcome"] == "done":
            dur_arch[t["arch"]].append(t["dur_s"] - (t.get("tool_wait_s", 0) if "chat" in t["arch"] else 0))
    done = [t for t in tasks if t["outcome"] == "done"]
    held = sum(s.get("kv_held_tokens") or 0 for s in sm)
    used = sum(s.get("kv_cache_tokens") or 0 for s in sm)
    slots, ctx = meta.get("slots") or meta["K"], None
    q = [d["queue_s"] for d in disp]
    c = dict(
        meta=meta, n=len(tasks), done=oc.get("done", 0), timeout=oc.get("timeout", 0),
        errors=oc.get("error", 0) + oc.get("overflow", 0),
        wall=meta.get("wall_s"), duration=meta["duration"],
        queue_p50=med(q), queue_p99=pct(q, 0.99),
        task_p50=med([t["dur_s"] for t in done]), task_p99=pct([t["dur_s"] for t in done], 0.99),
        chat_p50=med([t["dur_s"] - t.get("tool_wait_s", 0) for t in done if "chat" in t["arch"]]),
        cache=sum(r["cached_tokens"] for r in reqs) / max(1, sum(r["prompt_tokens"] for r in reqs)),
        idle_kv=held / used if used else float("nan"),
        peak_rss=max((s.get("mem_rss_bytes") or 0) for s in sm) / 2**30,
        mem_limit=max((s.get("mem_limit_bytes") or 0) for s in sm) / 2**30,
        by_arch=by_arch, dur_arch=dur_arch,
        steps_arch={a: sum(t["steps_done"] for t in tasks if t["arch"] == a) for a in by_arch},
        done_times=sorted(t["t"] - t0 for t in done),
        series=[(s["t"] - t0, s["inflight"], s["held_slots"], s["qlen"]) for s in sm],
        prefill_tok=sum(r["prompt_tokens"] - r["cached_tokens"] for r in reqs),
    )
    _cache[run] = c
    return c


def cells(root, pattern):
    root = Path(root)
    runs = [p for p in sorted(root.glob(pattern)) if (p / "meta.json").exists()
            and json.loads((p / "meta.json").read_text()).get("wall_s")]
    no_samples = [p for p in runs if not (p / "samples.jsonl").exists()]
    if no_samples:      # runs copied without their 250 ms samples: usable for scores, not for memory figures
        print(f"  note: {len(no_samples)} finished runs in {root.name} have no samples.jsonl and are skipped here")
    return [cell(p) for p in runs if p not in no_samples]


def gather(dirs, pattern):
    out = []
    for d in dirs:
        out += cells(R / d, pattern)
    return out


# ----------------------------------------------------------------------------- drawing helpers
def dots(ax, x, vals, color, size=10):
    ax.scatter([x] * len(vals), vals, s=size, color=color, edgecolor="white", linewidth=0.7, zorder=4)


def grouped_bars(ax, groups, series, width=0.34, gap=0.04, seed_dots=True, label_values=False, fmt="{:.0f}"):
    """series: [(name, color, [[values per seed] per group])]; bar = median, dots = seeds."""
    n = len(series)
    for i, (name, color, per_group) in enumerate(series):
        for g, vals in enumerate(per_group):
            x = g + (i - (n - 1) / 2) * (width + gap)
            m = med(vals)
            ax.bar(x, m, width=width, color=color, linewidth=0, zorder=2, label=name if g == 0 else None)
            if seed_dots and len(vals) > 1:
                dots(ax, x, vals, "#ffffff", size=7)
                ax.scatter([x] * len(vals), vals, s=2.5, color=INK, zorder=5, linewidth=0)
            if label_values:
                ax.text(x, m, fmt.format(m), ha="center", va="bottom", fontsize=7.2, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)


def hgrouped_bars(ax, groups, series, height=0.34, gap=0.04, seed_dots=True):
    """Horizontal version: groups top to bottom, series stacked within a group in legend order."""
    n = len(series)
    for i, (name, color, per_group) in enumerate(series):
        for g, vals in enumerate(per_group):
            y = g + (i - (n - 1) / 2) * (height + gap)
            m = med(vals)
            ax.barh(y, m, height=height, color=color, linewidth=0, zorder=2, label=name if g == 0 else None)
            if seed_dots and len(vals) > 1:
                ax.scatter(vals, [y] * len(vals), s=7, color="#ffffff", edgecolor="white", linewidth=0.7, zorder=4)
                ax.scatter(vals, [y] * len(vals), s=2.5, color=INK, zorder=5, linewidth=0)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels(groups)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)


def legend_top(ax, ncol=4, **kw):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol, columnspacing=1.2, handletextpad=0.5, **kw)


# ============================================================================= figures
def fig_mechanism():
    """Timeline of one three-step agent under hold and release (illustrative, durations schematic)."""
    fig, axes = plt.subplots(2, 1, figsize=(W1, 1.65), sharex=True, gridspec_kw={"hspace": 0.9})
    hold = [("prefill", 1.0), ("decode", 1.4), ("tool", 2.4), ("prefill", 0.25), ("decode", 1.4),
            ("tool", 2.0), ("prefill", 0.25), ("decode", 1.4)]
    rel = [("prefill", 1.0), ("decode", 1.4), ("tool", 2.4), ("queue", 0.85), ("re-prefill", 1.3), ("decode", 1.4),
           ("tool", 2.0), ("queue", 0.85), ("re-prefill", 1.6), ("decode", 1.4)]
    col = {"prefill": "#86b6ef", "re-prefill": REL, "decode": HOLD, "tool": "#fdf0c4", "queue": "#f8c9b4"}
    txt = {"prefill": INK, "re-prefill": "#ffffff", "decode": "#ffffff", "tool": INK2, "queue": INK}
    name = {"tool": "tool wait", "queue": "queue"}
    for ax, segs, title, slot_note in (
            (axes[0], hold, "Hold: the slot stays with the agent through each tool wait",
             "slot occupied for the whole task and idle during tool waits, later steps prefill only new tokens"),
            (axes[1], rel, "Release: the slot is returned at each tool wait",
             "slot free during tool waits, but the next step queues again and re-prefills the whole context")):
        x = 0
        for kind, w in segs:
            ax.add_patch(Rectangle((x + 0.02, 0), w - 0.04, 1, color=col[kind], lw=0, zorder=2))
            if w >= 0.6:
                ax.text(x + w / 2, 0.5, name.get(kind, kind), ha="center", va="center", fontsize=7.2, color=txt[kind])
            x += w
        # slot occupancy bar
        x = 0
        for kind, w in segs:
            occupied = (ax is axes[0]) or kind not in ("tool", "queue")
            if occupied:
                ax.add_patch(Rectangle((x, 1.18), w, 0.16, color=INK2 if kind != "tool" else "#f0d78a", lw=0))
            x += w
        ax.text(-0.15, 1.26, "slot", ha="right", va="center", fontsize=7.2, color=INK2)
        ax.text(-0.15, 0.5, "agent", ha="right", va="center", fontsize=7.2, color=INK2)
        ax.set_title(title, pad=4)
        ax.text(0, -0.42, slot_note, fontsize=7.5, color=INK3, va="center")
        ax.set_ylim(-0.6, 1.45)
        ax.set_yticks([])
        ax.axis("off")
    axes[1].set_xlim(-1.0, 14.5)
    save(fig, "fig_mechanism")


def fig_memory():
    groups = [
        ("4×4k", gather(["sweep3", "sweep4", "sweep5", "sweep6", "sweep7_agent_fair", "sweep8_seeds", "sweep9_shift",
                         "sec55_host2/cacheon", "sec55_host2/cacheoff", "stage1_4x4k"], "K*")),
        ("8×2k", gather(["sweep10_mem8", "sweep11_growth"], "K*")),
        ("8×4k", cells(R / "slots8_a_host2", "K*")),
        ("4×16k", cells(R / "longctx_b600", "K*")),
        ("8×32k", gather(["longctx_xl600", "delay_xl600_host2", "stage1_8x32k"], "K*")),
    ]
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    print("memory: layout, runs, peak RSS min-max GiB, cap GiB")
    for i, (lab, cs) in enumerate(groups):
        ys = [c["peak_rss"] for c in cs]
        cap = max(c["mem_limit"] for c in cs)
        jit = [i + ((j * 0.6180339) % 1 - 0.5) * 0.36 for j in range(len(ys))]
        ax.scatter(jit, ys, s=9, color=HOLD, alpha=0.55, edgecolor="white", linewidth=0.4, zorder=3)
        ax.plot([i - 0.32, i + 0.32], [cap, cap], color=INK2, lw=1.1, zorder=2)
        ax.text(i, cap * 1.07, f"cgroup cap {cap:.0f} GiB", fontsize=7.2, color=INK2, va="bottom", ha="center")
        ax.text(i, min(ys) / 1.35, f"{len(cs)} runs\n{min(ys):.2f}–{max(ys):.2f} GiB", fontsize=7.2, color=INK2,
                ha="center", va="top")
        print(f"  {lab:6s} {len(cs):4d} {min(ys):.2f}-{max(ys):.2f} {cap:.0f}")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 24)
    ax.set_yticks([1, 2, 4, 8, 16])
    ax.set_yticklabels(["1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] + " slots" for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("peak container RSS (GiB, log scale)")
    save(fig, "fig_memory")


def fig_concurrency():
    fig, axes = plt.subplots(2, 3, figsize=(W1, 3.0), sharex=True, gridspec_kw={"hspace": 0.45, "wspace": 0.28})
    print("concurrency (sweep3/sweep4, seed 1): rate, mode, K -> done, queue p99")
    for j, rate in enumerate((20, 30, 40)):
        for mode, root, color in (("hold", "sweep3", HOLD), ("release", "sweep4", REL)):
            cs = [cell(R / root / f"K{k}_r{rate}_dev_{mode}_s1") for k in (1, 2, 3, 4)]
            ks = [c["meta"]["K"] for c in cs]
            axes[0][j].plot(ks, [c["done"] for c in cs], color=color, marker="o", ms=4.5, mec="white", mew=0.8,
                            label=mode)
            axes[1][j].plot(ks, [c["queue_p99"] for c in cs], color=color, marker="o", ms=4.5, mec="white", mew=0.8)
            print(f"  {rate} {mode:7s}", [(c['meta']['K'], c['done'], round(c['queue_p99'])) for c in cs])
        axes[0][j].set_title(f"({'abc'[j]}) {rate} arrivals per minute")
        axes[1][j].set_xlabel("concurrency cap K (4 slots)")
        axes[1][j].set_xticks([1, 2, 3, 4])
        axes[0][j].set_ylim(0, 125)
        axes[1][j].set_ylim(0, None)
    axes[0][0].set_ylabel("completed tasks")
    axes[1][0].set_ylabel("p99 queue wait (s)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.07, 0.985), ncol=2)
    for mode, root in (("hold", "sweep3"), ("release", "sweep4")):
        for k in (1, 4):
            ev = [json.loads(l) for l in open(R / root / f"K{k}_r30_dev_{mode}_s1" / "events.jsonl")]
            rq = [e for e in ev if e["ev"] == "done" and not e.get("error")]
            busy = sum(e["prompt_ms"] + e["gen_ms"] for e in rq) / 1000
            wall = json.loads((R / root / f"K{k}_r30_dev_{mode}_s1" / "meta.json").read_text())["wall_s"]
            print(f"  saturation 30/min {mode} K={k}: server-busy/wall {busy / wall:.2f}, prefill tokens "
                  f"{sum(e['prompt_tokens'] - e['cached_tokens'] for e in rq)}")
    save(fig, "fig_concurrency")


def fig_holdrel():
    spec = [("balanced\n20/min", "K4_r20_dev_%s_s?"), ("balanced\n30/min", "K4_r30_dev_%s_s?"),
            ("chat-heavy\n30/min", "K4_r30_heldout-chat_%s_s?"), ("agent-heavy\n20/min", "K4_r20_heldout-agent_%s_s?"),
            ("10× delay\n20/min", "K4_r20_dev_%s_s?_d10")]
    dirs = ["sweep3", "sweep4", "sweep5", "sweep6", "sweep8_seeds"]
    fig, axes = plt.subplots(2, 2, figsize=(W1, 3.7), gridspec_kw={"hspace": 0.55, "wspace": 0.12, "width_ratios": [1.25, 1]})
    (a0, a1), (a2, a3) = axes
    print("holdrel (4x4k, K=4): mix -> n seeds, hold/release done, q99, cache")
    data = {m: [gather(dirs, pat % m) for _, pat in spec] for m in ("hold", "release")}
    labs = [l.replace("\n", ", ") for l, _ in spec]
    hgrouped_bars(a0, labs, [("hold", HOLD, [[c["done"] for c in cs] for cs in data["hold"]]),
                             ("release", REL, [[c["done"] for c in cs] for cs in data["release"]])])
    hgrouped_bars(a1, labs, [("hold", HOLD, [[c["queue_p99"] for c in cs] for cs in data["hold"]]),
                             ("release", REL, [[c["queue_p99"] for c in cs] for cs in data["release"]])])
    a1.set_yticklabels([])
    for (lab, _), h, r in zip(spec, data["hold"], data["release"]):
        print(f"  {lab.replace(chr(10), ' '):24s} n={len(h)}/{len(r)} done {med([c['done'] for c in h]):.0f}/{med([c['done'] for c in r]):.0f}"
              f"  q99 {med([c['queue_p99'] for c in h]):.0f}/{med([c['queue_p99'] for c in r]):.0f}"
              f"  cache {med([c['cache'] for c in h]):.2f}/{med([c['cache'] for c in r]):.2f}")
    a0.set_xlabel("completed tasks")
    a0.set_title("(a) Completed tasks: hold finishes more")
    a1.set_xlabel("p99 queue wait (s)")
    a1.set_title("(b) Tail queue wait: release waits less")
    # (c) prefix cache: completed tasks and prefill work, repeat set
    s2, work = [], []
    for name, color, sub, mode in (("hold", HOLD, "cacheon", "hold"), ("hold, cache off", OFF, "cacheoff", "hold"),
                                   ("release", REL, "cacheon", "release")):
        cs_by_rate = [cells(R / "sec55_host2" / sub, f"K4_r{r}_dev_{mode}_s?") for r in (20, 30)]
        s2.append((name, color, [[c["done"] for c in cs] for cs in cs_by_rate]))
        work.append((name, [med([c["prefill_tok"] / max(1, c["done"]) for c in cs]) for cs in cs_by_rate]))
    grouped_bars(a2, ["balanced 20/min", "balanced 30/min"], s2, width=0.25, gap=0.03)
    print("  cache-off repeat (done): " + "; ".join(f"{n}: {[med(v) for v in pg]}" for n, _, pg in s2))
    print("  prefill tokens per completed task: " + "; ".join(f"{n}: {[round(v) for v in w]}" for n, w in work))
    a2.set_ylabel("completed tasks")
    a2.set_ylim(0, 112)
    a2.set_title("(c) Hold's gain is prefix reuse")
    a2.tick_params(axis="x", labelsize=7.5)
    # (d) tail completion time by task class at balanced 30/min
    groups = [("chat", ("short-chat", "long-chat", "multi-turn-chat")), ("agents", ("tool-agent", "coding-agent-small"))]
    xt, xl = [], []
    print("  task time p50/p99 at balanced 30/min (pooled over seeds):")
    for gi, (gname, archs) in enumerate(groups):
        for mi, (mode, color) in enumerate((("hold", HOLD), ("release", REL))):
            cs = gather(["sweep3", "sweep4", "sweep8_seeds"], f"K4_r30_dev_{mode}_s?")
            v = [d for c in cs for a in archs for d in c["dur_arch"].get(a, [])]
            p50, p99 = pct(v, 0.5), pct(v, 0.99)
            x = gi + (mi - 0.5) * 0.34
            a3.plot([x, x], [p50, p99], color=color, lw=2.2, solid_capstyle="butt", zorder=2)
            a3.scatter([x], [p50], s=26, color=color, edgecolor="white", linewidth=1, zorder=3,
                       label=mode if gi == 0 else None)
            a3.scatter([x], [p99], s=26, color="white", edgecolor=color, linewidth=1.4, zorder=3)
            a3.text(x + 0.07, p99, f"{p99:.0f}", fontsize=7.2, color=INK2, va="center")
            print(f"    {gname:6s} {mode:7s} n={len(v)} p50 {p50:.0f}s p99 {p99:.0f}s")
    a3.set_xticks([0, 1])
    a3.set_xticklabels(["chat tasks", "agent tasks"])
    a3.set_xlim(-0.6, 1.6)
    a3.set_ylabel("task completion time (s)")
    a3.set_title("(d) Task time at 30/min, p50 (filled) to p99 (open)")
    a3.set_ylim(0, 270)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (HOLD, OFF, REL)]
    fig.legend(handles, ["hold", "hold, prefix cache off", "release"], loc="upper left", ncol=3,
               bbox_to_anchor=(0.06, 1.02), columnspacing=1.6)
    fig.text(0.06, -0.01, "4×4k slots, K = 4, 180 s of arrivals. Bars: median over seeds (3 per bar, 2 for agent-heavy). "
             "dots: individual seeds. Balanced and the 10× delay case are the balanced mix.", fontsize=7.2, color=INK3)
    save(fig, "fig_holdrel")


def fig_crossover():
    def A(mode, sc):
        suf = "" if sc == 1 else f"_d{sc}"
        return gather(["sweep3", "sweep4", "sweep5", "sweep8_seeds"], f"K4_r20_dev_{mode}_s?{suf}")

    def XL(mode, sc):
        suf = "" if sc == 1 else f"_d{sc}"
        return cells(R / "delay_xl600_host2", f"K8_r8_long-context_{mode}_s?{suf}")

    fig, axes = plt.subplots(1, 3, figsize=(W1, 1.75), gridspec_kw={"wspace": 0.35})
    print("crossover: layout, mode, scale -> done (median, seeds); idle KV")
    for ax, fn, title, key, ylab in ((axes[0], A, "4×4k slots, balanced mix", "done", "completed tasks"),
                                     (axes[1], XL, "8×32k slots, long-agent mix", "agent_steps", "agent steps completed")):
        for mode, color in (("hold", HOLD), ("release", REL)):
            ys = []
            for i, sc in enumerate((1, 3, 10)):
                cs = fn(mode, sc)
                if key == "done":
                    vals = [c["done"] for c in cs]
                else:
                    vals = [c["steps_arch"].get("coding-agent-long", 0) for c in cs]
                ys.append(med(vals))
                ax.scatter([i] * len(vals), vals, s=8, color=color, alpha=0.45, linewidth=0, zorder=3)
                print(f"  {title[:5]} {mode:7s} {sc:2d}x  {med(vals):.0f}  {vals}")
            ax.plot(range(3), ys, color=color, marker="o", ms=5, mec="white", mew=0.9, zorder=4, label=mode)
            ax.text(2.12, ys[-1], mode, color=INK2, fontsize=7.5, va="center")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["1×", "3×", "10×"])
        ax.set_xlim(-0.25, 2.65)
        ax.set_xlabel("tool-delay scale")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="normal", color=INK2)
    for fn, lab, color, ls in ((A, "4×4k", HOLD, "-"), (XL, "8×32k", "#184f95", "--")):
        ys = [med([c["idle_kv"] for c in fn("hold", sc)]) for sc in (1, 3, 10)]
        print(f"  idle KV under hold {lab}: {[round(y, 2) for y in ys]}")
        axes[2].plot(range(3), ys, color=color, ls=ls, marker="o", ms=5, mec="white", mew=0.9, label=lab)
        axes[2].text(2.12, ys[-1], lab, color=INK2, fontsize=7.5, va="center")
    axes[2].set_xticks(range(3))
    axes[2].set_xticklabels(["1×", "3×", "10×"])
    axes[2].set_xlim(-0.25, 2.75)
    axes[2].set_ylim(0, 1)
    axes[2].set_xlabel("tool-delay scale")
    axes[2].set_ylabel("share of occupied KV held idle")
    axes[2].set_title("Idle KV under hold", fontweight="normal", color=INK2)
    save(fig, "fig_crossover")


def fig_longctx():
    spec = [("4×16k, K=1", R / "longctx_b600", "K1_r4"), ("4×16k, K=4", R / "longctx_b600", "K4_r4"),
            ("8×32k, K=2", R / "longctx_xl600", "K2_r8"), ("8×32k, K=8", R / "longctx_xl600", "K8_r8")]
    fig, axes = plt.subplots(1, 3, figsize=(W1, 2.2), gridspec_kw={"wspace": 0.38})
    s_steps, s_done, s_chat = [], [], []
    for mode, color in (("hold", HOLD), ("release", REL)):
        st_, dn, ch = [], [], []
        for lab, root, pre in spec:
            cs = cells(root, f"{pre}_long-context_{mode}_s?")
            st_.append([c["steps_arch"].get("coding-agent-long", 0) for c in cs])
            n = [c["by_arch"]["coding-agent-long"] for c in cs]
            dn.append([x["done"] / max(1, sum(x.values())) * 100 for x in n])
            ch.append([c["chat_p50"] for c in cs])
        s_steps.append((mode, color, st_)); s_done.append((mode, color, dn)); s_chat.append((mode, color, ch))
    print("longctx: layout -> hold/release agent steps, % long agents done, chat p50")
    for i, (lab, _, _) in enumerate(spec):
        print(f"  {lab:12s} steps {med(s_steps[0][2][i]):.0f}/{med(s_steps[1][2][i]):.0f}  done% {med(s_done[0][2][i]):.0f}/{med(s_done[1][2][i]):.0f}"
              f"  chat p50 {med(s_chat[0][2][i]):.0f}/{med(s_chat[1][2][i]):.0f}")
    labels = [l.replace(", ", "\n") for l, _, _ in spec]
    grouped_bars(axes[0], labels, s_steps, width=0.32)
    grouped_bars(axes[1], labels, s_done, width=0.32)
    grouped_bars(axes[2], labels, s_chat, width=0.32)
    axes[0].set_title("Agent steps completed")
    axes[1].set_title("Long agents finished (%)")
    axes[2].set_title("Chat completion time, p50 (s)")
    axes[1].set_ylim(0, 100)
    axes[2].set_yscale("log")
    axes[2].minorticks_off()
    axes[2].set_yticks([1, 10, 100, 1000])
    axes[2].set_yticklabels(["1", "10", "100", "1000"])
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=2, bbox_to_anchor=(0.06, 1.1),
               columnspacing=1.6)
    fig.text(0.06, -0.12, "Long-agent mix (half long coding agents, contexts to 26k tokens), 600 s of arrivals, "
             "900 s timeout, median of 3 seeds, dots = seeds.", fontsize=7.2, color=INK3)
    save(fig, "fig_longctx")


def fig_timeseries():
    fig, axes = plt.subplots(2, 2, figsize=(W1, 3.0), sharex="col", gridspec_kw={"hspace": 0.45, "wspace": 0.2})
    pairs = [("4×4k, balanced, 30/min", R / "sec55_host2" / "cacheon", "K4_r30_dev_%s_s1", 4),
             ("8×32k, long-agent, 8/min", R / "delay_xl600_host2", "K8_r8_long-context_%s_s1", 8)]
    for col, (title, root, pat, nslots) in enumerate(pairs):
        for row, mode in enumerate(("hold", "release")):
            c = cell(root / (pat % mode))
            t = [s_[0] for s_ in c["series"]]
            ax = axes[row][col]
            ax.fill_between(t, 0, [s_[2] for s_ in c["series"]], color=HOLD, alpha=0.35, lw=0, step="post",
                            label="slots reserved by a task (hold)")
            ax.plot(t, [s_[1] for s_ in c["series"]], color=INK2, lw=0.9, label="requests in flight")
            ax.plot(t, [s_[3] for s_ in c["series"]], color=REL, lw=1.1, label="queue length")
            ax.axhline(nslots, color=AXIS, lw=0.8, ls=(0, (3, 2)))
            ax.axvline(c["meta"]["duration"], color=INK3, lw=0.8)
            ax.set_title(f"{title} — {mode}", fontweight="normal", color=INK2)
            ax.set_ylim(0, None)
        axes[1][col].set_xlabel("time (s), vertical line = arrivals stop")
    axes[0][0].set_ylabel("count")
    axes[1][0].set_ylabel("count")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=3, bbox_to_anchor=(0.06, 1.03), columnspacing=1.6)
    save(fig, "fig_timeseries")


# ----------------------------------------------------------------------------- stage 1 grid
sys.path.insert(0, str(HERE.parent / "agentserve"))
from agentserve import reward as prereg  # noqa: E402  the pre-registered reward

MIXES = ["bursty-chat", "flaky-tools", "drifting", "overload", "long-horizon", "gaming-trap"]
CFG_ORDER = ["t0_l0_anone", "t1_l0_anone", "t3_l0_anone", "t10_l0_anone", "tinf_l0_anone",
             "t0_l1_anone", "t1_l1_anone", "t3_l1_anone", "t10_l1_anone", "tinf_l1_anone",
             "t0_l1_a2", "t1_l1_a2", "t3_l1_a2", "t10_l1_a2", "tinf_l1_a2"]


def cfg_label(c):
    t, l, a = c.split("_")
    t = {"t0": "0", "t1": "1", "t3": "3", "t10": "10", "tinf": "∞"}[t]
    lam = l[1:]
    adm = "–" if a == "anone" else a[1:]
    tag = {"t0_l0_anone": "  (release)", "tinf_l0_anone": "  (hold)"}.get(c, "")
    return f"τ={t}, λ={lam}, a={adm}{tag}"


_stage = None


def stage1():
    """Scores of every finished stage 1 cell: pre-registered, corrected, per-type counts, arrival-segment scores."""
    global _stage
    if _stage is not None:
        return _stage
    out = {}
    for s in ("stage1_4x4k", "stage1_8x32k"):
        cl = [c for c in sorted((R / s).glob("K*")) if json.loads((c / "meta.json").read_text()).get("wall_s")]
        pf, dc = rescore.layout_speeds([str(c) for c in cl])
        print(f"  {s}: {len(cl)} cells, layout speeds prefill {pf:.0f} tok/s, decode {dc:.1f} tok/s")
        for c in cl:
            m = json.loads((c / "meta.json").read_text())
            ev = rescore.load(str(c))
            cfg = m["policy"].replace("threshold_", "")
            pre = prereg.run_reward(ev)["reward"]
            cor = rescore.score_cell(ev, pf, dc)
            # segment scores: the run's 30 s windows grouped by the arrival segment they fall in, so they
            # add up to the run score exactly; the last segment also holds the drain after arrivals stop
            b = [0, 180, 300, 420, 540] if m["mix"] == "overload" else [0, 120, 240, 360, 480]
            segs = [0.0] * len(b)
            for k, r in enumerate(cor["epochs"]):
                segs[max(i for i, x in enumerate(b) if k * rescore.EPOCH_S >= x)] += r
            segs = [round(x) for x in segs]
            out[(m["mix"], cfg)] = dict(pre=pre, cor=cor["R"], types=cor["types"], segs=segs)
    _stage = out
    return out


def regret_matrix(key):
    S = stage1()
    M = []
    for c in CFG_ORDER:
        row = []
        for mx in MIXES:
            col = {cf: v[key] for (m, cf), v in S.items() if m == mx}
            if c not in col:
                row.append(None); continue
            b, w = max(col.values()), min(col.values())
            row.append((b - col[c]) / (b - w) if b > w else 0.0)
        M.append(row)
    return M


def fig_grid():
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    fig, ax0 = plt.subplots(1, 1, figsize=(W1 * 0.62, 3.9))
    for k, (ax, key, title) in enumerate(((ax0, "cor", ""),)):
        M = regret_matrix(key)
        print(f"  {key}: worst normalised regret per setting:",
              {cfg_label(c).split('  ')[0]: round(max(v for v in r if v is not None), 2) for c, r in zip(CFG_ORDER, M)})
        for i, row in enumerate(M):
            for j, v in enumerate(row):
                if v is None:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f4f3f0", edgecolor="white", lw=1.5,
                                           hatch="////", zorder=1))
                    continue
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(v), edgecolor="white", lw=1.5, zorder=1))
                ax.text(j, i, "best" if v == 0 else f"{v:.2f}", ha="center", va="center", fontsize=6.7,
                        color="white" if v > 0.55 else INK, fontweight="bold" if v == 0 else "normal")
        ax.set_xlim(-0.5, len(MIXES) - 0.5)
        ax.set_ylim(len(CFG_ORDER) - 0.5, -0.5)
        ax.set_xticks(range(len(MIXES)))
        ax.set_xticklabels([m.replace("-", "-\n", 1) if m in ("long-horizon", "gaming-trap", "bursty-chat", "flaky-tools") else m
                            for m in MIXES], fontsize=7.2)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(CFG_ORDER)))
        ax.set_yticklabels([cfg_label(c) for c in CFG_ORDER] if k == 0 else [], fontsize=7.2)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for y in (4.5, 9.5):
            ax.axhline(y, color="white", lw=4)
    fig.text(0.0, 0.035, "Cell = normalised gap on that workload: 0 is the best fixed setting, 1 the worst.\n"
             "Hatched: not run. Seed 1 only.", fontsize=7.2, color=INK3)
    save(fig, "fig_grid")


def fig_tradeoff():
    S = stage1()
    sets = [("release", "t0_l0_anone", REL), ("hold", "tinf_l0_anone", HOLD), ("τ=1, λ=1, a=2", "t1_l1_a2", THIRD)]
    cols = [("flaky-tools", "flaky-tool-agent"), ("drifting", "coding-agent-small"), ("overload", "coding-agent-small"),
            ("long-horizon", "long-horizon-agent"), ("bursty-chat", "tool-agent")]
    short = {"flaky-tool-agent": "flaky agents", "coding-agent-small": "coding agents", "tool-agent": "tool agents",
             "long-horizon-agent": "long agents"}
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.2), gridspec_kw={"wspace": 0.08})
    print("tradeoff: workload, agent type -> % finished per setting; short-chat median slowdown per setting")
    fin_s, slow_s = [], []
    for name, cfg, color in sets:
        fin, slow = [], []
        for mx, agent in cols:
            t = S[(mx, cfg)]["types"]
            fin.append([100 * t[agent]["done"] / t[agent]["n"]])
            slow.append([t["short-chat"]["slow_med"]])
        fin_s.append((name, color, fin)); slow_s.append((name, color, slow))
        print(f"  {name:14s} finished% {[round(v[0]) for v in fin]}  chat slowdown {[v[0] for v in slow]}")
    labels = [f"{mx}  ({short[ag]})" for mx, ag in cols]
    hgrouped_bars(axes[0], labels, fin_s, height=0.25, gap=0.03, seed_dots=False)
    hgrouped_bars(axes[1], labels, slow_s, height=0.25, gap=0.03, seed_dots=False)
    axes[1].set_yticklabels([])
    axes[0].set_xlim(0, 105)
    axes[0].set_xlabel("agents of that type that finish (%)")
    axes[0].set_title("(a) The workload's stressed agent type")
    axes[1].set_xscale("log")
    axes[1].minorticks_off()
    axes[1].set_xticks([0.5, 1, 3, 10, 30, 100])
    axes[1].set_xticklabels(["0.5", "1", "3", "10", "30", "100"])
    axes[1].set_xlim(0.4, 150)
    axes[1].axvline(3, color=INK3, lw=0.8, ls=(0, (3, 2)))
    axes[1].set_xlabel("short-chat median slowdown (log scale, 3 is penalty-free)")
    axes[1].set_title("(b) Chat on the same workload")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=3, bbox_to_anchor=(0.12, 1.06),
               columnspacing=1.6)
    save(fig, "fig_tradeoff")


def fig_switch():
    S = stage1()
    fig, axes = plt.subplots(1, 2, figsize=(W1, 2.0), gridspec_kw={"wspace": 0.85})
    specs = [("drifting", "(a) Drifting", ["1  mixed, 1× delay", "2  agent-heavy, 3× delay", "3  agent-heavy, 6× delay",
                                           "4  chat-heavy, 1× delay", "5  agent-heavy, 10× delay\n    + queue drain"]),
             ("overload", "(b) Overload", ["1  normal rate", "2  2.5× rate", "3  normal rate", "4  3× rate",
                                           "5  normal rate\n    + queue drain"])]
    print("switch: per time segment (windows grouped, sums to run score), release vs t1_l1_a2")
    for ax, (mx, title, labs) in zip(axes, specs):
        a_, b_ = S[(mx, "t0_l0_anone")]["segs"], S[(mx, "t1_l1_a2")]["segs"]
        assert abs(sum(a_) - S[(mx, "t0_l0_anone")]["cor"]) <= 3 and abs(sum(b_) - S[(mx, "t1_l1_a2")]["cor"]) <= 3
        d = [y - x for x, y in zip(a_, b_)]
        lim = max(abs(v) for v in d[:4]) * 1.9
        for j, v in enumerate(d):
            vv = max(-lim, min(lim, v))
            ax.barh(j, vv, height=0.55, color=THIRD if v > 0 else REL, lw=0, zorder=2)
            if vv != v:
                ax.text(vv * 0.97, j, f"{v:+.0f}", va="center", ha="left" if v < 0 else "right", fontsize=7.1,
                        color="white", fontweight="bold", zorder=3)
            else:
                off = lim * 0.04
                ax.text(v + (off if v > 0 else -off), j, f"{v:+.0f}", va="center", ha="left" if v > 0 else "right",
                        fontsize=7.1, color=INK2)
        ax.axvline(0, color=INK2, lw=0.8, zorder=3)
        ax.set_xlim(-lim, lim)
        ax.set_yticks(range(5))
        ax.set_yticklabels(labs, fontsize=7.4)
        ax.set_ylim(4.6, -0.5)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel("score difference (τ=1, λ=1, a=2 minus release)")
        best = max(v["cor"] for (m, c), v in S.items() if m == mx)
        sw = sum(max(x, y) for x, y in zip(a_, b_))
        print(f"  {mx}: release {a_} = {sum(a_)}  t1_l1_a2 {b_} = {sum(b_)}  "
              f"switch-with-hindsight {sw} vs best fixed {best}: {100 * (sw - best) / abs(best):.1f}%")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (THIRD, REL)]
    fig.legend(handles, ["τ=1, λ=1, a=2 better", "release better"], loc="upper left", ncol=2,
               bbox_to_anchor=(0.2, 1.1), columnspacing=1.6)
    save(fig, "fig_switch")


def table_stage1():
    """LaTeX table: best fixed setting per workload and the normalised gap of key settings."""
    S = stage1()
    def lab(c):
        t, l, a = c.split("_")
        t = {"t0": "0", "t1": "1", "t3": "3", "t10": "10", "tinf": "\\infty"}[t]
        a = "\\text{--}" if a == "anone" else a[1:]
        name = {"t0_l0_anone": " (release)", "tinf_l0_anone": " (hold)"}.get(c, "")
        return f"$\\tau{{=}}{t}, \\lambda{{=}}{l[1:]}, a{{=}}{a}$" + name
    rows = []
    for mx in MIXES:
        col = {cf: v for (m, cf), v in S.items() if m == mx}
        out = [mx, str(len(col))]
        for key in ("cor",):
            b = max(col, key=lambda c: col[c][key])
            out.append(lab(b) + " & " + f"{col[b][key]:,.0f}".replace(",", "\\,").replace("-", "$-$"))
        cb, cw = max(v["cor"] for v in col.values()), min(v["cor"] for v in col.values())
        for c in ("t0_l0_anone", "tinf_l0_anone", "t1_l1_a2"):
            out.append(f"{(cb - col[c]['cor']) / (cb - cw):.2f}" if c in col else "--")
        rows.append(" & ".join(out) + r" \\")
    body = "\n".join(rows)
    tex = r"""\begin{tabular}{@{}lr L{4.2cm}r rrr@{}}
\toprule
 & & \multicolumn{2}{c}{best fixed setting} & \multicolumn{3}{c}{normalised gap} \\
\cmidrule(lr){3-4}\cmidrule(l){5-7}
workload & runs & setting & score & release & hold & $\tau{=}1,\lambda{=}1,a{=}2$ \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}"""
    (HERE / "stage1_summary_v2.tex").write_text(tex)
    print(body)


def fig_load():
    """Performance curves against arrival rate: completed tasks, completion time, server token throughput."""
    rates = (20, 30, 40)
    fig, axes = plt.subplots(1, 3, figsize=(W1, 2.05), gridspec_kw={"wspace": 0.38})
    print("load curves (4x4k, balanced, K=4): rate -> submitted, done, p50/p99, gen tok/s")
    for mode, color, root in (("hold", HOLD, "sweep3"), ("release", REL, "sweep4")):
        med_done, med_p50, med_p99, med_tps, subs = [], [], [], [], []
        for j, r in enumerate(rates):
            runs = sorted([R / root / f"K4_r{r}_dev_{mode}_s1"] + list((R / "sweep8_seeds").glob(f"K4_r{r}_dev_{mode}_s?")))
            runs = [x for x in runs if (x / "meta.json").exists()]
            done, p50, p99, tps, sub = [], [], [], [], []
            for run in runs:
                ev = [json.loads(l) for l in open(run / "events.jsonl")]
                wall = json.loads((run / "meta.json").read_text())["wall_s"]
                d = [e["dur_s"] for e in ev if e["ev"] == "task_done" and e["outcome"] == "done"]
                done.append(len(d)); p50.append(pct(d, 0.5)); p99.append(pct(d, 0.99))
                sub.append(sum(1 for e in ev if e["ev"] == "task_submit"))
                tps.append(sum(e["gen_tokens"] for e in ev if e["ev"] == "done" and not e.get("error")) / wall)
            for ax, vals in ((axes[0], done), (axes[2], tps)):
                ax.scatter([r] * len(vals), vals, s=8, color=color, alpha=0.4, linewidth=0, zorder=3)
            med_done.append(med(done)); med_p50.append(med(p50)); med_p99.append(med(p99)); med_tps.append(med(tps)); subs.append(med(sub))
            print(f"  {mode:7s} {r}/min n={len(runs)} submitted {med(sub):.0f} done {med(done):.0f} p50 {med(p50):.0f} p99 {med(p99):.0f} tok/s {med(tps):.1f}")
        kw = dict(color=color, marker="o", ms=5, mec="white", mew=0.9, zorder=4)
        axes[0].plot(rates, med_done, label=mode, **kw)
        axes[1].plot(rates, med_p50, **kw)
        axes[1].plot(rates, med_p99, color=color, ls=(0, (3, 2)), marker="o", ms=4.5, mfc="white", mec=color, mew=1.1, zorder=4)
        axes[2].plot(rates, med_tps, **kw)
        if mode == "hold":
            axes[0].plot(rates, subs, color=INK, lw=0.9, ls=(0, (2, 2)), zorder=2)
            axes[0].text(40.6, subs[-1], "arrived", fontsize=7.5, va="center")
    axes[1].axhline(240, color=INK, lw=0.8, ls=(0, (1, 2)))
    axes[1].text(20, 248, "time limit", fontsize=7.5, va="bottom")
    axes[1].text(17.8, 200, "solid: p50\ndashed: p99", fontsize=7.2, va="center", ha="left")
    axes[0].set_ylabel("completed tasks")
    axes[0].set_title("(a) Completed tasks")
    axes[1].set_ylabel("completion time (s)")
    axes[1].set_title("(b) Completion time")
    axes[1].set_ylim(0, 290)
    axes[2].set_ylabel("generated tokens per second")
    axes[2].set_title("(c) Output tokens/s")
    axes[2].set_ylim(0, 100)
    for ax in axes:
        ax.set_xticks(rates)
        ax.set_xlabel("arrivals per minute")
        ax.set_xlim(17, 43)
    axes[0].set_xlim(17, 46)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=2, bbox_to_anchor=(0.06, 1.1), columnspacing=1.6)
    save(fig, "fig_load")


FIGS = [fig_mechanism, fig_memory, fig_concurrency, fig_load, fig_holdrel, fig_crossover, fig_longctx, fig_timeseries,
        fig_grid, fig_tradeoff, fig_switch, table_stage1]

if __name__ == "__main__":
    for f in FIGS:
        if args.only and f.__name__ not in args.only:
            continue
        print(f.__name__)
        f()


def table_mempressure():
    """Memory pressure by layout during arrivals: pool use, idle share, completions, failures (Appendix A)."""
    import statistics as _st
    rows = [("4$\\times$4k", "hold, 30/min", R / "sec55_host2" / "cacheon", "K4_r30_dev_hold_s?", 4 * 4096),
            ("4$\\times$4k", "release, 30/min", R / "sec55_host2" / "cacheon", "K4_r30_dev_release_s?", 4 * 4096),
            ("8$\\times$4k (2$\\times$ KV)", "hold, $K{=}8$, 30/min", R / "slots8_a_host2", "K8_r30_dev_hold_s?", 8 * 4096),
            ("8$\\times$2k (same KV)", "hold, $K{=}8$, 30/min", R / "sweep11_growth", "K8_r30_dev_hold_s1", 8 * 2048),
            ("8$\\times$2k, growth 4$\\times$", "hold, $K{=}8$, 30/min", R / "sweep11_growth", "K8_r30_dev_hold_s1_g4", 8 * 2048),
            ("4$\\times$16k", "hold, long-agent", R / "longctx_b600", "K4_r4_long-context_hold_s?", 4 * 16384),
            ("4$\\times$16k", "release, long-agent", R / "longctx_b600", "K4_r4_long-context_release_s?", 4 * 16384),
            ("8$\\times$32k", "hold, long-agent", R / "longctx_xl600", "K8_r8_long-context_hold_s?", 8 * 32768),
            ("8$\\times$32k", "release, long-agent", R / "longctx_xl600", "K8_r8_long-context_release_s?", 8 * 32768)]
    out = []
    for lay, pol, root, pat, pool in rows:
        runs = sorted(p for p in root.glob(pat) if (p / "meta.json").exists())
        used, peak, idle, done, to, rej = [], [], [], [], [], []
        for p in runs:
            sm = [json.loads(l) for l in open(p / "samples.jsonl")]
            meta = json.loads((p / "meta.json").read_text())
            t0 = sm[0]["t"]
            a = [s for s in sm if s["t"] - t0 < meta["duration"]]
            u = [(s.get("kv_cache_tokens") or 0) / pool for s in a]
            used.append(_st.mean(u)); peak.append(max(u))
            idle.append(_st.mean((s.get("kv_held_tokens") or 0) / pool for s in a))
            td = [json.loads(l) for l in open(p / "events.jsonl")]
            td = [e for e in td if e["ev"] == "task_done"]
            done.append(sum(e["outcome"] == "done" for e in td))
            to.append(sum(e["outcome"] == "timeout" for e in td))
            rej.append(sum(e["outcome"] in ("error", "overflow") for e in td))
        f = []
        if _st.mean(to) >= 0.5: f.append(f"{_st.mean(to):.0f} timeouts")
        if _st.mean(rej) >= 0.5: f.append(f"{_st.mean(rej):.0f} rejected")
        out.append(f"{lay} & {pol} & {len(runs)} & {_st.mean(used):.2f} & {max(peak):.2f} & {_st.mean(idle):.2f} & "
                   f"{_st.mean(done):.0f} & {', '.join(f) if f else '0'} \\\\")
        print("  " + out[-1])
    tex = (r"\begin{tabular}{@{}llrrrrrl@{}}" "\n" r"\toprule" "\n"
           r"layout & policy, load & runs & pool used & peak & idle & completed & failures \\" "\n" r"\midrule" "\n"
           + "\n".join(out) + "\n" r"\bottomrule" "\n" r"\end{tabular}")
    (HERE / "table_mempressure.tex").write_text(tex)


if __name__ == "__main__" and args.only and "table_mempressure" in args.only:
    table_mempressure()
