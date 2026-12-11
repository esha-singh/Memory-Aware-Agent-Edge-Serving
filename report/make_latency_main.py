"""
Main-body latency figure (fig_latency_main), one column wide.

    python report/make_latency_main.py                  # into report/figures_phase2/
    python report/make_latency_main.py --out <dir>

Completion time of completed chats (a) and agents (b), median (filled) to 95th percentile (open),
three-seed means. The numbers are the latency columns of tab_latency.tex (phase2_tables.py), copied
here so that the figure can be drawn without the result logs. Style as in make_phase2_figures.py.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "figures_phase2"))
OUT = Path(ap.parse_args().out)

INK, INK3 = "#000000", "#555555"
GRID, AXIS = "#e6e5e1", "#b8b7b2"
REL, OURS, SINGLE = "#eb6834", "#1baf7a", "#9b7fe0"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 4, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5, "legend.handlelength": 1.2,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK,
})

MIXES = ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]
POLS = [("release", "release (FIFO)", REL), ("single", r"$\tau$1 $\lambda$1 a2", SINGLE),
        ("gate", "gate (ours)", OURS)]
# (p50, p95) in seconds, three-seed means, from tab_latency.tex. None: no agent completed.
CHAT = {
    "flaky-tools": {"release": (173, 637), "single": (32, 104), "gate": (35, 99)},
    "drifting": {"release": (188, 620), "single": (49, 275), "gate": (64, 266)},
    "overload": {"release": (196, 609), "single": (214, 477), "gate": (257, 565)},
    "bursty-chat": {"release": (39, 96), "single": (44, 144), "gate": (42, 144)},
    "long-horizon": {"release": (122, 514), "single": (15, 75), "gate": (22, 162)},
    "gaming-trap": {"release": (121, 211), "single": (8, 32), "gate": (11, 62)},
}
AGENT = {
    "flaky-tools": {"release": (652, 882), "single": (571, 875), "gate": (565, 859)},
    "drifting": {"release": (569, 868), "single": (307, 888), "gate": (603, 880)},
    "overload": {"release": (632, 875), "single": (584, 885), "gate": (545, 888)},
    "bursty-chat": {"release": (158, 281), "single": (94, 200), "gate": (95, 192)},
    "long-horizon": {"release": (388, 770), "single": (876, 895), "gate": (858, 886)},
    "gaming-trap": {"release": None, "single": (821, 821), "gate": None},
}

fig, axs = plt.subplots(2, 1, figsize=(3.35, 2.75), sharex=True, gridspec_kw={"hspace": 0.2})
for ax, data, title in zip(axs, (CHAT, AGENT), ("(a) Chats", "(b) Agents")):
    for i, m in enumerate(MIXES):
        for j, (p, lab, col) in enumerate(POLS):
            y = i + (j - 1) * 0.26
            v = data[m][p]
            if v is None:
                ax.text(8, y, "none finished", fontsize=7, color=INK3, va="center")
                continue
            a, b = v
            ax.plot([a, b], [y, y], color=col, lw=1.8, zorder=2, solid_capstyle="butt")
            ax.scatter([a], [y], s=14, color=col, zorder=3, lw=0, label=lab if i == 0 else None)
            ax.scatter([b], [y], s=14, facecolor="white", edgecolor=col, lw=1.1, zorder=3)
    ax.axvline(900, color=INK3, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlim(0, 940)
    ax.set_yticks(range(len(MIXES)))
    ax.set_yticklabels(MIXES)
    ax.set_ylim(len(MIXES) - 0.5, -0.5)
    ax.set_title(title)
axs[0].text(893, 5.4, "timeout", fontsize=7, color=INK3, ha="right", va="bottom")
axs[1].set_xlabel("completion time (s), median (filled) to 95th percentile (open)")
axs[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.1), ncol=3, columnspacing=1.0, handletextpad=0.3)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_latency_main.pdf")
fig.savefig(OUT / "fig_latency_main.png", dpi=200)
print("wrote fig_latency_main")
