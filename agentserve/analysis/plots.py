#!/usr/bin/env python3
"""
Figures 1 to 6 from a sweep directory (or a single run). Writes PNGs and summary.csv.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.metrics import summarize_dir, load_run  # noqa: E402


def agg(df, by, col):
    g = df.groupby(by)[col]
    return g.median(), g.quantile(0.25), g.quantile(0.75)


def fig_vs_K(df, col, ylabel, fname, out):
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for (mix, mode, rate), g in df.groupby(["mix", "mode", "rate"]):
        med, lo, hi = agg(g, "K", col)
        ax.plot(med.index, med.values, marker="o", label=f"{mix} {mode} r={rate:g}")
        ax.fill_between(med.index, lo.values, hi.values, alpha=0.2)
    ax.set_xlabel("concurrency K"); ax.set_ylabel(ylabel); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / fname, dpi=150); plt.close(fig)


def fig_timeseries(run: Path, out: Path):
    d = load_run(run)
    sm = d["samples"]
    t = sm.t - sm.t.min()
    fig, ax = plt.subplots(2, 1, figsize=(6, 4), sharex=True)
    if "kv_cache_tokens" in sm:
        ax[0].plot(t, sm.kv_cache_tokens, label="kv tokens")
    ax[0].plot(t, sm.held_slots, label="held slots"); ax[0].plot(t, sm.inflight, label="inflight")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    if "mem_bytes" in sm and sm.mem_bytes.notna().any():
        ax[1].plot(t, sm.mem_bytes / 1e9); ax[1].set_ylabel("GB")
    ax[1].set_xlabel("s"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / f"timeseries_{run.name}.png", dpi=150); plt.close(fig)


def main(root: Path):
    single = (root / "meta.json").exists()
    runs = [root] if single else [r for r in sorted(root.iterdir()) if (r / "meta.json").exists()]
    out = root / "figures"; out.mkdir(exist_ok=True)
    df = summarize_dir(root)
    df.to_csv(out / "summary.csv", index=False)
    print(df.to_string())
    if df.K.nunique() > 1:
        fig_vs_K(df, "task_throughput_per_min", "completed tasks / min", "fig1_throughput_vs_K.png", out)
        fig_vs_K(df, "task_p99_s", "task p99 (s)", "fig1b_p99_vs_K.png", out)
        fig_vs_K(df, "peak_mem_gb", "peak memory (GB)", "fig2_peakmem_vs_K.png", out)
        fig_vs_K(df, "failures", "failures + timeouts", "fig2b_failures_vs_K.png", out)
        fig_vs_K(df, "idle_kv_frac", "idle KV fraction", "fig4_idle_kv_vs_K.png", out)
        fig_vs_K(df, "cached_frac", "prefix cache hit fraction", "fig5_prefix_reuse_vs_K.png", out)
    for r in runs[:6]:
        fig_timeseries(r, out)
    print("figures in", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
