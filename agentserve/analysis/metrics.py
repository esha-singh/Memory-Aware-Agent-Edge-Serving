"""
Load one run directory into per-task, per-request, and sample dataframes, plus a summary row.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentserve.reward import run_reward  # noqa: E402


def load_run(run: Path) -> dict:
    ev = pd.read_json(run / "events.jsonl", lines=True)
    sm = pd.read_json(run / "samples.jsonl", lines=True)
    meta = json.loads((run / "meta.json").read_text())
    tasks = ev[ev.ev == "task_done"].copy()
    reqs = ev[ev.ev == "done"].drop(columns=["queue_s"], errors="ignore")
    disp = ev[ev.ev == "dispatch"][["task", "step", "queue_s"]]
    reqs = reqs.merge(disp, on=["task", "step"], how="left")
    return dict(meta=meta, tasks=tasks, reqs=reqs, samples=sm, events=ev)


def idle_kv_fraction(ev: pd.DataFrame, sm: pd.DataFrame) -> float:
    """
    Fraction of sampled KV tokens held by tasks sleeping on tools.
    Exact when the sampler logged per-slot kv_held_tokens; else the old slot-count approximation.
    """
    if "kv_cache_tokens" not in sm or sm.kv_cache_tokens.isna().all():
        return np.nan
    if "kv_held_tokens" in sm:
        tot = sm.kv_cache_tokens.fillna(0).sum()
        return float(sm.kv_held_tokens.fillna(0).sum() / tot) if tot > 0 else np.nan
    busy = sm.held_slots + sm.inflight
    frac = (sm.held_slots / busy.replace(0, np.nan)).fillna(0)
    w = sm.kv_cache_tokens.fillna(0)
    return float((frac * w).sum() / w.sum()) if w.sum() > 0 else np.nan


def summarize(run: Path) -> dict:
    d = load_run(run)
    m, tasks, reqs, sm = d["meta"], d["tasks"], d["reqs"], d["samples"]
    wall = m.get("wall_s", np.nan)
    done = tasks[tasks.outcome == "done"]
    mem_col = "mem_rss_bytes" if "mem_rss_bytes" in sm and sm.mem_rss_bytes.notna().any() else "mem_bytes"
    out = dict(
        run=run.name, K=m["K"], rate=m["rate"], mix=m["mix"], mode=m["mode"], seed=m["seed"],
        policy=m["policy"], threshold=str(m.get("threshold", "")), lane_share=m.get("lane_share", np.nan),
        admit_limit=str(m.get("admit_limit", "")), wall_s=wall,
        tasks_submitted=len(tasks), tasks_done=len(done),
        failures=int((tasks.outcome == "error").sum()), timeouts=int((tasks.outcome == "timeout").sum()),
        overflows=int((tasks.outcome == "overflow").sum()),
        steps_done=int(tasks.steps_done.sum()) if "steps_done" in tasks else np.nan,
        retries=int(tasks.retries.sum()) if "retries" in tasks else 0,
        task_throughput_per_min=len(done) / wall * 60 if wall else np.nan,
        task_p50_s=done.dur_s.median(), task_p99_s=done.dur_s.quantile(0.99),
        req_queue_p50_s=reqs.queue_s.median(), req_queue_p99_s=reqs.queue_s.quantile(0.99),
        req_count=len(reqs), gen_tokens_mean=reqs.gen_tokens.mean(),
        cached_frac=(reqs.cached_tokens.sum() / reqs.prompt_tokens.sum()) if reqs.prompt_tokens.sum() else np.nan,
        peak_mem_gb=sm[mem_col].max() / 1e9 if mem_col in sm and sm[mem_col].notna().any() else np.nan,
        peak_kv_tokens=sm.kv_cache_tokens.max() if "kv_cache_tokens" in sm else np.nan,
        idle_kv_frac=idle_kv_fraction(d["events"], sm),
    )
    for arch, g in done.groupby("arch"):
        out[f"p50_{arch}"] = g.dur_s.median()
    try:
        rw = run_reward([json.loads(l) for l in (run / "events.jsonl").open()])
        out.update(reward=rw["reward"], epochs=rw["epochs"], chat_ok=rw["chat_ok"],
                   slowdown_max=rw["slowdown_max"])
    except Exception as e:  # a run without agent/chat kinds still summarises
        out.update(reward=np.nan, reward_error=str(e))
    return out


def summarize_dir(root: Path) -> pd.DataFrame:
    if (root / "meta.json").exists():
        return pd.DataFrame([summarize(root)])
    rows = [summarize(r) for r in sorted(root.iterdir()) if (r / "meta.json").exists()]
    return pd.DataFrame(rows)
