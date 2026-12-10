"""Completion latency, throughput, peak memory and the per-term score for release, the best single
setting (tau1 lambda1 a2) and the deadline gate, on the six workloads at seeds 1-3.

Usage (from agentserve/):  ../.venv/bin/python scripts/phase2_latency.py
Reads results/phase2_all_runs.json (scripts/phase2_all_runs.py) to find the run directories, and
writes results/phase2_latency.json and, for the seed-1 grid, results/phase1_grid_latency.json.

Latency is a task's completion time (submit to last answer, tool and think time included), over
tasks that completed; tasks that timed out are counted separately. Throughput is completed tasks
and generated tokens per minute of wall time from the first submit to the last task end. Peak
memory is the largest container memory sample (cgroup usage, sampled every 0.25 s) and the largest
KV-cache token count reported by the server's slots."""
import json
import re
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "analysis"))
import rescore  # noqa: E402

MIXES = ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]
POL = {"release": re.compile(r"_t0_l0(_s\d)?$"),
       "t1_l1_a2": re.compile(r"_t1_l1_a2(_s\d)?$"),
       "gate": re.compile(r"^K\d_r\d+_[a-z-]+_(gate|gfx_x1_cg10)_s\d$")}   # the chosen gate (flaky, drifting s1: gfx_x1_cg10)
GATE_SETS = {"phase2_r3", "phase2_seeds"}


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else None


def measure(d, lay):
    ev = rescore.load(str(d))
    r = rescore.score_cell(ev, lay["prefill_tps"], lay["decode_tps"])
    td = [e for e in ev if e.get("ev") == "task_done"]
    sub = [e["t"] for e in ev if e.get("ev") == "task_submit"]
    t0, t1 = min(sub), max(e["t"] for e in td)
    mins = (t1 - t0) / 60
    lat = {"chat": [], "agent": []}
    for e in td:
        if e["outcome"] == "done":
            lat[e["kind"]].append(e["dur_s"])
    gen = sum(e.get("gen_tokens", 0) for e in ev if e.get("ev") == "done" and not e.get("error"))
    steps = sum(1 for e in ev if e.get("ev") == "done" and not e.get("error") and not e.get("orphan"))
    mem = kv = None
    if (d / "samples.jsonl").exists():   # a few Phase 1 cells kept only their events
        mem = kv = 0
        with open(d / "samples.jsonl") as f:
            for line in f:
                s = json.loads(line)
                mem = max(mem, s.get("mem_bytes") or 0)
                kv = max(kv, s.get("kv_cache_tokens") or 0)
    T = r["types"]
    ag = {e["task"] for e in ev if e.get("ev") == "task_submit" and e.get("kind") == "agent"}
    # the four terms of the score: R = steps + chat_ok - 5 timeouts - slow_pen
    terms = dict(steps=sum(1 for e in ev if e.get("ev") == "done" and not e.get("error")
                           and not e.get("orphan") and e["task"] in ag),
                 chat_ok=sum(x["chat_ok"] for x in T.values()),
                 timeouts=sum(x["timeout"] for x in T.values()),
                 slow_pen=r["slow_pen"])
    per = {}
    for e in td:
        x = per.setdefault(e["arch"], dict(n=0, done=0, timeout=0, lat=[]))
        x["n"] += 1
        if e["outcome"] == "done":
            x["done"] += 1; x["lat"].append(e["dur_s"])
        elif e["outcome"] == "timeout":
            x["timeout"] += 1
    per = {a: dict(n=x["n"], done=x["done"], timeout=x["timeout"], p50=pct(x["lat"], .5), p95=pct(x["lat"], .95))
           for a, x in per.items()}
    return dict(R=r["R"], terms=terms, tasks=len(td), types=per, gen_tokens=gen, calls=steps,
                gen_per_call=gen / steps if steps else None,
                chat_to=sum(e["outcome"] == "timeout" and e["kind"] == "chat" for e in td),
                agent_to=sum(e["outcome"] == "timeout" and e["kind"] == "agent" for e in td),
                completed=sum(e["outcome"] == "done" for e in td),
                timeouts=sum(e["outcome"] == "timeout" for e in td),
                chat_p50=pct(lat["chat"], .5), chat_p95=pct(lat["chat"], .95),
                agent_p50=pct(lat["agent"], .5), agent_p95=pct(lat["agent"], .95),
                all_p50=pct(lat["chat"] + lat["agent"], .5), all_p95=pct(lat["chat"] + lat["agent"], .95),
                tasks_per_min=sum(e["outcome"] == "done" for e in td) / mins,
                tok_per_min=gen / mins, calls_per_min=steps / mins, wall_min=mins,
                peak_mem_gb=None if mem is None else mem / 2**30, peak_kv_tokens=kv)


def run_dir(r):
    """A run's directory. Grid cells recorded after the Phase 1 report live in results/stage1_followup."""
    d = HERE / "results" / r["set"] / r["run"]
    return d if d.exists() else HERE / "results" / "stage1_followup" / r["run"]


def main():
    sp = json.loads((HERE / "workloads" / "score_speeds.json").read_text())
    runs = json.loads((HERE / "results" / "phase2_all_runs.json").read_text())
    out = {}
    for mix in MIXES:
        for pol, rx in POL.items():
            for seed in (1, 2, 3):
                c = [r for r in runs if r["mix"] == mix and r["seed"] == seed and r["status"] == "complete"
                     and rx.search(r["run"]) and (pol != "gate" or r["set"] in GATE_SETS)
                     and (pol == "gate" or r["set"] in {"stage1_4x4k", "stage1_8x32k", "baseline_s23"})]
                if not c:
                    print(f"missing {mix} {pol} s{seed}")
                    continue
                r = c[0]
                d = run_dir(r)
                meta = json.loads((d / "meta.json").read_text())
                m = measure(d, sp[meta["mix_layout"]])
                assert m["R"] == round(r["R"]), (r["run"], m["R"], r["R"])
                m["run"] = f'{r["set"]}/{r["run"]}'
                out[f"{mix}|{pol}|{seed}"] = m
                print(f'{mix:13s} {pol:9s} s{seed} R {m["R"]:7d} done {m["completed"]:4d} to {m["timeouts"]:3d} '
                      f'p50 {m["all_p50"]:6.1f} p95 {m["all_p95"]:6.1f} tasks/min {m["tasks_per_min"]:5.2f} '
                      f'mem {m["peak_mem_gb"]} kv {m["peak_kv_tokens"]} terms {m["terms"]}')
    p = HERE / "results" / "phase2_latency.json"
    p.write_text(json.dumps(out, indent=1))
    print("->", p)
    # the Phase 1 baseline grid (seed 1, 15 settings x 6 workloads), for the Phase 1 curves
    grid = {}
    for r in runs:
        if r["set"] in ("stage1_4x4k", "stage1_8x32k") and r["seed"] == 1 and r["status"] == "complete" \
                and "_threshold_s1_" in r["run"]:
            d = run_dir(r)
            meta = json.loads((d / "meta.json").read_text())
            m = measure(d, sp[meta["mix_layout"]])
            m.pop("types")
            m["layout"] = meta["mix_layout"]
            grid[f'{r["mix"]}|{r["run"].split("_threshold_s1_")[1]}'] = m
    p = HERE / "results" / "phase1_grid_latency.json"
    p.write_text(json.dumps(grid, indent=1))
    print(len(grid), "grid cells ->", p)


if __name__ == "__main__":
    main()
