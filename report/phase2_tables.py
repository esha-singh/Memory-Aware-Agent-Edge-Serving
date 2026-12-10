"""LaTeX tables of the Phase 2 report, from agentserve/results/phase2_all_runs.json
(made by agentserve/scripts/phase2_all_runs.py) and phase2_latency.json (phase2_latency.py):
    python report/phase2_tables.py
Writes LaTeX table fragments into report/ (tab_grid_s1, tab_allruns, tab_types, tab_mixes, tab_bandits,
tab_latency, tab_breakdown, tab_typelat). They are generated locally and not tracked in git."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = json.loads((HERE.parent / "agentserve" / "results" / "phase2_all_runs.json").read_text())
MIXES = ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]
SHORT = {"flaky-tools": "flaky", "drifting": "drift", "overload": "overl.", "bursty-chat": "bursty",
         "long-horizon": "long-h.", "gaming-trap": "gaming", "workday": "workday"}


def n(x):
    return f"${x:,}$".replace(",", "{,}").replace("$-", "$-") if isinstance(x, int) else str(x)


def setting(pol):
    p = pol.replace("threshold_", "").replace("_anone", "_none")
    t, l, a = p.split("_")
    t = t[1:].replace("inf", r"\infty")
    return f"${t}$ & ${l[1:]}$ & {a[1:] if a[1:] != 'one' else 'none'}"


def grid():
    cells = {}
    for r in RUNS:
        if r["set"].startswith("stage1") and r["status"] == "complete" and r["seed"] == 1:
            cells[(r["policy"], r["mix"])] = r["R"]
    pols = sorted({p for p, _ in cells}, key=lambda p: (("l0" not in p, "a2" in p),
                                                         float(p.split("_")[1][1:].replace("inf", "1e9"))))
    best = {m: max(cells[(p, m)] for p in pols if (p, m) in cells) for m in MIXES}
    L = [r"\begin{tabular}{@{}rrl" + "r" * len(MIXES) + "r@{}}", r"\toprule",
         r"$\tau$ & $\lambda$ & $a$ & " + " & ".join(MIXES) + r" & worst shortfall \\", r"\midrule"]
    for p in pols:
        vals, short = [], 0.0
        for m in MIXES:
            v = cells.get((p, m))
            if v is None:
                vals.append("--")
                continue
            short = max(short, (best[m] - v) / abs(best[m]) if best[m] else 0)
            s = n(v)
            vals.append(r"\textbf{" + s + "}" if v == best[m] else s)
        L.append(setting(p) + " & " + " & ".join(vals) + f" & {100 * short:.0f}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tab_grid_s1.tex").write_text("\n".join(L) + "\n")


def method(r):
    s, run = r["set"], r["run"]
    base = run.split("_", 3)[3] if run.count("_") >= 3 else run
    for suf in ("_s1", "_s2", "_s3"):
        base = base.replace(suf, "")
    base = base.split(".")[0]
    return base.replace("_", r"\_")


def allruns():
    keep = [r for r in RUNS if not r["set"].startswith("stage1")]
    L = [r"\begin{longtable}{@{}llllrrrrl@{}}", r"\toprule",
         r"set & workload & run & seed & score & chats ok & chat TO & agent TO & status \\", r"\midrule", r"\endhead"]
    prev = None
    for r in keep:
        if prev and prev != r["set"]:
            L.append(r"\midrule")
        prev = r["set"]
        ok = r["status"] == "complete"
        L.append(" & ".join([
            r["set"].replace("_", r"\_"), SHORT.get(r["mix"], r["mix"]), r"\code{" + method(r) + "}", str(r["seed"]),
            n(r["R"]) if ok else "--",
            f"{r['chat_ok']}/{r['chat_n']}" if ok else "--",
            str(r["chat_to"]) if ok else "--", str(r["agent_to"]) if ok else "--",
            r["status"]]) + r" \\")
    L += [r"\bottomrule", r"\end{longtable}"]
    (HERE / "tab_allruns.tex").write_text("\n".join(L) + "\n")


WL = HERE.parent / "agentserve" / "workloads"


def _d(x):
    """A distribution from the workload YAML, in short form."""
    if not isinstance(x, dict):
        return "0" if x == 0 else str(x)
    k = x["dist"]
    cap = f", $\\le${x['cap']}" if "cap" in x else ""
    if k == "lognormal":
        return f"LN({x['median']}, {x['sigma']}{cap})"
    if k == "pareto":
        return f"Par({x['xm']}, {x['alpha']}{cap})"
    return str(x.get("v"))


def types():
    import yaml
    A = yaml.safe_load((WL / "archetypes.yaml").read_text())
    E = yaml.safe_load((WL / "eval.yaml").read_text())["archetypes"]
    W = yaml.safe_load((WL / "realworld.yaml").read_text())["archetypes"]
    order = ["short-chat", "long-chat", "multi-turn-chat", "burst-chat", "tool-agent", "coding-agent-small",
             "coding-agent-long", "long-horizon-agent", "flaky-tool-agent", "tool-agent-rw", "coding-agent-small-rw"]
    allt = {**A, **E, **W}
    L = [r"\begin{tabular}{@{}lllrllll@{}}", r"\toprule",
         r"type & initial context & output & max & steps & tool delay (s) & growth / step & failures \\", r"\midrule"]
    for t in order:
        a = allt[t]
        fail = (f"{a['fail_prob']:.0%}, retry {_d(a['retry_delay'])}, $\\le${a['max_retries']}".replace("%", r"\%")
                if a.get("fail_prob") else ("branch 3\\%" if a.get("branch_prob") else "--"))
        L.append(" & ".join([r"\code{" + t + "}", _d(a["initial_ctx"]), _d(a["output"]), str(a["max_tokens"]),
                             _d(a["steps"]), _d(a["tool_delay"]), _d(a["growth"]), fail]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tab_types.tex").write_text("\n".join(L) + "\n")


def mixes():
    import yaml
    E = yaml.safe_load((WL / "eval.yaml").read_text())["mixes"]
    W = yaml.safe_load((WL / "realworld.yaml").read_text())["mixes"]
    cols = ["short-chat", "long-chat", "multi-turn-chat", "burst-chat", "tool-agent", "coding-agent-small",
            "long-horizon-agent", "flaky-tool-agent"]
    head = ["short", "long", "multi-turn", "burst", "tool", "coding-s", "long-hor.", "flaky"]
    L = [r"\begin{tabular}{@{}ll" + "r" * len(cols) + "l@{}}", r"\toprule",
         "workload & layout & " + " & ".join(head) + r" & arrivals \\", r"\midrule"]
    for m, d in list(E.items()) + list(W.items()):
        w = {k.replace("-rw", ""): v for k, v in d["weights"].items()}
        arr = {"trace": "BurstGPT gaps", "day": "one BurstGPT day"}.get(d.get("arrivals"), "Poisson")
        L.append(f"{m} & {d['layout']} & " + " & ".join(f"{100 * w[c]:.0f}" if c in w else "" for c in cols)
                 + f" & {arr} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tab_mixes.tex").write_text("\n".join(L) + "\n")


ARM = {"t0_l0_anone": "R", "t0_l1_a2": "0", "t1_l1_a2": "1", "t3_l1_a2": "3", "t10_l1_a2": "10"}


def bandits():
    """Every completed bandit-controlled run: its configuration and its arm choices."""
    cap = (r"\caption{Every completed bandit run. $k$: epochs per decision. Extras: ramp = admission ramp; "
           r"robust = clipped rewards; shape = fitted backlog potential; dl-shape = deadline penalty; gate = deadline "
           r"gate with chat guard (round 2: the half-blind gate, no guard). Picks: decisions on release / "
           r"\set{0}{1}{2} / \set{1}{1}{2} / \set{3}{1}{2} / \set{10}{1}{2} (--: arm not in the set).}"
           r"\label{tab:bandits}\\")
    L = [r"\begin{longtable}{@{}lllrrrlL{4.2cm}lr@{}}", cap, r"\toprule",
         r"run & workload & learner & $\gamma$ & $c$ & $k$ & credit & extras & picks (R/0/1/3/10) & score \\",
         r"\midrule", r"\endhead"]
    for r in RUNS:
        if r["status"] != "complete" or not r.get("ctrl") or r["mode"] not in ("bandit",):
            continue
        m = json.loads((HERE.parent / "agentserve" / "results" / r["set"] / r["run"] / "meta.json").read_text())
        ex = []
        if m.get("admit_ramp_s"):
            ex.append("ramp")
        if m.get("bandit_robust"):
            ex.append("robust")
        if m.get("shape"):
            ex.append("shape")
        if m.get("shape_deadline"):
            ex.append("dl-shape")
        if m.get("deadline_gate"):
            ex.append("gate" + ("" if m.get("chat_guard_s") else " (no guard)"))
        pk = r["ctrl"]["picks"]
        picks = "/".join(str(pk.get(a, 0)) if a in m["arms"].replace("0/0/none", "t0_l0_anone") or pk.get(a) else "--"
                         for a in ARM)
        L.append(" & ".join([r["set"].replace("phase2_", "").replace("_", r"\_"), SHORT[r["mix"]],
                             m["bandit"], f"{m['bandit_gamma']:g}", f"{m['bandit_c']:g}", str(m["decide_every"]),
                             m.get("credit") or "epoch", ", ".join(ex) or "--", picks, n(r["R"])]) + r" \\")
    L += [r"\bottomrule", r"\end{longtable}"]
    (HERE / "tab_bandits.tex").write_text("\n".join(L) + "\n")


def latency():
    """Three-seed means of latency, throughput and memory (agentserve/scripts/phase2_latency.py)."""
    from statistics import mean
    d = json.loads((HERE.parent / "agentserve" / "results" / "phase2_latency.json").read_text())
    POLS = [("release", "release"), ("t1_l1_a2", r"\set{1}{1}{2}"), ("gate", "gate")]

    def f(rs, k, fmt):
        v = [r[k] for r in rs if r[k] is not None]
        return fmt(mean(v)) if v else "--"
    L = [r"\begin{tabular}{@{}llrrrrrrrrrr@{}}", r"\toprule",
         r" & & & & & \multicolumn{2}{c}{chat latency (s)} & \multicolumn{2}{c}{agent latency (s)} & "
         r"\multicolumn{2}{c}{per minute} & peak \\",
         r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
         r"workload & policy & score & done & TO & p50 & p95 & p50 & p95 & tasks & ktok & mem (GB) \\", r"\midrule"]
    for i, mix in enumerate(["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]):
        if i:
            L.append(r"\addlinespace")
        for j, (pk, pl) in enumerate(POLS):
            rs = [d[f"{mix}|{pk}|{s}"] for s in (1, 2, 3)]
            L.append(" & ".join([mix if j == 0 else "", pl, f(rs, "R", lambda x: n(round(x))), f(rs, "completed", lambda x: f"{x:.0f}"),
                                 f(rs, "timeouts", lambda x: f"{x:.0f}"),
                                 *[f(rs, k, lambda x: f"{x:.0f}") for k in ("chat_p50", "chat_p95", "agent_p50", "agent_p95")],
                                 f(rs, "tasks_per_min", lambda x: f"{x:.1f}"), f(rs, "tok_per_min", lambda x: f"{x/1000:.1f}"),
                                 f(rs, "peak_mem_gb", lambda x: f"{x:.2f}")]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tab_latency.tex").write_text("\n".join(L) + "\n")


def _lat():
    return json.loads((HERE.parent / "agentserve" / "results" / "phase2_latency.json").read_text())


LMIX = ["flaky-tools", "drifting", "overload", "bursty-chat", "long-horizon", "gaming-trap"]
LPOL = [("release", "release"), ("t1_l1_a2", r"\set{1}{1}{2}"), ("gate", "gate")]


def breakdown():
    """Completed tasks, chats within 15 s and timeouts, three-seed means, three policies."""
    from statistics import mean
    d = _lat()
    L = [r"\begin{tabular}{@{}l" + "rrrr" * 3 + "@{}}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{4}{c}{%s}" % pl for _, pl in LPOL) + r" \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
         "workload (tasks) & " + " & ".join(["done & ok & cTO & aTO"] * 3) + r" \\", r"\midrule"]
    for mix in LMIX:
        tasks = mean(d[f"{mix}|release|{s}"]["tasks"] for s in (1, 2, 3))
        cells = []
        for pk, _ in LPOL:
            rs = [d[f"{mix}|{pk}|{s}"] for s in (1, 2, 3)]
            cells += [f"{mean(r[k] for r in rs):.0f}" for k in ("completed",)]
            cells += [f"{mean(r['terms']['chat_ok'] for r in rs):.0f}"]
            cells += [f"{mean(r[k] for r in rs):.0f}" for k in ("chat_to", "agent_to")]
        L.append(f"{mix} ({tasks:.0f}) & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (HERE / "tab_breakdown.tex").write_text("\n".join(L) + "\n")


def typelat():
    """Per task type: timeouts over three seeds and completion latency of completed tasks."""
    from statistics import mean
    d = _lat()
    L = [r"\begin{longtable}{@{}ll r" + "rrr" * 3 + "@{}}",
         r"\caption{Completion latency and timeouts per task type, release, \set{1}{1}{2} and the gate. "
         r"$n$: tasks over the three seeds; TO: of those, timed out; p50, p95: three-seed means of the "
         r"per-seed median and 95th percentile completion time (s) of the tasks that completed, tool and "
         r"think time included; ``--'': none completed.}\label{tab:typelat}\\",
         r"\toprule",
         " & & & " + " & ".join(r"\multicolumn{3}{c}{%s}" % pl for _, pl in LPOL) + r" \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
         "workload & type & $n$ & " + " & ".join(["TO & p50 & p95"] * 3) + r" \\", r"\midrule\endhead"]
    for i, mix in enumerate(LMIX):
        if i:
            L.append(r"\addlinespace")
        types = sorted(d[f"{mix}|release|1"]["types"], key=lambda a: (a.endswith("chat"), a))
        for j, a in enumerate(types):
            n_ = sum(d[f"{mix}|release|{s}"]["types"][a]["n"] for s in (1, 2, 3))
            cells = []
            for pk, _ in LPOL:
                xs = [d[f"{mix}|{pk}|{s}"]["types"].get(a) for s in (1, 2, 3)]
                xs = [x for x in xs if x]
                cells.append(str(sum(x["timeout"] for x in xs)))
                for q in ("p50", "p95"):
                    v = [x[q] for x in xs if x[q] is not None]
                    cells.append(f"{mean(v):.0f}" if v else "--")
            L.append(" & ".join([mix if j == 0 else "", r"\code{%s}" % a, str(n_)] + cells) + r" \\")
    L += [r"\bottomrule", r"\end{longtable}"]
    (HERE / "tab_typelat.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    grid()
    allruns()
    types()
    mixes()
    bandits()
    latency()
    breakdown()
    typelat()
