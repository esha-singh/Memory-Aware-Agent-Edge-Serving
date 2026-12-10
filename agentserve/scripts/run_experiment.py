#!/usr/bin/env python3
"""
Run one configuration. Writes events.jsonl, samples.jsonl, meta.json into --out.

--mode hold | release         Phase 1 global policies (FIFOFixed)
--mode threshold              Baseline 2 fixed-configuration policy (ThresholdPolicy) with
                              --threshold, --lane-share, --admit-limit, --prefill-tps
--mode pertype                The Phase 1 report's controller: per agent type a mixture of UCB, EXP3 and
                              FTRL experts picks (tau, limit) from --type-arms, coupled by a slot price
--mode adaptcap               The proposal's adaptive cap: DUCB over the concurrency cap K (--cap-arms),
                              FIFO hold, reward = completed tasks with a p99 penalty
--mode bandit                 Phase 2 online controller: a bandit (--bandit) picks one of --arms,
                              each a Baseline 2 setting tau/lambda/a, every --decide-every epochs,
                              from the evaluation score at the frozen layout speeds
                              (workloads/score_speeds.json, or --score-prefill-tps/--score-decode-tps)
Per-type knobs take "arch=value,arch=value" (use * for the default), e.g.
  --threshold "long-horizon-agent=3,*=inf" --admit-limit "long-horizon-agent=2"
"""
import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentserve.backend import FakeBackend, LlamaBackend
from agentserve.config import load_workload
from agentserve.controller import CapController, Controller, PerTypeController, make_bandit, parse_arm
from agentserve.log import JsonlWriter
from agentserve.runner import PromptMaker, Runner
from agentserve.sampler import Sampler
from agentserve.scheduler import AgentixPolicy, FIFOFixed, Scheduler, ThresholdPolicy
from agentserve.score import OnlineScorer

DEFAULT_ARMS = "0/0/none,0/1/2,1/1/2,3/1/2,10/1/2"


def container_name() -> str:
    """The llama container of this stream: llama, or llama-<x> with AGENTSERVE_INSTANCE=<x> (sweep.restart_server)."""
    inst = os.environ.get("AGENTSERVE_INSTANCE", "")
    return f"llama-{inst}" if inst else "llama"


def container_id(name=None) -> str | None:
    name = name or container_name()
    try:
        return subprocess.check_output(["docker", "inspect", "-f", "{{.Id}}", name], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def parse_knob(s: str | None, cast=float):
    """'3' -> 3.0; 'inf' -> inf; 'a=3,b=inf,*=0' -> {'a': 3.0, 'b': inf, '*': 0.0}; None -> None."""
    if s is None or s == "" or s == "none":
        return None
    if "=" not in s:
        return cast(s)
    out = {}
    for part in s.split(","):
        k, v = part.split("=", 1)
        out[k.strip()] = cast(v.strip())
    return out


def make_policy(a):
    if a.mode in ("hold", "release"):
        return FIFOFixed(hold=(a.mode == "hold"))
    if a.mode == "adaptcap":
        return FIFOFixed(hold=True)
    if a.mode == "pertype":
        return ThresholdPolicy(threshold={"*": a.chat_tau}, lane_share=a.lane_share, admit_limit=None,
                               prefill_tps=a.prefill_tps)
    if a.mode == "agentix":
        thr = parse_knob(a.threshold, float)
        return AgentixPolicy(threshold=1.0 if thr is None else thr, beta=a.agentix_beta,
                             bins=[float(x) for x in a.agentix_bins.split(",")],
                             admit_limit=parse_knob(a.admit_limit, int), prefill_tps=a.prefill_tps)
    if a.mode == "bandit":
        t, l, lim = parse_arm(a.arms.split(",")[0])
        return ThresholdPolicy(threshold=t, lane_share=l, admit_limit=lim, prefill_tps=a.prefill_tps,
                               admit_ramp_s=a.admit_ramp_s, **deadline_kw(a))
    thr = parse_knob(a.threshold, float)
    lim = parse_knob(a.admit_limit, int)
    return ThresholdPolicy(threshold=math.inf if thr is None else thr, lane_share=a.lane_share,
                           admit_limit=lim, prefill_tps=a.prefill_tps, **deadline_kw(a))


def deadline_kw(a):
    """The deadline-aware gate's settings; deadline 0 (the default) is Baseline 2's fixed limit."""
    return dict(deadline_s=a.task_timeout if a.deadline_gate else 0.0, deadline_max=a.deadline_max,
                deadline_window_s=a.deadline_window_s, deadline_step_s=a.deadline_step_s,
                deadline_s_scale=a.deadline_s_scale, deadline_slow_fall=a.deadline_slow_fall,
                chat_guard_s=a.chat_guard_s)


async def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    workload = load_workload(Path(a.workloads))
    if a.mix not in workload.mixes:
        sys.exit(f"unknown mix {a.mix}; have {sorted(workload.mixes)}")
    backend = FakeBackend(seed=a.seed) if a.backend == "fake" else LlamaBackend(a.url)
    await backend.start()
    ev = JsonlWriter(out / "events.jsonl")
    sm = JsonlWriter(out / "samples.jsonl")
    policy = make_policy(a)
    sched = Scheduler(backend, policy, K=a.K, N=a.slots, log=ev)
    ctrl = None
    if a.mode in ("pertype", "adaptcap"):
        layout = workload.mixes[a.mix].layout
        speeds = json.loads((Path(a.workloads) / "score_speeds.json").read_text()).get(layout, {})
        scorer = OnlineScorer(a.score_prefill_tps or speeds["prefill_tps"], a.score_decode_tps or speeds["decode_tps"])
        ev.listeners.append(scorer.feed)
        cs = a.seed if a.bandit_seed is None else a.bandit_seed
        if a.mode == "pertype":
            m = workload.mixes[a.mix]
            names = set(m.weights) | {k for sg in m.schedule if sg.weights for k in sg.weights}
            positions = sorted(n for n in names if workload.archetypes[n].is_agent)
            arms = []
            for x in a.type_arms.split(","):
                t, lim = x.split("/")
                arms.append((float(t), None if lim in ("none", "") else int(lim)))
            ctrl = PerTypeController(scorer, policy, positions, arms, ev, n_slots=a.slots,
                                     decide_every=a.decide_every, seed=cs, chat_tau=a.chat_tau,
                                     dual_eta=a.dual_eta, first_arm=a.type_first_arm,
                                     local_search=not a.no_local_search, ucb_c=a.bandit_c,
                                     ucb_gamma=a.bandit_gamma, exp3_gamma=a.exp3_gamma,
                                     credit=a.credit, w_slow=a.credit_w_slow, timeout_s=a.task_timeout)
            if a.credit == "task":
                ev.listeners.append(ctrl.feed_task)
        else:
            caps = [int(x) for x in a.cap_arms.split(",")] if a.cap_arms else list(range(a.K, 0, -max(1, a.K // 4)))
            ctrl = CapController(scorer, sched, caps, ev, decide_every=a.decide_every, seed=cs,
                                 p99_target_s=a.cap_p99_target, c=a.bandit_c, gamma=a.bandit_gamma)
            ev.listeners.append(ctrl.feed)
    if a.mode == "bandit":
        layout = workload.mixes[a.mix].layout
        speeds = json.loads((Path(a.workloads) / "score_speeds.json").read_text()).get(layout, {})
        pf = a.score_prefill_tps or speeds.get("prefill_tps")
        dc = a.score_decode_tps or speeds.get("decode_tps")
        if not (pf and dc):
            sys.exit(f"no frozen score speeds for layout {layout!r}; pass --score-prefill-tps/--score-decode-tps")
        scorer = OnlineScorer(pf, dc)
        ev.listeners.append(scorer.feed)
        arms = [parse_arm(x) for x in a.arms.split(",")]
        bandit = make_bandit(a.bandit, len(arms), c=a.bandit_c, gamma=a.bandit_gamma, window=a.bandit_window,
                             exp3_gamma=a.exp3_gamma, fixed_arm=a.fixed_arm, robust_k=a.bandit_robust)
        shape_w = None
        if a.shape:
            vw = json.loads((Path(a.workloads) / "value_weights.json").read_text())
            if layout not in vw:
                sys.exit(f"no backlog potential for layout {layout!r} in value_weights.json")
            shape_w = [a.shape_scale * x for x in vw[layout]["weights"]]
        ctrl = Controller(scorer, policy, arms, bandit, ev, decide_every=a.decide_every,
                          seed=a.seed if a.bandit_seed is None else a.bandit_seed,
                          shape_w=shape_w, timeout_s=a.task_timeout, shape_deadline=a.shape_deadline,
                          credit=a.credit, w_slow=a.credit_w_slow)
        if a.bandit == "linucb" and a.credit != "task":
            sys.exit("--bandit linucb needs --credit task")
        if a.credit == "task":
            ev.listeners.append(ctrl.feed_task)
    prompts = PromptMaker(backend)
    await prompts.calibrate()
    runner = Runner(sched, workload, a.mix, a.rate, a.duration, a.seed, ev, prompts, a.task_timeout,
                    arrivals=a.arrivals, burst_factor=a.burst_factor, burst_frac=a.burst_frac,
                    delay_scale=a.delay_scale, growth_scale=a.growth_scale, trace=a.trace)
    if a.backend == "llama":
        n = len(await backend.slots())
        if n != a.slots:
            sys.exit(f"server has {n} slots but --slots {a.slots}; fix one of them")
    sampler = Sampler(backend, sched, sm, a.sample_interval,
                      container_id=container_id() if a.backend == "llama" else None,
                      cadvisor_url=a.cadvisor if a.backend == "llama" else None,
                      container_name=container_name())
    meta = dict(vars(a), started=time.time(), tok_per_char=prompts.tok_per_char,
                arrivals_effective=runner.arrivals, trace_effective=runner.trace,
                mix_layout=workload.mixes[a.mix].layout, **policy.describe())
    if ctrl:
        meta.update(policy=a.mode if a.mode in ("pertype", "adaptcap") else f"bandit_{a.bandit}", controller=ctrl.describe(),
                    score_speeds=dict(prefill_tps=ctrl.scorer.prefill_tps, decode_tps=ctrl.scorer.decode_tps))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    t_sched = asyncio.create_task(sched.run())
    t_samp = asyncio.create_task(sampler.run())
    t_ctrl = asyncio.create_task(ctrl.run()) if ctrl else None
    t0 = time.time()
    await runner.run()
    for _ in range(600):                      # let orphan requests of timed-out tasks drain
        if not sched._busy and sched.state.inflight == 0:
            break
        await asyncio.sleep(0.5)
    st = sched.state
    ev.write(ev="sched_final", inflight=st.inflight, held=dict(st.held_slots), free=sorted(st.free_slots),
             busy=dict(sched._busy), orphan=sorted(sched._orphan), qlen=len(sched.queue))
    sampler.stop(); sched.stop()
    if ctrl:
        ctrl.stop()
    await asyncio.gather(t_sched, t_samp, *([t_ctrl] if t_ctrl else []), return_exceptions=True)
    meta["wall_s"] = time.time() - t0
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    ev.close(); sm.close()
    await backend.close()
    print(f"done {out} in {meta['wall_s']:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["fake", "llama"], default="fake")
    p.add_argument("--url", default=f"http://localhost:{os.environ.get('AGENTSERVE_PORT', '18080')}")
    p.add_argument("--K", type=int, required=True, help="max in-flight requests")
    p.add_argument("--slots", type=int, default=4, help="server slots N (>= K)")
    p.add_argument("--cadvisor", default="http://localhost:18081", help="cAdvisor URL for container memory")
    p.add_argument("--rate", type=float, required=True, help="task arrivals per minute (mean)")
    p.add_argument("--mix", default="dev")
    p.add_argument("--mode", choices=["hold", "release", "threshold", "bandit", "agentix", "pertype", "adaptcap"], default="hold")
    p.add_argument("--agentix-beta", type=float, default=3.0, help="agentix: anti-starvation wait/service ratio")
    p.add_argument("--agentix-bins", default="5,20,60", help="agentix: attained-service queue bounds, seconds")
    p.add_argument("--threshold", default=None,
                   help="release when tool wait > threshold x re-prefill cost; inf=hold, 0=release; per-type a=3,*=inf")
    p.add_argument("--lane-share", type=float, default=0.0, help="share of contested dispatches given to ready steps")
    p.add_argument("--admit-limit", default=None, help="max concurrent agent tasks, or per-type a=2,b=1")
    p.add_argument("--prefill-tps", type=float, default=500.0, help="prefill tok/s used to price re-prefill")
    p.add_argument("--admit-ramp-s", type=float, default=0.0,
                   help="bandit: when the agent limit rises or is removed, admit one more agent every N s (0 = at once)")
    p.add_argument("--deadline-gate", action="store_true",
                   help="Phase 2: raise the agent limit when waiting agents would reach the task timeout before starting")
    p.add_argument("--deadline-max", type=int, default=8, help="largest limit the deadline gate asks for")
    p.add_argument("--deadline-window-s", type=float, default=300.0, help="window of the active-time estimate")
    p.add_argument("--deadline-step-s", type=float, default=15.0, help="the gate rises by at most one agent per this many seconds")
    p.add_argument("--deadline-s-scale", type=float, default=1.0, help="multiply the gate's active-time estimate")
    p.add_argument("--deadline-slow-fall", action="store_true", help="the gate falls one agent per step too")
    p.add_argument("--chat-guard-s", type=float, default=0.0,
                   help="Phase 2: the gate holds and falls while a new chat has waited longer than this")
    p.add_argument("--shape", action="store_true", help="Phase 2: credit decisions with the backlog-potential shaped score")
    p.add_argument("--shape-deadline", type=float, default=0.0,
                   help="Phase 2: potential term per waiting agent projected to miss the timeout (needs --deadline-gate)")
    p.add_argument("--shape-scale", type=float, default=1.0, help="multiply the fitted potential")
    p.add_argument("--type-arms", default="1/2,0/none,1/1,3/2",
                   help="pertype: arms per agent type, tau/limit; the --type-first-arm one is the warm start")
    p.add_argument("--type-first-arm", type=int, default=0, help="pertype: warm-start arm index")
    p.add_argument("--chat-tau", type=float, default=1.0, help="pertype: tau for chat types (never limited)")
    p.add_argument("--dual-eta", type=float, default=0.1, help="pertype: step of the slot-budget price")
    p.add_argument("--no-local-search", action="store_true", help="pertype: every position re-chooses each decision")
    p.add_argument("--cap-arms", default=None, help="adaptcap: caps K, comma-separated; the first is the warm start (default K down to 1)")
    p.add_argument("--cap-p99-target", type=float, default=300.0, help="adaptcap: p99 task-time target, seconds")
    p.add_argument("--arms", default=DEFAULT_ARMS, help="bandit arms, comma-separated tau/lambda/a; the first is in force until the first decision")
    p.add_argument("--bandit", choices=["ducb", "swucb", "exp3", "fixed", "linucb"], default="ducb",
                   help="linucb: contextual (needs --credit task); --bandit-c is its exploration weight, --bandit-gamma its discount")
    p.add_argument("--bandit-c", type=float, default=1.0, help="UCB exploration weight")
    p.add_argument("--bandit-gamma", type=float, default=0.9, help="DUCB discount per decision")
    p.add_argument("--bandit-window", type=int, default=10, help="SW-UCB window, in decisions")
    p.add_argument("--bandit-robust", type=float, default=0.0,
                   help="UCB: clip rewards to median +- k x MAD and scale the bonus by the MAD (0 = off)")
    p.add_argument("--exp3-gamma", type=float, default=0.1, help="EXP3 exploration mix")
    p.add_argument("--fixed-arm", type=int, default=0, help="arm index for --bandit fixed")
    p.add_argument("--credit", choices=["epoch", "task"], default="epoch",
                   help="bandit: credit each decision with its epochs' score, or with the outcomes of the tasks submitted under it")
    p.add_argument("--credit-w-slow", type=float, default=1.0, help="bandit --credit task: weight of a task's slowdown above 3")
    p.add_argument("--decide-every", type=int, default=1, help="epochs of 30 s per decision")
    p.add_argument("--bandit-seed", type=int, default=None, help="controller RNG seed (default: --seed)")
    p.add_argument("--score-prefill-tps", type=float, default=None, help="override the frozen layout prefill speed")
    p.add_argument("--score-decode-tps", type=float, default=None, help="override the frozen layout decode speed")
    p.add_argument("--arrivals", choices=["poisson", "bursty", "trace", "day"], default="poisson")
    p.add_argument("--trace", default=None, help="arrival trace CSV for --arrivals trace (or set in the mix)")
    p.add_argument("--delay-scale", type=float, default=1.0, help="multiply every sampled tool delay")
    p.add_argument("--growth-scale", type=float, default=1.0, help="multiply context growth per step")
    p.add_argument("--burst-factor", type=float, default=10.0, help="burst rate / quiet rate (BurstGPT peak/mean ~10)")
    p.add_argument("--burst-frac", type=float, default=0.1, help="fraction of time in burst state")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--duration", type=float, default=600, help="arrival window seconds")
    p.add_argument("--task-timeout", type=float, default=900)
    p.add_argument("--sample-interval", type=float, default=0.25)
    p.add_argument("--workloads", default=str(Path(__file__).resolve().parents[1] / "workloads"))
    p.add_argument("--note", default="", help="free text: KV layout, mmap, image tag")
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
