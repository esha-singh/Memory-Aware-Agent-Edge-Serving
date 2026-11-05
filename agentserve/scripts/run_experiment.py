#!/usr/bin/env python3
"""
Run one configuration. Writes events.jsonl, samples.jsonl, meta.json into --out.

--mode hold | release         Phase 1 global policies (FIFOFixed)
--mode threshold              Baseline 2 fixed-configuration policy (ThresholdPolicy) with
                              --threshold, --lane-share, --admit-limit, --prefill-tps
Per-type knobs take "arch=value,arch=value" (use * for the default), e.g.
  --threshold "long-horizon-agent=3,*=inf" --admit-limit "long-horizon-agent=2"
"""
import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentserve.backend import FakeBackend, LlamaBackend
from agentserve.config import load_workload
from agentserve.log import JsonlWriter
from agentserve.runner import PromptMaker, Runner
from agentserve.sampler import Sampler
from agentserve.scheduler import FIFOFixed, Scheduler, ThresholdPolicy


def container_id(name="llama") -> str | None:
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
    thr = parse_knob(a.threshold, float)
    lim = parse_knob(a.admit_limit, int)
    return ThresholdPolicy(threshold=math.inf if thr is None else thr, lane_share=a.lane_share,
                           admit_limit=lim, prefill_tps=a.prefill_tps)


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
                      cadvisor_url=a.cadvisor if a.backend == "llama" else None)
    meta = dict(vars(a), started=time.time(), tok_per_char=prompts.tok_per_char,
                arrivals_effective=runner.arrivals, trace_effective=runner.trace,
                mix_layout=workload.mixes[a.mix].layout, **policy.describe())
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    t_sched = asyncio.create_task(sched.run())
    t_samp = asyncio.create_task(sampler.run())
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
    await asyncio.gather(t_sched, t_samp, return_exceptions=True)
    meta["wall_s"] = time.time() - t0
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    ev.close(); sm.close()
    await backend.close()
    print(f"done {out} in {meta['wall_s']:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["fake", "llama"], default="fake")
    p.add_argument("--url", default="http://localhost:18080")
    p.add_argument("--K", type=int, required=True, help="max in-flight requests")
    p.add_argument("--slots", type=int, default=4, help="server slots N (>= K)")
    p.add_argument("--cadvisor", default="http://localhost:18081", help="cAdvisor URL for container memory")
    p.add_argument("--rate", type=float, required=True, help="task arrivals per minute (mean)")
    p.add_argument("--mix", default="dev")
    p.add_argument("--mode", choices=["hold", "release", "threshold"], default="hold")
    p.add_argument("--threshold", default=None,
                   help="release when tool wait > threshold x re-prefill cost; inf=hold, 0=release; per-type a=3,*=inf")
    p.add_argument("--lane-share", type=float, default=0.0, help="share of contested dispatches given to ready steps")
    p.add_argument("--admit-limit", default=None, help="max concurrent agent tasks, or per-type a=2,b=1")
    p.add_argument("--prefill-tps", type=float, default=500.0, help="prefill tok/s used to price re-prefill")
    p.add_argument("--arrivals", choices=["poisson", "bursty", "trace"], default="poisson")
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
