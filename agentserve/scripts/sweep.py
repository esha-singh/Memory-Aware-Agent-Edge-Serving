#!/usr/bin/env python3
"""
Grid over K x rate x mix x seed x mode x delay-scale x (threshold x lane-share x admit-limit).
Restarts the server per run when --restart is set so each cell starts with an empty KV cache.
Skips cells that already finished.

Stage 1 grid: thresholds {0,1,3,10,inf} x (lane share, admission limit) in
{(0,none),(1,none),(1,2)}. The knobs are crossed as a product, so the 15-configuration grid is two sweeps
into one directory; scripts/stage1_seed1.sh does this for both layouts:
  sweep.py --backend llama --slots 4 --K 4 --rate 20 --mix flaky-tools bursty-chat drifting overload \
      --mode threshold --threshold 0 1 3 10 inf --lane-share 0 --admit-limit none \
      --seeds 1 --duration 600 --task-timeout 900 --restart --out results/stage1_4x4k
  sweep.py ... (same) ... --lane-share 1 --admit-limit none 2 --out results/stage1_4x4k
"""
import argparse
import itertools
import subprocess
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def restart_server(env_file=None):
    """Recreate the llama container from server/docker-compose.yml so every cell starts with empty slots.
    env_file: extra env file layered over server/.env (e.g. .env.longctx, .env.xl) to pick the config."""
    import time
    import urllib.request
    # AGENTSERVE_SERVER_DIR points at a host-specific server directory (compose file plus .env*)
    # when this tree's server/ is not the one running on the host.
    server = Path(os.environ.get("AGENTSERVE_SERVER_DIR") or HERE.parents[1] / "server")
    compose = server / "docker-compose.yml"
    envs = ["--env-file", str(server / ".env")]
    if env_file:
        envs += ["--env-file", str(server / env_file)]
    # parallel streams (2026-12-10): AGENTSERVE_INSTANCE=<x> runs its own server, container llama-<x> in
    # compose project agentserve-<x>, on port AGENTSERVE_PORT. Unset, this is the single server as before.
    inst, port = os.environ.get("AGENTSERVE_INSTANCE", ""), os.environ.get("AGENTSERVE_PORT", "18080")
    env, proj = dict(os.environ), []
    if inst:
        env.update(LLAMA_CONTAINER=f"llama-{inst}", LLAMA_PORT=port)
        proj = ["-p", f"agentserve-{inst}"]
    subprocess.run(["docker", "compose", "-f", str(compose), *proj, *envs, "up", "-d", "--force-recreate", "llama"],
                   check=True, capture_output=True, env=env)
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2)
            time.sleep(2)
            return
        except Exception:
            time.sleep(1)
    sys.exit("llama-server did not become healthy after restart")


def _tag(prefix, v, default):
    if v is None or v == default:
        return ""
    return f"_{prefix}{str(v).replace('*', 'all').replace('=', '-').replace(',', '+')}"


def main(a):
    knobs = list(itertools.product(a.threshold, a.lane_share, a.admit_limit))
    cells = list(itertools.product(a.K, a.rate, a.mix, a.seeds, a.mode, a.delay_scale))
    for K, rate, mix, seed, mode, ds in cells:
        for thr, lane, lim in (knobs if mode == "threshold" else [(None, None, None)]):
            tag = f"_d{ds:g}" if ds != 1 else ""
            if mode == "threshold":
                tag += _tag("t", thr, None) + _tag("l", lane, None) + _tag("a", lim, "none")
            out = Path(a.out) / f"K{K}_r{rate:g}_{mix}_{mode}_s{seed}{tag}"
            if (out / "meta.json").exists() and '"wall_s"' in (out / "meta.json").read_text():
                print("skip", out); continue
            if a.restart and a.backend == "llama":
                restart_server(a.env_file)
            cmd = [sys.executable, str(HERE / "run_experiment.py"), "--backend", a.backend, "--K", str(K),
                   "--slots", str(a.slots), "--rate", str(rate), "--mix", mix, "--mode", mode,
                   "--seed", str(seed), "--duration", str(a.duration), "--out", str(out), "--note", a.note,
                   "--arrivals", a.arrivals, "--task-timeout", str(a.task_timeout), "--delay-scale", str(ds),
                   "--growth-scale", str(a.growth_scale), "--prefill-tps", str(a.prefill_tps),
                   "--workloads", a.workloads]
            if a.trace:
                cmd += ["--trace", a.trace]
            if mode == "threshold":
                if thr is not None:
                    cmd += ["--threshold", str(thr)]
                if lane is not None:
                    cmd += ["--lane-share", str(lane)]
                if lim is not None and lim != "none":
                    cmd += ["--admit-limit", str(lim)]
            print(" ".join(cmd)); subprocess.run(cmd, check=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["fake", "llama"], default="fake")
    p.add_argument("--K", type=int, nargs="+", required=True)
    p.add_argument("--rate", type=float, nargs="+", required=True)
    p.add_argument("--mix", nargs="+", default=["dev"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--mode", nargs="+", default=["hold"], help="hold release threshold")
    p.add_argument("--threshold", nargs="+", default=[None], help="threshold multipliers (inf, 0, 3, or per-type a=3,*=inf)")
    p.add_argument("--lane-share", nargs="+", default=[None])
    p.add_argument("--admit-limit", nargs="+", default=["none"])
    p.add_argument("--prefill-tps", type=float, default=500.0)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--duration", type=float, default=600)
    p.add_argument("--restart", action="store_true")
    p.add_argument("--env-file", default=None, help="server env file layered over .env on --restart")
    p.add_argument("--arrivals", choices=["poisson", "bursty", "trace"], default="poisson")
    p.add_argument("--trace", default=None)
    p.add_argument("--task-timeout", type=float, default=600)
    p.add_argument("--delay-scale", type=float, nargs="+", default=[1.0])
    p.add_argument("--growth-scale", type=float, default=1.0)
    p.add_argument("--workloads", default=str(HERE.parent / "workloads"))
    p.add_argument("--note", default="")
    p.add_argument("--out", required=True)
    main(p.parse_args())
