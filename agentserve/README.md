# agentserve: Phase 1 harness for memory-aware agent serving

FIFO scheduler with fixed concurrency in front of `llama-server`, a stochastic agent
workload runner, a memory sampler, and analysis scripts. Everything is seeded.

## Quick start (no model needed)

    python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
    python scripts/run_experiment.py --backend fake --K 4 --rate 6 --mix dev --seed 1 \
        --duration 60 --out results/smoke
    python analysis/plots.py results/smoke

## Real backend

    docker/run_server.sh 8 16384 3g        # slots, total ctx, cgroup cap
    python scripts/run_experiment.py --backend llama --K 4 --rate 6 --mix dev --seed 1 \
        --duration 600 --mode hold --out results/K4_r6_dev_s1

## Sweeps

    python scripts/sweep.py --K 1 2 4 6 8 --rate 4 8 12 --mix dev --seeds 1 2 3 \
        --duration 600 --out results/sweep1
    python analysis/plots.py results/sweep1

## Layout

- `agentserve/` scheduler, policies, runner, llama client, sampler
- `workloads/` archetypes and mixes (YAML)
- `scripts/` experiment and sweep drivers
- `analysis/` metrics and figures
- `docker/` pinned llama-server launch

## Day-one checks

1. `curl localhost:8080/metrics` shows `llamacpp:kv_cache_tokens` and
   `llamacpp:requests_processing`. If not, the pinned image lacks `--metrics`.
2. `curl localhost:8080/slots` returns per-slot state. If 501, add `--slots` to the
   launch flags.
3. Confirm whether KV is partitioned per slot (default) or unified (`--kv-unified`).
   Record which in `results/<run>/meta.json` via `--note`.
4. Decide mmap on or off (`--no-mmap` locks weights resident). Record it.
