# Memory-aware scheduling of LLM agents

Code, configurations and recorded runs for a two-phase study of memory-aware agent serving on a small CPU server.

**The question.** LLM agents alternate model calls with tool calls. On a `llama.cpp` server running on CPU, memory is a pool of KV-cache slots reserved at startup. So the scheduling question is what to do with an agent's slot while it waits on a tool, and how many agents to let in at once:

- **hold:** keep the KV, so the next step only prefills new tokens, but the slot sits idle in the meantime;
- **release:** free the slot for other work and re-prefill the whole context when the agent returns;
- **admission:** cap how many agents are started at once, since every started agent competes for slots for its whole lifetime.

**Phase 1** measured this trade-off and evaluated fixed policies: two FIFO baselines and a tuned policy with three knobs, over a grid of settings on six evaluation workloads. **Phase 2** built online controllers that change the knobs during a run: a deadline-aware admission gate, and bandit controllers that learn which setting to apply. [`data/results/RESULTS.md`](data/results/RESULTS.md) summarises what each phase found.

Every figure, table and number can be rebuilt from the recorded runs here on a laptop, with no GPU, model or Docker.

## How it works

```
 workload runner ──► scheduler ──► llama-server (Docker, N KV slots, memory cap)
  (synthetic chat     FIFO queue,          │
   and agent tasks,   at most K calls      │ /metrics, /slots
   seeded arrivals)   at once; hold or     ▼
                      release on tool   sampler (every 250 ms: queue, slots, KV, container memory)
                      waits; agent         │
                      admission            │
        ▲                                  ▼
        └── controller (Phase 2) ◄── online score of every 30 s epoch, from the event stream
                                           │
                                           ▼
                           results/<set>/<cell>/ events.jsonl, samples.jsonl, meta.json
                                           │
                                           ▼
                 analysis/, agentserve/scripts/ and report/*.py → figures, tables, numbers
```

1. The **workload runner** generates tasks from a seed. Chat tasks make one or a few model calls. Agent tasks make several, each followed by a simulated tool wait that appends tokens to the context.
2. Every model call goes through the **scheduler**, which queues calls, runs at most *K* at once, decides what happens to an agent's slot during each tool wait, and admits at most *a* agents at once.
3. **llama-server** runs Llama-3.2-1B-Instruct (4-bit) on CPU in a Docker container with a fixed number of slots and a memory cap.
4. A **sampler** records scheduler state and container memory during the run. Everything is written to one folder per run.
5. In Phase 2 a **controller** reads the run's events as they happen, scores each 30 s epoch with the evaluation score, and changes the scheduler's knobs during the run.
6. The **analysis scripts** read the run folders and produce every figure and table.

## Key terms

| term | meaning |
|:--|:--|
| **slot** | one KV-cache region on the server, reserved at startup for a context of up to *C* tokens |
| **layout** *N*×*C* | *N* slots of *C* tokens each, e.g. 4×4k = 4 slots of 4,096 tokens |
| ***K*** | the scheduler's concurrency cap: how many model calls may run at once (≤ *N*) |
| **hold / release** | during an agent's tool wait, keep its slot and KV (hold) or free it and rebuild the context later (release) |
| **task type** | a kind of task with fitted length and step distributions, e.g. `short-chat`, `tool-agent`, `coding-agent-long` (`agentserve/workloads/archetypes.yaml`) |
| **mix** | the weights over task types for a run. Calibration mixes: `dev` (balanced), `heldout-chat` (chat-heavy), `heldout-agent` (agent-heavy), `shift` (chat → agent mid-run), `long-context` (long agents). Evaluation workloads: `bursty-chat`, `flaky-tools`, `drifting`, `overload`, `long-horizon`, `gaming-trap`. Phase 2 adds `workday` (one real day of traffic, `workloads/realworld.yaml`) and long drifting (drifting with 2 h of arrivals) |
| **Baseline 1** | FIFO with a fixed *K* where every agent always holds or always releases (`--mode hold` / `--mode release`) |
| **Baseline 2 (τ, λ, a)** | the tuned policy (`--mode threshold`): hold if the tool wait ≤ τ × the cost of rebuilding the context, else release (`--threshold`); give running agents a share λ of contested dispatches (`--lane-share`); let at most *a* agents be started and unfinished at once (`--admit-limit`). τ = ∞ is always hold, τ = 0 always release. A setting is written τ1 λ1 a2 |
| **stage 1** | the grid of 15 Baseline 2 settings × 6 evaluation workloads (result sets `stage1_*`) |
| **score** | the evaluation score fixed before the first Phase 1 run: per 30 s epoch, agent steps completed + chats answered within 15 s − 5 × timeouts − 2 × (worst task type's median slowdown above 3), summed over the run (`analysis/rescore.py`). Higher is better; it is negative on overloaded workloads |
| **best fixed / best single setting** | the best Baseline 2 setting per workload in hindsight, and the one setting with the smallest worst-case shortfall across workloads (τ1 λ1 a2) |
| **gate** | Phase 2's deadline-aware admission gate: it raises the agent limit only as far as needed for waiting agents to finish before the timeout, and holds it while chats wait (`--deadline-gate`) |
| **per-task credit** | Phase 2's reward for a learning controller: each task's outcome is credited to the setting in force when the task arrived, not to the epoch in which it ends (`--credit task`) |
| **cell / set** | a cell is one run (one folder); a set is a folder of related cells, e.g. one sweep |

## Contents

```
.
├── agentserve/
│   ├── agentserve/          scheduler and policies, workload runner, llama-server client, sampler;
│   │                        controller.py (Phase 2 controllers) and score.py (the score, online)
│   ├── analysis/            per-run metrics and plots; rescore.py = the evaluation score
│   ├── scripts/             experiment and sweep drivers; Phase 2 run lists (phase2_*.list),
│   │                        run queue, comparability checks and analyses
│   └── workloads/           task types and mixes (YAML), frozen score speeds
├── server/                  docker compose for llama-server and monitoring; one env file per layout
├── models/                  which model file to download (weights not included)
├── data/
│   ├── fits_*.json          dataset fits, with the fit_*.py scripts that made them
│   └── results/             recorded runs as .tar.gz (Phase 1: 32 sets, Phase 2: 14 archives, 93 MB),
│                            and RESULTS.md, a summary of both phases
├── report/
│   ├── make_figures_v2.py   every Phase 1 figure, table and number
│   ├── stage1_tables.py     stage 1 tables under the original score
│   ├── make_phase2_figures.py  every Phase 2 figure
│   ├── make_latency_main.py  main-body latency figure
│   ├── phase2_tables.py     every Phase 2 table
│   └── compact_allruns.py   run list, one row per run
└── REPRODUCE.md             server configurations, every set of runs and its command, procedure
```

## Setup

You need Python 3.10+ to rebuild the figures or try the simulated backend. Real experiments also need Linux, Docker with `docker compose` v2, the model file, and 4 GB of free RAM (20 GB for the largest layout).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
data/unpack_results.sh            # recorded runs → agentserve/results/ (≈ 2 GB)
```

`requirements.txt` gives minimum versions that work on current Python. To match the recorded runs exactly, use Python 3.12 with `agentserve/requirements.txt`. Those pins don't install on Python 3.13+.

For real experiments:
1. Download the model into `models/` as described in [`models/README.md`](models/README.md).
2. If you run Docker rootless, set `DOCKER_ROOT` in `server/.env`.
3. Start the server with `cd server && docker compose --env-file .env up -d`, and check it with `curl localhost:18080/health`.
4. For the bursty-chat and workday workloads, download `BurstGPT_1.csv` into `data/raw/` (see Source datasets).

## Quick start

Rebuild every figure and table from the recorded runs:

```bash
python report/make_figures_v2.py                      # Phase 1: all figures and tables; prints every number
python report/make_figures_v2.py --only fig_grid      # one figure
python agentserve/analysis/rescore.py agentserve out/ # stage 1 evaluation score only
python report/make_phase2_figures.py                  # Phase 2: all figures
python report/phase2_tables.py                        # Phase 2: all tables
python report/make_latency_main.py                    # Phase 2: main-body latency figure
python report/compact_allruns.py                      # Phase 2: compact run list (after phase2_tables.py)
```

Figures go to `report/figures_v2/` and `report/figures_phase2/`, tables to `report/`. All are generated locally and not tracked in git. The Phase 2 scripts read the run summaries in `agentserve/results/` (`phase2_all_runs.json` and others), which are unpacked with the runs. To recompute them from the runs:

```bash
cd agentserve
python scripts/phase2_all_runs.py                     # score every Phase 2 and baseline run
python scripts/phase2_latency.py                      # latency, throughput and memory
python scripts/adaptivity_analysis.py --out results/adaptivity_s1.json
python scripts/contextual_offline.py --target workload --out results/contextual_offline_s1.json
```

Try the harness without a model:

```bash
cd agentserve
python scripts/run_experiment.py --backend fake --K 4 --rate 8 --mix dev --seed 1 --duration 40 --out results/smoke
python analysis/plots.py results/smoke
```

Run a real experiment, after the server is up. A fixed policy:

```bash
cd agentserve
python scripts/run_experiment.py --backend llama --K 4 --rate 20 --mix dev --mode hold \
    --seed 1 --duration 180 --task-timeout 240 --out results/K4_r20_dev_hold_s1
```

The deadline-aware admission gate, as evaluated:

```bash
python scripts/run_experiment.py --backend llama --K 4 --slots 4 --rate 20 --mix flaky-tools \
    --mode threshold --threshold 1 --lane-share 1 --admit-limit 2 \
    --deadline-gate --deadline-max 16 --deadline-s-scale 1 --chat-guard-s 10 \
    --seed 1 --duration 600 --task-timeout 900 --prefill-tps 500 --out results/K4_r20_flaky-tools_gate_s1
```

The contextual bandit (LinUCB) with per-task credit, on the workday:

```bash
python scripts/run_experiment.py --backend llama --K 4 --slots 4 --rate 20 --mix workday \
    --mode bandit --bandit linucb --credit task --decide-every 4 --admit-ramp-s 15 --bandit-gamma 0.95 --bandit-c 1 \
    --seed 1 --duration 7200 --task-timeout 900 --prefill-tps 500 --out results/K4_r20_workday_linucb_s1
```

`--mode bandit --bandit {ducb, swucb, exp3, linucb, fixed}` selects the learner and `--arms` its settings (default: release and τ ∈ {0, 1, 3, 10} with λ1 a2). `--mode pertype` is the per-task-type controller, `--mode adaptcap` an adaptive concurrency cap, and `--mode agentix` an Agentix-style least-attained-service scheduler. `python scripts/run_experiment.py --help` lists every flag.

[REPRODUCE.md](REPRODUCE.md) has the server layouts, the exact command for every set of runs, and the checks a new machine must pass before its runs can be pooled with the recorded ones.

## Run data

Each archive in `data/results/` unpacks into `agentserve/results/`. To unpack only some, name them: `data/unpack_results.sh sweep3 stage1_4x4k`. Each run folder is named `K<cap>_r<arrivals per min>_<mix>_<mode>_s<seed>[_d<delay scale>][_g<growth scale>]` (Phase 2 runs name the controller in place of the mode), and a folder whose name ends in `.stopped_<reason>` or `.failed.<time>` is a run that was interrupted and rerun in full. Each run folder contains:

| file | contents |
|:--|:--|
| `meta.json` | full settings, server layout, host note, wall time |
| `events.jsonl` | one line per event; `done` holds per-request tokens and prefill/decode ms, `task_done` per-task type, outcome, steps and duration; Phase 2 adds `ctrl` (every controller decision) and `gate` (the gate's target limit) |
| `samples.jsonl` | every 250 ms: queue length, requests in flight, slots held, per-slot KV tokens, container memory |

The Phase 2 archives are listed in [REPRODUCE.md](REPRODUCE.md#phase-2). `phase2_checks` holds the comparability checks, and `phase2_summaries` the run summaries the Phase 2 figure and table scripts read.

## Source datasets

Task lengths, step counts and arrival times are fitted from three public datasets. Only the fits (`data/fits_*.json`) are included:

| dataset | source | refit with |
|:--|:--|:--|
| BurstGPT | [HPMLL/BurstGPT](https://github.com/HPMLL/BurstGPT), `BurstGPT_1.csv` | `python data/fit_burstgpt.py data/raw/BurstGPT_1.csv` |
| WildChat | [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (accept its terms) | `python data/fit_wildchat.py data/raw/wildchat_400.jsonl` |
| SWE-agent | [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), fetched by the script | `python data/fit_swe_agent.py data/raw/swe_agent_300.jsonl 3` |

The WildChat and SWE-agent fits count tokens through a running llama-server. The bursty-chat and workday workloads replay BurstGPT arrival times, so running them (not analysing the recorded runs) needs `data/raw/BurstGPT_1.csv`.

## License

The code, configurations and recorded runs are released under the [MIT License](LICENSE). The source datasets and the Llama 3.2 model are not included and keep their own licences.

## Caution: running the server stack

The Docker setups in `server/` (both `docker-compose.yml` and `generic/docker-compose.yml`) open the model server, cAdvisor, Prometheus and Grafana on `127.0.0.1` only, so they can be reached from the machine they run on and from nowhere else. Grafana runs without a login and gives every visitor admin rights, which is convenient on your own machine but unsafe on a network. Keep the `127.0.0.1` bindings. To watch a run on a remote machine, forward the ports over SSH (for example `ssh -L 3000:127.0.0.1:3000 <host>`) rather than opening them, and enable a Grafana login before exposing it in any other way.

Earlier versions of `server/generic/docker-compose.yml` opened these ports on every network interface. If you used that file on a machine reachable from other computers, update to the current version.
