# Memory-aware scheduling of LLM agents: Phase 1 code and data

Code, configurations and recorded runs for the Phase 1 study of memory-aware agent serving.

**The question.** LLM agents alternate model calls with tool calls. On a `llama.cpp` server running on CPU, memory is a pool of KV-cache slots reserved at startup. So the scheduling question is what to do with an agent's slot while it waits on a tool:

- **hold:** keep the KV, so the next step only prefills new tokens, but the slot sits idle in the meantime;
- **release:** free the slot for other work and re-prefill the whole context when the agent returns.

Every figure, table and number in the study can be rebuilt from the recorded runs here in about 15 seconds on a laptop, with no GPU, model or Docker.

## How it works

```
 workload runner ──► scheduler ──► llama-server (Docker, N KV slots, memory cap)
  (synthetic chat     FIFO queue,          │
   and agent tasks,   at most K calls      │ /metrics, /slots
   seeded arrivals)   at once; hold or     ▼
                      release on tool   sampler (every 250 ms: queue, slots, KV, container memory)
                      waits                │
                                           ▼
                           results/<set>/<cell>/ events.jsonl, samples.jsonl, meta.json
                                           │
                                           ▼
                           analysis/ and report/make_figures_v2.py → figures, tables, numbers
```

1. The **workload runner** generates tasks from a seed. Chat tasks make one or a few model calls. Agent tasks make several, each followed by a simulated tool wait that appends tokens to the context.
2. Every model call goes through the **scheduler**, which queues calls, runs at most *K* at once and decides what happens to an agent's slot during each tool wait.
3. **llama-server** runs Llama-3.2-1B-Instruct (4-bit) on CPU in a Docker container with a fixed number of slots and a memory cap.
4. A **sampler** records scheduler state and container memory during the run. Everything is written to one folder per run.
5. The **analysis scripts** read those folders and produce every figure and table.

## Key terms

| term | meaning |
|:--|:--|
| **slot** | one KV-cache region on the server, reserved at startup for a context of up to *C* tokens |
| **layout** *N*×*C* | *N* slots of *C* tokens each, e.g. 4×4k = 4 slots of 4,096 tokens |
| ***K*** | the scheduler's concurrency cap: how many model calls may run at once (≤ *N*) |
| **hold / release** | during an agent's tool wait, keep its slot and KV (hold) or free it and rebuild the context later (release) |
| **task type** | a kind of task with fitted length and step distributions, e.g. `short-chat`, `tool-agent`, `coding-agent-long` (`agentserve/workloads/archetypes.yaml`) |
| **mix** | the weights over task types for a run. Calibration mixes: `dev` (balanced), `heldout-chat` (chat-heavy), `heldout-agent` (agent-heavy), `shift` (chat → agent mid-run), `long-context` (long agents). Evaluation workloads: `bursty-chat`, `flaky-tools`, `drifting`, `overload`, `long-horizon`, `gaming-trap` |
| **Baseline 1** | FIFO with a fixed *K* where every agent always holds or always releases (`--mode hold` / `--mode release`) |
| **Baseline 2 (τ, λ, a)** | the tuned policy (`--mode threshold`): hold if the tool wait ≤ τ × the cost of rebuilding the context, else release (`--threshold`); give running agents a share λ of contested dispatches (`--lane-share`); let at most *a* agents hold a slot at once (`--admit-limit`). τ = ∞ is always hold, τ = 0 always release |
| **stage 1** | the grid of 15 Baseline 2 settings × 6 evaluation workloads (result sets `stage1_*`) |
| **normalised gap** | a setting's shortfall on a workload: (best − score) / (best − worst), so 0 = best setting, 1 = worst |
| **cell / set** | a cell is one run (one folder); a set is a folder of related cells, e.g. one sweep |

## Contents

```
.
├── agentserve/
│   ├── agentserve/          scheduler and policies, workload runner, llama-server client, sampler
│   ├── analysis/            per-run metrics and plots; rescore.py = stage 1 evaluation score
│   ├── scripts/             experiment and sweep drivers
│   └── workloads/           task types and mixes (YAML)
├── server/                  docker compose for llama-server and monitoring; one env file per layout
├── models/                  which model file to download (weights not included)
├── data/
│   ├── fits_*.json          dataset fits, with the fit_*.py scripts that made them
│   └── results/             recorded runs, 32 sets as .tar.gz (40 MB)
├── report/
│   ├── make_figures_v2.py   every figure, table and number
│   └── stage1_tables.py     stage 1 tables under the original score
└── REPRODUCE.md             server configurations, every set of runs and its command, procedure
```

## Setup

You need Python 3.10+ to rebuild the figures or try the simulated backend. Real experiments also need Linux, Docker with `docker compose` v2, the model file, and 4 GB of free RAM (20 GB for the largest layout).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
data/unpack_results.sh            # recorded runs → agentserve/results/ (≈ 820 MB)
```

`requirements.txt` gives minimum versions that work on current Python. To match the recorded runs exactly, use Python 3.12 with `agentserve/requirements.txt`. Those pins don't install on Python 3.13+.

For real experiments:
1. Download the model into `models/` as described in [`models/README.md`](models/README.md).
2. If you run Docker rootless, set `DOCKER_ROOT` in `server/.env`.
3. Start the server with `cd server && docker compose --env-file .env up -d`, and check it with `curl localhost:18080/health`.

## Quick start

Rebuild every figure and table from the recorded runs:

```bash
python report/make_figures_v2.py                      # all figures and tables; prints every number
python report/make_figures_v2.py --only fig_grid      # one figure
python agentserve/analysis/rescore.py agentserve out/ # stage 1 evaluation score only
```

Figures go to `report/figures_v2/` and tables to `report/`. Both are generated locally and not tracked in git.

Try the harness without a model:

```bash
cd agentserve
python scripts/run_experiment.py --backend fake --K 4 --rate 8 --mix dev --seed 1 --duration 40 --out results/smoke
python analysis/plots.py results/smoke
```

Run a real experiment, after the server is up:

```bash
cd agentserve
python scripts/run_experiment.py --backend llama --K 4 --rate 20 --mix dev --mode hold \
    --seed 1 --duration 180 --task-timeout 240 --out results/K4_r20_dev_hold_s1
```

[REPRODUCE.md](REPRODUCE.md) has the server layouts, the exact command for every set of runs, and the checks a new machine must pass before its runs can be pooled with the recorded ones.

## Run data

Each archive in `data/results/` unpacks to `agentserve/results/<set>/`. To unpack only some sets, name them: `data/unpack_results.sh sweep3 stage1_4x4k`. Each run folder is named `K<cap>_r<arrivals per min>_<mix>_<mode>_s<seed>[_d<delay scale>][_g<growth scale>]` and contains:

| file | contents |
|:--|:--|
| `meta.json` | full settings, server layout, host note, wall time |
| `events.jsonl` | one line per event; `done` holds per-request tokens and prefill/decode ms, `task_done` per-task type, outcome, steps and duration |
| `samples.jsonl` | every 250 ms: queue length, requests in flight, slots held, per-slot KV tokens, container memory |

## Source datasets

Task lengths, step counts and arrival times are fitted from three public datasets. Only the fits (`data/fits_*.json`) are included:

| dataset | source | refit with |
|:--|:--|:--|
| BurstGPT | [HPMLL/BurstGPT](https://github.com/HPMLL/BurstGPT), `BurstGPT_1.csv` | `python data/fit_burstgpt.py data/raw/BurstGPT_1.csv` |
| WildChat | [allenai/WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) (accept its terms) | `python data/fit_wildchat.py data/raw/wildchat_400.jsonl` |
| SWE-agent | [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories), fetched by the script | `python data/fit_swe_agent.py data/raw/swe_agent_300.jsonl 3` |

The WildChat and SWE-agent fits count tokens through a running llama-server.

## License

The code, configurations and recorded runs are released under the [MIT License](LICENSE). The source datasets and the Llama 3.2 model are not included and keep their own licences.
