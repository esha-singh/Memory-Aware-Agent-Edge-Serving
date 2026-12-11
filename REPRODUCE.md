# Reproducing the results

This file lists the server configurations, the command and output folder of every set of runs, one sample record from each dataset, and the procedure for rerunning them, for Phase 1 and then [Phase 2](#phase-2). Setup instructions are in the [README](README.md).

## From the recorded runs

```bash
data/unpack_results.sh
python report/make_figures_v2.py            # every figure and table, plus every number in the study
python report/stage1_tables.py              # stage 1 tables under the original (pre-registered) score
```

## Server configurations

All layouts share `server/.env`: llama.cpp image `server-b11783`, `THREADS=8`, `BATCH=2048`, `UBATCH=512`, `CACHE_RAM=0`. Each other env file is layered on top of it.

| layout | env file | slots × context | total `CTX` | memory cap | CPUs | workloads |
|:--|:--|:--|--:|:--|:--|:--|
| A, 4×4k   | `.env`         | 4 × 4096   | 16 384  | 3 GB  | 8  | `workloads/` |
| B, 8×2k   | `.env.mem8`    | 8 × 2048   | 16 384  | 3 GB  | 8  | `workloads_2048/` |
| A8, 8×4k  | `.env.a8`      | 8 × 4096   | 32 768  | 3 GB  | 8  | `workloads/` |
| C, 4×16k  | `.env.longctx` | 4 × 16 384 | 65 536  | 5 GB  | 8  | `workloads/` |
| XL, 8×32k | `.env.xl`      | 8 × 32 768 | 262 144 | 16 GB | 16 | `workloads/` |

## Sets of runs

Mix names: `dev` = balanced, `heldout-chat` = chat-heavy, `heldout-agent` = agent-heavy, `shift` = chat → agent shift, `long-context` = long-agent. Window and timeout are in seconds.

| set | layout | mix | K | rate /min | mode | seeds | window / timeout | used for |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| `profile_4slot`, `profile_8slot` | A, B | single requests | 1 | – | – | – | – | prefill and decode speed |
| `sweep3`, `sweep4` | A | dev | 1–4 | 20 30 40 | hold; release | 1 | 180 / 240 | concurrency cap, load curves |
| `sweep5` | A | dev | 4 | 20 | both | 1 | 180 / 240 | tool delay 3×, 10× |
| `sweep6` | A | heldout-chat, heldout-agent | 2 4 | 30 | both | 1 | 180 / 240 | held-out mixes |
| `sweep7_agent_fair` | A | heldout-agent | 4 | 15 20 | both | 1 | 180 / 240 | agent-heavy at lower rate |
| `sweep8_seeds` | A | dev, heldout-chat, heldout-agent | 4 | 20 30 | both | 2 3 | 180 / 240 | seeds for the above |
| `sweep9_shift` | A | shift | 4 | 25 | both | 1 2 3 | 300 / 240 | mix shift |
| `sweep10_mem8` | B | dev | 2 4 6 8 | 30 | hold | 1 | 180 / 240 | 8 slots, same memory |
| `sweep11_growth` | B | dev | 8 | 30 | hold | 1 | 180 / 240 | context growth 1×, 2×, 4× |
| `sec55_host2/cacheon` | A | dev | 4 | 20 30 | both | 1 2 3 | 180 / 240 | hold vs release, second machine |
| `sec55_host2/cacheoff` | A | dev | 4 | 20 30 | hold | 1 2 3 | 180 / 240 | prefix cache off |
| `slots8_a_host2` | A8 | dev | 4 8 | 20 30 | hold | 1 2 3 | 180 / 240 | 8 slots, double memory |
| `longctx_b600` | C | long-context | 1 4 | 4 | both | 1 2 3 | 600 / 900 | long contexts |
| `longctx_xl600` | XL | long-context | 2 8 | 8 | both | 1 2 3 | 600 / 900 | long contexts |
| `delay_xl600_host2` | XL | long-context | 8 | 8 | both | 1 2 3 | 600 / 900 | tool delay on 8×32k |
| `stage1_4x4k` | A | bursty-chat, flaky-tools, drifting, overload | 4 | 20 | threshold | 1 | 600 / 900 | stage 1 grid (60 runs) |
| `stage1_8x32k` | XL | long-horizon, gaming-trap | 8 | 10 | threshold | 1 | 600 / 900 | stage 1 grid (29 of 30 runs) |
| `stage1_followup` | A, XL | as above | 4, 8 | 20, 10 | threshold | 1 2 3 | 600 / 900 | 13 grid runs recorded after the Phase 1 report (see below) |

The stage 1 grid is τ ∈ {0, 1, 3, 10, ∞} crossed with (λ, a) ∈ {(0, none), (1, none), (1, 2)}. In `stage1_8x32k`, gaming-trap with τ=∞, λ=1, a=2 was not run in time for the Phase 1 report, and 14 runs have no `samples.jsonl`. Those runs count in every score but are left out of the memory figures.

`stage1_followup` holds the grid runs recorded after the Phase 1 report: that missing gaming-trap cell, and 12 runs at seeds 2 and 3 from `scripts/stage1_followup.py` (bursty-chat and drifting). They were recorded into `stage1_4x4k` and `stage1_8x32k`, and ship as a separate set so that `make_figures_v2.py` still sees exactly the 89 runs the Phase 1 report used. The Phase 2 scripts read all three sets as one grid.

The other archives in `data/results/` are earlier calibration runs and host checks. The main analysis does not use them.

## Commands

Run these from `agentserve/`:

```bash
PY=../.venv/bin/python
COMMON="--backend llama --duration 180 --task-timeout 240 --restart"
LONG="--backend llama --duration 600 --task-timeout 900 --restart"

$PY scripts/profile_single.py --out results/profile_4slot
$PY scripts/profile_single.py --env-file .env.mem8 --lengths 64 256 1024 1500 1900 --out results/profile_8slot

$PY scripts/sweep.py $COMMON --K 1 2 3 4 --rate 20 30 40 --mix dev --seeds 1 --mode hold    --slots 4 --out results/sweep3
$PY scripts/sweep.py $COMMON --K 1 2 3 4 --rate 20 30 40 --mix dev --seeds 1 --mode release --slots 4 --out results/sweep4
$PY scripts/sweep.py $COMMON --K 4 --rate 20 --mix dev --seeds 1 --mode hold release --delay-scale 3 10 --slots 4 --out results/sweep5
$PY scripts/sweep.py $COMMON --K 2 4 --rate 30 --mix heldout-chat heldout-agent --seeds 1 --mode hold release --slots 4 --out results/sweep6
$PY scripts/sweep.py $COMMON --K 4 --rate 15 20 --mix heldout-agent --seeds 1 --mode hold release --slots 4 --out results/sweep7_agent_fair
$PY scripts/sweep.py $COMMON --K 4 --rate 20 30 --mix dev --seeds 2 3 --mode hold release --slots 4 --out results/sweep8_seeds
$PY scripts/sweep.py $COMMON --K 4 --rate 30 --mix heldout-chat --seeds 2 3 --mode hold release --slots 4 --out results/sweep8_seeds
$PY scripts/sweep.py $COMMON --K 4 --rate 20 --mix heldout-agent --seeds 2 3 --mode hold release --slots 4 --out results/sweep8_seeds
$PY scripts/sweep.py $COMMON --K 4 --rate 20 --mix dev --delay-scale 10 --seeds 2 3 --mode hold release --slots 4 --out results/sweep8_seeds
$PY scripts/sweep.py --backend llama --duration 300 --task-timeout 240 --restart \
    --K 4 --rate 25 --mix shift --seeds 1 2 3 --mode hold release --slots 4 --out results/sweep9_shift
$PY scripts/sweep.py $COMMON --env-file .env.mem8 --workloads workloads_2048 --K 2 4 6 8 --rate 30 --mix dev \
    --seeds 1 --mode hold --slots 8 --out results/sweep10_mem8
$PY scripts/sweep.py $COMMON --env-file .env.mem8 --workloads workloads_2048 --K 8 --rate 30 --mix dev \
    --seeds 1 --mode hold --growth-scale 1 2 4 --slots 8 --out results/sweep11_growth

$PY scripts/sweep.py $COMMON --K 4 --rate 20 30 --mix dev --seeds 1 2 3 --mode hold release --slots 4 --out results/sec55_host2/cacheon
AGENTSERVE_CACHE_PROMPT=0 $PY scripts/sweep.py $COMMON --K 4 --rate 20 30 --mix dev --seeds 1 2 3 --mode hold \
    --slots 4 --out results/sec55_host2/cacheoff
$PY scripts/sweep.py $COMMON --env-file .env.a8 --K 4 8 --rate 20 30 --mix dev --seeds 1 2 3 --mode hold --slots 8 --out results/slots8_a_host2
$PY scripts/sweep.py $LONG --env-file .env.longctx --K 1 4 --rate 4 --mix long-context --seeds 1 2 3 --mode hold release \
    --slots 4 --out results/longctx_b600
$PY scripts/sweep.py $LONG --env-file .env.xl --K 2 8 --rate 8 --mix long-context --seeds 1 2 3 --mode hold release \
    --slots 8 --out results/longctx_xl600
$PY scripts/sweep.py $LONG --env-file .env.xl --K 8 --rate 8 --mix long-context --seeds 1 2 3 --mode hold release \
    --delay-scale 1 3 10 --slots 8 --out results/delay_xl600_host2

bash scripts/stage1_seed1.sh          # stage 1 grid: writes results/stage1_4x4k and results/stage1_8x32k
```

`sweep.py` skips runs that already finished, so an interrupted queue resumes when you rerun the same command. Delete any partial run folder first. A 180 s run takes 5–7 minutes and a 600 s run 20–25 minutes.

## Procedure

1. **Set up** Python, Docker and the model as described in the README.
2. **Smoke test.** Run `make smoke` from `agentserve/` (simulated backend). Then run one short real run:
   ```bash
   $PY scripts/run_experiment.py --backend llama --K 4 --slots 4 --rate 20 --mix dev --mode hold --seed 1 \
       --duration 60 --task-timeout 120 --out results/smoke_real
   $PY analysis/inspect_run.py results/smoke_real
   ```
   Expect about 20 tasks, no errors and a prefix-cache fraction near 0.7.
3. **Check the machine** before pooling its runs with the recorded ones. Run `scripts/profile_single.py`, and rerun `sec55_host2/cacheon` K4, 20/min, seed 1, for both hold and release. The task schedule must match exactly, and prefill and decode speeds must agree within 20%.
4. **Run the commands above**, then check each run with `analysis/inspect_run.py <run>`.
5. **Regenerate the figures and numbers** with `report/make_figures_v2.py`.

Pitfalls:
- Keep `--cache-ram 0`. Otherwise container memory grows and release keeps its KV.
- An `http 400` on the long-context mix is a slot overflow, which is expected on layout C under hold.
- Zero `cached_tokens` on a hold run means the prefix cache is off.

## Sample records

The datasets set lengths, step counts and arrival times only. Prompts are synthetic filler of the sampled length. The fitted statistics are in `data/fits_*.json`.

WildChat, one conversation (first turn shortened):

```json
{"model": "gpt-4-0314", "turn": 1, "lang": "English",
 "conv": [{"role": "user", "content": "Old age PT hx of DM, HTN, dyslipidemia ..."}, {"role": "assistant", "content": "..."}]}
```

SWE-agent, one trajectory reduced by `fit_swe_agent.py` to characters per step (46 steps, shortened):

```json
{"instance": "AnalogJ__lexicon-336", "model": "swe-agent-llama-70b", "exit": "submitted (exit_context)",
 "init_chars": 9507, "steps": [{"ai": 272, "obs": 1052}, {"ai": 494, "obs": 78}, "...", {"ai": 837, "obs": 0}]}
```

BurstGPT, one request per row (timestamp in seconds):

```
Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type
5,ChatGPT,472,18,490,Conversation log
```

## Evaluation score

`agentserve/analysis/rescore.py` computes the evaluation score used for stage 1. It keeps the formula and weights of the original score in `agentserve/reward.py` but changes how slowdown is measured in two ways. First, tasks that time out are included. Second, the denominator is the ideal service time: new prompt tokens at the layout's prefill speed plus generated tokens at its decode speed. Those speeds are measured over all runs of the layout: 698 and 21.2 tok/s on 4×4k, 592 and 7.6 tok/s on 8×32k. `make_figures_v2.py` computes both scores, and the analysis uses the revised one.

## Phase 2

Phase 2 keeps the server, workloads, seeds and run protocol of Phase 1 (600 s of arrivals, 900 s timeout, a fresh server per run; 2 h of arrivals for workday and long drifting) and adds controllers that change the scheduler's knobs during a run. Every run is scored with the evaluation score above at **frozen layout speeds**, `agentserve/workloads/score_speeds.json` (697.8 / 21.22 tok/s prefill / decode on 4×4k from the 60 seed-1 grid runs, 590.1 / 7.72 on 8×32k from all 30), so that a controller can compute the same score during the run (`agentserve/agentserve/score.py`). `scripts/check_online_score.py` replays every grid run through the online scorer and checks it against `rescore.py` epoch by epoch.

### Run sets

| archive | what | runs | incomplete |
|:--|:--|--:|--:|
| `baseline_s23` | release, τ1 λ1 a2, τ3 λ1 a2 at seeds 2 and 3 | 21 | 1 |
| `phase2_pilot` | round 1: discounted UCB rewarded by the epoch score, the tuned rerun, the admission ramp | 5 | 0 |
| `phase2_r2` | round 2: the first gate (it saw only runnable requests, fixed in round 3), shaped bandit | 12 | 2 |
| `phase2_r3` | round 3: the fixed gate and its variants, bandits on top of the gate | 18 | 3 |
| `phase2_seeds` | the chosen gate at seeds 2 and 3 | 12 | 0 |
| `phase2_agentix` | Agentix-style scheduler, seed 1 | 6 | 0 |
| `phase2_taskcredit` | DUCB with per-task credit, with and without the gate, on the six workloads | 12 | 0 |
| `phase2_pertype` | per-task-type controller (epoch and per-task credit), adaptive concurrency cap | 12 | 1 |
| `phase2_long` | 2 h drifting: release, τ1 λ1 a2, per-task DUCB and LinUCB at seeds 1–3; gate, epoch DUCB, DUCB with gate, per-type controller at seed 1 | 21 | 5 |
| `phase2_realworld` | workday: release, LinUCB, τ3 λ1 a2 at seeds 1–3 | 10 | 1 |
| `phase2_checks` | the comparability checks: fingerprints, drift checks and their pass or fail files, logs and notes | | |
| `phase2_summaries` | `phase2_all_runs.json` and the other summaries the figure and table scripts read | | |

An incomplete run stopped (reboot, overlap with another run, or a failed check) or failed, and was rerun in full; it is kept and listed with its status. `scripts/phase2_all_runs.py` scores every run of these sets and of the grid into `results/phase2_all_runs.json`.

### Commands

The runs come from list files, one run per line (`set mix tag args...`), run by `scripts/phase2_queue.sh`. The queue adds the protocol flags (`--K 4 --slots 4 --rate 20` on 4×4k, `--K 8 --slots 8 --rate 10` and `.env.xl` on 8×32k, `--duration 600 --task-timeout 900 --prefill-tps 500`, seed 1 unless the line sets one), restarts the server before every run, skips runs that already finished, and never overwrites a result folder. It starts only when `GATE` names a passed comparability check of the current boot.

```bash
cd agentserve
scripts/phase2_pilot.sh                 # round 1 (the pilot); phase2_drift_tuned.sh and phase2_ramp.sh follow it
for list in phase2_round2 phase2_round3 phase2_round4 phase2_seeds phase2_pertype phase2_long phase2_realworld; do
  GATE=results/gate_<tag>.pass scripts/phase2_queue.sh scripts/$list.list
done
```

| list | sets |
|:--|:--|
| `phase2_round2.list` | `phase2_r2` |
| `phase2_round3.list`, `phase2_round4.list` | `phase2_r3` |
| `phase2_seeds.list` | `baseline_s23`, `phase2_seeds`, `phase2_agentix` |
| `phase2_long.list` | `phase2_long` (seed 1), `phase2_taskcredit` |
| `phase2_pertype.list` | `phase2_pertype` |
| `phase2_realworld.list` | `phase2_realworld` |
| `phase2_extra.list`, `local2/a.list`, `local2/b.list`, `phase2_remote.list` | the 18 runs added last (below) |

### Comparability checks

After every reboot, and before any Phase 2 run, the machine is checked against the recorded runs:

```bash
scripts/phase2_gate.sh <tag> "<host note>"      # writes results/gate_<tag>.pass or .fail
```

It records single-request speeds (`results/profile_4slot_<tag>`) and repeats a fixed hold and a fixed release run (`results/drift_4x4k_<tag>`), which `scripts/drift_gate.py` compares with `sec55_host2/cacheon`: the task schedule must be identical and median prefill and decode speeds within 20%. The recorded checks are in `phase2_checks` (tags 20261112 to 20261209). Every check that was run passed.

### The runs added last

Eighteen runs were added after the main results, with parameters fixed before they ran: seeds 2 and 3 of the 2 h drifting comparison (release, τ1 λ1 a2, per-task DUCB), LinUCB on 2 h drifting at seeds 1–3, the per-task-type controller with per-task credit on overload, bursty-chat, long-horizon, gaming-trap and 2 h drifting, and seeds 2 and 3 of both per-task-type controllers on flaky-tools. To finish in time they ran as parallel streams, each with its own server container (`AGENTSERVE_INSTANCE`, `AGENTSERVE_PORT`; `server/docker-compose.yml` takes the container name from `LLAMA_CONTAINER`). The comparability check was repeated under the load each stream would see:

```bash
scripts/phase2_gate_parallel.sh parallel b c d     # three extra servers next to the main queue: failed
scripts/phase2_gate_parallel.sh parallel2 a b      # two servers at once: passed (decode 8-15%, prefill 0-4% slower)
```

The main host then ran two streams, `local2/a.list` and `local2/b.list`. A second host of the same CPU type passed the single-server check (within 6%) and failed the two-server check, so it ran one stream, `phase2_remote.list` (release and per-task DUCB at seeds 2 and 3); its checks and notes are the `*_remote*` files in `phase2_checks`. Four runs that started under the failed check (from a four-stream plan whose lists, `local4/*.list`, were withdrawn; `phase2_extra.list` still names them in comments) were stopped and rerun in full under the passed check. Under two streams decode was up to 15% slower than in single-stream runs, so these 18 scores may be slightly low.

### Figures, tables and summaries

```bash
python report/make_phase2_figures.py     # every Phase 2 figure, into report/figures_phase2/
python report/phase2_tables.py           # every Phase 2 table, as LaTeX fragments in report/
python report/make_latency_main.py       # main-body latency figure, into report/figures_phase2/
python report/compact_allruns.py         # run list, one row per run: report/tab_allruns_compact.tex
```

The first two read `agentserve/results/`, including the summaries from `phase2_summaries`. `make_latency_main.py` holds its numbers (the latency columns of `tab_latency.tex`) and needs no logs; `compact_allruns.py` reads the `tab_allruns.tex` that `phase2_tables.py` writes. To recompute those from the runs, run `phase2_all_runs.py`, `phase2_latency.py`, `adaptivity_analysis.py --out results/adaptivity_s1.json` and `contextual_offline.py --target workload --out results/contextual_offline_s1.json` from `agentserve/`.
