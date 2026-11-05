#!/usr/bin/env bash
# Overnight Phase 1 runs. Sequential, one server. Each block skips cells that already finished.
# Usage: nohup agentserve/scripts/night.sh > agentserve/results/night.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
NOTE_BASE="b11783, mmap on, 3g cap, cache-ram 0, archetypes v1, pass 1, 8 cpu"
COMMON="--backend llama --duration 180 --task-timeout 240 --restart"
step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }

step "1. single-request profile, 4 slots"
$PY scripts/profile_single.py --out results/profile_4slot

step "2. agent-heavy at a fair rate (hold completes everything), K4, both modes"
$PY scripts/sweep.py $COMMON --K 4 --rate 15 20 --mix heldout-agent --seeds 1 --mode hold release --slots 4 \
  --note "$NOTE_BASE, 4x4096, agent fair rate" --out results/sweep7_agent_fair

step "3. seeds 2 and 3 on report cells, 4 slots"
$PY scripts/sweep.py $COMMON --K 4 --rate 20 30 --mix dev --seeds 2 3 --mode hold release --slots 4 \
  --note "$NOTE_BASE, 4x4096, seeds" --out results/sweep8_seeds
$PY scripts/sweep.py $COMMON --K 4 --rate 30 --mix heldout-chat --seeds 2 3 --mode hold release --slots 4 \
  --note "$NOTE_BASE, 4x4096, seeds" --out results/sweep8_seeds
$PY scripts/sweep.py $COMMON --K 4 --rate 20 --mix heldout-agent --seeds 2 3 --mode hold release --slots 4 \
  --note "$NOTE_BASE, 4x4096, seeds" --out results/sweep8_seeds
$PY scripts/sweep.py $COMMON --K 4 --rate 20 --mix dev --seeds 2 3 --mode hold release --delay-scale 10 --slots 4 \
  --note "$NOTE_BASE, 4x4096, seeds, delay 10x" --out results/sweep8_seeds

step "4. mix shift, 300 s so the shift at 50% is visible, both modes"
$PY scripts/sweep.py --backend llama --duration 300 --task-timeout 240 --restart --K 4 --rate 25 --mix shift \
  --seeds 1 2 3 --mode hold release --slots 4 --note "$NOTE_BASE, 4x4096, mix shift" --out results/sweep9_shift

step "5. memory binding: 8 slots x 2048, K sweep, hold, 2048-trimmed workloads"
$PY scripts/sweep.py $COMMON --env-file .env.mem8 --workloads workloads_2048 --K 2 4 6 8 --rate 30 --mix dev \
  --seeds 1 --mode hold --slots 8 --note "$NOTE_BASE, 8x2048, memory binding" --out results/sweep10_mem8

step "6. context growth: 1x 2x 4x at 8 slots, hold, dev, rate 30"
$PY scripts/sweep.py $COMMON --env-file .env.mem8 --workloads workloads_2048 --K 8 --rate 30 --mix dev \
  --seeds 1 --mode hold --growth-scale 1 2 4 --slots 8 --note "$NOTE_BASE, 8x2048, growth" --out results/sweep11_growth

step "7. single-request profile, 8 slots"
$PY scripts/profile_single.py --env-file .env.mem8 --out results/profile_8slot

step "8. restore 4-slot server"
(cd ../server && docker-compose up -d --force-recreate llama >/dev/null 2>&1)

step "done"
