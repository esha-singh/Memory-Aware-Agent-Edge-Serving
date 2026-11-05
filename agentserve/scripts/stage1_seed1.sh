#!/usr/bin/env bash
# Stage 1, seed 1: the full 15-configuration grid on the six adversarial workloads.
# Block A: four 4x4k workloads at 20/min, K 4 (60 cells). Block B: two 8x32k workloads at 10/min, K 8 (30 cells).
# 600 s windows, 900 s timeouts, fresh server per cell. Resumable: sweep.py skips finished cells.
# Usage: setsid nohup scripts/stage1_seed1.sh [pid-to-wait-for] > results/stage1_seed1.log 2>&1 & disown
# AGENTSERVE_SERVER_DIR may point at the host's server directory when this tree's server/ is not the one running.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
SERVER="${AGENTSERVE_SERVER_DIR:-../server}"
R=results
NOTE="${STAGE1_NOTE:-b11783, cache-ram 0, Xeon 6975P-C host (booted 2026-11-01), stage 1 seed 1 grid, prefill-tps 500}"
log() { echo "[$(date +%H:%M:%S)] $*"; }
if [ -n "${1:-}" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi

# The grid is thresholds {0,1,3,10,inf} x (lane share, admission limit) in {(0,none),(1,none),(1,2)}:
# 15 configurations per workload, run as two sweeps into the same directory.
A="--backend llama --slots 4 --K 4 --rate 20 --mix flaky-tools bursty-chat drifting overload --mode threshold \
   --threshold 0 1 3 10 inf --seeds 1 --duration 600 --task-timeout 900 --restart --out $R/stage1_4x4k"
NOTE_A="config A 4x4096, 3g, 8 cpu; $NOTE"
log "block A: 4x4k workloads, K 4, rate 20, 60 cells"
$PY -u scripts/sweep.py $A --lane-share 0 --admit-limit none --note "$NOTE_A"
$PY -u scripts/sweep.py $A --lane-share 1 --admit-limit none 2 --note "$NOTE_A"

B="--backend llama --slots 8 --K 8 --rate 10 --mix long-horizon gaming-trap --mode threshold \
   --threshold 0 1 3 10 inf --seeds 1 --duration 600 --task-timeout 900 --restart --env-file .env.xl --out $R/stage1_8x32k"
NOTE_B="config XL 8x32768, 16g, 16 cpu; $NOTE"
log "block B: 8x32k workloads, K 8, rate 10, 30 cells"
$PY -u scripts/sweep.py $B --lane-share 0 --admit-limit none --note "$NOTE_B"
$PY -u scripts/sweep.py $B --lane-share 1 --admit-limit none 2 --note "$NOTE_B"

log "restoring config A"
(cd "$SERVER" && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
for d in $R/stage1_4x4k $R/stage1_8x32k; do $PY analysis/epochs.py $d > $d/stage1_epochs.txt 2>&1 || true; done
log "all done"
