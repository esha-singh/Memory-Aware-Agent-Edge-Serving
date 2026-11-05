#!/usr/bin/env bash
# 2026-11-02 evening: the workspace moved to another machine mid-queue (12 of 90 stage 1 cells done).
# Fingerprint the new host, repeat the drift check, then resume the stage 1 seed 1 queue.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "$0")/../../server" && pwd)}"
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "fingerprint"
$PY scripts/profile_single.py --out results/profile_4slot_20261102_host4
log "drift check"
$PY -u scripts/sweep.py --backend llama --K 4 --rate 20 --mix dev --seeds 1 --mode hold release --slots 4 \
  --duration 180 --task-timeout 240 --restart --out results/drift_4x4k_20261102c \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, Xeon 6975P-C host (64 vCPU, kernel .393), drift check after the workspace moved hosts mid stage 1, cache_prompt=true"
log "resume stage 1"
exec scripts/stage1_seed1.sh
