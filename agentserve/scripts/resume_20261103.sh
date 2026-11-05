#!/usr/bin/env bash
# 2026-11-03 17:05: the workspace was stopped at 12:45 (queue killed mid-cell, 49 of 60 4x4k seed 1
# cells finished) and came back on another machine (Xeon 6975P-C, 64 vCPU, booted 2026-10-29).
# Fingerprint it, rerun the drift check, gate on scripts/drift_gate.py, then restart the chain,
# which removes the interrupted cell and fills the grid.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "$0")/../../server" && pwd)}"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
HOST="Xeon 6975P-C host (64 vCPU, kernel .393, booted 2026-10-29)"
log "fingerprint"
$PY scripts/profile_single.py --out results/profile_4slot_20261103_host5
log "drift check"
$PY -u scripts/sweep.py --backend llama --K 4 --rate 20 --mix dev --seeds 1 --mode hold release --slots 4 \
  --duration 180 --task-timeout 240 --restart --out results/drift_4x4k_20261103 \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, $HOST, drift check after the workspace restart, cache_prompt=true"
log "gate"
if ! $PY scripts/drift_gate.py results/drift_4x4k_20261103; then
  log "machine not comparable; stage 1 NOT resumed"; exit 1
fi
log "resume stage 1 chain"
export STAGE1_NOTE="b11783, cache-ram 0, $HOST, stage 1 seed 1 grid, prefill-tps 500"
exec scripts/stage1_chain.sh
