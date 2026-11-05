#!/usr/bin/env bash
# Second pass 2 queue. Waits for parallel_runs.sh (pid $1) to exit, then:
# Phase 4: 8-slot config A8 (slots bind?).  Phase 5: prefix cache off on A.  Phase 6: bursty arrivals on A.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
R=results
log() { echo "[$(date +%H:%M:%S)] $*"; }
if [ -n "${1:-}" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi

log "phase 4: config A8, 8 slots x 4096, dev, hold"
$PY -u scripts/sweep.py --backend llama --K 4 8 --rate 20 30 --mix dev --seeds 1 --mode hold \
  --slots 8 --duration 180 --task-timeout 240 --restart --env-file .env.a8 --out $R/slots8_a \
  --note "b11783, config A8 8x4096, 3g, cache-ram 0, pass 2, slot test"

log "phase 5: config A, prefix cache off"
AGENTSERVE_CACHE_PROMPT=0 $PY -u scripts/sweep.py --backend llama --K 4 --rate 20 30 --mix dev --seeds 1 --mode hold \
  --slots 4 --duration 180 --task-timeout 240 --restart --out $R/cacheoff_a \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, pass 2, cache_prompt=false"

log "phase 6: config A, bursty arrivals"
$PY -u scripts/sweep.py --backend llama --K 4 --rate 20 30 --mix dev --seeds 1 --mode hold --arrivals bursty \
  --slots 4 --duration 180 --task-timeout 240 --restart --out $R/bursty_a \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, pass 2, bursty arrivals"

log "restoring config A"
(cd ../server && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
for d in $R/slots8_a $R/cacheoff_a $R/bursty_a; do $PY analysis/plots.py $d >/dev/null 2>&1 || true; done
log "all done"
