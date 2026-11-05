#!/usr/bin/env bash
# Section 5.5 set on the host active from 2026-10-28 03:50: config A, K4, dev, rates 20 and 30, seeds 1-3,
# hold with cache on, release with cache on, hold with cache off. All cells on one machine.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
R=results/sec55_host2
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "cache on: hold and release"
$PY -u scripts/sweep.py --backend llama --K 4 --rate 20 30 --mix dev --seeds 1 2 3 --mode hold release \
  --slots 4 --duration 180 --task-timeout 240 --restart --out $R/cacheon \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, pass 2, cache_prompt=true"
log "cache off: hold"
AGENTSERVE_CACHE_PROMPT=0 $PY -u scripts/sweep.py --backend llama --K 4 --rate 20 30 --mix dev --seeds 1 2 3 --mode hold \
  --slots 4 --duration 180 --task-timeout 240 --restart --out $R/cacheoff \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, pass 2, cache_prompt=false"
log "restoring config A"
(cd ../server && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
for d in $R/cacheon $R/cacheoff; do $PY analysis/plots.py $d >/dev/null 2>&1 || true; done
log "all done"
