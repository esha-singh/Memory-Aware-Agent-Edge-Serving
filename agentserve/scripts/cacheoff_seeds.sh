#!/usr/bin/env bash
# Seeds 2 and 3 for the prefix-cache-off cells (config A, K4, dev, hold). Seed 1 already in results/cacheoff_a.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "cache-off seeds 2 3"
AGENTSERVE_CACHE_PROMPT=0 $PY -u scripts/sweep.py --backend llama --K 4 --rate 20 30 --mix dev --seeds 1 2 3 --mode hold \
  --slots 4 --duration 180 --task-timeout 240 --restart --out results/cacheoff_a \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, pass 2, cache_prompt=false"
log "restoring config A"
(cd ../server && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
$PY analysis/plots.py results/cacheoff_a >/dev/null 2>&1 || true
log "all done"
