#!/usr/bin/env bash
# Resume of parallel_runs3.sh after the host restart: phase 9 only (sweep.py skips cells with a finished meta.json).
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
R=results
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "phase 9 (resumed): B report cells, 600 s, seeds 1-3"
$PY -u scripts/sweep.py --backend llama --K 1 4 --rate 4 --mix long-context --seeds 1 2 3 --mode hold release \
  --slots 4 --duration 600 --task-timeout 900 --restart --env-file .env.longctx --out $R/longctx_b600 \
  --note "b11783, config B 4x16384, 5g, cache-ram 0, pass 2, 600 s window"
log "restoring config A"
(cd ../server && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
for d in $R/delay_xl $R/longctx_xl600 $R/longctx_b600; do $PY analysis/plots.py $d >/dev/null 2>&1 || true; done
log "all done"
