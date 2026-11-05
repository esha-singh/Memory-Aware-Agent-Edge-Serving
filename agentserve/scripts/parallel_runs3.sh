#!/usr/bin/env bash
# Third pass 2 queue. Waits for parallel_runs2.sh (pid $1), then:
# Phase 7: tool-delay scale sweep on XL (does release ever win at long context?).
# Phase 8: XL report cells, 600 s window, seeds 1-3.   Phase 9: B report cells, same.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
R=results
log() { echo "[$(date +%H:%M:%S)] $*"; }
if [ -n "${1:-}" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi

log "phase 7: XL tool-delay scale sweep"
$PY -u scripts/sweep.py --backend llama --K 8 --rate 8 --mix long-context --seeds 1 --mode hold release \
  --delay-scale 3 10 --slots 8 --duration 180 --task-timeout 900 --restart --env-file .env.xl --out $R/delay_xl \
  --note "b11783, config XL 8x32768, 16g, 16 cpu, cache-ram 0, pass 2, tool-delay scale"

log "phase 8: XL report cells, 600 s, seeds 1-3"
$PY -u scripts/sweep.py --backend llama --K 2 8 --rate 8 --mix long-context --seeds 1 2 3 --mode hold release \
  --slots 8 --duration 600 --task-timeout 900 --restart --env-file .env.xl --out $R/longctx_xl600 \
  --note "b11783, config XL 8x32768, 16g, 16 cpu, cache-ram 0, pass 2, 600 s window"

log "phase 9: B report cells, 600 s, seeds 1-3"
$PY -u scripts/sweep.py --backend llama --K 1 4 --rate 4 --mix long-context --seeds 1 2 3 --mode hold release \
  --slots 4 --duration 600 --task-timeout 900 --restart --env-file .env.longctx --out $R/longctx_b600 \
  --note "b11783, config B 4x16384, 5g, cache-ram 0, pass 2, 600 s window"

log "restoring config A"
(cd ../server && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
for d in $R/delay_xl $R/longctx_xl600 $R/longctx_b600; do $PY analysis/plots.py $d >/dev/null 2>&1 || true; done
log "all done"
