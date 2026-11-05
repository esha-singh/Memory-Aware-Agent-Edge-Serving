#!/usr/bin/env bash
# Pass 2 experiment queue, run alongside sweep3 (config A, dev, hold).
# Part 1: hold vs release on config A.   Part 2: config B long-context K sweep.
# Phase 3: XL long-context sweep.          Finally: server back to config A.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
R=results
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "phase 1: config A hold vs release"
$PY scripts/sweep.py --backend llama --K 4 --rate 20 30 --mix dev --seeds 1 --mode hold release \
  --slots 4 --duration 180 --task-timeout 240 --restart --out $R/holdrel_a \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, pass 2, hold vs release"

log "part 2: config B long-context K sweep"
$PY scripts/sweep.py --backend llama --K 1 2 3 4 --rate 4 --mix long-context --seeds 1 --mode hold release \
  --slots 4 --duration 180 --task-timeout 900 --restart --env-file .env.longctx --out $R/longctx_b \
  --note "b11783, config B 4x16384, 5g, cache-ram 0, pass 2"

log "phase 3: XL long-context sweep"
$PY scripts/sweep.py --backend llama --K 2 4 8 --rate 8 --mix long-context --seeds 1 --mode hold release \
  --slots 8 --duration 180 --task-timeout 900 --restart --env-file .env.xl --out $R/longctx_xl \
  --note "b11783, config XL 8x32768, 16g, 16 cpu, cache-ram 0, pass 2"

log "restoring config A"
(cd ../server && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
for d in $R/holdrel_a $R/longctx_b $R/longctx_xl; do $PY analysis/plots.py $d >/dev/null 2>&1 || true; done
log "all done"
