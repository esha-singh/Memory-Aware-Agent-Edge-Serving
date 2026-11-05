#!/usr/bin/env bash
# Reruns from 2026-10-28 so every pass 2 config A comparison sits on one server, 3 seeds.
# Waits for sec55_host2.sh (pid $1). Block A: A8 slot test. Block B: XL delay sweep at 600 s incl. scale 1 baseline.
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
R=results
log() { echo "[$(date +%H:%M:%S)] $*"; }
if [ -n "${1:-}" ]; then while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi

log "block A: config A8 slot test, 3 seeds"
$PY -u scripts/sweep.py --backend llama --K 4 8 --rate 20 30 --mix dev --seeds 1 2 3 --mode hold \
  --slots 8 --duration 180 --task-timeout 240 --restart --env-file .env.a8 --out $R/slots8_a_host2 \
  --note "b11783, config A8 8x4096, 3g, cache-ram 0, pass 2, slot test"

log "block B: XL tool-delay sweep, 600 s, 3 seeds, scale 1 3 10"
$PY -u scripts/sweep.py --backend llama --K 8 --rate 8 --mix long-context --seeds 1 2 3 --mode hold release \
  --delay-scale 1 3 10 --slots 8 --duration 600 --task-timeout 900 --restart --env-file .env.xl --out $R/delay_xl600_host2 \
  --note "b11783, config XL 8x32768, 16g, 16 cpu, cache-ram 0, pass 2, 600 s, tool-delay scale"

log "restoring config A"
(cd ../server && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1
for d in $R/slots8_a_host2 $R/delay_xl600_host2; do $PY analysis/plots.py $d >/dev/null 2>&1 || true; done
log "all done"
