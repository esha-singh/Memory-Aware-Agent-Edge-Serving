#!/usr/bin/env bash
# Phase 2 pilot, 2026-11-12: discounted UCB (default arms and settings) on drifting and flaky-tools,
# seed 1, the Phase 1 run protocol (600 s of arrivals, 900 s timeout, 4x4k, 20/min, fresh server
# per cell). The machine rebooted at 2026-11-12 06:08, so it is fingerprinted and drift-checked
# first, and the pilot runs only if scripts/drift_gate.py passes.
# Usage: setsid nohup scripts/phase2_pilot.sh >> results/phase2_pilot.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/server}"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
HOST="Xeon 6975P-C host (64 vCPU, kernel .393, booted 2026-11-12)"

log "fingerprint"
$PY scripts/profile_single.py --out results/profile_4slot_20261112
log "drift check"
$PY -u scripts/sweep.py --backend llama --K 4 --rate 20 --mix dev --seeds 1 --mode hold release --slots 4 \
  --duration 180 --task-timeout 240 --restart --out results/drift_4x4k_20261112 \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, $HOST, drift check before the Phase 2 pilot, cache_prompt=true"
log "gate"
if ! $PY scripts/drift_gate.py results/drift_4x4k_20261112; then
  log "machine not comparable; pilot NOT run"; exit 1
fi

for mix in drifting flaky-tools; do
  out=results/phase2_pilot/K4_r20_${mix}_bandit_ducb_s1
  if [ -f $out/meta.json ] && grep -q wall_s $out/meta.json; then log "skip $out"; continue; fi
  rm -rf "$out"
  log "restart server, then $out"
  $PY -c "import sys; sys.path.insert(0, 'scripts'); import sweep; sweep.restart_server()"
  $PY -u scripts/run_experiment.py --backend llama --K 4 --slots 4 --rate 20 --mix $mix --mode bandit \
    --bandit ducb --seed 1 --duration 600 --task-timeout 900 --prefill-tps 500 --out $out \
    --note "Phase 2 pilot: discounted UCB, default arms; b11783, config A 4x4096, cache-ram 0, $HOST, prefill-tps 500"
done
log "pilot done"
