#!/usr/bin/env bash
# Phase 2, 2026-11-13: the tuned bandit of phase2_drift_tuned.sh (ducb, discount 0.97, exploration 0.5,
# rewards clipped at median +- 3 MAD, a decision every 60 s, arms release / tau1 lambda1 a2 /
# tau3 lambda1 a2) plus a gradual admission gate: when the bandit raises or removes the agent limit,
# one more agent is admitted every 15 s (--admit-ramp-s 15). The only change from the tuned rerun is
# the ramp. Drifting then flaky-tools, seed 1. The machine rebooted at 2026-11-13 17:30, so it is
# fingerprinted and drift-checked first; the cells wait for results/phase2_ramp.go (written once
# the fake-backend check of the ramp has passed).
# Usage: setsid nohup scripts/phase2_ramp.sh >> results/phase2_pilot.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/server}"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
HOST="Xeon 6975P-C host (64 vCPU, kernel 6.1.189 .400, booted 2026-11-13 17:30)"
log "ramp: fingerprint"
$PY scripts/profile_single.py --out results/profile_4slot_20261113
log "ramp: drift check"
$PY -u scripts/sweep.py --backend llama --K 4 --rate 20 --mix dev --seeds 1 --mode hold release --slots 4 \
  --duration 180 --task-timeout 240 --restart --out results/drift_4x4k_20261113 \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, $HOST, drift check before the gradual-gate runs, cache_prompt=true"
log "ramp: gate"
if ! $PY scripts/drift_gate.py results/drift_4x4k_20261113; then
  log "machine not comparable; ramp runs NOT run"; exit 1
fi
log "ramp: waiting for results/phase2_ramp.go"
while [ ! -f results/phase2_ramp.go ]; do sleep 20; done
for mix in drifting flaky-tools; do
  out=results/phase2_pilot/K4_r20_${mix}_bandit_ducb_s1_tuned1_ramp15
  if [ -f $out/meta.json ] && grep -q wall_s $out/meta.json; then log "skip $out"; continue; fi
  rm -rf "$out"
  log "restart server, then $out"
  $PY -c "import sys; sys.path.insert(0, 'scripts'); import sweep; sweep.restart_server()"
  $PY -u scripts/run_experiment.py --backend llama --K 4 --slots 4 --rate 20 --mix $mix --mode bandit \
    --bandit ducb --arms 0/0/none,1/1/2,3/1/2 --bandit-gamma 0.97 --bandit-c 0.5 --bandit-robust 3 --decide-every 2 \
    --admit-ramp-s 15 --seed 1 --duration 600 --task-timeout 900 --prefill-tps 500 --out $out \
    --note "Phase 2 tuned bandit + gradual gate (15 s per agent); b11783, config A 4x4096, cache-ram 0, $HOST, prefill-tps 500"
done
log "ramp runs done"
