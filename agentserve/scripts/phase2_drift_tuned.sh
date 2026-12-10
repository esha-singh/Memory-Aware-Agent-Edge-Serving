#!/usr/bin/env bash
# Phase 2, 2026-11-12: drifting rerun with the bandit tuned after the pilot (discounted UCB, discount
# 0.97, exploration weight 0.5, rewards clipped at median +- 3 MAD, a decision every 60 s, three arms:
# release, tau1 lambda1 a2, tau3 lambda1 a2). Seed 1 again, so this is an in-sample check of the
# tuning, not a result. Waits for scripts/phase2_pilot.sh to finish; runs only on the boot the
# drift gate passed on (2026-11-12 06:08).
# Usage: setsid nohup scripts/phase2_drift_tuned.sh >> results/phase2_pilot.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/server}"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
HOST="Xeon 6975P-C host (64 vCPU, kernel .393, booted 2026-11-12)"
log "tuned drifting rerun: waiting for the pilot"
while pgrep -f "phase2_pilot.sh" >/dev/null; do sleep 30; done
if ! who -b | grep -q "2026-11-12 06:08"; then log "machine rebooted since the drift gate; NOT run"; exit 1; fi
out=results/phase2_pilot/K4_r20_drifting_bandit_ducb_s1_tuned1
if [ -f $out/meta.json ] && grep -q wall_s $out/meta.json; then log "skip $out"; exit 0; fi
rm -rf "$out"
log "restart server, then $out"
$PY -c "import sys; sys.path.insert(0, 'scripts'); import sweep; sweep.restart_server()"
$PY -u scripts/run_experiment.py --backend llama --K 4 --slots 4 --rate 20 --mix drifting --mode bandit \
  --bandit ducb --arms 0/0/none,1/1/2,3/1/2 --bandit-gamma 0.97 --bandit-c 0.5 --bandit-robust 3 --decide-every 2 \
  --seed 1 --duration 600 --task-timeout 900 --prefill-tps 500 --out $out \
  --note "Phase 2 tuned rerun 1: ducb gamma 0.97 c 0.5 robust 3, decide every 2, 3 arms; b11783, config A 4x4096, cache-ram 0, $HOST, prefill-tps 500"
log "tuned drifting rerun done"
