#!/usr/bin/env bash
# Comparability check under parallel load, for the runs added last (2026-12-10).
#
#   scripts/phase2_gate_parallel.sh <tag> <instance> [<instance> ...]
#   e.g. scripts/phase2_gate_parallel.sh parallel2 a b      two servers at once (passed, used)
#        scripts/phase2_gate_parallel.sh parallel  b c d    three extra servers next to the main queue (failed)
#
# Each instance runs the standard drift check (fixed hold and release, dev mix, 20/min, seed 1, 180 s) at the
# same time. Instance a is the default server on port 18080; instance x runs its own server (container
# llama-x, compose project agentserve-x) on port 18080 + 10 * (x - a), so b is 18090, c 18100 and so on.
# Each must match results/sec55_host2/cacheon: identical task schedule, median prefill and decode speeds
# within 20%. Writes results/gate_<tag>.pass or results/gate_<tag>.fail.
set -u -o pipefail
[ $# -ge 2 ] || { echo "usage: $0 <tag> <instance> [<instance> ...]" >&2; exit 2; }
TAG=$1; shift
INSTANCES=("$@")
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd .. && pwd)/server}"
log() { echo "[$(date -u '+%m-%d %H:%M:%S')] $*"; }
HOST="Xeon 6975P-C host (64 vCPU, kernel $(uname -r)), ${#INSTANCES[@]} parallel streams"
for inst in "${INSTANCES[@]}"; do
  off=$(( $(printf '%d' "'$inst") - $(printf '%d' "'a") ))
  if [ "$inst" = a ]; then envs=(); else envs=(AGENTSERVE_INSTANCE=$inst); fi
  env ${envs[@]+"${envs[@]}"} AGENTSERVE_PORT=$((18080 + 10 * off)) $PY -u scripts/sweep.py --backend llama --K 4 \
    --rate 20 --mix dev --seeds 1 --mode hold release --slots 4 --duration 180 --task-timeout 240 --restart \
    --out results/drift_4x4k_${TAG}_$inst \
    --note "b11783, config A 4x4096, 3g, cache-ram 0, $HOST, server $inst, drift check under parallel load" \
    > results/drift_4x4k_${TAG}_$inst.log 2>&1 &
done
wait
ok=1
for inst in "${INSTANCES[@]}"; do
  log "server $inst:"
  $PY scripts/drift_gate.py results/drift_4x4k_${TAG}_$inst | tee results/drift_gate_${TAG}_$inst.txt || ok=0
done
if [ $ok = 1 ]; then log "gate $TAG PASS"; touch results/gate_$TAG.pass
else log "gate $TAG FAIL"; touch results/gate_$TAG.fail; fi
