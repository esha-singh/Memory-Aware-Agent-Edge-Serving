#!/usr/bin/env bash
# Phase 2 run queue, from 2026-11-17 (round 2 on). Two additions aimed at the delayed cost found in
# round 1 (agents held back by a = 2 time out in the drain, 15 min after the decision that held them):
#   --deadline-gate   the agent limit rises (one agent per 15 s, at most 8) when the waiting agents would
#                     reach the 900 s timeout before they start
#   --shape           the bandit is credited the score plus the change in a fitted backlog potential
#                     (workloads/value_weights.json, scripts/fit_value.py)
# Cells come from a list file (default scripts/phase2_round2.list), one per line: "set mix tag args...".
# The list is re-read before every cell, so lines can be appended while the queue runs; finished cells
# are skipped, and so are cells that failed twice. 4x4k mixes run at K 4, 20/min on config A; 8x32k mixes (long-horizon, gaming-trap) at K 8,
# 10/min on config XL, as in Phase 1. Seed 1 unless the args say otherwise. The queue waits for the
# comparability gate file GATE (default results/gate_20261117.pass).
# Usage: setsid nohup scripts/phase2_queue.sh [LIST] >> results/phase2_pilot.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/server}"
LIST=${1:-scripts/phase2_round2.list}
GATE=${GATE:-results/gate_20261117.pass}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
HOST="${HOST:-Xeon 6975P-C host (64 vCPU, kernel 6.18.56)}"
while [ ! -f "$GATE" ]; do
  if grep -q "gate 20261117 FAIL" results/phase2_pilot.log || [ -f "${GATE%.pass}.fail" ]; then log "queue: gate failed, nothing run"; exit 1; fi
  sleep 20
done
cellpath() {  # set mix tag args -> output dir
  local set=$1 mix=$2 tag=$3; shift 3
  local seed; seed=$(echo "$*" | grep -oP '(?<=--seed )\d+' || echo 1)
  case $mix in long-horizon|gaming-trap) echo "results/$set/K8_r10_${mix}_${tag}_s${seed}";;
               *) echo "results/$set/K4_r20_${mix}_${tag}_s${seed}";; esac
}
while true; do
  line=""
  while read -r set mix tag args; do
    case "$set" in ''|\#*) continue;; esac
    out=$(cellpath $set $mix $tag $args)
    if [ -f $out/meta.json ] && grep -q wall_s $out/meta.json; then continue; fi
    if [ $(ls -d $out.failed.* 2>/dev/null | wc -l) -ge 2 ]; then continue; fi   # gave up after two failures
    line="$set $mix $tag $args"; break
  done < "$LIST"
  [ -z "$line" ] && break
  read -r set mix tag args <<< "$line"
  out=$(cellpath $set $mix $tag $args)
  case "$args" in *--seed*) sarg="";; *) sarg="--seed 1";; esac
  case $mix in
    long-horizon|gaming-trap) env=.env.xl; L="--K 8 --slots 8 --rate 10"; cfg="config XL 8x32768, 16g, 16 cpu";;
    *) env=""; L="--K 4 --slots 4 --rate 20"; cfg="config A 4x4096";;
  esac
  rm -rf "$out"
  log "queue: restart server (${env:-config A}), then $out"
  if [ -n "$env" ]; then rs="sweep.restart_server('$env')"; else rs="sweep.restart_server()"; fi
  $PY -c "import sys; sys.path.insert(0, 'scripts'); import sweep; $rs" || { log "queue: restart failed"; exit 1; }
  # shellcheck disable=SC2086
  $PY -u scripts/run_experiment.py --backend llama $L --duration 600 --task-timeout 900 --prefill-tps 500 \
    --mix $mix $args $sarg --out $out \
    --note "Phase 2 ($tag); b11783, $cfg, cache-ram 0, $HOST, prefill-tps 500" \
    || { log "queue: $out failed"; mv "$out" "$out.failed.$(date +%s)"; }
done
log "queue: list done ($LIST)"
