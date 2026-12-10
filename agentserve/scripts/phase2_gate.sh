#!/usr/bin/env bash
# Comparability check, run after every reboot before any Phase 2 run.
#
#   scripts/phase2_gate.sh <tag> "<host note>"
#   e.g. scripts/phase2_gate.sh 20261209 "Xeon 6975P-C host (64 vCPU, kernel 6.18.56-126, booted 2026-12-08 15:23)"
#
# Fingerprints the server (single-request prefill and decode speeds, results/profile_4slot_<tag>), then repeats
# the standard drift check: fixed hold and release, dev mix, 20/min, seed 1, 180 s (results/drift_4x4k_<tag>).
# scripts/drift_gate.py compares it with results/sec55_host2/cacheon: identical task schedule, and median
# prefill and decode speeds within 20%. Writes results/gate_<tag>.pass or results/gate_<tag>.fail; the run
# queue (scripts/phase2_queue.sh) only starts with GATE pointing at a .pass file of the current boot.
# The recorded checks used the tags 20261112, 20261112b, 20261113, 20261117, 20261118, 20261124, 20261202,
# 20261206 and 20261209.
set -u
[ $# -ge 2 ] || { echo "usage: $0 <tag> \"<host note>\"" >&2; exit 2; }
TAG=$1
HOST=$2
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/server}"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "gate $TAG: fingerprint"
$PY scripts/profile_single.py --out results/profile_4slot_$TAG
log "gate $TAG: drift check"
$PY -u scripts/sweep.py --backend llama --K 4 --rate 20 --mix dev --seeds 1 --mode hold release --slots 4 \
  --duration 180 --task-timeout 240 --restart --out results/drift_4x4k_$TAG \
  --note "b11783, config A 4x4096, 3g, cache-ram 0, $HOST, drift check, cache_prompt=true"
if $PY scripts/drift_gate.py results/drift_4x4k_$TAG; then log "gate $TAG PASS"; touch results/gate_$TAG.pass
else log "gate $TAG FAIL"; touch results/gate_$TAG.fail; fi
