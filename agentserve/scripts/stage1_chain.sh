#!/usr/bin/env bash
# Everything the stage 1 baseline needs after the seed 1 grid, chained: wait for the running queue,
# check the grid is complete, write the seed 1 tables, run the three-seed follow-up (top 3 per
# workload plus hold and release at seeds 2 and 3), write the three-seed tables, restore config A,
# rebuild the project zip.
# Usage: setsid nohup scripts/stage1_chain.sh > results/stage1_chain.log 2>&1 < /dev/null & disown
set -u
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export AGENTSERVE_SERVER_DIR="${AGENTSERVE_SERVER_DIR:-$(cd "$(dirname "$0")/../../server" && pwd)}"
R=results
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

log "waiting for the seed 1 queue"
while pgrep -f "resume_20261102.sh|stage1_seed1.sh" >/dev/null; do sleep 60; done

count() { ls -d "$1"/*/ 2>/dev/null | while read -r d; do grep -q wall_s "$d/meta.json" 2>/dev/null && echo "$d"; done | wc -l; }
A=$(count $R/stage1_4x4k); B=$(count $R/stage1_8x32k)
log "seed 1 cells finished: 4x4k $A of 60, 8x32k $B of 30"
if [ "$A" -lt 60 ] || [ "$B" -lt 30 ]; then
  log "seed 1 grid incomplete; rerunning stage1_seed1.sh to fill the gaps"
  for d in $R/stage1_4x4k/*/ $R/stage1_8x32k/*/; do grep -q wall_s "$d/meta.json" 2>/dev/null || { log "removing incomplete $d"; rm -rf "$d"; }; done
  scripts/stage1_seed1.sh
  A=$(count $R/stage1_4x4k); B=$(count $R/stage1_8x32k)
  log "after refill: 4x4k $A of 60, 8x32k $B of 30"
  if [ "$A" -lt 60 ] || [ "$B" -lt 30 ]; then log "still incomplete; stopping"; exit 1; fi
fi

log "seed 1 tables"
for d in $R/stage1_4x4k $R/stage1_8x32k; do $PY analysis/epochs.py $d > $d/stage1_seed1_table.txt 2>&1; done

log "three-seed follow-up (seeds 2 and 3)"
$PY -u scripts/stage1_followup.py $R/stage1_4x4k $R/stage1_8x32k --seeds 2 3 --restart \
  --note "stage 1 three-seed follow-up: top 3 per workload plus hold and release; b11783, cache-ram 0, prefill-tps 500"

log "three-seed tables"
for d in $R/stage1_4x4k $R/stage1_8x32k; do $PY analysis/epochs.py $d --min-seeds 3 > $d/stage1_table3.txt 2>&1; done

log "restoring config A"
(cd "$AGENTSERVE_SERVER_DIR" && docker compose --env-file .env up -d --force-recreate llama) >/dev/null 2>&1

log "rebuilding the project zip"
(cd ../.. && rm -f memory_agent_new.zip && zip -qr memory_agent_new.zip memory_agent_new \
   -x "memory_agent_new/.venv" "memory_agent_new/.venv/*" "*.gguf" "*/__pycache__/*" "*.aux" "*.out" \
   && ls -l memory_agent_new.zip)
log "all done"
