#!/usr/bin/env bash
# Usage: server/memprobe.sh <label>
# Restarts llama with the current .env, reports idle memory, fires a fixed burst of 8 x 300-token
# completions, reports peak memory and cgroup limit hits. Compare two settings by running twice.
set -euo pipefail
cd "$(dirname "$0")"
label=${1:-probe}
docker-compose up -d --force-recreate llama >/dev/null 2>&1
for i in $(seq 1 60); do curl -sf -m 2 localhost:18080/health >/dev/null && break; sleep 1; done
sleep 3
stat() { docker exec llama sh -c 'echo "cur=$(cat /sys/fs/cgroup/memory.current) peak=$(cat /sys/fs/cgroup/memory.peak) max_hits=$(grep ^max /sys/fs/cgroup/memory.events | cut -d" " -f2) anon=$(grep ^anon\  /sys/fs/cgroup/memory.stat | cut -d" " -f2) file=$(grep ^file\  /sys/fs/cgroup/memory.stat | cut -d" " -f2)"'; }
echo "[$label] args: $(docker inspect llama --format '{{join .Args " "}}' | grep -oE '(-b|--batch-size|-ub|--ubatch-size) [0-9]+' | tr '\n' ' ')"
echo "[$label] idle:   $(stat)"
for i in $(seq 1 8); do
  curl -s localhost:18080/completion -d "{\"prompt\":\"Write a detailed essay number $i about the history of sailing ships.\",\"n_predict\":300}" -o /dev/null &
done
wait
echo "[$label] loaded: $(stat)"
