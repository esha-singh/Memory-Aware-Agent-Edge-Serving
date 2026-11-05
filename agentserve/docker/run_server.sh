#!/usr/bin/env bash
# Usage: docker/run_server.sh <slots> <total_ctx> <mem_cap>
# Recreates the compose "llama" service with the given slots / total context / memory cap.
# Prefer `make server*` or `sweep.py --restart --env-file`; this is the quick manual path.
set -euo pipefail
cd "$(dirname "$0")/../../server"
export SLOTS=${1:-4} CTX=${2:-16384} MEM_CAP=${3:-3g}
docker compose up -d --force-recreate --no-deps llama >/dev/null
for i in $(seq 1 120); do
  curl -sf localhost:18080/health >/dev/null && { echo "ready"; exit 0; }; sleep 1
done
echo "server failed to start"; docker logs llama | tail -20; exit 1
