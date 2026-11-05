#!/usr/bin/env bash
# Unpack the recorded runs into agentserve/results/, where the analysis scripts read them.
# Usage: data/unpack_results.sh [set ...]     (no arguments: every archive in data/results/)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/agentserve/results"
mkdir -p "$DEST"
if [ $# -eq 0 ]; then
  archives=("$ROOT"/data/results/*.tar.gz)
else
  archives=()
  for s in "$@"; do archives+=("$ROOT/data/results/$s.tar.gz"); done
fi
for f in "${archives[@]}"; do
  tar -xzf "$f" -C "$DEST"
  echo "unpacked $(basename "$f" .tar.gz)"
done
