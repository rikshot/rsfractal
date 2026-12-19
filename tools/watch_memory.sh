#!/bin/bash
# Usage: tools/watch_memory.sh <seconds> <command> [args...]
#
# Runs the command and, every <seconds>, prints its resident set and, on macOS,
# its physical footprint — which, unlike the resident set, counts the GPU
# memory Metal allocates for the process. A footprint that keeps climbing over
# a long run (`rsfractal-gui --flight 5000`, say) is a leak; one that levels
# off is a working set. The command's own output passes through.
set -euo pipefail
INTERVAL=$1
shift
"$@" &
PID=$!
trap 'kill $PID 2>/dev/null || true' INT TERM
START=$(date +%s)
while kill -0 "$PID" 2>/dev/null; do
  sleep "$INTERVAL"
  RSS=$(ps -o rss= -p "$PID" 2>/dev/null | tr -d ' ') || break
  [ -z "$RSS" ] && break
  FOOTPRINT=""
  if command -v footprint >/dev/null; then
    FOOTPRINT=$(footprint -p "$PID" 2>/dev/null | sed -n 's/.*Footprint: \([0-9.]* [KMG]*B\).*/\1/p' | head -1) || true
  fi
  echo "[watch_memory] $(( $(date +%s) - START ))s rss $(( RSS / 1024 )) MiB footprint ${FOOTPRINT:-n/a}" >&2
done
wait "$PID"
