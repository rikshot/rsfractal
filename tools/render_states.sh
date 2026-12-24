#!/bin/bash
# Usage: tools/render_states.sh <out_dir> [gui_binary]
#
# Renders every state in tools/states on the CPU and the GPU, for
# tools/compare_renders.sh. SAMPLES=N in the environment anti-aliases from N
# subframes.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$1
BIN=${2:-$ROOT/target/release/rsfractal-gui}
for d in "$ROOT"/tools/states/*/; do
  name=$(basename "$d")
  mkdir -p "$OUT/$name"
  cp "$d/state.json" "$OUT/$name/state.json"
  "$BIN" "$OUT/$name" ${SAMPLES:+--samples "$SAMPLES"} 2>&1 | grep -E "CPU:|GPU:" | sed "s/^/$name /"
done
