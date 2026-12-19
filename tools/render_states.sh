#!/bin/bash
# Usage: tools/render_states.sh <out_dir> [gui_binary]
#
# Renders every regression state in tools/states on the CPU and the GPU with
# the GUI's headless re-render mode, into <out_dir>/<state>/{cpu,gpu}_render.png,
# and prints each render's time. With SAMPLES=N in the environment, each is
# anti-aliased from N subframes. The states are copied into <out_dir> first, so
# concurrent runs into different directories never touch each other's files.
# Compare two runs with tools/compare_renders.sh.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$1
BIN=${2:-$ROOT/target/release/rsfractal-gui}
mkdir -p "$OUT"
for d in "$ROOT"/tools/states/*/; do
  name=$(basename "$d")
  mkdir -p "$OUT/$name"
  cp "$d/state.json" "$OUT/$name/state.json"
  "$BIN" "$OUT/$name" ${SAMPLES:+--samples "$SAMPLES"} 2>&1 | grep -E "CPU:|GPU:" | sed "s/^/$name /"
done
