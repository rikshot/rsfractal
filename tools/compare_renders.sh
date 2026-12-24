#!/bin/bash
# Usage: tools/compare_renders.sh <dir_a> [dir_b]
#
# Compares the CPU and GPU render of each state in a tools/render_states.sh
# output, or each render in <dir_a> with the same one in <dir_b>.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cargo build --quiet --release -p rsfractal-tools --bin compare --manifest-path "$ROOT/Cargo.toml"
CMP=$ROOT/target/release/compare
for d in "$1"/*/; do
  name=$(basename "$d")
  if [ $# -eq 1 ]; then
    printf "%-24s cpu/gpu  " "$name"; "$CMP" "$d/cpu_render.png" "$d/gpu_render.png"
  else
    for r in cpu gpu; do
      printf "%-24s %s      " "$name" "$r"
      if [ -f "$2/$name/${r}_render.png" ]; then
        "$CMP" "$d/${r}_render.png" "$2/$name/${r}_render.png"
      else
        echo "not in $2"
      fi
    done
  fi
done
