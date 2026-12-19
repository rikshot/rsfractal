#!/bin/bash
# Usage: tools/compare_renders.sh <dir_a> [dir_b]
#
# With one directory (a tools/render_states.sh output), compares each state's
# CPU render with its GPU render. With two, compares each render in <dir_a>
# with the same render in <dir_b>. Builds the compare tool on first use.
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
      # A state added since <dir_b> was rendered has nothing to compare with.
      if [ -f "$2/$name/${r}_render.png" ]; then
        "$CMP" "$d/${r}_render.png" "$2/$name/${r}_render.png"
      else
        echo "not in $2"
      fi
    done
  fi
done
