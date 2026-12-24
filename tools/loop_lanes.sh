#!/bin/bash
# Usage: tools/loop_lanes.sh [binary]
#
# Counts the NEON lane shuffles in the CPU perturbation loop of an aarch64 binary
# (default target/release/cpu_phases). LLVM pairs `w` into one register, which is
# slower, if a write to it bypasses `unpaired` (perturbation.rs): the plain
# `sample_carrying` (`uuEB8_`) then has about 20 shuffles instead of 6.
# About 23 is normal for `iterate_linear`.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-$ROOT/target/release/cpu_phases}
# Each symbol ends where the next one starts.
nm -n "$BIN" | awk 'symbol {print start, $1, symbol; symbol = ""}
  /Mandelbrot15sample_carrying|14iterate_linear/ {start = $1; symbol = $3}' | while read -r start stop symbol; do
  name=$(sed -E 's/.*(sample_carrying|iterate_linear)(.*)/\1<\2>/' <<<"$symbol")
  listing=$(objdump -d --no-show-raw-insn --start-address=0x"$start" --stop-address=0x"$stop" "$BIN")
  shuffles=$(grep -cE $'\t(dup\\.2s|mov\\.s|rev64\\.2s|ext\\.8b|faddp\\.2s)\t' <<<"$listing" || true)
  echo "$name: $shuffles lane shuffles"
  # The exact step starts with (w_re - w_im)·(w_re + w_im).
  awk '/\t(fsub|fsub\.2s)\t/ && !found {found = 1} found && n < 14 {sub(/^ *[0-9a-f]+: */, "    "); print; n++}' <<<"$listing"
done
