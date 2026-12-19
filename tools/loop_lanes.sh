#!/bin/bash
# Usage: tools/loop_lanes.sh [binary]
#
# Counts the two-lane NEON shuffles in the CPU perturbation loop as built into
# an aarch64 release binary (default target/release/cpu_phases): in each
# instance of `Mandelbrot::sample_carrying`, which `iterate_carrying` is inlined
# into. LLVM's SLP vectorizer pairs the loop's `w` into one two-lane register
# unless every write to it goes through `unpaired` (perturbation.rs), and the
# shuffles that pairing needs (dup.2s, mov.s, rev64.2s, ext.8b, faddp.2s) are
# what this counts. With LLVM 23 the plain instance (`uEB8_`) shows 5 with
# `w` held apart and 20 with it paired: an edit to the loop that brings the
# count back up has reached a write of `w` around the barrier. Also prints
# the exact step's first instructions, which are scalar fsub/fadd/fmul/fmadd
# when `w` is apart.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-$ROOT/target/release/cpu_phases}
SYMBOLS=$(nm -n "$BIN")
# Every instance, whatever its type parameters: each symbol and the next.
for symbol in $(grep -E "Mandelbrot15sample_carrying" <<<"$SYMBOLS" | awk '{print $3}'); do
  start=$(grep -A1 " $symbol\$" <<<"$SYMBOLS" | sed -n 1p | awk '{print $1}')
  stop=$(grep -A1 " $symbol\$" <<<"$SYMBOLS" | sed -n 2p | awk '{print $1}')
  name=${symbol##*sample_carrying}
  listing=$(objdump -d --no-show-raw-insn --start-address=0x"$start" --stop-address=0x"$stop" "$BIN")
  shuffles=$(grep -cE $'\t(dup\\.2s|mov\\.s|rev64\\.2s|ext\\.8b|faddp\\.2s)\t' <<<"$listing" || true)
  echo "sample_carrying<$name>: $shuffles lane shuffles"
  # The exact step: (w_re - w_im)·(w_re + w_im), then the fmas.
  awk '/\t(fsub|fsub\.2s)\t/ && !found {found = 1} found && n < 14 {sub(/^ *[0-9a-f]+: */, "    "); print; n++}' <<<"$listing"
done
