#!/usr/bin/env python3
"""Interleaved A/B GPU timing of two rsfractal-gui builds.

    tools/ab_gpu.py <base_bin> <new_bin> [--rounds N] [--frames N] [--size WxH] <state_dir>...

Alternates the two binaries' `--bench` mode (see gui/src/bench.rs) for
`--rounds` rounds (default 11), each run drawing every state `--frames` times
(default 5) and reporting its median. Prints, per state, the median over the
rounds of each build's per-run median and the ratio new/base, so drift in the
machine's load hits both builds alike. Run it inside
`tools/perf_lock.py exclusive --` so nothing else shares the GPU meanwhile.

Shader-only changes need no release build: the GPU time does not depend on how
the Rust side was compiled, so two debug binaries compare as well.
"""

import re
import statistics
import subprocess
import sys

LINE = re.compile(r"^(\S+) \d+x\d+ \w+: median ([\d.]+) ms")


def run(binary, extra, states):
    out = subprocess.run(
        [binary, "--bench", *extra, *states], check=True, capture_output=True, text=True
    ).stdout
    medians = {}
    for line in out.splitlines():
        m = LINE.match(line)
        if m:
            medians[m.group(1).rstrip("/")] = float(m.group(2))
    return medians


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    base, new = argv[0], argv[1]
    rounds, frames, extra, states = 11, "5", [], []
    args = iter(argv[2:])
    for arg in args:
        if arg == "--rounds":
            rounds = int(next(args))
        elif arg == "--frames":
            frames = next(args)
        elif arg == "--size":
            extra += ["--size", next(args)]
        else:
            states.append(arg)
    if not states:
        sys.exit("no states given")
    extra += ["--frames", frames]

    times = {"base": {}, "new": {}}
    for _ in range(rounds):
        for name, binary in (("base", base), ("new", new)):
            for state, ms in run(binary, extra, states).items():
                times[name].setdefault(state, []).append(ms)

    print(f"{'state':<40} {'base ms':>9} {'new ms':>9} {'new/base':>9}")
    for state in times["base"]:
        b = statistics.median(times["base"][state])
        n = statistics.median(times["new"].get(state, [float("nan")]))
        print(f"{state:<40} {b:9.3f} {n:9.3f} {n / b:9.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
