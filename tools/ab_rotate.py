#!/usr/bin/env python3
"""Usage: tools/ab_rotate.py <rounds> <cpu_phases>... -- [cpu_phases args...]

An interleaved comparison of any number of builds of the cpu_phases tool, the
first being the baseline: every round runs each build once with the arguments
given, starting from a different build each round, and the medians per state
and phase are printed with each build's ratio to the first.

Rotating the order keeps a drift in the machine's speed over a round (a
boost that fades, a neighbour that wakes) from landing on one build only.
Pass a copy of the baseline as one of the builds to see how far two identical
builds differ on the day: a change smaller than that spread is noise.

    cp target/release/cpu_phases /tmp/base_copy
    tools/perf_lock.py exclusive -- tools/ab_rotate.py 12 base/cpu_phases \\
        new/cpu_phases /tmp/base_copy -- --only render --runs 5 tools/states/*/
"""

import re
import statistics
import subprocess
import sys
from collections import defaultdict

PHASE = re.compile(r"(\w+)\s+([\d.]+)ms")


def main():
    if "--" not in sys.argv[2:]:
        sys.exit(__doc__)
    separator = sys.argv.index("--")
    rounds, builds, args = int(sys.argv[1]), sys.argv[2:separator], sys.argv[separator + 1 :]
    times = [defaultdict(list) for _ in builds]
    for r in range(rounds):
        for i in [(r + k) % len(builds) for k in range(len(builds))]:
            out = subprocess.run([builds[i], *args], check=True, capture_output=True, text=True).stdout
            for line in out.splitlines():
                if line.strip():
                    state, rest = line.split(None, 1)
                    for phase, ms in PHASE.findall(rest):
                        times[i][(state, phase)].append(float(ms))
    print(f"{'state':<24} {'phase':<7}" + "".join(f" {'#' + str(i):>10}" for i in range(len(builds))), end="")
    print("".join(f" {'#' + str(i) + '/#0':>8}" for i in range(1, len(builds))) + f"   ({rounds} rounds, medians)")
    for key in times[0]:
        medians = [statistics.median(t[key]) for t in times]
        ratios = [m / medians[0] if medians[0] else float("nan") for m in medians[1:]]
        print(f"{key[0]:<24} {key[1]:<7}" + "".join(f" {m:10.3f}" for m in medians) + "".join(f" {q:8.3f}" for q in ratios))
    for i, build in enumerate(builds):
        print(f"#{i}: {build}")


if __name__ == "__main__":
    main()
