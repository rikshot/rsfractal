#!/usr/bin/env python3
"""Usage: tools/ab_rotate.py <rounds> <build>... -- [args...]

Compares builds of cpu_phases, or of rsfractal-gui with --bench. Each round runs
every build once, starting from a different one. Prints the medians, and their
ratios to the first build. Add a copy of the baseline to see the noise.

    tools/perf_lock.py exclusive -- tools/ab_rotate.py 12 base/cpu_phases \\
        new/cpu_phases copy/cpu_phases -- --only render --runs 5 tools/states/*/
    tools/perf_lock.py exclusive -- tools/ab_rotate.py 11 base/rsfractal-gui \\
        new/rsfractal-gui -- --bench --frames 5 tools/states/*/
"""

import re
import statistics
import subprocess
import sys
from collections import defaultdict

# "render     12.34ms", or --bench's "perturbation: median 1.234 ms, min ...".
PHASE = re.compile(r"(\w+):?\s+(?:median\s+)?([\d.]+)\s*ms")


def times_of(output):
    """Yields ((state, phase), ms)."""
    state = None
    for line in output.splitlines():
        # Indented lines belong to the state above.
        if line.strip() and not line[0].isspace():
            state, line = line.split(None, 1)
        for phase, ms in PHASE.findall(line):
            yield (state.rstrip("/"), phase), float(ms)


def main():
    if "--" not in sys.argv[2:]:
        sys.exit(__doc__)
    separator = sys.argv.index("--")
    rounds, builds, args = int(sys.argv[1]), sys.argv[2:separator], sys.argv[separator + 1 :]
    times = [defaultdict(list) for _ in builds]
    for r in range(rounds):
        for i in [(r + k) % len(builds) for k in range(len(builds))]:
            out = subprocess.run([builds[i], *args], check=True, capture_output=True, text=True).stdout
            for key, ms in times_of(out):
                times[i][key].append(ms)
    if not times[0]:
        sys.exit(f"{builds[0]} printed no times")
    wide = [max(len(name), *(len(key[i]) for key in times[0])) for i, name in enumerate(("state", "phase"))]
    print(f"{'state':<{wide[0]}} {'phase':<{wide[1]}}" + "".join(f" {'#' + str(i):>10}" for i in range(len(builds))), end="")
    print("".join(f" {'#' + str(i) + '/#0':>8}" for i in range(1, len(builds))) + f"   ({rounds} rounds, medians)")
    for key in times[0]:
        medians = [statistics.median(t[key]) if t[key] else float("nan") for t in times]
        ratios = [m / medians[0] if medians[0] else float("nan") for m in medians[1:]]
        print(f"{key[0]:<{wide[0]}} {key[1]:<{wide[1]}}" + "".join(f" {m:10.3f}" for m in medians) + "".join(f" {q:8.3f}" for q in ratios))
    for i, build in enumerate(builds):
        print(f"#{i}: {build}")


if __name__ == "__main__":
    main()
