#!/usr/bin/env python3
"""A machine-wide lock that keeps timing runs apart from other heavy work.

    tools/perf_lock.py exclusive -- <timing command...>
        Waits for every other holder to finish, then runs the command alone.

    tools/perf_lock.py shared -- <heavy command...>
        For builds, tests and renders. At most $RSFRACTAL_PERF_SLOTS (default
        3) run at once, niced, with $RSFRACTAL_PERF_THREADS (default 3) threads
        each. A waiting exclusive run goes first.

    tools/perf_lock.py status
        Says who holds or waits for an exclusive run.

Keep each run to a few minutes, as others wait for it. The lock files are in
$RSFRACTAL_PERF_LOCK_DIR, or else the system temp directory.
"""

import fcntl
import os
import subprocess
import sys
import tempfile
import time

LOCK_DIR = os.environ.get("RSFRACTAL_PERF_LOCK_DIR", tempfile.gettempdir())
# An exclusive run holds this while waiting, so that new shared runs queue behind it.
GATE = os.path.join(LOCK_DIR, "rsfractal-perf.gate")
RW = os.path.join(LOCK_DIR, "rsfractal-perf.rw")
HOLDER = os.path.join(LOCK_DIR, "rsfractal-perf.holder")
SLOTS = int(os.environ.get("RSFRACTAL_PERF_SLOTS", "3"))
THREADS = os.environ.get("RSFRACTAL_PERF_THREADS", "3")


def open_lock(path):
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o666)


def describe(command):
    return f"pid {os.getpid()} since {time.strftime('%H:%M:%S')}: {' '.join(command)}\n"


def run(command, env=None, nice=0):
    return subprocess.call(command, env=env, preexec_fn=(lambda: os.nice(nice)) if nice else None)


def try_slot():
    """The locked descriptor of a free slot, or None."""
    for i in range(SLOTS):
        fd = open_lock(os.path.join(LOCK_DIR, f"rsfractal-perf.slot{i}"))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            os.close(fd)
    return None


def note(holder):
    """Records the exclusive run, for `status`."""
    with open(HOLDER, "w") as f:
        f.write(holder)


def exclusive(command):
    gate, rw = open_lock(GATE), open_lock(RW)
    fcntl.flock(gate, fcntl.LOCK_EX)
    note("waiting, " + describe(command))
    fcntl.flock(rw, fcntl.LOCK_EX)
    note("running, " + describe(command))
    try:
        return run(command)
    finally:
        note("")
        fcntl.flock(rw, fcntl.LOCK_UN)
        fcntl.flock(gate, fcntl.LOCK_UN)


def shared(command):
    gate, rw = open_lock(GATE), open_lock(RW)
    # Holding the gate, so that no slot sits idle behind a waiting exclusive run.
    while True:
        fcntl.flock(gate, fcntl.LOCK_EX)
        slot = try_slot()
        if slot is not None:
            fcntl.flock(rw, fcntl.LOCK_SH)
            fcntl.flock(gate, fcntl.LOCK_UN)
            break
        fcntl.flock(gate, fcntl.LOCK_UN)
        time.sleep(0.5)
    env = dict(os.environ)
    env.setdefault("CARGO_BUILD_JOBS", THREADS)
    env.setdefault("RAYON_NUM_THREADS", THREADS)
    try:
        return run(command, env=env, nice=10)
    finally:
        fcntl.flock(rw, fcntl.LOCK_UN)
        fcntl.flock(slot, fcntl.LOCK_UN)


def status():
    try:
        with open(HOLDER) as f:
            holder = f.read().strip()
    except FileNotFoundError:
        holder = ""
    print(f"exclusive: {holder}" if holder else "no exclusive run holds or waits for the lock")
    return 0


def main(argv):
    if len(argv) >= 1 and argv[0] == "status":
        return status()
    if len(argv) < 3 or argv[0] not in ("exclusive", "shared") or argv[1] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    return {"exclusive": exclusive, "shared": shared}[argv[0]](argv[2:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
