#!/usr/bin/env python3
"""Keep timing runs from sharing the machine with other heavy work.

Several processes (people, CI jobs, agents) may build and benchmark this
project on one machine at the same time, and a benchmark that runs beside a
fat-LTO link or another benchmark measures the neighbour as much as the code.
This is a machine-wide reader-writer lock:

    tools/perf_lock.py exclusive -- <timing command...>
        Waits until no other holder is left, then runs the command alone.
        Keep each exclusive run short (a few minutes at most): time a batch
        of interleaved A/B runs, not a whole investigation.

    tools/perf_lock.py shared -- <heavy command...>
        For builds, checks, clippy, test runs, renders and long tools: any
        command that keeps cores busy. At most $RSFRACTAL_PERF_SLOTS (default
        3) shared holders run at once, each niced and held to
        $RSFRACTAL_PERF_THREADS (default 3) threads through CARGO_BUILD_JOBS
        and RAYON_NUM_THREADS, so the machine stays usable for its owner.
        Further holders wait for a slot. A waiting exclusive run goes first:
        new shared holders queue behind it. Keep each shared run short (a
        few minutes): a long one holds up every timing run queued behind it.

    tools/perf_lock.py status
        Says who holds or waits for an exclusive run, if anyone.

The command's exit status is passed through. The locks are flock(2) locks,
released by the kernel when the process exits, so a killed holder never
leaves a stale lock behind. The lock files live in $RSFRACTAL_PERF_LOCK_DIR,
or else in the system temp directory, so every process that is to take part
must see the same one.
"""

import fcntl
import os
import subprocess
import sys
import tempfile
import time

LOCK_DIR = os.environ.get("RSFRACTAL_PERF_LOCK_DIR", tempfile.gettempdir())
# Held by an exclusive run from the moment it starts waiting, so that new
# shared holders queue behind it rather than starve it.
GATE = os.path.join(LOCK_DIR, "rsfractal-perf.gate")
# Shared by every shared holder, exclusive for a timing run.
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
    """One of the shared slots, if any is free, as its locked descriptor."""
    for i in range(SLOTS):
        fd = open_lock(os.path.join(LOCK_DIR, f"rsfractal-perf.slot{i}"))
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            os.close(fd)
    return None


def exclusive(command):
    gate, rw = open_lock(GATE), open_lock(RW)
    fcntl.flock(gate, fcntl.LOCK_EX)
    with open(HOLDER, "w") as f:
        f.write("waiting, " + describe(command))
    fcntl.flock(rw, fcntl.LOCK_EX)
    with open(HOLDER, "w") as f:
        f.write("running, " + describe(command))
    try:
        return run(command)
    finally:
        with open(HOLDER, "w") as f:
            f.write("")
        fcntl.flock(rw, fcntl.LOCK_UN)
        fcntl.flock(gate, fcntl.LOCK_UN)


def shared(command):
    gate, rw = open_lock(GATE), open_lock(RW)
    # Through the gate, which waits out any exclusive run that holds it or
    # waits for it, then a slot: a holder takes a slot only once it may run,
    # so no slot sits idle behind a waiting timing run, and it lets the gate
    # go while it waits for one.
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
