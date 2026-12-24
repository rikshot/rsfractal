#!/usr/bin/env python3
"""Usage: tools/gpu_profile.py [--gui BINARY] [--size WxH] [--save DIR] <state>...

Profiles the GPU drawing each state with rsfractal-gui --bench and prints how busy
the GPU's units are, for the passes that take most of the time. Needs macOS 27 and
an M3 or newer. With --save, keeps the captures, which gpudebug and Xcode can open.

    tools/perf_lock.py exclusive -- tools/gpu_profile.py --size 2560x1440 tools/states/deep10
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A frame submits about 13, most of them empty.
COMMAND_BUFFERS = "20"

# Passes that take less of the time are left out, in percent.
LEAST_COST = 2.0


def run(*command, seconds=120):
    done = subprocess.run(command, capture_output=True, text=True, timeout=seconds)
    if done.returncode != 0:
        sys.exit(f"{' '.join(command)}\n{done.stdout}{done.stderr}")
    return done.stdout


def capture(gui, state, size, path):
    command = [gui, "--bench", "--frames", "100000", *(["--size", size] if size else []), state]
    environment = {**os.environ, "MTL_CAPTURE_ENABLED": "1"}
    bench = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        # It writes one line once it has the GPU. Then let the warm-up frames pass.
        if not bench.stderr.readline():
            sys.exit(f"{gui} stopped")
        time.sleep(2)
        if bench.poll() is not None:
            sys.exit(bench.stderr.read())
        run("gpucapture", "start", "--pid", str(bench.pid), "--count", COMMAND_BUFFERS, "--output", path)
    finally:
        bench.kill()
        bench.wait()


class Session:
    def __init__(self, path):
        started = run("gpudebug", "-q", "-t", path, "-c", "status")
        self.id = re.search(r"Session (\d+) created", started).group(1)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        run("gpudebug", "--terminate", self.id)

    def __call__(self, *commands):
        """Each command's answer. Those that aren't JSON are left out."""
        text = run("gpudebug", "-s", self.id, "--json", *(part for c in commands for part in ("-c", c)))
        answers, at = [], 0
        while (start := text.find("{", at)) >= 0:
            try:
                answer, at = json.JSONDecoder().raw_decode(text, start)
                answers.append(answer)
            except json.JSONDecodeError:
                at = start + 1
        return answers

    def children(self, url):
        return [child["name"] for child in self(f"go {url}")[0]["children"]]

    def info(self, url, name):
        return self(f"go {url}", f"info {name} --all")[-1]


def percent(text):
    return float(text.replace(",", ".").rstrip(" %"))


def report(session):
    session("profile run --gpu-state high")
    for name in session.children("/performance/encoders"):
        encoder = session.info("/performance/encoders", name)
        cost = encoder.get("Cost")
        if not cost or percent(cost) < LEAST_COST:
            continue
        print(f"  {encoder['Encoder type'].lower()} pass: {encoder['Duration']}, {cost} of the frame")
        for key, value in encoder.items():
            if value.endswith("%") and key not in ("Cost", "Compute", "Vertex", "Fragment"):
                print(f"    {key:34} {value:>10}")
        if encoder["Encoder type"] != "Compute":
            continue
        for command in session.children(f"/performance/encoders/{name}/commands"):
            url = f"/performance/commands/{command}/counters/compute_kernel"
            for counter in session(f"go {url}")[0]["children"]:
                values = counter.get("values")
                if values and values[0]["value"].endswith("%"):
                    print(f"    {counter['name'].removeprefix('kernel_alu_'):34} {values[0]['value']:>10}")
    for name in session.children("/performance/shaders"):
        shader = session.info("/performance/shaders", name)
        if percent(shader.get("Cost", "0")) >= LEAST_COST:
            shown = ("Instructions", "ALU", "FP32", "INT32", "INT16", "Branch", "Temp registers", "Spilled bytes")
            print(f"  {shader['Stage']} shader as compiled: " + ", ".join(f"{key} {shader[key]}" for key in shown))


def main():
    parser = argparse.ArgumentParser(usage=__doc__, add_help=False)
    parser.add_argument("--gui", default=os.path.join(ROOT, "target/release/rsfractal-gui"))
    parser.add_argument("--size")
    parser.add_argument("--save")
    parser.add_argument("states", nargs="+")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        folder = args.save or scratch
        os.makedirs(folder, exist_ok=True)
        for state in args.states:
            name = os.path.basename(os.path.normpath(state.removesuffix("state.json")))
            path = os.path.join(os.path.abspath(folder), f"{name}.gputrace")
            if os.path.exists(path):
                sys.exit(f"{path} is already there")
            print(f"{name}:", flush=True)
            capture(args.gui, state, args.size, path)
            with Session(path) as session:
                report(session)


if __name__ == "__main__":
    main()
