#!/usr/bin/env python3
"""Usage: tools/samply_top.py <profile.json.gz> [--top N] [--thread SUBSTR]

Prints the hottest functions of a samply profile, by self and by inclusive
samples, without opening the Firefox profiler. Record with the sidecar that
carries the symbols:

    samply record --save-only --unstable-presymbolicate -o prof.json.gz -- <cmd>

Every thread is summed unless --thread picks those whose name contains SUBSTR.
Symbols are whole functions: inlined callees are charged to their caller, so
a fat-LTO build shows few, large functions. Build with
CARGO_PROFILE_RELEASE_DEBUG=line-tables-only for better names.
"""

import argparse
import gzip
import json
import os
from bisect import bisect_right
from collections import Counter


def load_symbols(profile_path):
    sidecar = profile_path.removesuffix(".gz").removesuffix(".json") + ".json.syms.json"
    if not os.path.exists(sidecar):
        return {}
    syms = json.load(open(sidecar))
    strings = syms["string_table"]
    tables = {}
    for lib in syms["data"]:
        entries = sorted((e["rva"], e["size"], strings[e["symbol"]]) for e in lib["symbol_table"])
        tables[lib["debug_name"]] = ([e[0] for e in entries], entries)
    return tables


def lookup(tables, lib, address):
    if lib not in tables:
        return None
    starts, entries = tables[lib]
    i = bisect_right(starts, address) - 1
    if i >= 0:
        rva, size, name = entries[i]
        if address < rva + size:
            return name
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--thread", default=None)
    args = parser.parse_args()

    profile = json.load(gzip.open(args.profile))
    tables = load_symbols(args.profile)
    libs = [lib["debugName"] for lib in profile["libs"]]
    self_counts, total_counts = Counter(), Counter()
    samples_total = 0

    for thread in profile["threads"]:
        if args.thread and args.thread not in thread["name"]:
            continue
        strings = thread["stringArray"]
        frames, funcs, stacks = thread["frameTable"], thread["funcTable"], thread["stackTable"]
        resources = thread["resourceTable"]

        def frame_name(f):
            func = frames["func"][f]
            resource = funcs["resource"][func]
            address = frames["address"][f]
            if resource is not None and resource >= 0 and address is not None and address >= 0:
                lib = libs[resources["lib"][resource]]
                name = lookup(tables, lib, address)
                if name:
                    return name
                return f"{lib}+{address:#x}"
            return strings[funcs["name"][func]]

        names = [frame_name(f) for f in range(frames["length"])]
        # Each stack's function chain, root last, computed once per stack.
        chains = {}

        def chain(s):
            out = []
            while s is not None:
                if s in chains:
                    out.extend(chains[s])
                    break
                out.append(names[stacks["frame"][s]])
                s = stacks["prefix"][s]
            return out

        weights = thread["samples"].get("weight") or [1] * thread["samples"]["length"]
        for stack, weight in zip(thread["samples"]["stack"], weights):
            if stack is None:
                continue
            if stack not in chains:
                chains[stack] = chain(stack)
            funcs_in = chains[stack]
            weight = weight or 1
            samples_total += weight
            self_counts[funcs_in[0]] += weight
            for name in set(funcs_in):
                total_counts[name] += weight

    print(f"{samples_total} samples")
    print("\n-- self --")
    for name, n in self_counts.most_common(args.top):
        print(f"{100.0 * n / samples_total:6.2f}%  {name[:150]}")
    print("\n-- inclusive --")
    for name, n in total_counts.most_common(args.top):
        print(f"{100.0 * n / samples_total:6.2f}%  {name[:150]}")


if __name__ == "__main__":
    main()
