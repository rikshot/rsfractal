# Development tools

`tools/` is the crate `rsfractal-tools`: binaries that measure, check and stress
the library and the GUI, and a few scripts around them. It is not a default
member, so build it by name; the binaries land in `target/release`:

```sh
cargo build --release -p rsfractal-gui -p rsfractal-tools
```

Every binary explains itself with `--help`: what it measures, how to read its
output, and each option (`-h` for the short of it); every script has its usage
at the top. What follows is a map of them. A *state* is a directory holding a
`state.json`, or that file itself: one of the regression states in
`tools/states`, a debug dump from the viewer, or a view saved from the web app.

What the binaries share is the crate's library, `tools/src/lib.rs`: the state
arguments, and loading and naming states (`state`), the f64 truth renders are
measured against (`truth`), a frame's pixels put through the perturbation loop
by hand (`sweep`), the benchmark flight replayed (`flight`), times, medians and
quantiles (`timing`), reading, writing and comparing images (`png`), every
colouring there is (`colour`), and a random sequence that is the same everywhere
(`rng`).

Anything that times something, and anything heavy, goes under the
[machine lock](../README.md#the-machine-lock).

## Regression renders and comparison

| Tool | What it is for |
| --- | --- |
| `tools/render_states.sh <out_dir> [gui_binary]` | Renders every state in `tools/states` on the CPU and the GPU, through the GUI's headless re-render, into `<out_dir>/<state>/{cpu,gpu}_render.png`. With `SAMPLES=N` in the environment, each is anti-aliased from N subframes (`--samples N`). |
| `tools/compare_renders.sh <dir> [other_dir]` | With one directory, each state's CPU render against its GPU render; with two, each render against the same render in the other run. |
| `compare <reference.png> <image.png>... [--counts] [--histogram] [--delta-e]` | The share of pixels that differ at all, and by more than 16/255 in some channel; given several images, which is nearer the reference. `--counts` adds the exact pixels, those off by more than 16/255 and the mean channel error; `--histogram` a histogram of each pixel's worst channel difference, which tells rounding everywhere from a few escape counts far off, and the pixels black in one image only; `--delta-e` how far the pixels moved to the eye, in ΔEOK. |
| `fast_vs_smooth [views] [seed] [--stripes]` | Random views at both qualities on the CPU; fails if Fast differs from Smooth other than by a filled black pixel, or on more than 0.5% of a view. |
| `gen_states <out>` | Writes the fixed set of views twelve of `tools/states` came from. |
| `deep_location <out_dir> <depth>...` | Writes a state at zoom 1e-`depth` beside a minibrot, found by Newton's method at any depth; `minibrot60` and `minibrot298` came from it. |

See [Regression renders](../README.md#regression-renders) for the workflow.

## Correctness and ground truth

| Tool | What it is for |
| --- | --- |
| `ground_truth <state>... [--size WxH] [--verify N] [--out DIR]` | Renders a state far more precisely than either renderer, by perturbation in f64 with nothing between a pixel and its exact orbit but f64's rounding, and measures how far the CPU render strays from it, against the floor f32 itself sets. Writes `gt_render.png` and `gt_diff.png`. |
| `accuracy [--width W] [--verify N] [--no-refine] [--perturb] [--maps DIR] <state>...` | The same truth, with the pixels the CPU render disputes settled in high precision: the counts, smoothed counts and colours the render gets wrong, and for a view on the direct path the share that its f32 `c` alone accounts for. `--perturb` draws such a view by perturbation instead, to compare the two paths; `--maps` draws where the render misses. |
| `inside_out [--size WxH] [--show N] [--trace INDEX]... <state>...` | Which pixels the frame calls inside that escape, or escaped that are inside, and which the perturbation loop does from the orbit's start, with its BLA table and without, against the truth and the floor; `--trace` finds the pass that made a pixel so. |
| `antialias <state>... [--samples 1,4,16,32] [--truth K] [--size WxH] [--out DIR]` | How close anti-aliasing brings a frame to each pixel's mean colour, a K×K grid of samples a pixel (default 16): mean and RMS error in code values, the pixels off by more than 16/255 and 64/255, and the CPU time a subframe takes, at each sample count. |
| `distance <state>... [--size WxH] [--verify N]` | The exterior distance estimate the shading darkens by, from the f32 loops, against the same estimate in f64 around a reference 96 bits more precise: its error in percent (median, 99th percentile, worst) and the share of pixels whose distance shading moves by more than 1/255. |
| `stripe_truth <state>... [--size WxH] [--out DIR]` | The renderers' stripe average against the true one, every iteration's term taken from its own `z` in f64: the median and 99th percentile of the difference in palette position, and the share past one table entry and past a twentieth of the palette. `--out` writes both averages as grey images. |
| `bla_error [--every N] <state>...` | The error each kind of pass of the perturbation loop adds on its own — exact steps, rescaled steps, BLA runs by length — each replayed exactly in f64: how many a pixel takes, and the median, 99th and 99.9th percentile of their relative error. Diff two builds' output to see what a change to the table costs. |
| `orbit_check [--extra-bits N] <state>...` | The library's reference orbit against dashu's, at the centre's precision and at N (default 256) more. |
| `gpu_arith` | How this machine's GPU does f32 arithmetic: contraction of `a*b + c`, transcendentals in ulps, `round`, subnormals, a palette sampler and an sRGB target. The questions behind every CPU/GPU difference, and mostly measurements of what the renderer's shaders avoid, and why. |

## Colour

| Tool | What it is for |
| --- | --- |
| `palettes strips <out.png>` | Every colouring as a strip, LCH first and then each palette by index; a cyclic palette's loop is drawn twice over, so a seam would show. |
| `palettes sheet <out_dir> <state> [key=json]...` | One view in every colouring, `<out_dir>/NN_<name>.png`, LCH as `00` and each palette at its index plus one, with fields of the state overridden: `mapping='"Cyclic"' density=0.5`. |
| `palettes render <out.png> <state> [key=json]...` | The view, with the overrides, in its own colouring. |
| `gamut` | The palette table against sRGB: the entries out of gamut, how far clipping and the CSS Color 4 gamut mapping each move them, and the table's interpolation error. |

`recolour`, under [The benchmark flight](#the-benchmark-flight), compares the
mappings on the flight's frames; `stripe_truth` and `distance`, under
[Correctness](#correctness-and-ground-truth), check the stripes and the
distance shading against the truth.

## Performance

| Tool | What it is for |
| --- | --- |
| `rsfractal-gui --bench ...` | GPU time per frame of each state, from timestamp queries; with `--accumulate`, of the pass each anti-aliased subframe adds too; with `--recolour`, of the colour pass alone, which is all a change of colours draws. See [Headless modes](../README.md#headless-modes). |
| `rsfractal-gui <state> --idle MS` | The GPU time of the state's first frame MS milliseconds after the renderer was made and started building its pipelines in the background, as the window's does: what turning the shading or the stripes on costs a moment after the window opened. |
| `rsfractal-gui --flight ...` | The benchmark zoom without a window: frame rate, CPU and GPU time per frame; with `--log FILE`, every frame's, and what it was drawn with, to find the ones that dip. `--sample N` covers the whole depth quickly, `--paced` draws 60 frames a second as a screen would, so that background work gets the time it really has, and `--out DIR` saves frames from it. |
| `rsfractal-gui --by-hand [--size WxH] [--out DIR] <state>...` | Zooming and dragging by hand, without a window: CPU and GPU time per frame, the frames that miss 60 Hz, and the exact frame once the view holds still. With `--out DIR`, saves the last moving frame next to the exact one. |
| `tools/perf_lock.py exclusive\|shared -- <command>` | Keeps timing runs apart from everything else on the machine and caps the rest: see [The machine lock](../README.md#the-machine-lock). |
| `cpu_phases [--runs N] [--only PHASES] <state>...` | The median time of each CPU phase of a frame (`search`, `orbit`, `render`, `probe`), over 11 runs unless told otherwise; `--flight FRAMES` times each step of the benchmark flight instead. |
| `tools/ab_rotate.py <rounds> <build>... -- [args...]` | Any number of builds of `cpu_phases`, or of the GUI with `--bench`, the first the baseline, in an order that rotates each round, with medians and each build's ratio to the first. A copy of the baseline among them shows how far identical builds differ on the day. |
| `cancel_latency [--budget N] [--after MS,MS,...] [--lead MS] <state>...` | How soon reference work and a render stop once cancelled, and what reference work left running costs the frames rendered beside it. |
| `tools/loop_lanes.sh [binary]` | Counts the two-lane NEON shuffles in each instance of the CPU perturbation loop, with LA rows and without, in an aarch64 release binary (default `target/release/cpu_phases`): about 5–8 while every write to `w` goes through `unpaired` (23 with the rows, whose own products pair), about 20 if LLVM's SLP vectorizer has paired it again. |
| `path_cost <state>...` | The CPU render time of each view on its own path, and by perturbation around its centre instead. |
| `bla_stats <state>...` | Where a perturbation frame's time goes, on the CPU and the GPU alike: the reference's length and period and its BLA table's size, the share of pixels at the iteration cap and what they cost, and per pixel the iterations, those the frame's head start makes for it (`mandelbrot/src/series.rs`), the loop's passes (what a pixel costs), lookups, BLA runs, LA rows, rebases and rescaled steps, the iterations the runs and rows covered, the quantiles of iterations and passes, and the runs taken by length. |
| `stripe_cost <state>...` | The median Smooth render time without stripes, with the state's (or the default) stripes carried through the table's runs, and with every iteration stepped instead. |
| `ref_stall [--runs N] [--budgets B,B,...] [--only ACTIONS] [--deferred] <state>...` | How long the reference work holds up a frame, at each budget (default 2¹⁷, 2²¹ and 2²²): cold, and through the moves that follow — a budget step, zooming in and out, a pan, a click, a turn. For each, the worst update and the sum over the move, and how many updates replaced the orbit or only rebuilt its table. `--deferred` times the GUI's own split: the UI thread's share, and the wait for the job off it. |
| `la_stats [--size WxH] [--truth] [--cache DIR] [--variants ...] <state>...` | The LA table (`mandelbrot/src/la.rs`) of each state's reference, and per pixel the passes the production loop makes with it and without (`loop`, `loop0`), from the orbit's start, and those of its model: without it (`bla`), with it (`la`), and under other choices (`first`, `nolatch`, `laonly`, `la64`, `exact`), with `--truth` each one's errors against `ground_truth`'s truth. |
| `tools/samply_top.py <profile.json.gz> [--top N] [--thread SUBSTR]` | The hottest functions of a [samply](https://github.com/mstange/samply) profile, by self and inclusive samples, without opening the Firefox profiler. |
| `tools/gpu_profile.py [--gui BINARY] [--size WxH] [--save DIR] <state>...` | How busy each of the GPU's units is while it draws a state, and the mix of instructions, from the GPU's own counters. It captures a frame of `--bench` with `gpucapture` and replays it with `gpudebug`, without a window; needs macOS 27 and an M3 or newer. Run it under the lock. |

Compare builds by alternating them, never by one run each: `ab_rotate.py` does
that. Keep a copy of the binary from before a change to compare against, since a
rebuild replaces it:

```sh
cp target/release/rsfractal-gui /tmp/gui-base
# ...change, rebuild...
tools/perf_lock.py exclusive -- tools/ab_rotate.py 11 /tmp/gui-base target/release/rsfractal-gui -- \
    --bench --frames 5 tools/states/*/
```

A change to the shaders alone needs no release build: the GPU time does not
depend on how the Rust side was compiled.

To profile the CPU side:

```sh
samply record --save-only --unstable-presymbolicate -o prof.json.gz -- target/release/cpu_phases --only render tools/states/deep10
tools/samply_top.py prof.json.gz --top 20
```

The release build is fat LTO, so inlined callees are charged to their callers;
build with `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only` for better names.

## Memory

| Tool | What it is for |
| --- | --- |
| `memory orbit [max_iterations] [zoom] [re im]` | Heap use, by a counting allocator, of one deep view whose reference never escapes: the search's peak, and what the orbit, its table and a CPU render hold. |
| `memory flight [frames] [every]` | The live heap, the peak and the references alive while the benchmark flight runs, every `every` frames. |
| `memory render <state>...` | What a CPU render of each state holds at its peak. |
| `memory fast [max_iterations]` | A Fast render of the default view at that budget. |
| `tools/watch_memory.sh <seconds> <command> [args...]` | Runs the command and prints its resident set and, on macOS, its physical footprint, which counts the GPU memory Metal allocates for it. A footprint that keeps climbing is a leak; one that levels off is a working set. |

Run `memory` under `/usr/bin/time -l` for the process's RSS alongside, and a
long flight under the watcher to look for leaks:

```sh
tools/watch_memory.sh 10 target/release/rsfractal-gui --flight 5000
```

## Fuzzing

| Tool | What it is for |
| --- | --- |
| `fuzz [cases] [seed] [--seconds N] [--log]` | Hostile states (missing fields, wrong types, absurd values) and random sequences of the calls the GUI, the flight and the web app make, checking after every step that nothing panics, hangs or draws garbage, and that the view keeps its promises. |

Case `i` is seeded `seed + i`, so `fuzz --log 1 <seed>` replays one case
with its steps printed. A case that runs past `--seconds` (30 by default) ends
the run; since the limit is wall time, a timeout counts only if it repeats under
`tools/perf_lock.py exclusive`.

## The web app in a browser

`cargo browsers` runs `tools/tests/browsers.rs`, which opens the page in
Playwright's Chromium, Firefox and WebKit (Safari's engine), on profiles of its
own, so it touches no tab or login of yours. It first builds the page with trunk
if its sources have changed. The README says how to install the browsers.

In each browser, by GPU and by CPU, it opens a few links and waits for each
picture to come to rest, then drives the page by the wheel, a drag, a double
click and a key. The address has to follow, the console to show no errors, and
the picture to be the one its address gives when opened afresh. In Chromium it
also crashes the GPU's process, which the page has to outlive. By GPU it flies
the benchmark, too, which must show at least 30 new pictures a second.

- Firefox has a GPU only in a window, so one opens for a while. It needs a
  screen of scale 2, such as a Mac's own.
- The shaders are changed a little on every page, or macOS would take them from
  its cache, and no test would see what a first visitor does.
- The pictures are kept in `target/browsers`.
- `RSFRACTAL_SITE=https://rsfractal.orkas.fi/ cargo browsers` tests the published
  page instead.
- `cargo browsers firefox` runs only the tests with that in their name.

## The benchmark flight

| Tool | What it is for |
| --- | --- |
| `flight_route [frames] [--width W] [--height H] [--dump DIR] [--dump-every N]` | Replays the flight as the GUI flies it (a 1920² steering view, and a window, 1280 x 720 unless told otherwise, following it) and prints the route. `--dump` also writes the window's state every N frames (default 100) to `DIR/frame_NNNN/state.json`. The options can be given as `FLIGHT_W`, `FLIGHT_H`, `FLIGHT_DUMP` and `FLIGHT_DUMP_EVERY` in the environment too. |
| `recolour [frames] [--every N] [--images DIR]` | How much of the window each colour mapping repaints when the flight's iteration budget moves. |

The route is a function of the frame number alone, whatever the window, the
threads or the browser. But browsers fly another one than the native viewer:
WebAssembly has no fused multiply-add, and the last bit decides where a chaotic
flight goes. So two builds that fly it alike print the same route. Diff two builds' output to check that a change left
it alone:

```sh
target/release/flight_route 1500 > route-new.txt
diff route-base.txt route-new.txt
```

The flight's dumped states are realistic deep views for the other tools:
`ground_truth`, `accuracy`, `cpu_phases` and `rsfractal-gui <state>` all take
them.
