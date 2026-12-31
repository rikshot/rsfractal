# Rusty fractals

Explore the mandelbrot set on the GPU, natively or in your browser, using Rust,
wgpu and WebAssembly. Deep views are drawn by perturbation around a
high-precision reference orbit, down to a half-width of 1e-300 (see
[Deep zoom](#deep-zoom)), and coloured by a choice of palettes and mappings,
stripes and shading (see [Colouring](#colouring)).

- `mandelbrot/` — the library: the view and its colouring, the CPU renderers,
  the reference orbit and perturbation, and the benchmark flight.
- `gpu/` — `rsfractal-gpu`, the same renderer on the GPU (wgpu) and its shaders:
  whole frames for the viewer, or a piece at a time without ever waiting, as a
  web page has to.
- `viewer/` — `rsfractal-viewer`, the viewer itself (egui): the panel, the input
  and the frames, drawn on the GPU or the CPU, for a window or a web page.
- `gui/` — `rsfractal-gui`, its native window (winit), with headless modes for
  re-rendering and benchmarking.
- `wasm/` — its web page (eframe), with links and a pool of web workers.
- `tools/` — `rsfractal-tools`, the development tools: see
  [docs/tools.md](docs/tools.md).

## The web app

The web app is the [native viewer](#the-native-viewer) on a page: the same panel,
and the same frames, drawn by the browser's GPU through WebGPU. Where a browser
has no WebGPU, or takes the GPU away, the CPU draws on a pool of web workers,
and WebGL shows the frames. Drag to pan, scroll or pinch to zoom, double-click
to zoom in and shift-double-click to zoom out; H hides the panel, which starts
out hidden on a narrow screen, with a button to bring it back.

A browser forbids its page to wait, so what the window does in place is done a
piece at a time here: a frame is cut into pieces, of which the GPU gets some
40 ms at a time, and the benchmark's steps, new references and the CPU's frames
are worked out on the pool, while the last frame stays on show. So it does until
the shaders for a new kind of view are compiled, which happens in the background
too. The pictures are the window's own. A frame the CPU draws is refined only up
to about 4K UHD.

The address follows the view: its fragment is a link to it, so a copied
address opens the same view, drawn at the opening page's own size. A new view's
link is
`#re=-0.5&im=0&zoom=2e0&iter=1000&render=Fast&color=Palette&palette=3&map=Cyclic&density=1&phase=0&bailout=65536`,
and its fields are:

| Field | What it holds |
| --- | --- |
| `re`, `im` | The centre. A deep one is written exactly, in hexadecimal floating point; a decimal one, as other explorers share them, is read to an f64's precision. |
| `zoom` | The half-width. |
| `rot` | The rotation in radians, if the view is turned. |
| `iter`, `bailout` | The iteration budget, and the bailout on `\|z\|²`. |
| `render` | The quality, `Fast` or `Smooth`. |
| `color`, `palette`, `rev` | `LCH` or `Palette`, the palette's index, and `rev=1` if reversed. |
| `exp` | The budget mapping's exponent; a link with it and no `map` is drawn by the budget. |
| `map`, `density`, `period`, `phase` | `Cyclic` or `Histogram` with its density, or `Linear` with its period, and the phase. |
| `stripes`, `blend`, `memory` | The stripe density, which turns the stripes on, their blend and their memory. |
| `distance`, `relief` | `=1` for each of the distance and relief shadings that is on. |
| `light`, `height`, `strength`, `highlight` | The relief's light angle, height, strength and highlight, where they differ from the defaults. |
| `aa`, `samples` | `aa=0` if anti-aliasing is off, and the samples if not 16. |

A field a link leaves out takes a new view's default, and one the page does not
know is passed over. Save View downloads the view as `state.json` — the native
viewer's debug dump format, which holds everything — and Load View opens one
from either, after bringing it into range.

It builds with [trunk](https://trunkrs.dev) (0.22) on nightly Rust: threads on
wasm32 need `+atomics` and `-Z build-std`, which only nightly has, and
`wasm/rust-toolchain` selects it inside `wasm/`. Trunk fetches wasm-bindgen
and wasm-opt (pinned in `wasm/Trunk.toml`) itself; the release build's
post-build hook also writes gzip and brotli copies, so it needs `brotli` on the
path.

```sh
rustup toolchain install nightly --profile minimal --component rust-src --target wasm32-unknown-unknown
trunk -C wasm serve --release              # http://127.0.0.1:8080, rebuilt on every change
trunk -C wasm build --release              # into wasm/dist
cargo browsers                             # tests it in three browsers: see Tests
cargo +nightly check -p rsfractal-wasm --target wasm32-unknown-unknown    # a quick check
```

All from the project's root: `-C wasm` has trunk work inside `wasm/`, where that
nightly is picked. A `Trunk.toml` in the root would build with the root's stable
Rust, and fail.

The app runs on WebAssembly threads, which a browser allows only on a
cross-origin isolated page. `trunk serve` isolates it with the two headers in
`Trunk.toml` (`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`). A host that cannot send them,
such as a plain static file server, has `coi-serviceworker.js` add them: it
installs itself as a service worker and reloads the page once. Service workers
run only on https or localhost and not in private windows; there the page says
why it cannot start.

Pushing `main` [builds the page](.github/workflows/deploy.yml) and copies it to
<https://rsfractal.orkas.fi>. Nothing is tested on the way.

## The native viewer

```sh
cargo run --release
```

Drag to pan, scroll, pinch or double-click to zoom (with Shift, a double click
zooms out), H toggles the panel and Escape quits. The panel
picks the renderer (GPU or CPU), the quality on the CPU (Fast fills the black
regions rather than iterating them, and draws the same image as Smooth),
anti-aliasing, the [colouring](#colouring) — palette, mapping, colour cycling,
shading and stripes — the iteration budget and the rotation. While the view is
drawn by perturbation it shows the reference orbit's length and its table's
levels, and "Updating the reference…" while a new one is worked out (see
[Deep zoom](#deep-zoom)). With anti-aliasing on (the default), a view that
holds still is drawn again, a subframe a frame, with each pixel sampled off its
centre, and the samples are averaged in linear light up to the chosen count (16
by default, 2 to 256): the speckle of detail finer than a pixel settles into
its true colour. Any change shows the plain frame at once and starts again.
A change of colours alone — the colouring, palette, reverse, mapping and its
parameters, colour cycling, the stripes' blend, the relief's light — recolours
the frame on the GPU from the escapes it kept, in one colour pass far cheaper
than iterating it again; turning the shading or the stripes on
or off, or a new stripe density or memory, changes what the loops carry, and
iterates it. The pipelines are built in the background while the window opens,
so that turning either on, or zooming in to where perturbation takes over, does
not stall a frame while one compiles.
Debug Dump writes the view's `state.json` and its CPU and GPU renders to a new
`debug_dump_<ms>/` in the working directory. Benchmark Zoom flies the
benchmark: an endless zoom that steers itself toward the most finely
structured part of the view, on a view of its own that the window follows, so
its route depends on the frame number alone.

### Headless modes

Given arguments, the viewer runs without a window; `--help` explains each:

```sh
target/release/rsfractal-gui <state_dir | state.json> [--samples N] [--idle MS]
target/release/rsfractal-gui --flight [frames] [width] [height] [--skip F] [--sample N] [--out DIR] [--log FILE]
target/release/rsfractal-gui --by-hand [--size WxH] [--out DIR] <state>...
target/release/rsfractal-gui --bench [--frames N] [--size WxH] [--out DIR] [--accumulate] [--recolour] <state_dir | state.json>...
```

- **Re-render** a saved view on the CPU and the GPU, at its own size, into
  `cpu_render.png` and `gpu_render.png` beside its `state.json`, printing each
  one's time. The state can be a debug dump, a `state.json` saved from the web
  app, or one of the regression states in `tools/states`. Where the GPU cannot
  draw it — an orbit longer than it can bind, or a frame larger than its
  largest texture — only the CPU render is written. One sample a pixel,
  whatever the state's anti-aliasing setting, unless `--samples N` asks for the
  mean of N jittered subframes, which the CPU and the GPU draw to the same
  bytes. `--idle MS` has the GPU's renderer build its pipelines in the
  background, as the window's does, and waits MS milliseconds before drawing:
  its time is then that of a window's first frame of the view a moment after
  it opened, where without it a view that shades or stripes includes building
  their pipelines.
- **`--flight`** flies the benchmark zoom into an offscreen target, by default
  1000 frames at 1280 x 720, each frame the GUI's own, and every hundred frames
  prints the frame rate and the median CPU and GPU time per frame. `--skip F`
  flies the first `F` frames without drawing them, to reach a deep stretch
  sooner. `--sample N` draws only the first 120 of every `N` frames, to cover the
  whole depth quickly, and `--out DIR` then saves the last frame of each stretch.
  On a Retina screen the window has twice as many pixels each way as its size in
  points, so measure at that size: `--flight 20000 2560 1440`.
- **`--by-hand`** zooms saved views in and out with the wheel and drags them, as
  a user would, and prints how many frames miss 60 Hz.
- **`--bench`** draws each state `N` times (default 31, after three warm-up
  draws), at its own size or at `WxH`, and prints the median, minimum and
  slowest tenth of the GPU time per frame. `--out` saves each state's last
  frame as `DIR/<state>.png`, making `DIR` if needed, to check that a
  faster build draws the same. `--accumulate` also times the pass each
  anti-aliased subframe adds to the frame's own, and `--recolour` the colour
  pass alone, from the frame's kept escapes: what a change of colours costs.

## Colouring

An escaped pixel takes its colour from its smoothed escape count `μ`, through
a table of the colouring that the CPU builds and both renderers sample alike;
a pixel inside the set is black. Both apps share everything here.

**Palettes.** LCH is a ramp of fifteen hue turns; Palette picks one of fifteen,
numbered as dumps and links name them: 0 Rust, 1 Cold Teal, 2 Sunset, 3 Ultra,
4 Fire, 5 Ice, 6 Ocean, 7 Dusk, 8 Neon, 9 Rainbow, 10 Pastel, 11 Monochrome,
12 Gold, 13 Psychedelic and 14 Aurora. A new view is drawn in Ultra, Ultra
Fractal's classic deep blue through white to orange and black. Ultra, Ocean,
Neon, Rainbow, Pastel, Psychedelic and Aurora are cyclic: each is a closed
loop, its end meeting its start in colour and in slope, which a cyclic mapping
goes round and round without a seam. The rest, and LCH, are ramps, which a
cyclic mapping runs there and back. Reverse runs any of them from its end to
its start.

**Mapping.** How `μ` picks a place along the palette:

- **Budget**: the palette spans the iteration budget once, shaped by the
  exponent (0.1 to 5). Every change of budget recolours the whole frame.
- **Cyclic**, a new view's: `density` times round the palette (1/1024 to 64,
  default 1) for each doubling of `μ + 1`. A pixel's colour follows its own
  count and nothing else, so zooming and a new budget leave the colours in
  place.
- **Linear**: once round the palette every `period` iterations (1 to 2²²,
  default 64): evenly spaced bands, blind to the budget too.
- **Histogram**: each escaped pixel by its rank among the frame's escapes, so
  the palette is spread evenly over the pixels however their counts spread —
  the classic equalisation, over `μ` rather than the whole count, so it has no
  steps. `density` is the cycles from the frame's earliest escape to its latest
  (Cycles in the panel). Both renderers count the frame alike and rank by one
  table, to the bit. On the GPU the table follows the frames as the mode says:
  **Live**, each frame ranked by its own escapes, as every image the CPU draws
  and every re-render is; **Smoothed**, each frame's table blended into the
  last's, so a zoom's colours drift rather than flicker (a frame late, so that
  no frame waits for its counts to come back);
  **Frozen**, the table kept as it is, so each colour stays with its count, as
  stable as Cyclic. The benchmark flight freezes it, whatever the mode, so its
  zoom does not rank the whole frame anew each frame.

The cyclic mappings and the histogram start `phase` (0 to 1) of the way into
a cycle. Cycle turns the phase round at Speed palette cycles a second (0.01 to
4, default 0.1), and the colours flow. A dump from before there were mappings
loads as Budget.

**Gamut.** Where a ramp asks for a colour sRGB cannot show, as a third of LCH's
does, the table holds the colour CSS Color 4's gamut mapping gives: its chroma
lowered in Oklch, at its own lightness and hue, until clipping the rest moves
it by less than a just-noticeable difference. Clipping each channel instead
turned LCH's hues by up to 20°. The table is built in f64 on the CPU, once per
colouring, and `gamut` measures it.

**Shading** works on the palette's colour from each pixel's derivative
`∂z/∂c`, which the loops carry beside `z` only while it is on — as an f32
mantissa with an exponent of its own, so it holds at any depth. Both kinds are
off by default:

- **Distance** darkens each pixel toward the set by its exterior distance
  estimate, `2·|z|·ln|z| / |∂z/∂c|` in pixels: black on the boundary and half
  the colour half a pixel out, so filaments far finer than a pixel show as dark
  lines.
- **Relief** lights the escape-time landscape as it slopes down to the set:
  Light angle (degrees counter-clockwise from the screen's right, where it stays
  as the view turns; default 45), Light height (0 to 8, default 1.5; low rakes
  across the slopes, high lights them flat), Relief strength (how much of the
  colour light and shadow replace, 0 to 1, default 0.8) and Highlight (0 to 2,
  default 0.25).

**Stripes**, off by default, colour by Härkönen's stripe average: each
iteration adds `½ + ½·sin(s·arg z)`, and an escaped pixel takes the average of
its terms as its palette position, interpolated across the bands of equal
count so the image stays continuous. They draw bands that flow along the
filaments. The average is weighted toward the last iterations, so the stripes
keep their contrast at depth, where a plain mean goes flat. Stripe density is
`s`, stripes per turn (1 to 32, default 5); Stripe blend the share of the
position they choose against the escape count (0 to 1, default 0.5); Stripe
memory about how many of the last iterations they average (1 to 4096, default
24; the top is the classic plain mean). With the shading on, it lights the
colour the stripes choose.

In a `state.json` these are `coloring` (`"Palette"` or `"LCH"`),
`selected_palette`, `reverse`, `mapping` (`"Budget"`, `"Cyclic"`, `"Linear"`
or `"Histogram"`), `histogram` (`"Live"`, `"Smoothed"` or `"Frozen"`),
`exponent`, `density`, `period`, `phase`, `shading` (`distance`,
`relief`, `light_angle`, `light_height`, `relief_strength`, `specular`) and
`stripes` (`enabled`, `density`, `blend`, `memory`); the anti-aliasing is
`antialiasing` and `samples`. A field a dump leaves out takes its default, and
one out of range is brought into it. The CPU and the GPU draw every colouring
to the same bytes (see [CPU/GPU parity](#cpugpu-parity)).

## Deep zoom

A shallow view iterates each pixel's own `c` in f32. Once neighbouring pixels'
`c` come within a couple of f32 ulps of each other — a pixel spacing of 1e-7
near the origin — both renderers switch to perturbation: one reference orbit is
computed in high precision, and each pixel iterates only its difference from
it, in f32. The difference is carried scaled by a power of two kept beside it,
which takes f32 far below its own floor of 1e-38; what stops the zoom, at a
half-width of 1e-300, is the f64 that the view and its pixel spacing are held
in. A pixel whose `z` comes nearer zero than its distance from the reference
rebases onto the reference's start (Zhuoran's method), which leaves no glitches
to detect.

- **The reference** is the centre if its orbit lasts the budget, and otherwise
  the first of a grid of candidates across the frame that does, or failing
  that the longest-lived. Its orbit is computed in fixed point, at the zoom's
  precision plus 64 bits, in a few 64-bit limbs on the stack — two to ten
  times as fast as a general big float, and more accurate — and stored as f32
  mantissas with exponents. The view keeps it while it still serves,
  rebuilding only its table for a wider frame.
- **The head start.** Neighbouring pixels of a deep view stay together for most
  of their iterations, so those are done once for all of them, on the CPU
  (`mandelbrot/src/series.rs`). A power series of 16 terms around the reference
  serves the whole view until its corners drift apart, then one per quarter, and
  so on down to tiles of 64 pixels. On a web page's own thread, which has to do
  this alone while you move the view by hand, only down to 256 pixels. Each pixel
  starts where its tile's series stops being exact to f32's rounding. At 1e-160 that leaves about 700 of 33,000
  iterations per pixel. Against the ground truth it is as accurate as taking
  every step. Shallow views less than 1/64 wide get one too, which also spares
  them most of the error of rounding `c` to f32. With stripes on, which need
  every iteration, only if the view jumps.
- **Jumps.** Once its pixels have drifted apart, a deep view iterates one map,
  `z² + c`, for all of them: their `c` hardly differ. So a table over the z-plane
  (`mandelbrot/src/jumps.rs`) holds, for each of its cells, the longest run of
  steps that a series of 8 terms can stand for, and a pixel jumps from cell to
  cell, typically 3 to 10 times. Squaring moves points apart by less the closer
  they are to zero, so the cells get smaller there (`mandelbrot/src/cells.rs`),
  and the table still fits the GPU's cache. Cells whose points all escape hold the
  escape itself. In wider views, from a zoom of about 7e-5 on, each cell also says how far
  to move a pixel for its own `c`, to third order. A pixel jumps only while its
  neighbours are far enough away for f32 to tell them apart, and follows the
  reference otherwise. A sample of the pixels decides whether a view jumps, also in
  place of the tables below.
  A table takes 15 to 55 ms to make, on threads of its own, and serves until the
  zoom has halved a few times, or for good below about 1e-13. Against f64 the
  jumps are more accurate than the steps they replace, as they round less often.
- **Minibrots.** Near one, a pixel comes back close to zero once per period, and
  neighbours stay too close together to jump. But a minibrot is a small copy of
  the whole set, so its views are shallow views in other units
  (`mandelbrot/src/ladder.rs`): one step there is a whole period here. The view
  gets an inner view, which any of the loops can draw, and once a pixel has left
  the minibrot it goes on with the jumps. This also works deep inside a minibrot,
  and for a minibrot in a minibrot. The larger ones are slightly bent copies, so
  their inner views iterate the real map from one return to the next, a polynomial
  of degree 2 to 8 (`mandelbrot/src/returns.rs`). Where f32 is too coarse for it, pixels
  follow the reference from return to return, or jump over dozens of returns at a
  time with a table of their own. With 300 periods of budget this takes 4 to 20 ms
  where the tables took 30 to 900, or up to 10 seconds, and it is more accurate.
- **Stripes** need every step, but forget the old ones: only the last 200 or so
  matter with the default memory. So a pixel jumps until it escapes, then once
  more, to where those begin, and steps from there. If its tile starts to jump
  later than that, it begins from an earlier start, found by following the
  tile's pixels backwards (`mandelbrot/src/series.rs`). Minibrots with stripes still use the tables
  below.
- **The BLA table** (bivariate linear approximation) holds, for runs of 2, 4,
  8 and more of the reference's iterations, the linear map that carries a
  pixel's difference across the whole run, and the radius within which it
  holds. Each pixel takes the longest run that holds for it, anywhere along the
  orbit and after a rebase too, and skips most of its iterations; the shading's
  derivative and the stripes' sum are carried across the runs. A sample of the
  view's pixels decides whether the table pays, and it is drawn without it where
  it does not: just past the switch no run holds for long, and exact steps
  alone are faster. Below about 1e-27 it is looked up only until a pixel's
  difference outgrows every run; what is left of the pixel is exact steps on
  one fixed scale.
- **The LA table** (linear approximation, as in Imagina and FractalShark) has
  rows that start where the reference passes close to zero, which no run can
  cross. Beside a deep minibrot a row covers a whole period, or many, and a
  pixel there takes a sixth to an eighth of the passes. It is used, beside the
  BLA table, where the same sample finds that it at least halves the passes, and
  never with stripes on. Beside most minibrots an inner view is used instead of
  both tables, except with stripes, which need the BLA table.
- **Inside the set** a pixel never escapes, and costs the whole budget unless
  it is caught. A shallow one is recognised in the main cardioid or the
  period-2 bulb, or stops when its orbit closes an exact cycle. At depth, a
  reference orbit that repeats itself bit for bit stops there and is filled out
  from its cycle rather than run to the budget in high precision; and around a
  reference proven to settle onto an attracting cycle, each pixel is watched
  for the same steady contraction, which lets a pixel inside stop long before
  the budget. The inner view of a bent minibrot has two more tests. A pixel never
  escapes once a small disc around an earlier point of its orbit maps into itself.
  And a point is inside where the multiplier of its cycle is below one. Each tile
  gets that multiplier as a series, so most pixels inside aren't iterated at all
  (`mandelbrot/src/black.rs`). Fast quality traces the regions at the cap and fills
  them.
- **On the CPU** each core iterates 24 pixels of a shallow view side by side
  (`mandelbrot/src/lanes.rs`), and jumps with 8 of a deep one
  (`mandelbrot/src/jump_lanes.rs`), as one pixel alone leaves it waiting for each
  step's result. Fast does this too, and traces only the pixels that take far
  longer than most. Shading, stripes and views with a table go pixel by pixel.
- **The iteration budget** is the panel's, up to 2²² (4,194,304). The benchmark
  flight sizes its own every frame: it follows the derivative `dZ/dc` along the
  reference until a step of an eighth of a pixel would escape, past which every
  band is finer than the screen, and raises it while a probe of the frame sees
  many pixels escaping late in the budget.
- **Off the UI thread.** A new reference — a search, an orbit and its table,
  seconds of work at a deep zoom and a large budget — is worked out on a thread
  of its own in the native viewer, while the window goes on drawing with the
  reference it has, which stays exact unless the view has outgrown its table.
  The benchmark flight draws every frame with its own view's reference instead,
  and as its route depends on the frame number alone, a thread flies it up to 90
  steps ahead of the window, which so seldom has to wait for one. The web app
  does all of this on its worker pool.
- **Moving a heavy view by hand.** If the exact frame takes more than 11 ms,
  points are reused while you zoom or drag (`gpu/src/renderer/lattice.rs`),
  because each frame shows almost the same ones as the last. They lie on columns
  and rows that move apart as the view zooms, and new lines are only added in the
  widest gaps, so the picture is only close to exact. The exact frame follows
  once the view holds still. The benchmark flight never does this.
- **On the GPU** the orbit and its table are storage buffers as long as the
  budget; a view whose orbit is longer than the adapter can bind is drawn on the
  CPU instead. The loops are compute shaders, whose invocations are not
  pixels but workers: each takes the next pixel nobody has, iterates it, and
  takes another (`gpu/src/pixels.wgsl`). A GPU runs its invocations in groups
  that last as long as their slowest member, so with a pixel each, as a
  fragment shader has it, most of a deep frame was spent waiting. Down to a
  zoom of about 1e-27 one scale holds all that a pixel computes, and the shader
  is built without what moves it. A view that jumps has a loop of its own
  (`gpu/src/jump.wgsl`), which leaves pixels that have to follow the reference to
  `follow.wgsl`, and one that takes exact steps a shorter one
  (`gpu/src/alone.wgsl`); the few pixels these can't draw go through the full one.
  Tests for an escape cost the GPU as much as the arithmetic. An escaped point only
  gets larger, so `alone.wgsl` tests every fourth step and the direct loop every
  sixteenth, and either finds the exact step afterwards. Short loops are written out,
  as Metal doesn't unroll them, and stripes get a pipeline made for their density.
  None of this changes a bit of the image.

## Tests

The tests run under [cargo-nextest](https://nexte.st), and coverage is measured
with [cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov) through it:

```sh
cargo install --locked cargo-nextest cargo-llvm-cov
cargo tests             # every crate's, the web app's logic natively too
cargo cov               # coverage, a summary per file
cargo cov --html        # a browsable report in target/llvm-cov/html
cargo browsers          # the built web app in Chromium, Firefox and WebKit
```

The toolchain file pulls in `llvm-tools`, which cargo-llvm-cov needs. The
browsers come from [playwright-rs](https://crates.io/crates/playwright-rs), whose
command must be of the version in `Cargo.lock`:

```sh
cargo install --locked playwright-rs@0.22.0 --features cli
playwright-rs install chromium firefox webkit
```

The GPU renderer's tests draw on a real one — headless, through wgpu, with no
window — and need an adapter to run. The control panel is tested with
[egui_kittest](https://docs.rs/egui_kittest), which drives it through its
accessibility tree, and so are the web page's frames, with threads standing in
for its workers. What is left to be exercised by running the apps is their
shells: the winit event loop in `gui/src/main.rs`, and the browser wiring in
`wasm/src/page.rs` and `wasm/src/pool.js`, which `cargo browsers` runs in real
browsers. Run it before a push, which publishes the page.

## Regression renders

`tools/states` holds seventeen saved views, from the default view down to the
1e-300 floor, beside minibrots at 4e-61 and 3e-298, turned and not, in both
qualities and in LCH and palettes. Fourteen are coloured by the budget, without
shading or stripes; three more add them: `deep100_relief` (distance and relief
shading), `mid_stripes` (stripes through the direct path) and
`deep45_stripes_relief` (both, through BLA runs), each a copy of a state beside
it with those fields set and its colouring switched to a cyclic palette. Render
them all before and after a change, and compare:

```sh
cargo build --release -p rsfractal-gui -p rsfractal-tools
cp target/release/rsfractal-gui /tmp/gui-base                  # before the change
tools/render_states.sh /tmp/renders/base /tmp/gui-base
# ...change, rebuild...
tools/render_states.sh /tmp/renders/new                        # every state, on the CPU and the GPU
tools/compare_renders.sh /tmp/renders/new                      # CPU against GPU, state by state
tools/compare_renders.sh /tmp/renders/new /tmp/renders/base    # each render against the same one before
SAMPLES=16 tools/render_states.sh /tmp/renders/aa16             # anti-aliased from 16 subframes
tools/compare_renders.sh /tmp/renders/aa16                     # CPU against GPU: the same, accumulated
```

`compare_renders.sh` prints two shares per pair: the pixels that differ at all,
and those off by more than 16/255 in some channel. CPU against GPU, every state
should read `0.00% differ, 0.00% by >16/255`: the two renderers draw the same
image (see [CPU/GPU parity](#cpugpu-parity)). The figures are rounded, so
`0.00%` is fewer than one pixel in 20,000. Smooth states match to the bit; a
Fast state may differ in a stray pixel where Fast filled a capped region black
over an escaping channel finer than a pixel, which the GPU, iterating every
pixel, draws. `compare --counts` counts the pixels exactly.

Against an earlier run, every pixel that moved needs a reason.
`compare --histogram` tells rounding apart from escape counts that changed,
`compare` given several images says which is nearer the first, and
`ground_truth` and `accuracy` say how far the CPU's is from the truth.

## Benchmarks

The GUI binary has two headless timing modes. Both time the fractal's GPU pass
with timestamp queries where the adapter has them, and otherwise by waiting for
the queue:

```sh
cargo build --release -p rsfractal-gui
target/release/rsfractal-gui --bench tools/states/*/                # GPU ms per frame of each state (gui/src/bench.rs)
target/release/rsfractal-gui --flight 300 1280 720 --skip 900       # the benchmark zoom: frame rate, CPU and GPU ms (gui/src/headless.rs)
tools/ab_rotate.py 11 old-binary new-binary -- --bench --frames 5 tools/states/*/    # two builds' --bench, interleaved, medians
```

For the CPU, `cpu_phases` gives the median time of each phase of a frame, its
render among them (`--only render`). `tools/ab_rotate.py` alternates builds of
either (see [docs/tools.md](docs/tools.md#performance)). One run says little:
compare builds by alternating them, and by medians.

### The machine lock

A benchmark that runs beside a fat-LTO link, a test run or another benchmark
measures its neighbour as much as the code, and a machine running several
builds at once is no use to its owner. Where several people, CI jobs or agents
share a machine, `tools/perf_lock.py` keeps timing runs apart from everything
else and caps the rest:

```sh
tools/perf_lock.py exclusive -- tools/ab_rotate.py 11 old-binary new-binary -- --bench --frames 5 tools/states/*/   # alone
tools/perf_lock.py shared -- cargo build --release -p rsfractal-gui                    # in one of the shared slots
tools/perf_lock.py status                                                             # who holds or waits for an exclusive run
```

An exclusive run waits until no other holder is left and then has the machine
to itself. Shared holders run side by side, but at most
`$RSFRACTAL_PERF_SLOTS` (default 3) of them at once, each niced and held to
`$RSFRACTAL_PERF_THREADS` (default 3) threads through `CARGO_BUILD_JOBS` and
`RAYON_NUM_THREADS`, unless those are set already; the rest wait for a slot. A
waiting exclusive run goes first, so new shared holders queue behind it. Use
exclusive for every timing whose numbers you will act on, and shared for
anything that keeps cores busy: cargo builds, checks, clippy and test runs,
renders and the longer tools. Keep an exclusive hold to a few minutes: one batch
of interleaved runs, not a whole investigation. The locks are `flock(2)` locks,
which the kernel releases when a holder exits, so a killed run never leaves one
stale; they live in `$RSFRACTAL_PERF_LOCK_DIR`, or else the system temp
directory, so everyone taking part must see the same one.

## CPU/GPU parity

The CPU renderers and the shaders are one computation written twice, and they
draw the same image to the bit. Anyone editing an iteration loop, the colouring
or a shader has to keep it so.

Plain f32 arithmetic would not. wgpu compiles shaders under Metal's fast math,
which fuses some `a * b + c` into a single fma and leaves others, at the
compiler's whim, and evaluates `log`, `pow` and division to within a few ulps
rather than correctly rounded. One ulp near the boundary is enough to tip an
escape by hundreds of iterations: before the arithmetic was pinned down, the
compiler's fusing moved up to 9% of a frame. What the compiler honours is an
explicit `fma`, so:

- Every multiply whose result is added or subtracted is an explicit fma —
  `float::fma` on the CPU, `fma()` in WGSL — nested the same way on both sides.
- No library division, `sqrt`, `log`, `exp` or `pow` on anything that reaches a
  pixel. `mandelbrot/src/float.rs` has `log2`, `exp2` and `pow` built from fmas,
  with their WGSL twins in `gpu/src/common.wgsl`; or the CPU computes the value
  and hands it to the shader.
- Subnormals are zero on the GPU: `float::flush` wherever the CPU could make one
  that matters.

The rules in full are at the top of
[`mandelbrot/src/float.rs`](mandelbrot/src/float.rs), and the headers of
[`common.wgsl`](gpu/src/common.wgsl),
[`mandelbrot.wgsl`](gpu/src/mandelbrot.wgsl) and
[`perturbation.wgsl`](gpu/src/perturbation.wgsl) point back to them. The exact
GPU tests in `gpu/src/renderer.rs` enforce them by drawing views on both and
requiring the same bytes, with no tolerance:
`the_gpu_draws_what_the_cpu_draws`,
`every_quality_and_colouring_draws_alike_on_both` (which allows Fast only its
filled black pixels), `shading_draws_alike_on_both`,
`stripes_draw_alike_on_both_on_every_state`,
`the_gpu_antialiases_as_the_cpu_does`, and the ones at the deepest zoom and
beside deep minibrots. They are what catches a stray plain `a * b + c`.
`gpu_arith` shows what this machine's GPU does with each kind of operation.

`float::fma` is fused where the CPU has the instruction (aarch64, or x86-64 with
the `fma` feature); elsewhere, as on wasm32, it rounds twice, and no GPU draws
beside those builds to be matched.

Shaders have one more rule: they are compiled without wgpu's guard against
endless loops, so every loop must count up to a bound on its own (the SAFETY
note at `fractal_module` in `gpu/src/renderer.rs`).
