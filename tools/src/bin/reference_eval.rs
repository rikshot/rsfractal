//! `reference_eval [--runs N] [--modes grid,nucleus,nucleus-full] [--budget N]
//! [--search-only] [--precision] [--out DIR] <state>...`
//!
//! Compares where the reference is placed, view by view: by the search
//! `update_perturbation_state` runs (`grid`: the centre, then the
//! longest-lived of a grid of candidates), or at the nucleus of the
//! lowest-period minibrot in the frame (`Mandelbrot::place_reference_at_nucleus`),
//! storing one period of its orbit (`nucleus`) or the whole budget
//! (`nucleus-full`). A view whose frame holds no nucleus falls back to the
//! search, and is marked `*`; `+w` marks a reference whose pixels the loops
//! watch for settling inside the set.
//!
//! Per view and placement, it prints:
//! - `search`: the median time to place the reference on a freshly loaded
//!   state, the orbit and its table included; for a nucleus that falls back,
//!   the failed attempt and the search after it.
//! - `render`: the median CPU render time, the placements' renders
//!   interleaved so drift in the machine's load hits them alike.
//! - `orbit` and `bla`: the stored orbit's length and its table's entries.
//! - `offset`: the reference's distance from the centre, in half-widths.
//! - `budget`: what `suggested_max_iterations` asks for, without a probe.
//! - `diff%`: the pixels whose iteration count differs from the first mode's.
//!   Run `ground_truth` with each placement to say which is right.
//!
//! `--search-only` skips the renders. `--budget N` replaces the states'
//! iteration budgets. `--precision` re-renders with each reference computed
//! 8, 16 and 24 bits short of the zoom's precision — as far as reuse lets
//! the zoom run ahead of it, past which the view would replace the reference —
//! and prints the pixels that change. `--out DIR` writes each render to
//! `DIR/<state>/cpu_<mode>.png`, beside a copy of the state, for `compare` and
//! `ground_truth`.
//!
//! Time it under `tools/perf_lock.py exclusive`: the search runs its
//! candidates across every thread, a nucleus on one.
use std::sync::Arc;

use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, with_precision};
use rsfractal_mandelbrot::perturbation::{compute_periodic_orbit, compute_reference_orbit};
use rsfractal_tools::timing::{median, median_of, time};
use rsfractal_tools::{png, state};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Grid,
    Nucleus,
    NucleusFull,
}

impl Mode {
    fn parse(name: &str) -> Self {
        match name {
            "grid" => Self::Grid,
            "nucleus" => Self::Nucleus,
            "nucleus-full" => Self::NucleusFull,
            _ => panic!("unknown mode {name}: grid, nucleus or nucleus-full"),
        }
    }

    /// Places the reference; false when a nucleus placement fell back.
    fn place(self, m: &mut Mandelbrot) -> bool {
        let placed = self != Self::Grid && m.place_reference_at_nucleus(self == Self::Nucleus);
        m.update_perturbation_state();
        self == Self::Grid || placed
    }
}

struct Run {
    name: String,
    mode: Mode,
    placed: bool,
    search: f64,
    m: Mandelbrot,
    pixels: Vec<u8>,
    render: Vec<f64>,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut runs, mut budget, mut out) = (5, None::<usize>, None::<String>);
    let (mut search_only, mut precision) = (false, false);
    let mut modes = "grid,nucleus".to_string();
    let mut states = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => runs = args.next().expect("--runs N").parse().unwrap(),
            "--modes" => modes = args.next().expect("--modes LIST"),
            "--budget" => budget = Some(args.next().expect("--budget N").parse().unwrap()),
            "--out" => out = args.next(),
            "--search-only" => search_only = true,
            "--precision" => precision = true,
            _ => states.push(arg),
        }
    }
    println!(
        "{:<30} {:>7} {:>9} {:>9} {:>8} {:>8} {:>7} {:>8} {:>7}",
        "state/mode", "zoom", "search", "render", "orbit", "bla", "offset", "budget", "diff%"
    );
    for state in &states {
        let state_name = state::name(state);
        let mut loaded = state::load(state, None);
        if let Some(budget) = budget {
            loaded.max_iterations = budget;
        }
        let mut results: Vec<Run> = modes
            .split(',')
            .map(|name| {
                let mode = Mode::parse(name);
                let search = median_of(runs.min(5), || {
                    let mut m = loaded.clone();
                    time(|| mode.place(&mut m)).0
                });
                let mut m = loaded.clone();
                let placed = mode.place(&mut m);
                let pixels = vec![0u8; m.width * m.height * 4];
                Run {
                    name: name.to_string(),
                    mode,
                    placed,
                    search,
                    m,
                    pixels,
                    render: Vec::new(),
                }
            })
            .collect();
        if !search_only {
            for run in results.iter_mut() {
                run.m.render(&mut run.pixels);
            }
            for _ in 0..runs {
                for run in results.iter_mut() {
                    run.render.push(time(|| run.m.render(&mut run.pixels)).0);
                }
            }
        }
        let first = if search_only {
            Vec::new()
        } else {
            results[0].m.escape_data()
        };
        for run in &results {
            let m = &run.m;
            let orbit = m.active_orbit();
            let escapes = if search_only { Vec::new() } else { m.escape_data() };
            let differ = first.iter().zip(&escapes).filter(|(a, b)| a.1 != b.1).count();
            let tag = format!(
                "{state_name}/{}{}{}",
                run.name,
                if run.placed { "" } else { "*" },
                if orbit.is_some_and(|o| o.watches_interior()) {
                    "+w"
                } else {
                    ""
                }
            );
            println!(
                "{:<30} {:>7.0e} {:>7.2}ms {:>7.1}ms {:>8} {:>8} {:>7.2} {:>8} {:>7.3}",
                tag,
                m.zoom.x,
                run.search,
                median(run.render.clone()),
                orbit.map_or(0, |o| o.values.len()),
                orbit.map_or(0, |o| o.bla.coefficients().len()),
                m.reference_offset().0.hypot(m.reference_offset().1) / m.zoom.x,
                m.suggested_max_iterations(m.width as f64, None),
                100.0 * differ as f64 / first.len().max(1) as f64
            );
            if let Some(dir) = &out
                && !search_only
            {
                let dir = format!("{dir}/{state_name}");
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::copy(state::path(state), format!("{dir}/state.json")).unwrap();
                png::save(format!("{dir}/cpu_{}.png", run.name), m.width, m.height, &run.pixels);
            }
        }
        if precision {
            for run in &results {
                print_precision(run);
            }
        }
    }
}

/// How many pixels change when the reference is computed short of the zoom's
/// precision, at the same point and with the same storage.
fn print_precision(run: &Run) {
    let mut m = run.m.clone();
    let Some(orbit) = m.active_orbit().cloned() else {
        return;
    };
    let centre = orbit.center();
    let full = centre.precision();
    let (re, im) = m.reference_offset();
    let one_period = run.mode == Mode::Nucleus && run.placed;
    let max_delta = re.hypot(im) + m.zoom.x.hypot(m.zoom.y);
    let mut render = |precision: usize| {
        let c = with_precision(centre.clone(), precision);
        let orbit = if one_period {
            compute_periodic_orbit(&c, orbit.values.len() - 1, m.max_iterations, m.bailout).with_bla(max_delta)
        } else {
            compute_reference_orbit(&c, m.max_iterations, m.bailout, max_delta)
        };
        m.offer_reference(&Arc::new(orbit));
        m.update_perturbation_state();
        m.escape_data()
    };
    let exact = render(full);
    print!("  {} at {full} bits:", run.name);
    for short in [8, 16, 24] {
        let changed = render(full - short)
            .iter()
            .zip(&exact)
            .filter(|(a, b)| a.1 != b.1)
            .count();
        print!("  -{short}: {:.3}%", 100.0 * changed as f64 / exact.len() as f64);
    }
    println!();
}
