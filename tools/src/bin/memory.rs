use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

use clap::{Parser, Subcommand};
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Rendering};
use rsfractal_mandelbrot::perturbation::{OrbitValue, complex_from_f64, required_precision_bits};
use rsfractal_tools::at_least_one;
use rsfractal_tools::flight::fly;
use rsfractal_tools::state::States;
use rsfractal_tools::timing::{median, time};

/// Measures heap use with a counting allocator. `/usr/bin/time -l` adds the RSS.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// A deep view whose orbit and table are as long as the budget allows.
    #[command(allow_negative_numbers = true)]
    Orbit {
        #[arg(value_parser = count, default_value = "1e5")]
        max_iterations: usize,
        #[arg(default_value_t = 1e-30)]
        zoom: f64,
        /// View centre; the default is inside the main cardioid.
        #[arg(default_value_t = -0.1)]
        re: f64,
        #[arg(default_value_t = 0.1)]
        im: f64,
    },
    /// The benchmark flight: live heap, peak since the last line, and reference
    /// orbits alive.
    Flight {
        #[arg(value_parser = count, default_value = "1000")]
        frames: usize,
        /// Frames between lines.
        #[arg(value_parser = at_least_one(), default_value_t = 100)]
        every: usize,
    },
    /// A CPU render of each state, and the reference work before it.
    Render {
        #[command(flatten)]
        states: States,
    },
    /// A Fast render of the default view.
    Fast {
        #[arg(value_parser = count, default_value = "1e6")]
        max_iterations: usize,
    },
}

/// Accepts 1e6 as well.
fn count(value: &str) -> Result<usize, String> {
    match value.parse::<f64>() {
        Ok(n) if n >= 0.0 && n.fract() == 0.0 => Ok(n as usize),
        _ => Err("not a whole number".into()),
    }
}

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

fn grew(size: usize) {
    let live = LIVE.fetch_add(size, Ordering::Relaxed) + size;
    PEAK.fetch_max(live, Ordering::Relaxed);
    CALLS.fetch_add(1, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grew(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        grew(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() {
            grew(new_size - layout.size());
        } else {
            LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const MB: f64 = 1024.0 * 1024.0;

fn live() -> usize {
    LIVE.load(Ordering::Relaxed)
}

fn reset_peak() {
    PEAK.store(live(), Ordering::Relaxed);
    CALLS.store(0, Ordering::Relaxed);
}

/// Sizes are in MiB, relative to the heap at the start.
struct Measured {
    ms: f64,
    peak: f64,
    held: f64,
    calls: usize,
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, Measured) {
    let base = live();
    reset_peak();
    let (ms, out) = time(f);
    let measured = Measured {
        ms,
        peak: (PEAK.load(Ordering::Relaxed) - base) as f64 / MB,
        held: (live() as f64 - base as f64) / MB,
        calls: CALLS.load(Ordering::Relaxed),
    };
    (out, measured)
}

fn orbit(max_iterations: usize, zoom: f64, centre: (f64, f64)) {
    let mut m = Mandelbrot::default();
    m.set_resolution(640, 360);
    m.rendering = Rendering::Smooth;
    m.max_iterations = max_iterations;
    m.set_zoom(zoom);
    m.set_centre(complex_from_f64(centre.0, centre.1, required_precision_bits(zoom)));

    let ((), update) = measure(|| m.update_perturbation_state());
    let orbit = m.active_orbit().expect("deep enough for perturbation").clone();
    println!(
        "orbit {max_iterations} at {zoom:e}: length {}, {} levels; search+orbit {:.0} ms, peak {:.1} MiB in {} allocations; \
         held {:.1} MiB (values {:.1}, table {:.1})",
        orbit.values.len(),
        orbit.bla.levels(),
        update.ms,
        update.peak,
        update.calls,
        update.held,
        size_of_val(&orbit.values[..]) as f64 / MB,
        (size_of_val(orbit.bla.coefficients()) + size_of_val(orbit.bla.radii())) as f64 / MB,
    );

    let (budget, profile) = measure(|| m.suggested_max_iterations(None));
    println!(
        "  detail profile: {:.1} ms, peak {:.1} MiB, held {:.1} MiB (suggested budget {budget})",
        profile.ms, profile.peak, profile.held
    );

    let mut pixels = vec![0u8; m.width * m.height * 4];
    let ((), render) = measure(|| m.render(&mut pixels));
    println!(
        "  CPU render: {:.0} ms, peak {:.2} MiB in {} allocations",
        render.ms, render.peak, render.calls
    );

    drop(orbit);
    let rebuilds = [(); 9].map(|()| {
        m.set_zoom(2.0 * m.zoom.x);
        measure(|| m.update_perturbation_state()).1
    });
    println!(
        "  table rebuild for a wider view: median {:.1} ms, peak {:.1} MiB, held {:+.1} MiB",
        median(rebuilds.iter().map(|r| r.ms).collect()),
        rebuilds.iter().map(|r| r.peak).fold(0.0, f64::max),
        rebuilds[8].held,
    );
}

fn flight(frames: usize, every: usize) {
    let mut seen: Vec<Weak<Vec<OrbitValue>>> = Vec::new();
    let start = Instant::now();
    reset_peak();
    let mut max_peak = 0usize;

    fly(frames, (1280, 720), |frame, flight, window| {
        let (frame, steering) = (frame + 1, flight.steering());

        for orbit in [steering.active_orbit(), window.active_orbit()].into_iter().flatten() {
            if !seen.iter().any(|w| Weak::as_ptr(w) == Arc::as_ptr(&orbit.values)) {
                seen.push(Arc::downgrade(&orbit.values));
            }
        }
        seen.retain(|w| w.strong_count() > 0);

        if frame % every == 0 || frame == frames {
            let peak = PEAK.load(Ordering::Relaxed);
            max_peak = max_peak.max(peak);
            let orbit_len = |m: &Mandelbrot| m.active_orbit().map_or(0, |o| o.values.len());
            println!(
                "frame {frame:5} {:7.1}s zoom {:9.2e} iters {:8} live {:7.1} MiB peak {:7.1} MiB orbits alive {} (lengths {} / {})",
                start.elapsed().as_secs_f64(),
                steering.zoom.x,
                steering.max_iterations,
                live() as f64 / MB,
                peak as f64 / MB,
                seen.len(),
                orbit_len(steering),
                orbit_len(window),
            );
            reset_peak();
        }
    });
    let max_peak = max_peak.max(PEAK.load(Ordering::Relaxed));
    println!("max peak {:.1} MiB", max_peak as f64 / MB);
}

fn render(name: &str, mut m: Mandelbrot) {
    let ((), update) = measure(|| m.update_perturbation_state());
    let holding = live() as f64 / MB;
    let mut pixels = vec![0u8; m.width * m.height * 4];
    let ((), render) = measure(|| m.render(&mut pixels));
    println!(
        "{name}: perturbation update {:.0} ms, peak {:.2} MiB in {} allocations, holding {holding:.2} MiB; \
         render {:.0} ms, peak {:.2} MiB in {} allocations",
        update.ms, update.peak, update.calls, render.ms, render.peak, render.calls,
    );
}

fn fast(max_iterations: usize) {
    let mut m = Mandelbrot::default();
    m.set_resolution(640, 360);
    m.rendering = Rendering::Fast;
    m.max_iterations = max_iterations;
    let mut pixels = vec![0u8; m.width * m.height * 4];
    let ((), render) = measure(|| m.render(&mut pixels));
    println!(
        "fast render at {max_iterations}: {:.0} ms, peak {:.2} MiB in {} allocations",
        render.ms, render.peak, render.calls
    );
}

fn main() {
    match Args::parse().command {
        Command::Orbit {
            max_iterations,
            zoom,
            re,
            im,
        } => orbit(max_iterations, zoom, (re, im)),
        Command::Flight { frames, every } => flight(frames, every),
        Command::Render { states } => states.load().for_each(|(name, m)| render(&name, m)),
        Command::Fast { max_iterations } => fast(max_iterations),
    }
}
