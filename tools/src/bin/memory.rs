use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

use clap::{Parser, Subcommand};
use rsfractal_mandelbrot::flight::Flight;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Rendering};
use rsfractal_mandelbrot::perturbation::{OrbitValue, complex_from_f64, required_precision_bits};
use rsfractal_mandelbrot::vector::Vector;
use rsfractal_tools::state;
use rsfractal_tools::timing::{median, time};

/// Heap use, measured by a counting global allocator: what is live, and the
/// peak, over the operations that allocate in proportion to the iteration
/// budget or the frame. Run it under `/usr/bin/time -l` for the process's RSS
/// and footprint alongside.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// One deep view whose reference never escapes, so its orbit and its table
    /// are as long as the budget lets them be: the search's peak, what the orbit,
    /// its table and its detail profile hold, and a CPU render's peak.
    #[command(allow_negative_numbers = true)]
    Orbit {
        #[arg(value_parser = count, default_value = "1e5")]
        max_iterations: usize,
        #[arg(default_value_t = 1e-30)]
        zoom: f64,
        /// The centre: by default inside the main cardioid, off its own centre,
        /// where every level of the table survives.
        #[arg(default_value_t = -0.1)]
        re: f64,
        #[arg(default_value_t = 0.1)]
        im: f64,
    },
    /// The benchmark flight as the GUI flies it, a 1280x720 window following the
    /// steering view: the live heap, the peak since the last line and the
    /// references alive.
    Flight {
        #[arg(value_parser = count, default_value = "1000")]
        frames: usize,
        /// The frames from one line to the next.
        #[arg(value_parser = count, default_value = "100")]
        every: usize,
    },
    /// A CPU render of each saved state, with its perturbation update, and what
    /// each holds at its peak.
    Render {
        /// Saved views: a `state.json`, or the directory holding one.
        #[arg(required = true, value_name = "STATE")]
        states: Vec<String>,
    },
    /// A Fast render of the default view.
    Fast {
        #[arg(value_parser = count, default_value = "1e6")]
        max_iterations: usize,
    },
}

/// A count, which may be written as 1e6.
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

/// Starts a new peak window at the current live size.
fn reset_peak() {
    PEAK.store(live(), Ordering::Relaxed);
    CALLS.store(0, Ordering::Relaxed);
}

/// `f`'s result, the time it took, its peak heap above where it started, and
/// how many allocations it made.
fn measure<T>(f: impl FnOnce() -> T) -> (T, f64, f64, usize) {
    let base = live();
    reset_peak();
    let (ms, out) = time(f);
    (
        out,
        ms,
        (PEAK.load(Ordering::Relaxed) - base) as f64 / MB,
        CALLS.load(Ordering::Relaxed),
    )
}

fn orbit(max_iterations: usize, zoom: f64, centre: (f64, f64)) {
    let mut m = Mandelbrot::default();
    m.set_resolution(640, 360);
    m.rendering = Rendering::Smooth;
    m.max_iterations = max_iterations;
    m.set_zoom(zoom);
    m.high_precision_position = Some(complex_from_f64(centre.0, centre.1, required_precision_bits(zoom)));
    m.position = Vector::new(centre.0 as f32, centre.1 as f32);

    let before = live();
    let ((), ms, peak, calls) = measure(|| m.update_perturbation_state());
    let orbit = m.active_orbit().expect("deep enough for perturbation").clone();
    let held = (live() - before) as f64 / MB;
    let values = (orbit.values.len() * size_of::<OrbitValue>()) as f64 / MB;
    let table = (orbit.bla.coefficients().len() * 16 + orbit.bla.radii().len() * 4) as f64 / MB;
    println!(
        "orbit {max_iterations} at {zoom:e}: length {}, {} levels; search+orbit {ms:.0} ms, peak {peak:.1} MiB in {calls} allocations; \
         held {held:.1} MiB (values {values:.1}, table {table:.1})",
        orbit.values.len(),
        orbit.bla.levels(),
    );

    let before = live();
    let (budget, ms, peak, _) = measure(|| m.suggested_max_iterations(640.0, None));
    println!(
        "  detail profile: {ms:.1} ms, peak {peak:.1} MiB, held {:.1} MiB (suggested budget {budget})",
        (live() - before) as f64 / MB
    );

    let mut pixels = vec![0u8; m.width * m.height * 4];
    let ((), ms, peak, calls) = measure(|| m.render(&mut pixels));
    println!("  CPU render: {ms:.0} ms, peak {peak:.2} MiB in {calls} allocations");

    // A view twice as wide rebuilds the table around the same values; the
    // time is the median of nine such rebuilds.
    drop(orbit);
    let (mut times, mut peaks, mut held) = (Vec::new(), Vec::new(), 0.0);
    for _ in 0..9 {
        m.set_zoom(2.0 * m.zoom.x);
        let before = live();
        let ((), ms, peak, _) = measure(|| m.update_perturbation_state());
        times.push(ms);
        peaks.push(peak);
        held = (live() as f64 - before as f64) / MB;
    }
    println!(
        "  table rebuild for a wider view: median {:.1} ms, peak {:.1} MiB, held {held:+.1} MiB",
        median(times),
        peaks.iter().copied().fold(0.0, f64::max),
    );
}

/// The benchmark flight, as `flight_route` and the GUI fly it.
fn flight(frames: usize, every: usize) {
    let mut flight = Flight::new();
    let mut window = Mandelbrot::default();
    window.set_resolution(1280, 720);
    // Every orbit's values seen, to count how many are still alive.
    let mut seen: Vec<Weak<Vec<OrbitValue>>> = Vec::new();
    let start = Instant::now();
    reset_peak();
    let mut max_peak = 0usize;

    for frame in 1..=frames {
        let alive = flight.advance(&mut window);
        window.update_perturbation_state();
        let steering = flight.steering();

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
                orbit_len(&window),
            );
            reset_peak();
        }
        if !alive {
            break;
        }
    }
    println!("max peak {:.1} MiB", max_peak as f64 / MB);
}

fn render(state: &str) {
    let mut m = state::load(state, None);
    let ((), ms, peak, calls) = measure(|| m.update_perturbation_state());
    let held = live() as f64 / MB;
    let mut pixels = vec![0u8; m.width * m.height * 4];
    let ((), render_ms, render_peak, render_calls) = measure(|| m.render(&mut pixels));
    println!(
        "{}: perturbation update {ms:.0} ms, peak {peak:.2} MiB in {calls} allocations, holding {held:.2} MiB; \
         render {render_ms:.0} ms, peak {render_peak:.2} MiB in {render_calls} allocations",
        state::name(state),
    );
}

fn fast(max_iterations: usize) {
    let mut m = Mandelbrot::default();
    m.set_resolution(640, 360);
    m.rendering = Rendering::Fast;
    m.max_iterations = max_iterations;
    let mut pixels = vec![0u8; m.width * m.height * 4];
    let ((), ms, peak, calls) = measure(|| m.render(&mut pixels));
    println!("fast render at {max_iterations}: {ms:.0} ms, peak {peak:.2} MiB in {calls} allocations");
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
        Command::Render { states } => states.iter().for_each(|state| render(state)),
        Command::Fast { max_iterations } => fast(max_iterations),
    }
}
