//! `cpu_phases [--runs N] [--only PHASES] <state>...`: the median time of
//! each CPU phase of a frame, per state.
//!
//! - `search`: `update_perturbation_state` on a freshly loaded state — the
//!   reference search, the orbit and its BLA table.
//! - `orbit`: `compute_reference_orbit` alone, at the reference the search
//!   picked (the BLA table included).
//! - `render`: `Mandelbrot::render` with that reference.
//! - `probe`: the benchmark flight's probe, about the centre.
//!
//! `--only search,render` limits the phases run. Prints one line per state;
//! for an A/B comparison run two builds of this binary alternately.
//!
//! `cpu_phases --flight FRAMES` instead replays the benchmark flight (as
//! `flight_route` does, with a 1280x720 window) and prints the time it spent
//! in each phase of `Flight::advance` and in the window's own update, summed
//! over the frames. With `FLIGHT_DUMP=<dir>` it also writes the window's view,
//! at 640x360, to `<dir>/frame<N>/state.json` every 500 frames: realistic deep
//! states for the other mode.
use rsfractal_mandelbrot::flight::{self, Flight};
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::compute_reference_orbit;
use rsfractal_tools::state;
use rsfractal_tools::timing::{median_of, time};

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let mut runs = 11;
    let mut only: Option<String> = None;
    let mut states = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--runs" => runs = args.next().expect("--runs N").parse().unwrap(),
            "--only" => only = args.next(),
            "--flight" => return flight(args.next().expect("--flight FRAMES").parse().unwrap()),
            _ => states.push(arg),
        }
    }
    let wanted = |phase: &str| only.as_ref().is_none_or(|o| o.split(',').any(|p| p == phase));

    for state in states {
        let loaded = state::load(&state, None);
        print!("{:<24}", state::name(&state));

        if wanted("search") {
            let median = median_of(runs, || {
                let mut m = loaded.clone();
                time(|| m.update_perturbation_state()).0
            });
            print!(" search {median:9.2}ms");
        }

        let mut m = loaded;
        m.update_perturbation_state();
        if wanted("orbit")
            && let Some(orbit) = m.active_orbit()
        {
            let (re, im) = m.reference_offset();
            // `Mandelbrot::max_delta`, which the search builds the table for.
            let max_delta = re.hypot(im) + m.zoom.x.hypot(m.zoom.y);
            let median = median_of(runs, || {
                time(|| compute_reference_orbit(orbit.center(), m.max_iterations, m.bailout, max_delta)).0
            });
            print!(" orbit {median:9.2}ms");
        }

        if wanted("render") {
            let mut pixels = vec![0u8; m.width * m.height * 4];
            let median = median_of(runs, || time(|| m.render(&mut pixels)).0);
            print!(" render {median:9.2}ms");
        }

        if wanted("probe") {
            let median = median_of(runs, || time(|| m.probe(flight::PROBE_GRID, (0.0, 0.0))).0);
            print!(" probe {median:9.3}ms");
        }
        println!();
    }
}

/// `Flight::advance` and the window's own update, as `flight_route` replays
/// them, timed phase by phase.
fn flight(frames: usize) {
    let mut flight = Flight::new();
    let mut window = Mandelbrot::default();
    window.set_resolution(1280, 720);
    let mut spent = [0.0f64; 4];
    let total = std::time::Instant::now();

    for frame in 0..frames {
        let (t, probe) = time(|| flight.probe());
        spent[0] += t;
        let (t, alive) = time(|| flight.steer(probe));
        spent[1] += t;
        spent[2] += time(|| flight.update_perturbation_state()).0;
        flight.lead(&mut window);
        spent[3] += time(|| window.update_perturbation_state()).0;
        if (frame + 1) % 500 == 0
            && let Ok(dump) = std::env::var("FLIGHT_DUMP")
        {
            let mut view = window.clone();
            view.set_resolution(640, 360);
            state::save(&format!("{dump}/frame{}", frame + 1), &view);
        }
        if (frame + 1) % 500 == 0 || frame + 1 == frames {
            eprintln!(
                "frame {:5} zoom {:9.2e} iters {:8}: probe {:8.0}ms steer {:6.0}ms steering update {:8.0}ms window update {:8.0}ms total {:8.0}ms",
                frame + 1,
                flight.steering().zoom.x,
                flight.steering().max_iterations,
                spent[0],
                spent[1],
                spent[2],
                spent[3],
                total.elapsed().as_secs_f64() * 1000.0
            );
        }
        if !alive {
            break;
        }
    }
}
