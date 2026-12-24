use clap::Parser;
use rsfractal_mandelbrot::flight::{self, Flight};
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::compute_reference_orbit;
use rsfractal_tools::at_least_one;
use rsfractal_tools::state;
use rsfractal_tools::timing::{median_of, median_time, time};

/// Prints the median time of each CPU phase of a frame, per state.
///
/// - `search`: the reference search, with the orbit and its BLA table
/// - `orbit`: the orbit and table alone
/// - `render`: the render, with that reference
/// - `probe`: the benchmark flight's probe
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Time each phase N times.
    #[arg(long, value_name = "N", default_value_t = 11, value_parser = at_least_one())]
    runs: usize,
    /// Time only these phases.
    #[arg(long, value_name = "PHASE,...", value_delimiter = ',', value_parser = ["search", "orbit", "render", "probe"])]
    only: Vec<String>,
    /// Print the total time per phase over this many frames of the benchmark
    /// flight instead.
    #[arg(long, value_name = "FRAMES", conflicts_with_all = ["states", "only", "runs"])]
    flight: Option<usize>,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required_unless_present = "flight", value_name = "STATE")]
    states: Vec<String>,
}

fn main() {
    let Args {
        runs,
        only,
        flight: frames,
        states,
    } = Args::parse();
    if let Some(frames) = frames {
        return flight(frames);
    }
    let wanted = |phase: &str| only.is_empty() || only.iter().any(|p| p == phase);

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
            let max_delta = m.max_delta(m.reference_offset());
            let median = median_time(runs, || {
                compute_reference_orbit(orbit.center(), m.max_iterations, m.bailout, max_delta)
            });
            print!(" orbit {median:9.2}ms");
        }

        if wanted("render") {
            let mut pixels = vec![0u8; m.width * m.height * 4];
            let median = median_time(runs, || m.render(&mut pixels));
            print!(" render {median:9.2}ms");
        }

        if wanted("probe") {
            let median = median_time(runs, || m.probe(flight::PROBE_GRID, (0.0, 0.0)));
            print!(" probe {median:9.3}ms");
        }
        println!();
    }
}

/// Must run the same steps as `Flight::advance`.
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
