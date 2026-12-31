use clap::Parser;
use rsfractal_mandelbrot::flight::PROBE_GRID;
use rsfractal_mandelbrot::perturbation::compute_reference_orbit;
use rsfractal_tools::at_least_one;
use rsfractal_tools::state::States;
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
    #[command(flatten)]
    states: States,
}

fn main() {
    let Args { runs, only, states } = Args::parse();
    let wanted = |phase: &str| only.is_empty() || only.iter().any(|p| p == phase);

    for (name, loaded) in states.load() {
        print!("{name:<24}");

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
            let median = median_time(runs, || m.probe(PROBE_GRID, (0.0, 0.0)));
            print!(" probe {median:9.3}ms");
        }
        println!();
    }
}
