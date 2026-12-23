use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::pixel_centre;
use rsfractal_mandelbrot::perturbation::{LoopTally, tally_perturbation};
use rsfractal_tools::state;

/// How far the BLA table carries each saved state's pixels, counted pass by pass
/// on the CPU loop, which the GPU's runs operation for operation.
///
/// Per state: the table's levels and the orbit's length, then per pixel the
/// iterations, the loop's passes (what a pixel costs: one per exact step or run),
/// the lookups, runs taken, rebases and rescaled steps (and of those, the ones
/// `d` being out of range sent there), the iterations the runs covered, and a
/// histogram of the runs taken by length. Fewer passes for the same iterations is
/// the table skipping further.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

fn main() {
    for state in Args::parse().states {
        let m = state::ready(&state, None);
        let name = state::name(&state);
        let Some(orbit) = m.active_orbit() else {
            println!("{name}: drawn directly, no table");
            continue;
        };
        let basis = m.perturbation_basis(m.width as f64, m.height as f64);
        let tally = (0..m.width * m.height)
            .into_par_iter()
            .map(|index| {
                let (x, y) = pixel_centre(index, m.width);
                tally_perturbation(
                    orbit,
                    basis.at(x, y),
                    basis.scale_exponent,
                    m.max_iterations,
                    m.bailout,
                    basis.start.as_ref(),
                )
            })
            .reduce(LoopTally::default, |a, b| a.merge(&b));
        let per = |count: u64| count as f64 / tally.pixels as f64;
        let runs: u64 = tally.runs.iter().sum();
        let covered: u64 = tally.runs.iter().enumerate().map(|(j, &n)| n << j).sum();
        println!(
            "{name}: table {} levels, orbit {}; per pixel: {:.1} iterations, {} of them its head start, {:.1} passes, {:.1} lookups, \
             {:.2} runs covering {:.1} iterations, {:.2} rebases, {:.3} rescaled ({:.3} for d out of range)",
            orbit.bla.levels(),
            orbit.values.len(),
            per(tally.iterations),
            basis.start.map_or(0, |start| start.skip),
            per(tally.passes),
            per(tally.lookups),
            per(runs),
            per(covered),
            per(tally.rebases),
            per(tally.rescaled),
            per(tally.out_of_range),
        );
        let histogram: Vec<String> = tally
            .runs
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(j, &n)| format!("{}:{:.2}", 1u64 << j, per(n)))
            .collect();
        println!("    runs per pixel by length: {}", histogram.join(" "));
    }
}
