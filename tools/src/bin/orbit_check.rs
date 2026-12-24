use clap::Parser;
use dashu::complex::CBig;
use rsfractal_mandelbrot::mandelbrot::with_precision;
use rsfractal_mandelbrot::perturbation::{OrbitValue, compute_reference_orbit, norm_sqr_f64, split_pair};
use rsfractal_tools::state::States;
use rsfractal_tools::truth;

/// Checks the library's reference orbits, and dashu's at the same precision,
/// against dashu's at a higher one. Prints how many stored values are wrong.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Extra bits for the truth.
    #[arg(long, value_name = "N", default_value_t = 256)]
    extra_bits: usize,
    #[command(flatten)]
    states: States,
}

fn dashu_orbit(center: &CBig, max_iterations: usize, bailout: f32) -> Vec<OrbitValue> {
    let mut values = truth::orbit(center, max_iterations, bailout);
    // The library drops the last value of an orbit that never escapes.
    values.pop_if(|last| norm_sqr_f64(*last) <= bailout as f64);
    values.into_iter().map(split_pair).collect()
}

fn wrong(a: &[OrbitValue], truth: &[OrbitValue]) -> usize {
    a.iter().zip(truth).filter(|(x, y)| x != y).count()
}

fn main() {
    let Args { extra_bits, states } = Args::parse();
    for (name, m) in states.ready() {
        let Some(orbit) = m.active_orbit() else {
            println!("{name}: not a perturbation view");
            continue;
        };
        let center = orbit.center();
        let (max_iterations, bailout) = (m.max_iterations, m.bailout);

        let library = compute_reference_orbit(center, max_iterations, bailout, 1.0);
        let dashu = dashu_orbit(center, max_iterations, bailout);
        let wider = with_precision(center.clone(), center.precision() + extra_bits);
        let truth = dashu_orbit(&wider, max_iterations, bailout);
        println!(
            "{name:<24} {} bits, lengths library {} dashu {} truth {}; entries wrong: library {} dashu {}, library vs dashu {}",
            center.precision(),
            library.values.len(),
            dashu.len(),
            truth.len(),
            wrong(&library.values, &truth),
            wrong(&dashu, &truth),
            wrong(&library.values, &dashu),
        );
    }
}
