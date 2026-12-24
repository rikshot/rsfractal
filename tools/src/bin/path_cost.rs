use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::Rendering;
use rsfractal_tools::state::States;
use rsfractal_tools::timing::{alternating_renders, time};

/// Compares the CPU render time of directly drawn views with drawing them by
/// perturbation. `accuracy --perturb` compares their accuracy.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[command(flatten)]
    states: States,
}

fn main() {
    for (name, mut direct) in Args::parse().states.ready() {
        direct.rendering = Rendering::Smooth;
        if direct.perturbation_active() {
            println!("{name}: already drawn by perturbation");
            continue;
        }
        let mut perturbed = direct.clone();
        let (reference_ms, ()) = time(|| perturbed.perturb_about_centre());

        let [a, b] = alternating_renders(11, [&direct, &perturbed]);
        println!(
            "{name}: direct {a:.1}ms, perturbed {b:.1}ms (x{:.2}), plus {reference_ms:.1}ms for the reference",
            b / a
        );
    }
}
