use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::Rendering;
use rsfractal_tools::state;
use rsfractal_tools::timing::{median, time};

/// The median CPU Smooth render time of each view
/// on the path it is drawn with, and drawn instead by perturbation around its
/// own centre — the cost side of moving the direct/perturbation threshold,
/// whose accuracy side `accuracy --perturb` measures. 11 renders each,
/// alternating.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

fn main() {
    for state in Args::parse().states {
        let mut direct = state::ready(&state, None);
        direct.rendering = Rendering::Smooth;
        if direct.perturbation_active() {
            println!("{state}: already drawn by perturbation");
            continue;
        }
        let mut perturbed = direct.clone();
        let (reference_ms, ()) = time(|| perturbed.perturb_about_centre());

        let mut pixels = vec![0u8; direct.width * direct.height * 4];
        let (a, b) = (0..11)
            .map(|_| {
                (
                    time(|| direct.render(&mut pixels)).0,
                    time(|| perturbed.render(&mut pixels)).0,
                )
            })
            .unzip();
        let (a, b) = (median(a), median(b));
        println!(
            "{}: direct {a:.1}ms, perturbed {b:.1}ms (x{:.2}), plus {reference_ms:.1}ms for the reference",
            state::name(&state),
            b / a
        );
    }
}
