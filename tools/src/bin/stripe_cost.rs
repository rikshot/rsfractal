use std::sync::Arc;

use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::Rendering;
use rsfractal_tools::state::States;
use rsfractal_tools::timing::alternating_renders;

/// Compares CPU render times without stripes, with them, and with them but no BLA
/// table, so that every iteration is stepped.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[command(flatten)]
    states: States,
}

fn main() {
    for (name, mut striped) in Args::parse().states.load() {
        striped.rendering = Rendering::Smooth;
        striped.stripes.enabled = true;
        striped.update_perturbation_state();
        let mut plain = striped.clone();
        plain.stripes.enabled = false;
        // The update keeps this reference, because it still serves the view.
        let mut stepped = striped.clone();
        if let Some(orbit) = striped.active_orbit() {
            stepped.offer_reference(&Arc::new(orbit.without_bla()));
            stepped.update_perturbation_state();
            assert_eq!(stepped.active_orbit().map(|o| o.bla.levels()), Some(0));
        }
        let [off, table, steps] = alternating_renders(11, [&plain, &striped, &stepped]);
        println!(
            "{name}: off {off:.1} ms, stripes through runs {table:.1} ms ({:.2}x), stepped {steps:.1} ms ({:.2}x)",
            table / off,
            steps / off,
        );
    }
}
