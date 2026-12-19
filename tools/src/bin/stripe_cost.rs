//! `stripe_cost <state>...`: what the stripe colouring costs on the CPU,
//! and what carrying its sum through the BLA table saves.
//!
//! Per state, the median Smooth render time over 11 renders each, alternating:
//! without stripes; with the state's stripes (the defaults, if it has none),
//! carried through the table's runs; and with the same stripes and the table
//! taken away, every iteration stepped — the simplest exact way to stripe a
//! deep view, and what the table is measured against.
use std::sync::Arc;

use rsfractal_mandelbrot::mandelbrot::Rendering;
use rsfractal_tools::state;
use rsfractal_tools::timing::{median, time};

fn main() {
    for state in std::env::args().skip(1) {
        let mut striped = state::load(&state, None);
        striped.rendering = Rendering::Smooth;
        striped.stripes.enabled = true;
        striped.update_perturbation_state();
        let mut plain = striped.clone();
        plain.stripes.enabled = false;
        // The same reference with an empty table, which a view it already
        // serves keeps.
        let mut stepped = striped.clone();
        if let Some(orbit) = striped.active_orbit() {
            stepped.offer_reference(&Arc::new(orbit.without_bla()));
            stepped.update_perturbation_state();
            assert_eq!(stepped.active_orbit().map(|o| o.bla.levels()), Some(0));
        }
        let views = [&plain, &striped, &stepped];
        let mut pixels = vec![0u8; striped.width * striped.height * 4];
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..11 {
            for (view, times) in views.iter().zip(&mut times) {
                times.push(time(|| view.render(&mut pixels)).0);
            }
        }
        let [off, table, steps] = times.map(median);
        println!(
            "{}: off {off:.1} ms, stripes through runs {table:.1} ms ({:.2}x), stepped {steps:.1} ms ({:.2}x)",
            state::name(&state),
            table / off,
            steps / off,
        );
    }
}
