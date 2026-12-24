//! Runs the perturbation loop over a frame's pixels.
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PerturbationBasis, pixel_centre};
use rsfractal_mandelbrot::perturbation::{LoopTally, tally_perturbation};

/// The scaled `δc` of each pixel, row-major.
pub fn deltas(m: &Mandelbrot, basis: PerturbationBasis) -> impl IndexedParallelIterator<Item = [f32; 2]> {
    let width = m.width;
    (0..width * m.height).into_par_iter().map(move |index| {
        let (x, y) = pixel_centre(index, width);
        basis.at(x, y)
    })
}

/// Loop counts per pixel, row-major, as the renderers run it. `None` for a view drawn directly.
pub fn tallies(m: &Mandelbrot) -> Option<impl IndexedParallelIterator<Item = LoopTally>> {
    let orbit = m.active_orbit()?;
    let basis = m.perturbation_basis();
    let rows = m.linear_table().is_some();
    let (k, start) = (basis.scale_exponent, basis.start);
    Some(
        deltas(m, basis)
            .map(move |d| tally_perturbation(orbit, d, k, m.max_iterations, m.bailout, start.as_ref(), rows).1),
    )
}
