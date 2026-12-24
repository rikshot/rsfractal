//! Runs the perturbation loop over a frame's pixels.
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PerturbationBasis, pixel_centre};
use rsfractal_mandelbrot::perturbation::{LoopTally, tally_perturbation};

/// The scaled `δc` of each pixel, row-major.
pub fn deltas<'a>(
    m: &Mandelbrot,
    basis: &'a PerturbationBasis,
) -> impl IndexedParallelIterator<Item = [f32; 2]> + use<'a> {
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
    let width = m.width;
    Some((0..width * m.height).into_par_iter().map(move |index| {
        let (x, y) = pixel_centre(index, width);
        let (d, k) = (basis.at(x, y), basis.scale_exponent);
        tally_perturbation(orbit, d, k, m.max_iterations, m.bailout, basis.head(x, y), rows).1
    }))
}
