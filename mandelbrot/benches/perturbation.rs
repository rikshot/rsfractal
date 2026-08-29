use dashu::complex::CBig;
use dashu::float::FBig;
use divan::Bencher;
use rsfractal_mandelbrot::perturbation::{compute_reference_orbit_with_sa, test_orbit_hp};

fn main() {
    divan::main();
}

/// Precisions spanning the range `required_precision_bits` produces, from the
/// f64 handoff (64) to roughly 1e-290 zoom (1024).
const PRECISIONS: [usize; 4] = [64, 128, 256, 1024];

const ITERATIONS: usize = 2000;

/// A Seahorse Valley point that stays bounded, so every run costs the full
/// iteration count instead of bailing out early.
fn center(precision: usize) -> CBig {
    CBig::from_parts(
        FBig::try_from(-0.743_643_887_037_158_7)
            .unwrap()
            .with_precision(precision)
            .value(),
        FBig::try_from(0.131_825_904_205_312)
            .unwrap()
            .with_precision(precision)
            .value(),
    )
}

/// The candidate-search hot spot: one full HP orbit per candidate.
#[divan::bench(args = PRECISIONS)]
fn orbit_test(bencher: Bencher, precision: usize) {
    let c = center(precision);
    bencher.bench_local(|| test_orbit_hp(divan::black_box(&c), ITERATIONS, 4.0));
}

/// The per-frame path: same HP loop plus f64 readback and SA fitting.
#[divan::bench(args = PRECISIONS)]
fn reference_orbit(bencher: Bencher, precision: usize) {
    let c = center(precision);
    bencher.bench_local(|| compute_reference_orbit_with_sa(divan::black_box(&c), ITERATIONS, 4.0, 1e-9, 6));
}
