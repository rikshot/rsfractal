use dashu::complex::CBig;
use divan::Bencher;
use rsfractal_mandelbrot::perturbation::{complex_from_f64, compute_reference_orbit};

fn main() {
    divan::main();
}

/// Bits, from the f64 handoff to a zoom of about 1e-290.
const PRECISIONS: [usize; 4] = [64, 128, 256, 1024];

const ITERATIONS: usize = 2000;

/// In Seahorse Valley. Never escapes, so every run takes all the iterations.
fn center(precision: usize) -> CBig {
    complex_from_f64(-0.743_643_887_037_158_7, 0.131_825_904_205_312, precision)
}

#[divan::bench(args = PRECISIONS)]
fn reference_orbit(bencher: Bencher, precision: usize) {
    let c = center(precision);
    bencher.bench_local(|| compute_reference_orbit(divan::black_box(&c), ITERATIONS, 4.0, 1e-9));
}
