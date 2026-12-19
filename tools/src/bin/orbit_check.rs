//! `orbit_check [extra_bits] <state>...`: how the library's reference
//! orbit compares with dashu's, for the reference each state's search picks.
//!
//! Three orbits of the same centre, stored as the renderers store them (f32
//! mantissa and exponent per part): the library's (`compute_reference_orbit`),
//! dashu's `z = z.sqr() + c` at the centre's own precision — what the library
//! computed before it moved to fixed point — and dashu's at `extra_bits`
//! (default 256) more, as ground truth. Prints, per state, each orbit's length
//! and how many stored values each of the first two gets wrong against the
//! truth.
use dashu::complex::CBig;
use rsfractal_mandelbrot::mandelbrot::with_precision;
use rsfractal_mandelbrot::perturbation::{
    OrbitValue, complex_from_f64, compute_reference_orbit, split_pair, to_f64_parts,
};
use rsfractal_tools::state;

/// `compute_reference_orbit`'s loop as it was, on dashu.
fn dashu_orbit(center: &CBig, max_iterations: usize, bailout: f32) -> Vec<OrbitValue> {
    let mut z = complex_from_f64(0.0, 0.0, center.precision());
    let mut parts = [0.0, 0.0];
    let mut values = Vec::with_capacity(max_iterations);
    for _ in 0..max_iterations {
        values.push(split_pair(parts));
        z = z.sqr() + center;
        parts = to_f64_parts(&z);
        if parts[0] * parts[0] + parts[1] * parts[1] > bailout as f64 {
            values.push(split_pair(parts));
            break;
        }
    }
    values
}

/// Entries of `a` that differ from `truth`, over the length both have.
fn wrong(a: &[OrbitValue], truth: &[OrbitValue]) -> usize {
    a.iter().zip(truth).filter(|(x, y)| x != y).count()
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let extra = match args.first().map(|a| a.parse::<usize>()) {
        Some(Ok(bits)) => {
            args.remove(0);
            bits
        }
        _ => 256,
    };
    for state in args {
        let m = state::ready(&state, None);
        let Some(orbit) = m.active_orbit() else {
            println!("{state}: not a perturbation view");
            continue;
        };
        let center = orbit.center();
        let (max_iterations, bailout) = (m.max_iterations, m.bailout);

        let library = compute_reference_orbit(center, max_iterations, bailout, 1.0);
        let dashu = dashu_orbit(center, max_iterations, bailout);
        let wider = with_precision(center.clone(), center.precision() + extra);
        let truth = dashu_orbit(&wider, max_iterations, bailout);
        println!(
            "{:<24} {} bits, lengths library {} dashu {} truth {}; entries wrong: library {} dashu {}, library vs dashu {}",
            state::name(&state),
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
