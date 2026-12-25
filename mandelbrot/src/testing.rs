//! Test helpers, shared with the other crates through the `testing` feature.

use crate::mandelbrot::{Mandelbrot, pixel_centre, with_precision};
use crate::nucleus::{ball_period, nucleus};
use crate::perturbation::{
    BlaTable, LoopTally, OrbitValue, ReferenceOrbit, cmul, complex_from_f64, iterate_carrying, norm_sqr_f64, orbit_f64,
    required_precision_bits, split_pair, to_f64_parts,
};
use crate::shading::Dzdc;
use crate::wide::{self, Cx};

/// In Seahorse Valley. Escapes at iteration 3088.
pub const SEAHORSE: (f64, f64) = (-0.743643887037151, 0.131825904205330);

/// The nucleus of the period-3 bulb.
pub const RABBIT: (f64, f64) = (-0.122_561_166_876_653_6, 0.744_861_766_619_744_2);

/// Xorshift64 with a fixed seed.
pub struct Random(u64);

impl Default for Random {
    fn default() -> Self {
        Self::new()
    }
}

impl Random {
    pub fn new() -> Self {
        Self(0x2545_F491_4F6C_DD1D)
    }

    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// In `0..n`.
    pub fn below(&mut self, n: u64) -> i32 {
        (self.next() % n) as i32
    }

    /// In `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Non-negative, but may be subnormal, infinite or NaN.
    pub fn any_f32(&mut self) -> f32 {
        f32::from_bits(self.next() as u32 & 0x7FFF_FFFF)
    }
}

/// As bits, so that comparisons tell zeros and NaNs apart.
pub fn bits(values: &[[f32; 4]]) -> Vec<u32> {
    values.iter().flatten().map(|v| v.to_bits()).collect()
}

/// `tolerance` is relative to the larger part of `b`.
pub fn close(a: Cx, b: [f64; 2], tolerance: f64) -> bool {
    let a = a.to_f64();
    let scale = b[0].abs().max(b[1].abs()).max(1e-300);
    (a[0] - b[0]).abs() <= tolerance * scale && (a[1] - b[1]).abs() <= tolerance * scale
}

/// `Z_0` to `Z_n`.
pub fn orbit_of(c: [f64; 2], n: usize) -> Vec<OrbitValue> {
    orbit_f64(c[0], c[1]).take(n + 1).map(split_pair).collect()
}

/// Coefficients, radii, `level0`, `levels` and `scaled`.
pub type TableBits = (Vec<u32>, Vec<u32>, usize, usize, bool);

pub fn table_bits(table: &BlaTable) -> TableBits {
    let (coefficients, radii) = (bits(table.coefficients()), table.radii().to_vec());
    (coefficients, radii, table.level0(), table.levels(), table.scaled())
}

pub fn same_orbit(a: &ReferenceOrbit, b: &ReferenceOrbit) -> bool {
    bits(&a.values) == bits(&b.values)
        && (a.escape_iteration(), a.computed_max_iterations) == (b.escape_iteration(), b.computed_max_iterations)
        && a.settling == b.settling
        && a.center == b.center
        && a.center.precision() == b.center.precision()
        && table_bits(&a.bla) == table_bits(&b.bla)
        && a.bla.max_delta == b.bla.max_delta
}

/// Errors, in log2 and sorted, of the view's distance estimates against those
/// without a BLA table, at every `step`-th pixel. `rows` uses the LA table too.
///
/// Skips chaotic pixels, where `|z|²` at the escape differs by 5% or more.
pub fn distance_errors(m: &Mandelbrot, rows: bool, step: usize) -> (Vec<f32>, LoopTally) {
    let orbit = m.active_orbit().expect("a view drawn by perturbation");
    let exact = orbit.without_bla();
    assert!(orbit.bla.levels() > 0 && exact.bla.levels() == 0);
    let (basis, params) = (m.perturbation_basis(), m.shading_params());
    let (k, budget, bailout) = (basis.scale_exponent, m.max_iterations, m.bailout);
    let mut tally = LoopTally::default();
    let mut errors = Vec::new();
    for index in (0..m.width * m.height).step_by(step) {
        let (x, y) = pixel_centre(index, m.width);
        let d = basis.at(x, y);
        let (mut u, mut v) = (Dzdc::default(), Dzdc::default());
        let carried = (&mut u, &mut ());
        let (a, n) = if rows {
            let table = orbit.la_table();
            iterate_carrying(orbit, d, k, budget, bailout, &mut tally, carried, table, None)
        } else {
            iterate_carrying(orbit, d, k, budget, bailout, &mut tally, carried, (), None)
        };
        let carried = (&mut v, &mut ());
        let (b, p) = iterate_carrying(&exact, d, k, budget, bailout, &mut (), carried, (), None);
        if n == p && n < budget && (a / b - 1.0).abs() < 0.05 {
            errors.push((u.log2_distance(a, &params) - v.log2_distance(b, &params)).abs());
        }
    }
    errors.sort_by(f32::total_cmp);
    (errors, tally)
}

pub fn state(name: &str) -> Mandelbrot {
    let path = format!("{}/../tools/states/{name}/state.json", env!("CARGO_MANIFEST_DIR"));
    Mandelbrot::load_state(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// [`state`] at this size, with its reference computed.
pub fn ready(name: &str, width: usize, height: usize) -> Mandelbrot {
    let mut m = state(name);
    m.set_resolution(width, height);
    m.update_perturbation_state();
    m
}

/// [`ready`], but drawn with its table even if jumping is faster.
pub fn tabled(name: &str, width: usize, height: usize) -> Mandelbrot {
    let mut m = ready(name, width, height);
    m.keep_table();
    m
}

/// The view of `width` around `centre`, but inside the minibrot of the state `name`.
pub fn inside(name: &str, centre: [f64; 2], width: f64, max_iterations: usize, size: (usize, usize)) -> Mandelbrot {
    let mut m = ready(name, size.0, size.1);
    let ladder = m.inner().expect("beside a minibrot").ladder.clone();
    let (by_c, exponent) = ladder.by_c;
    let norm = norm_sqr_f64(by_c);
    let back = |v: [f64; 2]| cmul(v, [by_c[0] / norm, -by_c[1] / norm]).map(|part| wide::ldexp(part, -exponent));
    let zoom = back([width, 0.0]);
    let zoom = zoom[0].hypot(zoom[1]);
    let bits = required_precision_bits(zoom) + 64;
    let wanted = complex_from_f64(centre[0], centre[1], bits);
    let mut c = with_precision(m.active_orbit().unwrap().center().clone(), bits);
    for _ in 0..8 {
        let step = back(to_f64_parts(&(&wanted - ladder.origin(&c, bits))));
        c += complex_from_f64(step[0], step[1], bits);
    }
    m.set_centre(c);
    m.set_zoom(zoom);
    m.max_iterations = max_iterations * ladder.period as usize;
    m.update_perturbation_state();
    m
}

/// The view of `width` around the lowest-period minibrot within `radius` of `near`, with a budget of so many periods.
pub fn minibrot(near: [f64; 2], radius: f64, width: f64, periods: usize, size: (usize, usize)) -> Mandelbrot {
    let near = complex_from_f64(near[0], near[1], required_precision_bits(width) + 64);
    let period = ball_period(&near, radius, 100_000).expect("a minibrot");
    let nucleus = nucleus(&near, period).expect("its nucleus");
    let mut m = Mandelbrot::default();
    m.set_resolution(size.0, size.1);
    m.set_centre(nucleus.c);
    m.set_zoom(width);
    m.max_iterations = periods * nucleus.period;
    m.update_perturbation_state();
    m
}
