//! Finds the period of a minibrot near a point, and its nucleus by Newton's method, at any depth.
//!
//! A nucleus of period `p` is a root of `z_p(c) = 0`. The orbit is high-precision but its derivative only f64, so
//! Newton's method converges linearly, by about 45 bits a step.

use dashu::complex::CBig;

use crate::fixed::HpComplex;
use crate::perturbation::Recurrence;
use crate::wide::Cx;

/// Well inside what [`HpComplex`] holds.
const ESCAPE_LOG2: f64 = 8.0;

/// `|z|²` at [`ESCAPE_LOG2`].
const ESCAPE_NORM_SQ: f32 = 65536.0;

const NEWTON_STEPS: usize = 64;

/// Times to halve a Newton step that overshoots.
const BACKTRACKS: usize = 8;

/// Bits of the orbit's rounding error to allow for when testing for convergence.
const NEWTON_SLACK: f64 = 16.0;

fn narrowed(c: &CBig) -> Cx {
    Cx::from_scaled(HpComplex::new(c, ESCAPE_NORM_SQ).to_scaled())
}

struct DerivativeOrbit {
    c: HpComplex,
    z: HpComplex,
    zw: Cx,
    dz: Cx,
}

impl DerivativeOrbit {
    fn new(c: &CBig) -> Self {
        let c = HpComplex::new(c, ESCAPE_NORM_SQ);
        Self {
            z: c.zero(),
            c,
            zw: Cx::ZERO,
            dz: Cx::ZERO,
        }
    }

    fn step(&mut self) {
        // `dz ← 2·z·dz + 1`, with the `z` before the step.
        self.dz = (self.zw * self.dz).scale(1) + Cx::ONE;
        self.z.square_add(&self.c);
        self.zw = Cx::from_scaled(self.z.to_scaled());
    }

    fn escaped(&self) -> bool {
        self.zw.log2_abs() > ESCAPE_LOG2
    }
}

/// `z_n` and `dz_n/dc`, or `None` if the orbit escapes before the last step.
fn orbit_with_derivative(c: &CBig, n: usize) -> Option<(Cx, Cx)> {
    let mut orbit = DerivativeOrbit::new(c);
    for _ in 0..n {
        if orbit.escaped() {
            return None;
        }
        orbit.step();
    }
    Some((orbit.zw, orbit.dz))
}

/// The period of the lowest-period nucleus within about `radius` of `c`: the first `n` with
/// `|z_n| < radius·|dz_n/dc|`. `None` if the orbit escapes or settles on a cycle first.
///
/// The test is first-order, so with a large `radius` the minibrot can be well outside it.
pub fn ball_period(c: &CBig, radius: f64, limit: usize) -> Option<usize> {
    let mut orbit = DerivativeOrbit::new(c);
    let log_radius = radius.log2();
    let mut recurrence = Recurrence::new(&orbit.z);
    for n in 1..=limit {
        orbit.step();
        // Before the escape test, because the step that escapes can be the first to cover zero.
        if orbit.zw.log2_abs() < log_radius + orbit.dz.log2_abs() {
            return Some(n);
        }
        if orbit.escaped() || recurrence.period(n, &orbit.z).is_some() {
            return None;
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct Nucleus {
    pub c: CBig,
    pub period: usize,
}

/// Newton's method on `z_period(c) = 0` from `guess`, at its precision. The root found can have a lower period that
/// divides `period`; [`Nucleus::period`] is the true one.
pub fn nucleus(guess: &CBig, period: usize) -> Option<Nucleus> {
    if period == 0 {
        return None;
    }
    let precision = guess.precision();
    let mut c = guess.clone();
    let (mut z, mut dz) = orbit_with_derivative(&c, period)?;
    for _ in 0..NEWTON_STEPS {
        if dz.is_zero() {
            return None;
        }
        let mut step = z * dz.inv();
        // Far from the root a step can overshoot to where the orbit escapes, so halve it until it doesn't.
        let mut landed = None;
        for _ in 0..BACKTRACKS {
            let next = &c - step.to_big(precision);
            if let Some(values) = orbit_with_derivative(&next, period) {
                landed = Some((next, values));
                break;
            }
            step = step.scale(-1);
        }
        (c, (z, dz)) = landed?;
        let scale = narrowed(&c).log2_abs().max(0.0);
        if step.log2_abs() < scale - precision as f64 + NEWTON_SLACK {
            let period = own_period(&c, period)?;
            return Some(Nucleus { c, period });
        }
    }
    None
}

/// The smallest divisor of `period` at which the orbit returns to zero.
fn own_period(c: &CBig, period: usize) -> Option<usize> {
    let precision = c.precision() as f64;
    let scale = narrowed(c).log2_abs().max(0.0);
    let mut orbit = DerivativeOrbit::new(c);
    for n in 1..=period {
        orbit.step();
        if orbit.escaped() {
            return None;
        }
        if period.is_multiple_of(n)
            && orbit.zw.log2_abs() - orbit.dz.log2_abs() < scale - precision + 2.0 * NEWTON_SLACK
        {
            return Some(n);
        }
    }
    None
}

/// Scale and orientation of the minibrot at `c` relative to the whole set (Heiland-Allen, "Deriving the size
/// estimate", 2016).
pub fn minibrot_size(c: &CBig, period: usize) -> Cx {
    let hc = HpComplex::new(c, ESCAPE_NORM_SQ);
    let mut z = hc.zero();
    let (mut l, mut b) = (Cx::ONE, Cx::ONE);
    for _ in 1..period {
        z.square_add(&hc);
        l = Cx::from_scaled(z.to_scaled()).scale(1) * l;
        b = b + l.inv();
    }
    (b * l * l).inv()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perturbation::{complex_from_f64, to_f64_parts};

    #[test]
    fn newton_finds_the_low_period_nuclei() {
        for ((re, im), p, guess) in [
            ((0.0, 0.0), 1, (0.05, -0.03)),
            ((-1.0, 0.0), 2, (-1.04, 0.02)),
            ((-1.754_877_666_246_693, 0.0), 3, (-1.75, 0.001)),
            ((-0.122_561_166_876_653_6, 0.744_861_766_619_744_2), 3, (-0.12, 0.74)),
        ] {
            let guess = complex_from_f64(guess.0, guess.1, 128);
            let found = nucleus(&guess, p).unwrap();
            assert_eq!(found.period, p);
            let [fr, fi] = to_f64_parts(&found.c);
            assert!((fr - re).abs() < 1e-15 && (fi - im).abs() < 1e-15, "{p}: {fr} {fi}");
        }
    }

    #[test]
    fn a_multiple_of_the_period_finds_the_nucleus_s_own() {
        // `z_6` also vanishes at the period-3 nucleus.
        let guess = complex_from_f64(-1.754, 0.0, 128);
        assert_eq!(nucleus(&guess, 6).unwrap().period, 3);
        assert!(nucleus(&guess, 0).is_none());
    }

    #[test]
    fn the_ball_finds_the_period_of_the_minibrot_it_covers() {
        assert_eq!(ball_period(&complex_from_f64(-1.76, 0.0, 128), 0.02, 100), Some(3));
        assert_eq!(ball_period(&complex_from_f64(-1.01, 0.0, 128), 0.05, 100), Some(2));
        assert_eq!(ball_period(&complex_from_f64(1.0, 1.0, 128), 1e-6, 100), None);
        assert_eq!(ball_period(&complex_from_f64(0.1, 0.1, 128), 1e-6, 10_000), None);
        assert_eq!(ball_period(&complex_from_f64(-0.75, 0.01, 128), 1e-9, 10), None);
    }

    /// Along a line into the Misiurewicz point `i`, which has minibrots at every scale.
    #[test]
    fn newton_finds_deep_minibrots() {
        for (depth, bits) in [(20.0f64, 200), (60.0, 360), (150.0, 700), (290.0, 1100)] {
            let (c, d, p) = (0..16)
                .find_map(|step| {
                    let d = 10f64.powf(-depth) * (1.0 + step as f64 / 8.0);
                    let c = complex_from_f64(0.0, 1.0, bits) + complex_from_f64(0.6 * d, 0.8 * d, bits);
                    ball_period(&c, 0.25 * d, 1_000_000).map(|p| (c, d, p))
                })
                .unwrap();
            let found = nucleus(&c, p).unwrap();
            assert!(found.period > depth as usize / 2, "{depth}: {}", found.period);
            let offset = narrowed(&(&found.c - &c));
            assert!(offset.log2_abs() < d.log2() + 1.0, "{depth}: {}", offset.log2_abs());
            let size = minibrot_size(&found.c, found.period);
            assert!(size.log2_abs() < d.log2() - 4.0, "{depth}: {}", size.log2_abs());
            let (z, dz) = orbit_with_derivative(&found.c, found.period).unwrap();
            assert!(
                z.log2_abs() - dz.log2_abs() < -(bits as f64) + 2.0 * NEWTON_SLACK,
                "{depth}"
            );
        }
    }

    #[test]
    fn newton_reaches_a_minibrot_from_far_outside_it() {
        let d = 10f64.powf(-30.5);
        let c = complex_from_f64(0.0, 1.0, 359) + complex_from_f64(0.6 * d, 0.8 * d, 359);
        let p = ball_period(&c, 0.25 * d, 1_000_000).unwrap();
        assert_eq!(p, 86);
        let found = nucleus(&c, p).unwrap();
        assert_eq!(found.period, 86);
        assert!((minibrot_size(&found.c, found.period).log2_abs() / std::f64::consts::LOG2_10 + 62.53).abs() < 0.01);
    }

    #[test]
    fn newton_gives_up_where_the_orbit_escapes() {
        assert!(nucleus(&complex_from_f64(2.0, 2.0, 128), 5).is_none());
    }
}
