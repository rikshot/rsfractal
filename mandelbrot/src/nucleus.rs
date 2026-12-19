//! Minibrot nuclei: finding the period of the lowest-period minibrot near a
//! point, and that minibrot's nucleus by Newton's method, at any depth.
//!
//! A nucleus `c` of period `p` is a root of `z_p(c) = 0`: its orbit returns
//! to zero exactly, once a period, and never escapes. It is what the deep-zoom
//! renderers that place their reference (Fraktaler 3, FractalShark, Imagina,
//! KF's Newton zoom) place it at, and what `deep_location` builds its test
//! views around.
//!
//! The orbit itself is carried in [`HpComplex`], at the precision of the point
//! it starts from; its derivative `dz/dc` only steers, so it is carried in f64
//! with an exponent of its own ([`Cx`]), which is all the range a derivative
//! of order 1e300 needs. Newton's method with an f64 derivative converges
//! linearly, by about 45 bits a step once it is close, rather than doubling its
//! bits: a few more steps, each far cheaper than one carrying the derivative in
//! high precision.

use dashu::complex::CBig;

use crate::fixed::HpComplex;
use crate::perturbation::Recurrence;
use crate::wide::Cx;

/// `|z|` past which an orbit has escaped: well past 2, where the escape is
/// certain, and well inside what [`HpComplex`]'s fixed point holds.
const ESCAPE_LOG2: f64 = 8.0;

/// The bailout [`HpComplex`] is chosen for: `|z|²` at [`ESCAPE_LOG2`].
const ESCAPE_NORM_SQ: f32 = 65536.0;

/// Newton steps before giving up on a guess. An f64 derivative gains about 45
/// bits a step once the step is in the root's basin, and the deepest view's
/// reference has 1061 bits.
const NEWTON_STEPS: usize = 64;

/// Halvings of a Newton step that overshoots before giving up on it.
const BACKTRACKS: usize = 8;

/// Bits of a converged Newton step above the precision's last place: the
/// rounding the orbit itself accumulates over a period, as `z_p` carries it
/// into the step.
const NEWTON_SLACK: f64 = 16.0;

/// `c` in f64's precision, at any exponent.
fn narrowed(c: &CBig) -> Cx {
    Cx::from_scaled(HpComplex::new(c, ESCAPE_NORM_SQ).to_scaled())
}

/// The orbit of `c` from zero, and its derivative `dz/dc` beside it.
struct DerivativeOrbit {
    c: HpComplex,
    z: HpComplex,
    /// `z` as the derivative's step reads it.
    zw: Cx,
    dz: Cx,
}

impl DerivativeOrbit {
    fn new(c: &HpComplex) -> Self {
        Self {
            c: c.clone(),
            z: c.zero(),
            zw: Cx::ZERO,
            dz: Cx::ZERO,
        }
    }

    fn step(&mut self) {
        // dz <- 2·z·dz + 1, from the z before the step.
        self.dz = (self.zw * self.dz).scale(1) + Cx::ONE;
        self.z.square_add(&self.c);
        self.zw = Cx::from_scaled(self.z.to_scaled());
    }

    fn escaped(&self) -> bool {
        self.zw.log2_abs() > ESCAPE_LOG2
    }
}

/// `z_n` and `dz_n/dc` of `c`'s orbit, `n` steps from zero; `None` if it
/// escapes before the last of them. The last may be past the escape radius:
/// one step from inside it stays well inside what [`HpComplex`] holds.
fn orbit_with_derivative(c: &HpComplex, n: usize) -> Option<(Cx, Cx)> {
    let mut orbit = DerivativeOrbit::new(c);
    for _ in 0..n {
        if orbit.escaped() {
            return None;
        }
        orbit.step();
    }
    Some((orbit.zw, orbit.dz))
}

/// The period of the lowest-period nucleus within about `radius` of `c`: the
/// first `n` at which the disc of that radius about `c`, carried through `z_n`
/// to first order, covers zero — `|z_n| < radius·|dz_n/dc|`, the test
/// Fraktaler 3 and FractalShark end their references at.
///
/// `None` if no such `n` comes within `limit`, or the orbit of `c` escapes or
/// settles onto a cycle before one does: `c` is then deep in the exterior, or
/// in the interior, of everything near it.
///
/// First order is the catch: a disc large against the minibrot the test finds
/// is carried through `z_n` far from linearly, so the period it gives can be
/// of a minibrot well outside it. [`nucleus`] finds where that minibrot is.
pub fn ball_period(c: &CBig, radius: f64, limit: usize) -> Option<usize> {
    let mut orbit = DerivativeOrbit::new(&HpComplex::new(c, ESCAPE_NORM_SQ));
    let log_radius = radius.log2();
    let mut recurrence = Recurrence::new(&orbit.z);
    for n in 1..=limit {
        orbit.step();
        // Tested before the escape: the step the orbit leaves on can be the
        // one at which the disc's image, grown as fast, first covers zero.
        if orbit.zw.log2_abs() < log_radius + orbit.dz.log2_abs() {
            return Some(n);
        }
        if orbit.escaped() || recurrence.period(n, &orbit.z).is_some() {
            return None;
        }
    }
    None
}

/// A minibrot's nucleus and its period.
#[derive(Clone, Debug)]
pub struct Nucleus {
    pub c: CBig,
    pub period: usize,
}

/// The nucleus that Newton's method on `z_period(c) = 0` reaches from `guess`,
/// at `guess`'s precision; `None` if it does not converge, wanders where the
/// orbit escapes within the period, or strays further than `reach` from
/// `guess` — which a caller that only wants a nucleus nearby can say, and
/// stop paying for one it would turn down.
///
/// Every root of `z_period` is a nucleus whose period divides `period`, so the
/// one reached can be of a lower period than asked: the period returned is
/// its own, the smallest divisor at which its orbit returns to zero.
pub fn nucleus(guess: &CBig, period: usize, reach: f64) -> Option<Nucleus> {
    if period == 0 {
        return None;
    }
    let precision = guess.precision();
    let at = |c: &CBig| orbit_with_derivative(&HpComplex::new(c, ESCAPE_NORM_SQ), period);
    let log_reach = reach.log2();
    let mut c = guess.clone();
    let (mut z, mut dz) = at(&c)?;
    for _ in 0..NEWTON_STEPS {
        if dz.is_zero() {
            return None;
        }
        let mut step = z * dz.inv();
        // Far from the root a whole step can overshoot to where the orbit
        // escapes within the period, and z_p says nothing there: back off
        // until it lands where the orbit stays.
        let mut landed = None;
        for _ in 0..BACKTRACKS {
            let next = &c - step.to_big(precision);
            if let Some(values) = at(&next) {
                landed = Some((next, values));
                break;
            }
            step = step.scale(-1);
        }
        let next;
        (next, (z, dz)) = landed?;
        c = next;
        if narrowed(&(&c - guess)).log2_abs() > log_reach {
            return None;
        }
        // A step below the precision's last place, give or take the orbit's
        // own rounding, moves nothing that matters.
        let scale = narrowed(&c).log2_abs().max(0.0);
        if step.log2_abs() < scale - precision as f64 + NEWTON_SLACK {
            let period = own_period(&c, period)?;
            return Some(Nucleus { c, period });
        }
    }
    None
}

/// The smallest divisor `d` of `period` at which the orbit of the nucleus `c`
/// is back at zero, to `c`'s precision: where a Newton step on `z_d` would not
/// move it.
fn own_period(c: &CBig, period: usize) -> Option<usize> {
    let precision = c.precision() as f64;
    let scale = narrowed(c).log2_abs().max(0.0);
    let mut orbit = DerivativeOrbit::new(&HpComplex::new(c, ESCAPE_NORM_SQ));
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

/// The minibrot at the nucleus `c` of period `p` sits about at `c + size·M`,
/// `M` the whole set: its scale and orientation, by the renormalisation
/// estimate (Heiland-Allen, "Deriving the size estimate", 2016).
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

    /// Period 1 at 0, 2 at -1, 3 at the airship's -1.7549 and the rabbit's
    /// -0.1226+0.7449i, from a guess a little off each.
    #[test]
    fn newton_finds_the_low_period_nuclei() {
        for ((re, im), p, guess) in [
            ((0.0, 0.0), 1, (0.05, -0.03)),
            ((-1.0, 0.0), 2, (-1.04, 0.02)),
            ((-1.754_877_666_246_693, 0.0), 3, (-1.75, 0.001)),
            ((-0.122_561_166_876_653_6, 0.744_861_766_619_744_2), 3, (-0.12, 0.74)),
        ] {
            let guess = complex_from_f64(guess.0, guess.1, 128);
            let found = nucleus(&guess, p, 1.0).unwrap();
            assert_eq!(found.period, p);
            let [fr, fi] = to_f64_parts(&found.c);
            assert!((fr - re).abs() < 1e-15 && (fi - im).abs() < 1e-15, "{p}: {fr} {fi}");
        }
    }

    #[test]
    fn a_multiple_of_the_period_finds_the_nucleus_s_own() {
        // z_6 vanishes at the period-3 airship as well as at its period-6
        // neighbours, so from beside the airship Newton finds it.
        let guess = complex_from_f64(-1.754, 0.0, 128);
        assert_eq!(nucleus(&guess, 6, 1.0).unwrap().period, 3);
        assert!(nucleus(&guess, 0, 1.0).is_none());
        // The airship's nucleus is 8e-4 away: out of a reach of 1e-4.
        assert!(nucleus(&guess, 3, 1e-4).is_none());
    }

    #[test]
    fn the_ball_finds_the_period_of_the_minibrot_it_covers() {
        // The airship from beside it, and the period-2 bulb's nucleus from
        // inside its disc.
        assert_eq!(ball_period(&complex_from_f64(-1.76, 0.0, 128), 0.02, 100), Some(3));
        assert_eq!(ball_period(&complex_from_f64(-1.01, 0.0, 128), 0.05, 100), Some(2));
        // Far outside, the orbit escapes before anything is found.
        assert_eq!(ball_period(&complex_from_f64(1.0, 1.0, 128), 1e-6, 100), None);
        // Inside the cardioid, away from its nucleus, it settles instead.
        assert_eq!(ball_period(&complex_from_f64(0.1, 0.1, 128), 1e-6, 10_000), None);
        // Or the budget runs out.
        assert_eq!(ball_period(&complex_from_f64(-0.75, 0.01, 128), 1e-9, 10), None);
    }

    /// Minibrots found at depth, the way `deep_location` places its views:
    /// along a line into the Misiurewicz point `i`, where they sit at every
    /// scale. Each nucleus returns to zero at its period to the precision it
    /// was found at, and its size estimate is far below its distance from `i`.
    #[test]
    fn newton_finds_deep_minibrots() {
        for (depth, bits) in [(20.0f64, 200), (60.0, 360), (150.0, 700), (290.0, 1100)] {
            // Not every distance along the line has a minibrot within reach
            // before its orbit escapes: step along until one does.
            let (c, d, p) = (0..16)
                .find_map(|step| {
                    let d = 10f64.powf(-depth) * (1.0 + step as f64 / 8.0);
                    let c = complex_from_f64(0.0, 1.0, bits) + complex_from_f64(0.6 * d, 0.8 * d, bits);
                    ball_period(&c, 0.25 * d, 1_000_000).map(|p| (c, d, p))
                })
                .unwrap();
            let found = nucleus(&c, p, f64::INFINITY).unwrap();
            // A period grows with the depth, about linearly.
            assert!(found.period > depth as usize / 2, "{depth}: {}", found.period);
            let offset = narrowed(&(&found.c - &c));
            assert!(offset.log2_abs() < d.log2() + 1.0, "{depth}: {}", offset.log2_abs());
            let size = minibrot_size(&found.c, found.period);
            assert!(size.log2_abs() < d.log2() - 4.0, "{depth}: {}", size.log2_abs());
            let (z, dz) = orbit_with_derivative(&HpComplex::new(&found.c, ESCAPE_NORM_SQ), found.period).unwrap();
            assert!(
                z.log2_abs() - dz.log2_abs() < -(bits as f64) + 2.0 * NEWTON_SLACK,
                "{depth}"
            );
        }
    }

    /// `deep_location`'s first guess for a view at 1e-60: the disc is a
    /// quarter of the distance to `i` across, far larger than the minibrot
    /// it finds, so Newton starts a long way out.
    #[test]
    fn newton_reaches_a_minibrot_from_far_outside_it() {
        let d = 10f64.powf(-30.5);
        let c = complex_from_f64(0.0, 1.0, 359) + complex_from_f64(0.6 * d, 0.8 * d, 359);
        let p = ball_period(&c, 0.25 * d, 1_000_000).unwrap();
        assert_eq!(p, 86);
        let found = nucleus(&c, p, f64::INFINITY).unwrap();
        assert_eq!(found.period, 86);
        assert!((minibrot_size(&found.c, found.period).log2_abs() / std::f64::consts::LOG2_10 + 62.53).abs() < 0.01);
    }

    #[test]
    fn newton_gives_up_where_the_orbit_escapes() {
        // Far out, z_p is dominated by escape, not by any nucleus.
        assert!(nucleus(&complex_from_f64(2.0, 2.0, 128), 5, f64::INFINITY).is_none());
    }
}
