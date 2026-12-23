//! A frame's head start: the iterations every pixel of a deep view makes
//! alike, made once for all of them.
//!
//! Until its correction `δ` has grown to some size beside the reference, a
//! pixel follows it, and `δ_n` is a smooth function of the pixel's `δc`: a
//! power series whose coefficients the reference alone decides, by
//! `δ' = 2·Z·δ + δ² + δc` taken term by term. So the coefficients are carried
//! along the orbit once, in f64, as far as [`TERMS`] of them stand for `δ` to
//! f32's rounding over the whole view, and each pixel starts there, from one
//! polynomial in its `δc`. The deeper the view the longer that is: on the
//! benchmark flight it is a sixth of a pixel's iterations at 1e-7 and over two
//! thirds from 1e-20 on, which without it had each frame cost more than the
//! last.
//!
//! The BLA table's runs cover much of the same stretch, but to first order, so
//! not nearly as far, and each pixel has to look its own up.
//!
//! Both renderers start from the one [`Series`], and evaluate it operation for
//! operation alike: [`Series::correction`] and [`Series::slope`] here,
//! `series` in `perturbation.wgsl`. See the rules in [`crate::float`].

use crate::float::{cmul_flushed, flush, fma, pow2};
use crate::perturbation::{OrbitValue, cmul, exponent_f64, unsplit};

/// Terms of the series a pixel evaluates.
pub const TERMS: usize = 8;

/// Terms carried past those, to tell how much is dropped with them.
const DROPPED: usize = 2;

/// How large the terms dropped may be beside the first: an eighth of f32's unit
/// roundoff. They grow by a power of two or more for every quarter of one the
/// first does, so a tighter bound costs few iterations.
const LEAST: f64 = 1.0 / (1u64 << 27) as f64;

/// The fewest worth skipping.
const SHORTEST: usize = 8;

/// `δ` after `skip` iterations, for a view of the scale `2^k0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Series {
    /// The iterations skipped, and so the reference index landed on.
    pub skip: usize,
    /// `δ = 2^exponent · Σ bⱼ·d^j` for a pixel's `d = δc/2^k0`.
    pub exponent: i32,
    /// `bⱼ` from the first on, and beside each `j·bⱼ`, the derivative's.
    pub terms: [[f32; 4]; TERMS],
}

/// Where a head start lands for pixels of `|δc|` up to `2^reach`, whatever the
/// view's scale: after `n` iterations, with each coefficient times the reach to
/// its power.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Landing {
    reach: i32,
    n: usize,
    e: [[f64; 2]; TERMS + DROPPED],
}

/// The landings an orbit has been asked for, the last few.
///
/// A zoom asks for a new one at every power of two, each some way past the
/// last. Scaling by a power of two is exact, so the coefficients for a smaller
/// reach are the ones for a larger one scaled down, and a landing for it is
/// looked for from the nearest of those on: the same landing, to the bit, that
/// the whole orbit walked again would give, for the few steps between.
#[derive(Debug, Default)]
pub(crate) struct Landings(Vec<Landing>);

impl Landings {
    /// How many are kept: a flight's steering and its window, a zoom apart and a
    /// second or so ahead of the window, ask in turns.
    const KEPT: usize = 16;

    /// The nearest to look from for pixels of `|δc|` up to `2^reach`, landing at
    /// most `limit` iterations in.
    pub(crate) fn nearest(&self, reach: i32, limit: usize) -> Option<Landing> {
        let serves = |landing: &&Landing| landing.reach >= reach && landing.n <= limit;
        let nearest = self.0.iter().filter(serves);
        nearest
            .min_by_key(|landing| (landing.reach, std::cmp::Reverse(landing.n)))
            .copied()
    }

    pub(crate) fn keep(&mut self, landing: Landing) {
        if self
            .0
            .iter()
            .any(|kept| (kept.reach, kept.n) == (landing.reach, landing.n))
        {
            return;
        }
        if self.0.len() >= Self::KEPT {
            self.0.remove(0);
        }
        self.0.push(landing);
    }
}

impl Landing {
    /// This one for pixels of `|δc|` up to `2^reach`, no further than its own.
    fn scaled(&self, reach: i32) -> Self {
        let mut landing = Self { reach, ..*self };
        for (j, term) in (1..).zip(&mut landing.e) {
            // In two halves, as the power can be past f64's least.
            let by = ((reach - self.reach) * j).max(-2000);
            let (half, rest) = (pow2(by / 2), pow2(by - by / 2));
            *term = term.map(|part| part * half * rest);
        }
        landing
    }

    /// The last landing along the orbit `values`, at most `limit` iterations in,
    /// looked for from `from` on, one for a reach no smaller, or from the start.
    ///
    /// It may land only where no pixel would have rebased, `|δ|` well under
    /// `|Z|`, and before any could have escaped.
    pub(crate) fn find(
        values: &[OrbitValue],
        reach: i32,
        limit: usize,
        bailout: f32,
        from: Option<&Self>,
    ) -> Option<Self> {
        let reach_c = pow2(reach);
        let mut landing = from.map(|from| from.scaled(reach));
        // Each coefficient times the reach to its power, so that they compare as
        // the terms of the furthest pixel. One past f64's range is zero: it is
        // then that far under the first, and what it adds to later ones is
        // outgrown by what the first adds.
        let mut e = landing.map_or([[0.0; 2]; TERMS + DROPPED], |landing| landing.e);
        let limit = limit.min(values.len().saturating_sub(2));
        for n in landing.map_or(0, |landing| landing.n) + 1..=limit {
            let z = unsplit(values[n - 1]);
            let twice = [2.0 * z[0], 2.0 * z[1]];
            let mut next = [[0.0; 2]; TERMS + DROPPED];
            for j in 0..e.len() {
                let mut sum = cmul(twice, e[j]);
                // The square's: every pair whose powers add up to this one's.
                for i in 0..j / 2 {
                    let pair = cmul(e[i], e[j - 1 - i]);
                    sum = [sum[0] + 2.0 * pair[0], sum[1] + 2.0 * pair[1]];
                }
                if j % 2 == 1 {
                    let pair = cmul(e[j / 2], e[j / 2]);
                    sum = [sum[0] + pair[0], sum[1] + pair[1]];
                }
                next[j] = sum;
            }
            next[0][0] += reach_c;
            e = next;

            let size = |v: [f64; 2]| v[0].hypot(v[1]);
            let first = size(e[0]);
            let dropped: f64 = e[TERMS..].iter().map(|&term| size(term)).sum();
            // Terms past f64's range end it too.
            if 2.0 * dropped > LEAST * first || !dropped.is_finite() {
                break;
            }
            let (at, largest) = (size(unsplit(values[n])), e.iter().map(|&term| size(term)).sum::<f64>());
            if (at + largest) * (at + largest) >= bailout as f64 {
                break;
            }
            if n >= SHORTEST && 4.0 * largest < at && first >= 2.0 * reach_c {
                landing = Some(Self { reach, n, e });
            }
        }
        landing
    }
}

impl Series {
    /// The series that `landing` has, for a view of the scale `2^k0` whose
    /// pixels have `|d|` up to `2^reach`.
    pub(crate) fn at(landing: &Landing, k0: i32, reach: i32) -> Self {
        debug_assert_eq!(landing.reach, k0 + reach);
        let scaled = |j: usize, part: usize| landing.e[j][part] * pow2(-reach * (j as i32 + 1));
        let exponent = exponent_f64(scaled(0, 0).abs().max(scaled(0, 1).abs()));
        let down = pow2(-exponent);
        Self {
            skip: landing.n,
            exponent,
            terms: std::array::from_fn(|j| {
                let b = [0, 1].map(|part| scaled(j, part) * down);
                let slope = b.map(|part| part * (j + 1) as f64);
                [b[0], b[1], slope[0], slope[1]].map(|v| flush(v as f32))
            }),
        }
    }

    /// The series along the orbit `values`, for pixels of `|d|` up to
    /// `2^reach`, landing at most `limit` iterations in. `None` where there are
    /// too few to skip.
    #[cfg(test)]
    fn of(values: &[OrbitValue], k0: i32, reach: i32, limit: usize, bailout: f32) -> Option<Self> {
        Landing::find(values, k0 + reach, limit, bailout, None).map(|landing| Self::at(&landing, k0, reach))
    }

    /// `Σ cⱼ·d^(j-1)` over the pairs of `terms` that start at `part`.
    #[inline(always)]
    fn horner(&self, d: [f32; 2], part: usize) -> [f32; 2] {
        let pair = |term: &[f32; 4]| [term[part], term[part + 1]];
        let mut q = pair(&self.terms[TERMS - 1]);
        for term in self.terms[..TERMS - 1].iter().rev() {
            let c = pair(term);
            q = [
                flush(fma(d[0], q[0], fma(-d[1], q[1], c[0]))),
                flush(fma(d[0], q[1], fma(d[1], q[0], c[1]))),
            ];
        }
        q
    }

    /// The correction a pixel of `d` starts with, over `2^exponent`.
    #[inline(always)]
    pub fn correction(&self, d: [f32; 2]) -> [f32; 2] {
        cmul_flushed(d, self.horner(d, 0))
    }

    /// `∂z/∂c` there, over `2^(exponent - k0)`.
    #[inline(always)]
    pub fn slope(&self, d: [f32; 2]) -> [f32; 2] {
        self.horner(d, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::pow2;
    use crate::mandelbrot::Mandelbrot;
    use crate::perturbation::{orbit_f64, split_pair};
    use crate::testing::{Random, state};

    fn orbit_of(c: [f64; 2], n: usize) -> Vec<OrbitValue> {
        orbit_f64(c[0], c[1]).take(n + 1).map(split_pair).collect()
    }

    /// `δ_n` and `∂z/∂c` after `n` iterations of the exact recurrence in f64,
    /// beside the stored orbit.
    fn stepped(values: &[OrbitValue], dc: [f64; 2], n: usize) -> ([f64; 2], [f64; 2]) {
        let (mut delta, mut u) = ([0.0; 2], [0.0; 2]);
        for &value in &values[..n] {
            let z = unsplit(value);
            let full = [2.0 * (z[0] + delta[0]), 2.0 * (z[1] + delta[1])];
            let slope = cmul(full, u);
            u = [slope[0] + 1.0, slope[1]];
            let sum = cmul([2.0 * z[0] + delta[0], 2.0 * z[1] + delta[1]], delta);
            delta = [sum[0] + dc[0], sum[1] + dc[1]];
        }
        (delta, u)
    }

    /// Anywhere in the view, at any depth f64 steps reach, a pixel starts with
    /// the correction and the derivative that stepping there gives it, to a few
    /// of f32's roundings of the polynomial's terms: for a few pixels those
    /// nearly cancel, as a step's do.
    #[test]
    fn a_pixel_starts_where_stepping_takes_it() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let mut random = Random::new();
        let mut last = 0;
        for k0 in [-14, -20, -25, -30, -45, -60, -90, -200] {
            let series = Series::of(&values, k0, 1, 3000, 65536.0).expect("a deep view has a head start");
            assert!(
                series.skip >= last,
                "the deeper, the longer: {} after {last}",
                series.skip
            );
            last = series.skip;
            for _ in 0..200 {
                let mut part = || random.below(2801) as f32 / 1000.0 - 1.4;
                let d = [part(), part()];
                let dc = d.map(|part| part as f64 * pow2(k0));
                let (delta, u) = stepped(&values, dc, series.skip);
                let first = series.terms[0][0].hypot(series.terms[0][1]) as f64;
                let near = |got: [f32; 2], scale: i32, want: [f64; 2], term: f64| {
                    let want = want.map(|part| part * pow2(-scale));
                    let off = (got[0] as f64 - want[0]).hypot(got[1] as f64 - want[1]);
                    off <= 4e-7 * want[0].hypot(want[1]).max(term)
                };
                let reach = d[0].hypot(d[1]) as f64;
                assert!(
                    near(series.correction(d), series.exponent, delta, first * reach),
                    "2^{k0}: {d:?}"
                );
                assert!(near(series.slope(d), series.exponent - k0, u, first), "2^{k0}: {d:?}");
                // Well clear of a rebase.
                let z = unsplit(values[series.skip]);
                assert!(3.0 * delta[0].hypot(delta[1]) < z[0].hypot(z[1]));
            }
        }
    }

    /// Carried on from any landing before it, a zoom's next one is the one the
    /// whole orbit walked again gives, to the bit, at every depth down to the
    /// deepest and in any order.
    #[test]
    fn a_landing_carried_on_is_the_one_walked_to() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let fresh = |k0, limit| Series::of(&values, k0, 1, limit, 65536.0);
        let mut kept = Landings::default();
        let mut carried = |k0, limit| {
            let landing = Landing::find(&values, k0 + 1, limit, 65536.0, kept.nearest(k0 + 1, limit).as_ref())?;
            kept.keep(landing);
            assert!(kept.0.len() <= Landings::KEPT);
            Some(Series::at(&landing, k0, 1))
        };
        for k0 in (-990..=-14).rev().step_by(7).chain([-400, -20, -30, -950]) {
            assert_eq!(carried(k0, 3000), fresh(k0, 3000), "2^{k0}");
        }
        // Nor does a smaller budget take one past it.
        assert_eq!(carried(-950, 700), fresh(-950, 700));
    }

    /// It lands inside the budget and the orbit, however short, and there is
    /// none where there is next to nothing to skip.
    #[test]
    fn it_lands_inside_the_budget_and_the_orbit() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let skip = |values: &[OrbitValue], k0, limit| Series::of(values, k0, 1, limit, 65536.0).map(|s| s.skip);
        assert!(skip(&values, -200, 3000).unwrap() > 1000);
        assert!(skip(&values, -200, 500).unwrap() <= 500);
        assert!(skip(&values[..400], -200, 3000).unwrap() <= 398);
        for limit in 0..SHORTEST {
            assert_eq!(skip(&values, -200, limit), None);
        }
        for short in 0..4 {
            assert_eq!(skip(&values[..short], -200, 3000), None);
        }
        assert_eq!(skip(&values, 0, 3000), None);
    }

    /// A view starts with one, kept for the next to ask, and a striped one, whose
    /// sums take every iteration, with none.
    #[test]
    fn a_deep_view_has_one_unless_it_stripes() {
        let start = |m: &Mandelbrot| m.perturbation_basis(64.0, 36.0).start;
        let mut m = state("deep10");
        m.update_perturbation_state();
        let first = start(&m).expect("a head start");
        assert!(first.skip > 100 && start(&m) == Some(first));
        m.stripes.enabled = true;
        assert_eq!(start(&m), None);
    }
}
