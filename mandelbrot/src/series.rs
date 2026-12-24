//! Skips the iterations that all pixels of a deep view start with alike.
//!
//! While `δ` is small, `δ_n` is a power series in `δc` whose coefficients depend only on the reference, so each pixel
//! can start from the value of a polynomial. Must match `series` in `perturbation.wgsl` bit for bit.

use std::sync::Mutex;

use crate::float::{cmul_flushed, exponent_f64, flush, fma, pow2};
use crate::kept::unless_taken;
use crate::perturbation::{OrbitValue, cmul, unsplit};
use crate::wide::ldexp;

/// Terms a pixel evaluates.
pub const TERMS: usize = 8;

/// Further terms, only for estimating the truncation error.
const DROPPED: usize = 2;

/// Largest truncation error relative to the first term: an eighth of f32's unit roundoff.
const LEAST: f64 = 1.0 / (1u64 << 27) as f64;

/// Fewer iterations are not worth skipping.
const SHORTEST: usize = 8;

const KEPT: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Series {
    pub skip: usize,
    /// `δ = 2^exponent · Σ bⱼ·d^j` for `d = δc/2^k0`.
    pub exponent: i32,
    /// `bⱼ` and, for the derivative, `j·bⱼ`, starting at `j = 1`.
    pub terms: [[f32; 4]; TERMS],
}

#[derive(Debug, Default)]
pub(crate) struct HeadStarts(Mutex<Kept>);

#[derive(Debug, Default)]
struct Kept {
    series: Vec<(Key, Option<Series>)>,
    landings: Landings,
}

/// `(k0, log2 of the reach, most iterations to skip)`
type Key = (i32, i32, usize);

impl HeadStarts {
    /// `reach` is the largest `|d|` in the view. It is rounded up to a power of two, so that a zoom can reuse a series
    /// for several frames.
    pub(crate) fn get(
        &self,
        values: &[OrbitValue],
        bailout: f32,
        k0: i32,
        reach: f64,
        max_iterations: usize,
    ) -> Option<Series> {
        if !(f64::MIN_POSITIVE..1e6).contains(&reach) {
            return None;
        }
        let (reach, limit) = (reach.log2().ceil() as i32, max_iterations.saturating_sub(1));
        // Keep `2^(k0 + reach)` well inside f64's range.
        if !(-1000..=100).contains(&(k0 + reach)) {
            return None;
        }
        let kept = || unless_taken(&self.0);
        let key = (k0, reach, limit);
        let mut from = None;
        if let Some(kept) = kept() {
            if let Some((_, series)) = kept.series.iter().find(|(of, _)| *of == key) {
                return *series;
            }
            from = kept.landings.nearest(k0 + reach, limit);
        }
        let landing = Landing::find(values, k0 + reach, limit, bailout, from.as_ref());
        let series = landing.map(|landing| Series::at(&landing, k0, reach));
        if let Some(mut kept) = kept() {
            landing.inspect(|&landing| kept.landings.keep(landing));
            push(&mut kept.series, (key, series));
        }
        series
    }
}

fn push<T>(kept: &mut Vec<T>, item: T) {
    if kept.len() >= KEPT {
        kept.remove(0);
    }
    kept.push(item);
}

/// A start `n` iterations in for `|δc|` up to `2^reach`. The coefficient of `δc^j` is stored times `2^(reach·j)`.
#[derive(Clone, Copy, Debug)]
struct Landing {
    reach: i32,
    n: usize,
    e: [[f64; 2]; TERMS + DROPPED],
}

/// Recent landings. Scaling by a power of two is exact, so a search can continue from a landing for a larger reach and
/// give the same result to the bit.
#[derive(Debug, Default)]
struct Landings(Vec<Landing>);

impl Landings {
    fn nearest(&self, reach: i32, limit: usize) -> Option<Landing> {
        let serves = |landing: &&Landing| landing.reach >= reach && landing.n <= limit;
        let nearest = self.0.iter().filter(serves);
        nearest
            .min_by_key(|landing| (landing.reach, std::cmp::Reverse(landing.n)))
            .copied()
    }

    fn keep(&mut self, landing: Landing) {
        let known = |kept: &Landing| (kept.reach, kept.n) == (landing.reach, landing.n);
        if !self.0.iter().any(known) {
            push(&mut self.0, landing);
        }
    }
}

impl Landing {
    /// `reach` must not exceed `self.reach`.
    fn scaled(&self, reach: i32) -> Self {
        let mut landing = Self { reach, ..*self };
        for (j, term) in (1..).zip(&mut landing.e) {
            *term = term.map(|part| ldexp(part, (reach - self.reach) * j));
        }
        landing
    }

    /// The last landing within `limit` iterations, searching on from `from` if given. No pixel may have rebased or
    /// escaped by then.
    fn find(values: &[OrbitValue], reach: i32, limit: usize, bailout: f32, from: Option<&Self>) -> Option<Self> {
        let reach_c = pow2(reach);
        let mut landing = from.map(|from| from.scaled(reach));
        // Scaled by the reach, so that their sizes compare. Underflow to zero is harmless.
        let mut e = landing.map_or([[0.0; 2]; TERMS + DROPPED], |landing| landing.e);
        let limit = limit.min(values.len().saturating_sub(2));
        for n in landing.map_or(0, |landing| landing.n) + 1..=limit {
            let z = unsplit(values[n - 1]);
            let twice = [2.0 * z[0], 2.0 * z[1]];
            let mut next = [[0.0; 2]; TERMS + DROPPED];
            for j in 0..e.len() {
                let mut sum = cmul(twice, e[j]);
                // The `δ²` part: every pair whose powers add up to this one's.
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
            let sizes = e.map(size);
            let first = sizes[0];
            let dropped: f64 = sizes[TERMS..].iter().sum();
            if 2.0 * dropped > LEAST * first || !dropped.is_finite() {
                break;
            }
            let (at, largest) = (size(unsplit(values[n])), sizes.iter().sum::<f64>());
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
    fn at(landing: &Landing, k0: i32, reach: i32) -> Self {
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

    /// `Σ cⱼ·d^(j-1)`, where `cⱼ` is the pair in term `j` that starts at `part`.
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

    /// The starting `δ`, over `2^exponent`.
    #[inline(always)]
    pub(crate) fn correction(&self, d: [f32; 2]) -> [f32; 2] {
        cmul_flushed(d, self.horner(d, 0))
    }

    /// The starting `∂z/∂c`, over `2^(exponent - k0)`.
    #[inline(always)]
    pub(crate) fn slope(&self, d: [f32; 2]) -> [f32; 2] {
        self.horner(d, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mandelbrot::Mandelbrot;
    use crate::testing::{Random, orbit_of, state};

    fn series_of(values: &[OrbitValue], k0: i32, limit: usize) -> Option<Series> {
        Landing::find(values, k0 + 1, limit, 65536.0, None).map(|landing| Series::at(&landing, k0, 1))
    }

    /// `δ_n` and `∂z/∂c` by the exact recurrence.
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

    #[test]
    fn a_pixel_starts_where_stepping_takes_it() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let mut random = Random::new();
        let mut last = 0;
        for k0 in [-14, -20, -25, -30, -45, -60, -90, -200] {
            let series = series_of(&values, k0, 3000).expect("a deep view has a head start");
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
                let z = unsplit(values[series.skip]);
                assert!(3.0 * delta[0].hypot(delta[1]) < z[0].hypot(z[1]));
            }
        }
    }

    #[test]
    fn a_landing_carried_on_is_the_one_walked_to() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let fresh = |k0, limit| series_of(&values, k0, limit);
        let mut kept = Landings::default();
        let mut carried = |k0, limit| {
            let landing = Landing::find(&values, k0 + 1, limit, 65536.0, kept.nearest(k0 + 1, limit).as_ref())?;
            kept.keep(landing);
            assert!(kept.0.len() <= KEPT);
            Some(Series::at(&landing, k0, 1))
        };
        for k0 in (-990..=-14).rev().step_by(7).chain([-400, -20, -30, -950]) {
            assert_eq!(carried(k0, 3000), fresh(k0, 3000), "2^{k0}");
        }
        assert_eq!(carried(-950, 700), fresh(-950, 700));
    }

    #[test]
    fn it_lands_inside_the_budget_and_the_orbit() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let skip = |values: &[OrbitValue], k0, limit| series_of(values, k0, limit).map(|s| s.skip);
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

    #[test]
    fn a_deep_view_has_one_unless_it_stripes() {
        let start = |m: &Mandelbrot| m.perturbation_basis().start;
        let mut m = state("deep10");
        m.update_perturbation_state();
        let first = start(&m).expect("a head start");
        assert!(first.skip > 100 && start(&m) == Some(first));
        m.stripes.enabled = true;
        assert_eq!(start(&m), None);
    }
}
