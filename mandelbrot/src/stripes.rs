//! Stripe-average colouring (Jussi Härkönen, "On smooth fractal coloring techniques", 2007).
//!
//! Every iteration adds a term `½ + ½·sin(density·arg z)`. Older terms decay, unlike in Härkönen's plain mean, which
//! is flat in deep views because almost all iterations follow the reference.

use std::ops::RangeInclusive;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::float::{self, flush, fma, recip};
use crate::mandelbrot::{held, wrap};
use crate::perturbation::{OrbitValue, PINNED, cmul, orbit_exponent};
use crate::wide::ldexp;

pub const STRIPE_DENSITY_RANGE: RangeInclusive<u32> = 1..=32;

pub const STRIPE_MEMORY_RANGE: RangeInclusive<f32> = 1.0..=4096.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Stripes {
    pub enabled: bool,
    /// Stripes per turn of `arg z`. Whole, so that they are continuous across the negative real axis.
    pub density: u32,
    /// Share of the palette position, 0 to 1.
    pub blend: f32,
    /// Roughly how many iterations the average covers.
    pub memory: f32,
}

impl Default for Stripes {
    fn default() -> Self {
        Self {
            enabled: false,
            density: 5,
            blend: 0.5,
            memory: 24.0,
        }
    }
}

impl Stripes {
    pub(crate) fn sanitize(&mut self) {
        let defaults = Self::default();
        self.density = self
            .density
            .clamp(*STRIPE_DENSITY_RANGE.start(), *STRIPE_DENSITY_RANGE.end());
        self.blend = held(self.blend, 0.0..=1.0, defaults.blend);
        self.memory = held(self.memory, STRIPE_MEMORY_RANGE, defaults.memory);
    }

    /// The steps before an escape that its average is made of. The older ones add less than half a palette entry.
    pub fn steps(&self) -> usize {
        const LEFT_OUT: f64 = 1.0 / (1u32 << 13) as f64;
        let beta = 1.0 - 1.0 / self.memory as f64;
        let steps = if beta > 0.0 { LEFT_OUT.ln() / beta.ln() } else { 0.0 };
        // An average is drawn between those with and without the last step.
        (steps.ceil() as usize).max(2)
    }

    pub fn setup(&self, bailout: f32) -> Option<StripeSetup> {
        self.enabled.then(|| {
            let alpha = 1.0 / self.memory;
            StripeSetup {
                density: self.density,
                alpha,
                beta: 1.0 - alpha,
                offset: 1.0 + float::escape_fraction(bailout),
                steps: self.steps(),
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripeSetup {
    pub density: u32,
    pub alpha: f32,
    pub beta: f32,
    /// `1 + log2(½·log2 bailout)`. An escape's smooth fraction is this minus `log2(½·log2 |z|²)`.
    pub offset: f32,
    /// [`Stripes::steps`]
    pub steps: usize,
}

/// `1/√x` to about 5e-6. Must match `stripe_rsqrt` in `common.wgsl`.
///
/// Ends in an fma, so that the shader compiler can't reassociate it with the caller's product.
#[inline(always)]
fn rsqrt(x: f32) -> f32 {
    let half = 0.5 * x;
    let mut y = f32::from_bits(0x5F37_59DF - (x.to_bits() >> 1));
    for _ in 0..2 {
        y = fma(y, fma(-(half * y), y, 0.5), y);
    }
    y
}

/// Below this `|z|²` a term is ½. Must match `STRIPE_TERM_FLOOR` in `common.wgsl`.
pub(crate) const TERM_FLOOR: f32 = 1.0 / (1u128 << 112) as f32;

/// Explicitly fused, because the shader compiler may or may not fuse these.
#[inline(always)]
fn square([re, im]: [f32; 2]) -> [f32; 2] {
    [fma(re, re, -(im * im)), fma(re, im, re * im)]
}

/// `½ + ½·sin(density·arg z)`, with the sine as `Im((z/|z|)^density)`. Must match `stripe_term` in `common.wgsl`.
#[inline(always)]
pub fn stripe_term(re: f32, im: f32, density: u32) -> f32 {
    // The GPU flushes subnormals.
    let (re, im) = (flush(re), flush(im));
    let x = fma(re, re, flush(im * im));
    if x < TERM_FLOOR {
        return 0.5;
    }
    let y = rsqrt(x);
    let mut base = [flush(re * y), flush(im * y)];
    let mut power = None;
    let mut e = density;
    // The shader needs a fixed bound. Densities fit in six bits.
    for _ in 0..6 {
        if e & 1 != 0 {
            power = Some(match power {
                Some(p) => float::cmul(p, base),
                None => base,
            });
        }
        e >>= 1;
        if e == 0 {
            break;
        }
        base = square(base);
    }
    fma(0.5, power.map_or(0.0, |p| p[1]), 0.5)
}

/// A pixel's stripe sum, or `()` in a frame without stripes, so that its loops compile to plain code.
pub(crate) trait Stripe: Copy + Sync {
    const ON: bool;
    /// Adds `stride` iterations from reference index `from`, ending at `z`, which may be scaled by a positive factor.
    fn pass(&mut self, from: usize, stride: usize, z: impl FnOnce() -> [f32; 2]);
    fn average(&self, norm_sq: f32) -> f32;
    /// [`Stripes::steps`]
    fn steps(&self) -> usize;
    /// Goes on from a sum and its weight.
    fn start(&mut self, sums: [f32; 2]);
    /// The sum is of a path of its own, which ended at this `|z|²`.
    fn end(&mut self, norm_sq: f32);
}

impl Stripe for () {
    const ON: bool = false;
    #[inline(always)]
    fn pass(&mut self, _: usize, _: usize, _: impl FnOnce() -> [f32; 2]) {}
    #[inline(always)]
    fn average(&self, _: f32) -> f32 {
        0.0
    }
    fn steps(&self) -> usize {
        0
    }
    fn start(&mut self, _: [f32; 2]) {}
    fn end(&mut self, _: f32) {}
}

pub(crate) struct StripeFrame {
    pub(crate) setup: StripeSetup,
    pub(crate) table: Option<Arc<StripeTable>>,
}

impl StripeFrame {
    #[inline(always)]
    pub(crate) fn start(&self) -> StripeSum<'_> {
        StripeSum::new(self.setup, self.table.as_deref())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct StripeSum<'a> {
    setup: StripeSetup,
    table: Option<&'a StripeTable>,
    sum: f32,
    weight: f32,
    sum_before: f32,
    weight_before: f32,
    /// From [`Stripe::end`].
    end: Option<f32>,
}

impl<'a> StripeSum<'a> {
    pub(crate) fn new(setup: StripeSetup, table: Option<&'a StripeTable>) -> Self {
        Self {
            setup,
            table,
            sum: 0.0,
            weight: 0.0,
            sum_before: 0.0,
            weight_before: 0.0,
            end: None,
        }
    }
}

/// Interpolates between the averages without and with the last term, so that bands of equal escape count join
/// seamlessly. Must match `stripe_average` in `common.wgsl`.
pub fn stripe_average(setup: &StripeSetup, [sum, weight, sum_before, weight_before]: [f32; 4], norm_sq: f32) -> f32 {
    let fraction = (setup.offset - float::escape_fraction(norm_sq)).clamp(0.0, 1.0);
    let inverse = recip(weight);
    // A pixel that escapes at once has only one term.
    if weight_before > 0.0 {
        let before = sum_before * recip(weight_before);
        fma(fraction, fma(sum, inverse, -before), before)
    } else {
        sum * inverse
    }
}

/// Moves the palette position `t` by a stripe average: added if the palette wraps, to keep its seam invisible,
/// and mixed if not. Must match `stripe_blend` in `colour.wgsl`.
pub fn blend(blend: f32, value: f32, t: f32, wraps: bool) -> f32 {
    if wraps {
        wrap(fma(blend, value, t))
    } else {
        fma(blend, value, fma(-blend, t, t))
    }
}

impl StripeSum<'_> {
    #[inline(always)]
    fn sums(&self) -> [f32; 4] {
        [self.sum, self.weight, self.sum_before, self.weight_before]
    }
}

impl Stripe for StripeSum<'_> {
    const ON: bool = true;

    #[inline(always)]
    fn average(&self, norm_sq: f32) -> f32 {
        stripe_average(&self.setup, self.sums(), self.end.unwrap_or(norm_sq))
    }

    fn steps(&self) -> usize {
        self.setup.steps
    }

    fn start(&mut self, sums: [f32; 2]) {
        [self.sum, self.weight] = sums;
    }

    fn end(&mut self, norm_sq: f32) {
        self.end = Some(norm_sq);
    }

    #[inline(always)]
    fn pass(&mut self, from: usize, stride: usize, z: impl FnOnce() -> [f32; 2]) {
        let StripeSetup { alpha, beta, .. } = self.setup;
        // All of a run's terms but the last come from the reference.
        (self.sum_before, self.weight_before) = if stride > 1 {
            let table = self.table.expect("a loop that takes runs has the reference's sums");
            let [decay, filled] = table.run(stride);
            (
                fma(
                    decay,
                    self.sum - table.reference(from),
                    table.reference(from + stride - 1),
                ),
                fma(decay, self.weight, filled),
            )
        } else {
            (self.sum, self.weight)
        };
        let [re, im] = z();
        let t = stripe_term(re, im, self.setup.density);
        self.sum = fma(beta, self.sum_before, alpha * t);
        self.weight = fma(beta, self.weight_before, alpha);
    }
}

/// More than a BLA table can have.
const RUN_LEVELS: usize = 32;

/// Index of the first reference sum in [`StripeTable::values`].
pub const STRIPE_RUNS: usize = 2 * RUN_LEVELS;

/// The shader's layout: `β^(len-1)` and `1 - β^(len-1)` for each run length `len = 2 << level`, then the
/// reference's sum `E_i = β·E_(i-1) + α·t(Z_i)` at each index, with `E_0 = 0`.
///
/// Before its last term, a run from `m` turns a sum `A` into `β^(len-1)·(A - E_m) + E_(m+len-1)`: the `z` it skips
/// have the reference's argument to within `2^-23`.
#[derive(Debug)]
pub struct StripeTable {
    values: Vec<f32>,
}

impl StripeTable {
    pub(crate) fn build(orbit: &[OrbitValue], setup: &StripeSetup) -> Self {
        let (alpha, beta) = (setup.alpha as f64, setup.beta as f64);
        let mut values = Vec::with_capacity(STRIPE_RUNS + orbit.len());
        for level in 0..RUN_LEVELS {
            let skipped = ((2u64 << level) - 1) as f64;
            // Avoids cancellation for `β` near one.
            let filled = if beta > 0.0 {
                -(skipped * beta.ln()).exp_m1()
            } else {
                1.0
            };
            values.extend([flush(beta.powf(skipped) as f32), flush(filled as f32)]);
        }
        values.par_extend(orbit.par_iter().map(|value| reference_term(value, setup.density)));
        let mut sum = 0.0;
        values[STRIPE_RUNS] = 0.0;
        for value in &mut values[STRIPE_RUNS + 1..] {
            sum = beta.mul_add(sum, alpha * *value as f64);
            *value = flush(sum as f32);
        }
        Self { values }
    }

    #[inline(always)]
    fn run(&self, stride: usize) -> [f32; 2] {
        let level = stride.trailing_zeros() as usize - 1;
        [self.values[2 * level], self.values[2 * level + 1]]
    }

    #[inline(always)]
    fn reference(&self, index: usize) -> f32 {
        self.values[STRIPE_RUNS + index]
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// The constant one included.
pub const STRIPE_TERMS: usize = 8;

/// Where the pixels of a tile start adding up their stripes if they escape soon after they start to jump. They are close
/// together there, and share all terms until then.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StripeStart {
    /// Their distance from the reference over `2^PINNED`, as a series across the tile.
    pub terms: [[f32; 2]; STRIPE_TERMS],
    /// The sum so far, and its weight.
    pub sums: [f32; 2],
    /// One more than the steps so far, or 0 if there is no such place.
    pub after: u32,
    /// The index in the reference there.
    pub index: u32,
}

impl StripeStart {
    /// The latest step in `back` that can serve. `back[i]` is `i + 1` steps before the tile's start, which is `n` steps in.
    pub(crate) fn find(n: usize, back: &[TileStep], setup: &StripeSetup) -> Self {
        /// The error of the shared terms.
        const SHARED: f64 = 1.0 / (1u32 << 13) as f64;
        let (alpha, beta, density) = (setup.alpha as f64, setup.beta as f64, setup.density as f64);
        // How far the terms are off that the pixels would share, by how much they count at the tile's start.
        let mut off = 0.0;
        let mut found = None;
        for (at, step) in back.iter().enumerate().rev() {
            off += alpha * beta.powi(at as i32 + 1) * (density * step.size).min(1.0);
            if off <= SHARED && step.whole {
                found = Some(at);
            }
        }
        let Some(at) = found else { return Self::default() };
        let after = n - at;
        let shared = back[at..]
            .iter()
            .take(setup.steps)
            .rev()
            .filter(|step| step.z != [0.0; 2]);
        let sums = shared.fold([0.0, 0.0], |[sum, weight], step| {
            let term = 0.5 + 0.5 * (density * step.z[1].atan2(step.z[0])).sin();
            [beta * sum + alpha * term, beta * weight + alpha]
        });
        Self {
            terms: std::array::from_fn(|j| back[at].terms[j].map(|part| flush(ldexp(part, -PINNED) as f32))),
            sums: sums.map(|part| part as f32),
            after: after as u32,
            index: back[at].index,
        }
    }
}

/// A step of a tile: its distance from the reference as a series, and its centre's `z`.
pub(crate) struct TileStep {
    /// One more than pixels evaluate.
    pub terms: [[f64; 2]; STRIPE_TERMS + 1],
    pub z: [f64; 2],
    /// Half the tile's width, over `|z|`.
    pub size: f64,
    /// Whether the terms without the last stand for all of the tile.
    pub whole: bool,
    /// In the reference.
    pub index: u32,
}

/// [`stripe_term`] in f64. The value may be below f64's range, so its parts are scaled first.
fn reference_term(value: &OrbitValue, density: u32) -> f32 {
    let Some(top) = orbit_exponent(value) else {
        return 0.5;
    };
    let part = |mantissa: f32, exponent: f32| ldexp(mantissa as f64, exponent as i32 - top);
    let (re, im) = (part(value[0], value[1]), part(value[2], value[3]));
    let length = re.hypot(im);
    let mut base = [re / length, im / length];
    let mut power = [1.0, 0.0];
    let mut e = density;
    while e > 0 {
        if e & 1 != 0 {
            power = cmul(power, base);
        }
        base = cmul(base, base);
        e >>= 1;
    }
    (0.5 + 0.5 * power[1]) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perturbation::{complex_from_f64, compute_reference_orbit};
    use crate::testing::Random;

    fn setup(density: u32, memory: f32) -> StripeSetup {
        Stripes {
            enabled: true,
            density,
            blend: 1.0,
            memory,
        }
        .setup(65536.0)
        .unwrap()
    }

    #[test]
    fn the_term_is_the_sine_of_the_multiplied_angle() {
        for density in STRIPE_DENSITY_RANGE {
            let mut worst = 0.0f64;
            for step in 0..720 {
                let angle = step as f64 * std::f64::consts::TAU / 720.0 + 0.001;
                for length in [1e-16, 1e-3, 0.7, 1.0, 3.0, 1e9] {
                    let (re, im) = ((length * angle.cos()) as f32, (length * angle.sin()) as f32);
                    let exact = 0.5 + 0.5 * (density as f64 * (im as f64).atan2(re as f64)).sin();
                    worst = worst.max((stripe_term(re, im, density) as f64 - exact).abs());
                }
            }
            assert!(worst < 1e-6 + 3e-6 * density as f64, "density {density}: {worst}");
        }
        assert_eq!(stripe_term(0.0, 0.0, 5), 0.5);
        assert_eq!(stripe_term(1e-20, 0.0, 5), 0.5);
        assert_eq!(stripe_term(1.0, 0.0, 3), 0.5);
        assert!((stripe_term(0.0, 2.0, 1) - 1.0).abs() < 3e-6);
    }

    #[test]
    fn a_run_carries_the_sum_as_its_steps_would() {
        let orbit: Vec<OrbitValue> = (0..300)
            .map(|i| {
                let angle = i as f64 * 0.37;
                let (re, im) = (angle.cos() * 1.5, angle.sin() * 0.25);
                let split = |v: f64| {
                    let e = v.abs().log2().floor();
                    [(v / e.exp2()) as f32, e as f32]
                };
                let ([rm, re_], [im_m, ie]) = (split(re), split(im));
                [rm, re_, im_m, ie]
            })
            .collect();
        for memory in [1.0, 3.0, 16.0, 4096.0] {
            let setup = setup(7, memory);
            let table = StripeTable::build(&orbit, &setup);
            for (from, stride) in [(0, 2), (4, 4), (64, 64), (128, 128), (96, 32)] {
                let mut stepped = StripeSum::new(setup, None);
                let mut run = StripeSum::new(setup, Some(&table));
                for sum in [&mut stepped, &mut run] {
                    for i in 0..5 {
                        sum.pass(0, 1, || [0.3 * i as f32 - 0.6, 0.4]);
                    }
                }
                let z = |i: usize| {
                    let [re, im] = [orbit[i][0] * orbit[i][1].exp2(), orbit[i][2] * orbit[i][3].exp2()];
                    [re, im]
                };
                for i in from + 1..=from + stride {
                    stepped.pass(i - 1, 1, || z(i));
                }
                run.pass(from, stride, || z(from + stride));
                for (a, b) in [
                    (stepped.sum, run.sum),
                    (stepped.weight, run.weight),
                    (stepped.sum_before, run.sum_before),
                    (stepped.weight_before, run.weight_before),
                ] {
                    assert!((a - b).abs() < 2e-5, "memory {memory}, run {from}+{stride}: {a} {b}");
                }
                let (a, b) = (stepped.average(1e6), run.average(1e6));
                assert!((a - b).abs() < 1e-4, "{a} {b}");
            }
        }
    }

    #[test]
    fn the_average_is_a_mean_of_the_terms() {
        let mut sum = StripeSum::new(setup(1, 4096.0), None);
        let terms = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)];
        for (re, im) in terms {
            sum.pass(0, 1, || [re, im]);
        }
        // All four terms just past the bailout, the first three at its square.
        let close = |got: f32, want: f32| assert!((got - want).abs() < 1e-3, "{got} against {want}");
        close(sum.average(65537.0), 0.625);
        close(sum.average(65536.0 * 65536.0), 0.5);
        // Halfway, where `log2 |z|` is √2 times the bailout's.
        close(sum.average(f32::powf(65536.0, std::f32::consts::SQRT_2)), 0.5625);
        let mut first = StripeSum::new(setup(1, 16.0), None);
        first.pass(0, 1, || [0.0, 1.0]);
        close(first.average(1e30), 1.0);
        let mut last = StripeSum::new(setup(1, 1.0), None);
        for (re, im) in terms {
            last.pass(0, 1, || [re, im]);
        }
        close(last.average(65537.0), 1.0);
    }

    const _: () = assert!(!<() as Stripe>::ON && <StripeSum as Stripe>::ON);

    #[test]
    fn the_stripes_move_the_position_round_or_along_the_palette() {
        let mut sum = StripeSum::new(setup(1, 1.0), None);
        sum.pass(0, 1, || [0.0, 1.0]);
        let at = |blend: f32, t: f32, wraps: bool| super::blend(blend, sum.average(1e6), t, wraps);
        assert!((at(0.5, 0.75, true) - 0.25).abs() < 1e-5);
        assert!((at(0.5, 0.75, false) - 0.875).abs() < 1e-5);
        for t in [0.0, 0.3, 0.999] {
            assert_eq!((at(0.0, t, true), at(0.0, t, false)), (t, t));
        }
        let mut nothing = ();
        nothing.pass(0, 1, || unreachable!("nothing is summed"));
        let frame = StripeFrame {
            setup: setup(3, 8.0),
            table: None,
        };
        assert_eq!(frame.start().setup, setup(3, 8.0));
    }

    #[test]
    fn rsqrt_is_close_across_its_range() {
        let mut random = Random::new();
        let worst = std::iter::repeat_with(move || random.any_f32())
            .filter(|x| (1e-33..1e36).contains(x))
            .take(100_000)
            .map(|x| (rsqrt(x) as f64 * (x as f64).sqrt() - 1.0).abs())
            .fold(0.0, f64::max);
        assert!(worst < 6e-6, "{worst}");
        assert!((rsqrt(4.0) - 0.5).abs() < 3e-6);
    }

    #[test]
    fn settings_load_into_range() {
        let mut stripes = Stripes {
            enabled: true,
            density: 0,
            blend: f32::NAN,
            memory: 1e9,
        };
        stripes.sanitize();
        assert_eq!((stripes.density, stripes.blend, stripes.memory), (1, 0.5, 4096.0));
        stripes = Stripes {
            density: 99,
            blend: -2.0,
            memory: f32::NAN,
            ..stripes
        };
        stripes.sanitize();
        assert_eq!((stripes.density, stripes.blend, stripes.memory), (32, 0.0, 24.0));
        assert_eq!(Stripes::default().setup(4.0), None);
        let on = Stripes {
            enabled: true,
            ..Stripes::default()
        };
        assert_eq!(on.setup(4.0).unwrap().offset, 1.0);
    }

    #[test]
    fn the_table_is_built_once_per_orbit_and_setup() {
        let orbit = compute_reference_orbit(&complex_from_f64(0.1, 0.2, 64), 40, 4.0, 1e-3);
        let first = orbit.stripe_table(&setup(5, 16.0));
        assert!(Arc::ptr_eq(&first, &orbit.stripe_table(&setup(5, 16.0))));
        assert!(Arc::ptr_eq(&first, &orbit.without_bla().stripe_table(&setup(5, 16.0))));
        assert!(!Arc::ptr_eq(&first, &orbit.stripe_table(&setup(6, 16.0))));
        assert!(!Arc::ptr_eq(&first, &orbit.stripe_table(&setup(6, 8.0))));
        assert_eq!(first.values().len(), STRIPE_RUNS + orbit.values.len());
        assert_eq!(reference_term(&[0.0, 0.0, 0.0, 0.0], 3), 0.5);
    }
}
