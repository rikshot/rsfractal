//! Stripe-average colouring: Jussi Härkönen's stripe average ("On smooth
//! fractal coloring techniques", 2007), weighted toward the iterations just
//! before escape.
//!
//! Every iteration adds `t = ½ + ½·sin(s·arg z)`, and an escaped pixel takes
//! the average of its terms as its palette position, or blends it with the
//! escape count's. Neighbouring pixels sum nearly the same terms, so the
//! average varies smoothly across the frame and draws flowing bands along the
//! filaments, `s` of them to a turn of `arg z`. A pixel whose escape count
//! differs from its neighbour's by one has a term more or less: the average
//! with the last term and the one without it are interpolated by the escape's
//! smooth fraction, which runs from 0 to 1 across each band of equal count,
//! so the image is continuous across the bands too.
//!
//! # The average forgets
//!
//! Härkönen's plain mean has nothing left to show at depth. Every pixel of a
//! deep view follows the reference for all but the last few dozen of its
//! thousands of iterations, so the terms that differ are a few dozen out of
//! thousands and the frame is flat. Here the terms are weighted by
//! `β^(n-j)`, `β = 1 - 1/memory`, and normalised: a mean over the whole orbit
//! while it is shorter than the memory, an average of the last `memory` or so
//! once longer. Shallow views look as Härkönen's do, and the stripes keep
//! their contrast at any depth.
//!
//! # Through a run of the table
//!
//! A BLA run skips iterations whose terms the sum needs. Within a run the
//! correction is below `2ε·|Z|` (`EPSILON` in `perturbation.rs`), so each
//! skipped `z` has the reference's argument to within `2^-23` radians, and its
//! term is the reference's own. [`StripeTable`] holds the reference's weighted
//! sum at every index, from which a run's share is one fma. That is the exact
//! per-iteration average to well under the palette's resolution, at the cost
//! of one table lookup a run, where switching the table off would cost the
//! whole of what it saves. The term of the value a pass lands on is always
//! computed from that value.
//!
//! # One computation on both sides
//!
//! `common.wgsl` and the shaders' loops compute all of this as the CPU does,
//! operation for operation, under the rules at the top of [`crate::float`]: no
//! trigonometry, with `sin(s·arg z) = Im((z/|z|)^s)` for whole `s`, the
//! normalisation by [`rsqrt`], and the division by [`recip`]. A whole `s` is
//! also what keeps the stripes continuous across the negative real axis, where
//! `arg z` jumps by a turn.
//!
//! # Into the palette
//!
//! The stripe value takes the blend's share of the palette position the
//! count gives, through the same table, and through the shading after it
//! where that is on. Round a palette whose end meets its start the stripes
//! turn the position, `wrap(t + blend·v)`, so the count's own wrap stays
//! seamless; along any other they pull it toward themselves, `t + blend·(v -
//! t)`, which stays on the ramp.

use std::ops::RangeInclusive;
use std::sync::Arc;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::float::{self, flush, fma, norm_sq};
use crate::mandelbrot::{held, wrap};
use crate::perturbation::{OrbitValue, cmul};

/// Stripes per turn of `arg z`. Past the top the bands are finer than the
/// pixels that sample them almost everywhere.
pub const STRIPE_DENSITY_RANGE: RangeInclusive<u32> = 1..=32;

/// How many iterations the average remembers, about. One is the last term
/// alone; the top is a plain mean for any view short of thousands of
/// iterations.
pub const STRIPE_MEMORY_RANGE: RangeInclusive<f32> = 1.0..=4096.0;

/// The colouring's settings, carried in a view and its dump. Off unless asked
/// for: a dump from before it existed loads without it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Stripes {
    pub enabled: bool,
    /// `s`, in [`STRIPE_DENSITY_RANGE`].
    pub density: u32,
    /// Share of the palette position taken from the stripes rather than from
    /// the escape count, from 0 to 1.
    pub blend: f32,
    /// In [`STRIPE_MEMORY_RANGE`]: see the module's notes.
    pub memory: f32,
}

/// Half stripes and half escape count: the count's bands and gradients stay,
/// which carry the structure where the stripes alias — beside a deep minibrot,
/// where the count moves by several iterations a pixel — and a ramp that
/// turns fast, as LCH does, is not turned all the way by the stripes alone.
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
    /// Into range, as [`crate::mandelbrot::Mandelbrot::sanitize`] brings the
    /// rest of a view: a value out of range clamped, one that is not a number
    /// the default's.
    pub fn sanitize(&mut self) {
        let defaults = Self::default();
        self.density = self
            .density
            .clamp(*STRIPE_DENSITY_RANGE.start(), *STRIPE_DENSITY_RANGE.end());
        self.blend = held(self.blend, 0.0..=1.0, defaults.blend);
        self.memory = held(self.memory, STRIPE_MEMORY_RANGE, defaults.memory);
    }

    /// What both renderers take per frame, worked out once on the CPU and
    /// handed to the GPU as it is; `None` while off.
    pub fn setup(&self, bailout: f32) -> Option<StripeSetup> {
        self.enabled.then(|| {
            let alpha = 1.0 / self.memory;
            StripeSetup {
                density: self.density,
                alpha,
                beta: 1.0 - alpha,
                blend: self.blend,
                offset: 1.0 + float::escape_fraction(bailout),
            }
        })
    }
}

/// The constants of one frame's stripes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripeSetup {
    pub density: u32,
    /// `1/memory`, the newest term's weight, and `β = 1 - α`, the factor every
    /// older one's shrinks by an iteration.
    pub alpha: f32,
    pub beta: f32,
    pub blend: f32,
    /// `1 + log2(½·log2 bailout)`: the smooth fraction of an escape at `|z|²`
    /// is this less `log2(½·log2 |z|²)`, 1 just past the bailout and 0 at its
    /// square.
    pub offset: f32,
}

/// `1/√x` for a positive normal `x` with `x/2` normal too, to about 5e-6:
/// the exponent halved from the bits, then two Newton steps. Neither side's
/// library `sqrt` or division is in it, so `stripe_rsqrt` in `common.wgsl`
/// gives the same bits. Only its own direction is wanted where it is used — a
/// unit vector's angle comes out of `z·rsqrt(|z|²)` exactly whatever the
/// length — so two steps are plenty.
///
/// Each step is `y + y·(½ - x·y²/2)`, fused, rather than `y·(1.5 - x·y²/2)`:
/// the result then comes out of an fma, which the shader compiler cannot
/// reassociate with a product the caller takes of it, as it did `a·(y·f)`.
#[inline(always)]
fn rsqrt(x: f32) -> f32 {
    let half = 0.5 * x;
    let mut y = f32::from_bits(0x5F37_59DF - (x.to_bits() >> 1));
    for _ in 0..2 {
        y = fma(y, fma(-(half * y), y, 0.5), y);
    }
    y
}

/// `1/x` for a positive normal `x`, to about 1e-7: an estimate from the bits,
/// then three Newton steps, `y + y·(1 - x·y)` fused as [`rsqrt`]'s are, as
/// `stripe_recip` in `common.wgsl` computes it. The GPU's own division is
/// not correctly rounded.
pub(crate) fn recip(x: f32) -> f32 {
    let mut y = f32::from_bits(0x7EF3_11C7 - x.to_bits());
    for _ in 0..3 {
        y = fma(y, fma(-x, y, 1.0), y);
    }
    y
}

/// Below this `|z|²` a term is taken as ½, the mean of all directions: its
/// half is the smallest normal's square root's square, and [`rsqrt`] wants
/// both normal. The perturbation loop hands over a value this small only
/// where its scaled form is just as small.
const TERM_FLOOR: f32 = 1.0 / (1u128 << 112) as f32;

/// `z²` with the real part fused: the parts are plain products, the
/// normalisation's or the last squaring's, and a product that feeds a
/// difference is fused or not at the shader compiler's whim.
#[inline(always)]
fn square([re, im]: [f32; 2]) -> [f32; 2] {
    [fma(re, re, -(im * im)), 2.0 * re * im]
}

#[inline(always)]
fn multiply(p: [f32; 2], q: [f32; 2]) -> [f32; 2] {
    [fma(p[0], q[0], -(p[1] * q[1])), fma(p[0], q[1], p[1] * q[0])]
}

/// `½ + ½·sin(s·arg z)`, as `Im((z/|z|)^s)` by repeated squaring: the term
/// one iteration adds. `stripe_term` in `common.wgsl`, operation for
/// operation. A unit vector's powers stay of order one, and a part small
/// enough to be subnormal is flushed where it is made or taken in, so no step
/// can make one the GPU would flush differently.
#[inline(always)]
pub fn stripe_term(re: f32, im: f32, density: u32) -> f32 {
    // A subnormal part is zero to the GPU, which would scale it up no longer.
    let (re, im) = (flush(re), flush(im));
    let x = norm_sq(re, im);
    if x < TERM_FLOOR {
        return 0.5;
    }
    let y = rsqrt(x);
    let mut base = [flush(re * y), flush(im * y)];
    let mut power = None;
    let mut e = density;
    // Six bits cover the densities; the shader needs the bound.
    for _ in 0..6 {
        if e & 1 != 0 {
            power = Some(match power {
                Some(p) => multiply(p, base),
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

/// A pixel's stripe sum as a loop carries it beside `z`: `()`, nothing, for a
/// frame without stripes — zero-sized, so that copy of each loop is the plain
/// one — or a [`StripeSum`]. Chosen by type once a frame, as
/// [`crate::shading::Track`] is.
pub(crate) trait Stripe {
    /// Whether this sums anything: the loops skip what would feed it.
    const ON: bool;
    /// One pass: `stride` iterations from reference index `from` — the direct
    /// loop has no reference, and only steps — landing on `z`, which is the
    /// full value or one with its argument.
    fn pass(&mut self, from: usize, stride: usize, z: impl FnOnce() -> [f32; 2]);
    /// The palette position of the escape at `|z|² = norm_sq` that the count
    /// alone puts at `t`, round a palette that `wraps` or along one that does
    /// not: `t` itself without stripes.
    fn position(&self, norm_sq: f32, t: f32, wraps: bool) -> f32;
    /// The stripe average of the escape at `|z|² = norm_sq`, which
    /// [`Self::position`] blends in: what a frame's planes hold of the
    /// stripes. Zero without them.
    fn average(&self, norm_sq: f32) -> f32;
}

impl Stripe for () {
    const ON: bool = false;
    #[inline(always)]
    fn pass(&mut self, _: usize, _: usize, _: impl FnOnce() -> [f32; 2]) {}
    #[inline(always)]
    fn position(&self, _: f32, t: f32, _: bool) -> f32 {
        t
    }
    fn average(&self, _: f32) -> f32 {
        0.0
    }
}

/// What a frame's stripes are worked out from: the constants, and the
/// reference's table where the frame is drawn by perturbation.
pub(crate) struct StripeFrame {
    pub(crate) setup: StripeSetup,
    pub(crate) table: Option<Arc<StripeTable>>,
}

impl StripeFrame {
    /// A pixel's sum before its first pass.
    #[inline(always)]
    pub(crate) fn start(&self) -> StripeSum<'_> {
        StripeSum::new(self.setup, self.table.as_deref())
    }
}

/// A pixel's weighted stripe sum and its total weight, after its last pass
/// and before the term that pass landed on. The total weight is the sum's
/// with every term one, so the average is their ratio.
#[derive(Clone, Copy)]
pub(crate) struct StripeSum<'a> {
    setup: StripeSetup,
    table: Option<&'a StripeTable>,
    sum: f32,
    weight: f32,
    sum_before: f32,
    weight_before: f32,
}

impl<'a> StripeSum<'a> {
    /// The table is the reference's, for a loop that takes runs.
    pub(crate) fn new(setup: StripeSetup, table: Option<&'a StripeTable>) -> Self {
        Self {
            setup,
            table,
            sum: 0.0,
            weight: 0.0,
            sum_before: 0.0,
            weight_before: 0.0,
        }
    }
}

/// The stripe value of a pixel that escaped at `|z|² = norm_sq`, from its
/// sums `[sum, weight, sum_before, weight_before]`: the average with its
/// last term and without, interpolated by the escape's smooth fraction.
fn average(setup: &StripeSetup, [sum, weight, sum_before, weight_before]: [f32; 4], norm_sq: f32) -> f32 {
    let fraction = (setup.offset - float::escape_fraction(norm_sq)).clamp(0.0, 1.0);
    let inverse = recip(weight);
    // Nothing before the first term: a pixel escaping at once is its first
    // term's. Taken as it is rather than through the interpolation, where
    // `sum·inverse - sum·inverse` is the product's rounding error, exactly,
    // which the shader compiler may take for zero.
    if weight_before > 0.0 {
        // The difference fused, since both sides are products.
        let before = sum_before * recip(weight_before);
        fma(fraction, fma(sum, inverse, -before), before)
    } else {
        sum * inverse
    }
}

/// The palette position of an escape the count alone would put at `t`, from
/// the pixel's sums as [`average`] takes them: the stripes' share of it is
/// the blend, round a palette that `wraps` and along one that does not, see
/// the module's notes. Fused so that `t`, which can be a plain product, feeds
/// no difference. `stripe_average` in `common.wgsl`, then `stripe_blend` in
/// `colour.wgsl`.
pub fn stripe_position(setup: &StripeSetup, sums: [f32; 4], norm_sq: f32, t: f32, wraps: bool) -> f32 {
    blend(setup.blend, average(setup, sums, norm_sq), t, wraps)
}

/// [`stripe_position`] from the stripe average `value` the loops worked out:
/// its share `blend` of the position, as the colour pass takes it.
/// `stripe_blend` in `colour.wgsl`.
pub fn blend(blend: f32, value: f32, t: f32, wraps: bool) -> f32 {
    if wraps {
        wrap(fma(blend, value, t))
    } else {
        fma(blend, value, fma(-blend, t, t))
    }
}

impl StripeSum<'_> {
    /// As [`average`] takes them.
    #[inline(always)]
    fn sums(&self) -> [f32; 4] {
        [self.sum, self.weight, self.sum_before, self.weight_before]
    }
}

impl Stripe for StripeSum<'_> {
    const ON: bool = true;

    #[inline(always)]
    fn position(&self, norm_sq: f32, t: f32, wraps: bool) -> f32 {
        stripe_position(&self.setup, self.sums(), norm_sq, t, wraps)
    }

    fn average(&self, norm_sq: f32) -> f32 {
        average(&self.setup, self.sums(), norm_sq)
    }

    #[inline(always)]
    fn pass(&mut self, from: usize, stride: usize, z: impl FnOnce() -> [f32; 2]) {
        let StripeSetup { alpha, beta, .. } = self.setup;
        // A run's terms but its last are the reference's: decay what came
        // before over them, and add their share of the reference's sum.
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

/// Levels of run constants the table carries: more than a BLA table can have.
const RUN_LEVELS: usize = 32;

/// Where the reference's sums start in [`StripeTable::values`], after the
/// runs' constants. `STRIPE_RUNS` in `common.wgsl`.
pub const STRIPE_RUNS: usize = 2 * RUN_LEVELS;

/// What a run of the BLA table needs to carry a stripe sum over the
/// iterations it skips, laid out as the shader binds it: for each level `l`
/// of runs, `2 << l` long, `β^(len-1)` and `1 - β^(len-1)`; then at each
/// reference index `i` the reference's own weighted sum `E_i = β·E_(i-1) +
/// α·t(Z_i)`, from `E_0 = 0`. A run from `m` of length `len` turns a sum `A`
/// into `β^(len-1)·(A - E_m) + E_(m+len-1)` before its last term.
///
/// Worked out in f64 on the CPU alone and read by both renderers, so its
/// rounding is no difference between them.
#[derive(Debug)]
pub struct StripeTable {
    values: Vec<f32>,
}

impl StripeTable {
    pub fn build(orbit: &[OrbitValue], setup: &StripeSetup) -> Self {
        let (alpha, beta) = (setup.alpha as f64, setup.beta as f64);
        let mut values = Vec::with_capacity(STRIPE_RUNS + orbit.len());
        for level in 0..RUN_LEVELS {
            let skipped = ((2u64 << level) - 1) as f64;
            // 1 - β^k without the cancellation, for a β near one.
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

    /// `[β^(len-1), 1 - β^(len-1)]` for a run `stride` long.
    #[inline(always)]
    fn run(&self, stride: usize) -> [f32; 2] {
        let level = stride.trailing_zeros() as usize - 1;
        [self.values[2 * level], self.values[2 * level + 1]]
    }

    #[inline(always)]
    fn reference(&self, index: usize) -> f32 {
        self.values[STRIPE_RUNS + index]
    }

    /// Everything, in the shader's layout.
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

/// [`stripe_term`] of a stored reference value, in f64. Its parts are put on
/// the larger one's exponent first: the argument does not depend on the
/// scale, and the value itself may be far below even f64's range.
fn reference_term(value: &OrbitValue, density: u32) -> f32 {
    let exponent = |mantissa: f32, exponent: f32| (mantissa != 0.0).then_some(exponent as i32);
    let Some(top) = exponent(value[0], value[1]).max(exponent(value[2], value[3])) else {
        return 0.5;
    };
    let part = |mantissa: f32, exponent: f32| mantissa as f64 * 2f64.powi((exponent as i32 - top).max(-1100));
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

    /// The term is `½ + ½·sin(s·arg z)` to well within a palette entry, at
    /// any length of `z`, every density, every direction.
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
            // The normalisation's error, 5e-6 of the length, grows with the
            // power; still a fiftieth of a palette entry at the top density.
            assert!(worst < 1e-6 + 3e-6 * density as f64, "density {density}: {worst}");
        }
        assert_eq!(stripe_term(0.0, 0.0, 5), 0.5);
        assert_eq!(stripe_term(1e-20, 0.0, 5), 0.5);
        assert_eq!(stripe_term(1.0, 0.0, 3), 0.5);
        assert!((stripe_term(0.0, 2.0, 1) - 1.0).abs() < 3e-6);
    }

    /// The table's reference terms are the f32 terms the loop would compute,
    /// and its sums the recurrence: a run carries a sum exactly as stepping
    /// through the reference's own terms does, to f32's rounding.
    #[test]
    fn a_run_carries_the_sum_as_its_steps_would() {
        // An orbit of plain values, each stored with its exponent.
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
                // Some history first, the same for both.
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
                let (a, b) = (stepped.position(1e6, 0.0, false), run.position(1e6, 0.0, false));
                assert!((a - b).abs() < 1e-4, "{a} {b}");
            }
        }
    }

    /// Normalised, the sum is a weighted mean: the terms all one average one,
    /// and with a long memory a short orbit's average is its plain mean.
    #[test]
    fn the_average_is_a_mean_of_the_terms() {
        let mut sum = StripeSum::new(setup(1, 4096.0), None);
        let terms = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)];
        for (re, im) in terms {
            sum.pass(0, 1, || [re, im]);
        }
        // Terms of 1, ½, 0 and 1. Just past the bailout: all four. At its
        // square: the first three.
        let close = |got: f32, want: f32| assert!((got - want).abs() < 1e-3, "{got} against {want}");
        close(sum.position(65537.0, 0.0, false), 0.625);
        close(sum.position(65536.0 * 65536.0, 0.0, false), 0.5);
        // Halfway between in the smooth count, where log2 |z| is √2 times the
        // bailout's.
        close(
            sum.position(f32::powf(65536.0, std::f32::consts::SQRT_2), 0.0, false),
            0.5625,
        );
        // A pixel escaping on its first iteration is its one term.
        let mut first = StripeSum::new(setup(1, 16.0), None);
        first.pass(0, 1, || [0.0, 1.0]);
        close(first.position(1e30, 0.0, false), 1.0);
        // With no memory, only the last term counts.
        let mut last = StripeSum::new(setup(1, 1.0), None);
        for (re, im) in terms {
            last.pass(0, 1, || [re, im]);
        }
        close(last.position(65537.0, 0.0, false), 1.0);
    }

    const _: () = assert!(!<() as Stripe>::ON && <StripeSum as Stripe>::ON);

    /// Round a palette that wraps, the stripes turn the count's position by
    /// their share and stay on the table; along one that does not, they pull
    /// it toward themselves. A blend of nothing leaves it where it was.
    #[test]
    fn the_stripes_move_the_position_round_or_along_the_palette() {
        let mut sum = StripeSum::new(setup(1, 1.0), None);
        sum.pass(0, 1, || [0.0, 1.0]);
        // A stripe value of one.
        let at = |blend: f32, t: f32, wraps: bool| {
            let setup = StripeSetup { blend, ..sum.setup };
            stripe_position(&setup, [sum.sum, sum.weight, 0.0, 0.0], 1e6, t, wraps)
        };
        assert!((at(0.5, 0.75, true) - 0.25).abs() < 1e-5);
        assert!((at(0.5, 0.75, false) - 0.875).abs() < 1e-5);
        for t in [0.0, 0.3, 0.999] {
            assert_eq!((at(0.0, t, true), at(0.0, t, false)), (t, t));
        }
        // The trait's position is this, and nothing for a frame without.
        assert_eq!(sum.position(1e6, 0.75, true), at(1.0, 0.75, true));
        assert_eq!(().position(1e6, 0.75, true), 0.75);
        let mut nothing = ();
        nothing.pass(0, 1, || unreachable!("nothing is summed"));
        let frame = StripeFrame {
            setup: setup(3, 8.0),
            table: None,
        };
        assert_eq!(frame.start().setup, setup(3, 8.0));
    }

    #[test]
    fn rsqrt_and_recip_are_close_across_their_range() {
        let mut random = Random::new();
        let samples: Vec<f32> = std::iter::repeat_with(move || random.any_f32())
            .filter(|x| (1e-33..1e36).contains(x))
            .take(100_000)
            .collect();
        let worst = |f: fn(f32) -> f32, want: fn(f64) -> f64| {
            samples
                .iter()
                .map(|&x| ((f(x) as f64 - want(x as f64)) / want(x as f64)).abs())
                .fold(0.0, f64::max)
        };
        assert!(worst(rsqrt, |x| 1.0 / x.sqrt()) < 6e-6);
        assert!(worst(recip, |x| 1.0 / x) < 5e-7);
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

    /// One orbit, and any copy of it with another BLA table, keeps the last
    /// table asked for.
    #[test]
    fn the_table_is_built_once_per_orbit_and_setup() {
        let orbit = compute_reference_orbit(&complex_from_f64(0.1, 0.2, 64), 40, 4.0, 1e-3);
        let first = orbit.stripe_table(&setup(5, 16.0));
        assert!(Arc::ptr_eq(&first, &orbit.stripe_table(&setup(5, 16.0))));
        assert!(Arc::ptr_eq(&first, &orbit.without_bla().stripe_table(&setup(5, 16.0))));
        assert!(!Arc::ptr_eq(&first, &orbit.stripe_table(&setup(6, 16.0))));
        assert!(!Arc::ptr_eq(&first, &orbit.stripe_table(&setup(6, 8.0))));
        assert_eq!(first.values().len(), STRIPE_RUNS + orbit.values.len());
        // A zero value has no direction.
        assert_eq!(reference_term(&[0.0, 0.0, 0.0, 0.0], 3), 0.5);
    }
}
