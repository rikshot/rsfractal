//! A model of the perturbation loop over the LA table, for measurement and not
//! for speed: the production loop's structure with the climb in front of it and
//! the Approximation Transform, which neither renderer runs, before it, in f64
//! or rounded to f32's 24 bits after every operation, counting every pass.
//! `tools/src/bin/la_stats.rs` drives it and the production loop over saved
//! views.

use super::{LaOptions, LaTable, MIN_ROW, NONE, build_stages};
use crate::perturbation::{
    BlaTable, CONTRACTION_BITS, CONTRACTION_START, NO_PEAK, RADIUS_BITS, RADIUS_EXPONENT_SHIFT, ReferenceOrbit,
    coefficient_exponent, needs_perturbation,
};
use crate::wide::{Cx, Fx, round24};

/// The Approximation Transform a stage's first row gives. That row starts at
/// `Z_0 = 0`, where Prepare is `z²`, so it maps `z ↦ A·z² + B·δc + q` with
/// `q = Z_ℓ`; in `w = A·z` that is `w ↦ w² + c_w`, `c_w = A·B·δc + A·q`: the
/// Mandelbrot iteration itself, a period at a time, on a copy of the set
/// drawn at the scale of the minibrot the reference sits in. Neither renderer
/// runs it (see [`select_transform`]).
#[derive(Clone, Copy, Debug)]
pub struct AtCandidate {
    pub stage: u32,
    pub len: usize,
    pub ab: Cx,
    pub inv_a: Cx,
    pub ref_c: Cx,
    /// `|w|²` past which the row no longer holds, `|A|²·T`, capped.
    pub sqr_escape: Fx,
    /// The row's `T_c`, and the cap on `‖A·B·δc‖∞`.
    pub tc: Fx,
}

/// The cap on the transformed iteration's `|w|²` and `‖c_w‖∞`, so `w²` stays
/// far inside f32: FractalShark's float path's.
const AT_LIMIT_LOG2: i32 = 32;

/// Every stage's transform for an orbit's values, coarsest first.
pub fn transforms(z: &[Cx], options: &LaOptions) -> Vec<AtCandidate> {
    let (stages, _) = build_stages(z, options);
    let limit = Fx::ONE.scale(AT_LIMIT_LOG2);
    stages
        .iter()
        .enumerate()
        .rev()
        .map(|(s, accs)| {
            let row = &accs[0];
            let ab = row.a * row.b;
            AtCandidate {
                stage: s as u32,
                len: row.len,
                ab,
                inv_a: row.a.inv(),
                ref_c: row.a * z[row.len],
                sqr_escape: (row.a.norm_sq() * row.t).min(limit),
                tc: row.tc.min(limit / ab.cheb()),
            }
        })
        .collect()
}

/// The coarsest transform for a view of half-extents `zoom`, `width`
/// pixels wide, whose centre is `offset` from the reference: one whose
/// escape radius is past 2, whose `w`-space copy of the view the direct
/// f32 loop could draw, and whose copy is at least `min_extent` wide in
/// `w`, which is at the scale of the whole set. Imagina asks only for 16
/// bits between the copy's size and its centre, which leaves f64 37 bits
/// and f32 none.
///
/// The f32 gate alone is not enough: the transformed loop is the direct
/// loop, and as accurate as it at the copy's depth — which this project
/// measured to be worse than perturbation's at every zoom below about 0.1
/// (see `needs_perturbation`). Its coefficients are built from the f32
/// orbit too, so each period adds an error of `2^-24` of `|w|`, where
/// perturbation adds `2^-24` of the pixel's distance from the reference.
pub fn select_transform(
    transforms: &[AtCandidate],
    offset: [f64; 2],
    zoom: (f64, f64),
    width: usize,
    min_extent: f64,
) -> Option<&AtCandidate> {
    transforms.iter().find(|at| {
        let scale = at.ab.cheb();
        let half = ((Fx::new(zoom.0) * scale).to_f64(), (Fx::new(zoom.1) * scale).to_f64());
        let centre = (at.ref_c + at.ab * Cx::new(offset[0], offset[1])).to_f64();
        // Every pixel's `δc` is within this of the reference. Past `T_c`
        // a pixel skips the transform, and a transform part of the view
        // skips stands in the way of a finer one all of it could take:
        // beside an escaping reference, the last stage's single row.
        let reach = Fx::new(offset[0].abs().max(offset[1].abs()) + zoom.0.hypot(zoom.1));
        at.len > 0
            && Fx::normal(4.0, 0).lt(at.sqr_escape)
            && half.0.is_finite()
            && half.0.min(half.1) >= min_extent
            && reach.lt(at.tc)
            && !needs_perturbation(half, width, centre)
    })
}

/// The stage of `table` that `row` is in.
pub(super) fn stage_of(table: &LaTable, row: usize) -> usize {
    table.stages.iter().position(|range| range.contains(&row)).unwrap_or(0)
}

/// What the measurement loop runs.
#[derive(Clone, Copy, Debug)]
pub struct Model {
    /// Climb the LA table where a row starts.
    pub la: bool,
    /// Take BLA runs where no row is taken; exact steps where neither is.
    pub bla: bool,
    /// Stop trying rows after one fails at its lowest kept stage, until the
    /// next rebase: Imagina's descend-only rule, reopened at every rebase.
    pub latch: bool,
    /// Rows shorter than this are left to BLA.
    pub min_len: usize,
    /// Where both a row and a BLA run apply, take the longer rather than the
    /// row.
    pub longest: bool,
    /// Run the transform first, where the view has one.
    pub at: bool,
    /// Round to f32's 24 bits after every operation, rather than f64's 53.
    pub f32: bool,
}

impl Model {
    /// The production loop's structure: BLA runs and exact steps.
    pub const BLA: Self = Self {
        la: false,
        bla: true,
        latch: false,
        min_len: 0,
        longest: false,
        at: false,
        f32: true,
    };
    /// The production loop with the table: the longer of the row and the run,
    /// latched.
    pub const LA: Self = Self {
        la: true,
        bla: true,
        latch: true,
        min_len: MIN_ROW,
        longest: true,
        at: false,
        f32: true,
    };
}

/// Counts per pixel, summed over pixels.
#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub pixels: u64,
    pub iterations: u64,
    /// Passes of the loop: rows, runs and steps taken.
    pub passes: u64,
    pub la_rows: u64,
    pub la_iterations: u64,
    /// Rows taken, by stage.
    pub la_by_stage: Vec<u64>,
    /// Prepares computed, and rows tested against them.
    pub prepares: u64,
    pub la_tests: u64,
    /// Climbs that failed at the first row, and climbs whose best row was too
    /// short or shorter than the run.
    pub disarms: u64,
    pub short: u64,
    pub bla_runs: u64,
    pub bla_iterations: u64,
    pub steps: u64,
    pub rebases: u64,
    pub at_pixels: u64,
    pub at_iterations: u64,
    pub settled: u64,
}

impl Tally {
    pub fn add(&mut self, o: &Self) {
        self.pixels += o.pixels;
        self.iterations += o.iterations;
        self.passes += o.passes;
        self.la_rows += o.la_rows;
        self.la_iterations += o.la_iterations;
        if self.la_by_stage.len() < o.la_by_stage.len() {
            self.la_by_stage.resize(o.la_by_stage.len(), 0);
        }
        for (a, b) in self.la_by_stage.iter_mut().zip(&o.la_by_stage) {
            *a += b;
        }
        self.prepares += o.prepares;
        self.la_tests += o.la_tests;
        self.disarms += o.disarms;
        self.short += o.short;
        self.bla_runs += o.bla_runs;
        self.bla_iterations += o.bla_iterations;
        self.steps += o.steps;
        self.rebases += o.rebases;
        self.at_pixels += o.at_pixels;
        self.at_iterations += o.at_iterations;
        self.settled += o.settled;
    }
}

/// The production loop's interior check, `Contraction` in perturbation.rs, on
/// a [`Cx`] derivative: the peak of `log2|∂z/∂z₁|` over windows that double,
/// two of them falling by [`CONTRACTION_BITS`] running.
struct Contraction {
    v: Cx,
    next: usize,
    log: i32,
    peak: i32,
    last: [i32; 2],
}

impl Contraction {
    fn new() -> Self {
        Self {
            v: Cx::ONE,
            next: CONTRACTION_START,
            log: 0,
            peak: 0,
            last: [NO_PEAK; 2],
        }
    }

    fn apply(&mut self, f: Cx, r: fn(f64) -> f64) {
        self.v = f.mul_rounded(self.v, r);
        // The frexp exponent of the larger part: the mantissa is in [1, 2).
        self.log = if self.v.is_zero() { NO_PEAK } else { self.v.e + 1 };
        self.peak = self.peak.max(self.log);
    }

    fn settled(&mut self, n: usize) -> bool {
        if n < self.next {
            return false;
        }
        self.next *= 2;
        let settled = self.log == NO_PEAK
            || (self.peak < self.last[0] - CONTRACTION_BITS && self.last[0] < self.last[1] - CONTRACTION_BITS);
        self.last = [self.peak, self.last[0]];
        self.peak = self.log;
        settled
    }
}

/// A BLA run's radius from its word, unscaled: `1.f·2^-e`.
fn bla_radius(word: u32) -> Fx {
    let fraction = (word & ((1 << RADIUS_BITS) - 1)) as f64 / (1u32 << RADIUS_BITS) as f64;
    Fx::normal(1.0 + fraction, -((word >> RADIUS_EXPONENT_SHIFT) as i32))
}

/// The production lookup, `BlaTable::find`, on an unscaled `|δ|²`: runs start
/// one past a multiple of their stride.
fn bla_lookup(bla: &BlaTable, m: usize, delta_sq: Fx, max_stride: usize) -> Option<(usize, Cx, Cx)> {
    let mut found = None;
    let (mut offset, mut count) = (0, bla.level0());
    let start = m.checked_sub(1)?;
    for level in 0..bla.levels() {
        let stride = 2usize << level;
        if stride > max_stride || start & (stride - 1) != 0 {
            break;
        }
        let index = start >> (level + 1);
        if index >= count {
            break;
        }
        let word = bla.radii()[offset + index];
        let r = bla_radius(word);
        if word == 0 || !delta_sq.lt(r * r) {
            break;
        }
        let c = bla.coefficients()[offset + index];
        let e = coefficient_exponent(word);
        found = Some((
            stride,
            Cx::normal(c[0] as f64, c[1] as f64, e),
            Cx::normal(c[2] as f64, c[3] as f64, e),
        ));
        offset += count;
        count /= 2;
    }
    found
}

/// The orbit's stored values in [`Cx`] form, as [`iterate`] reads them.
pub fn orbit_values(orbit: &ReferenceOrbit) -> Vec<Cx> {
    orbit.values.iter().map(Cx::from_orbit).collect()
}

/// `(|z|², iterations)` for the pixel `δc = d·2^k0` around `orbit`, whose
/// values are `z` ([`orbit_values`]), as `model` runs it, counting into
/// `tally`: a model of the production loop, in f64 or rounded to f32's 24
/// bits after every operation but at f64's exponent range, for measuring
/// what the table does and costs apart from f32's range. `at` is the view's
/// transform ([`select_transform`]).
#[allow(clippy::too_many_arguments)]
pub fn iterate(
    orbit: &ReferenceOrbit,
    z: &[Cx],
    table: &LaTable,
    at: Option<&AtCandidate>,
    model: &Model,
    d: [f32; 2],
    k0: i32,
    max_iterations: usize,
    bailout: f32,
    tally: &mut Tally,
) -> (f64, usize) {
    tally.pixels += 1;
    let len = z.len();
    if len < 2 {
        tally.iterations += max_iterations as u64;
        return (0.0, max_iterations);
    }
    if tally.la_by_stage.len() < table.stages.len() {
        tally.la_by_stage.resize(table.stages.len(), 0);
    }
    let r: fn(f64) -> f64 = if model.f32 { round24 } else { std::convert::identity };
    let stored = |c: Cx| if model.f32 { c.rounded() } else { c };
    let dc = Cx::new(d[0] as f64, d[1] as f64).scale(k0);
    let dc_norm = dc.cheb();
    let bailout = bailout as f64;
    let norm = |c: Cx| {
        let [x, y] = c.to_f64();
        r(x * x + r(y * y))
    };

    let mut delta = Cx::ZERO;
    let (mut m, mut n) = (0usize, 0usize);
    let mut armed = true;
    let watch = orbit.watches_interior();
    let mut contraction = Contraction::new();
    let mut twice_z = Cx::ZERO;

    if let Some(at) = at.filter(|at| model.at && !at.tc.lt(dc_norm)) {
        tally.at_pixels += 1;
        let [cx, cy] = stored(at.ab)
            .mul_rounded(dc, r)
            .add_rounded(stored(at.ref_c), r)
            .to_f64();
        let escape = at.sqr_escape.to_f64();
        let (mut wx, mut wy) = (0.0f64, 0.0f64);
        let mut i = 0;
        while i < max_iterations / at.len {
            if r(wx * wx + r(wy * wy)) > escape {
                break;
            }
            (wx, wy) = (r(r(wx - wy) * r(wx + wy) + cx), r(r(2.0 * wx) * wy + cy));
            i += 1;
        }
        tally.at_iterations += i as u64;
        n = i * at.len;
        delta = Cx::new(wx, wy).mul_rounded(stored(at.inv_a), r);
    }

    while n < max_iterations {
        let max_stride = (max_iterations - n).min(len - 1 - m);
        // The pass's `∂z_out/∂z_in`, for the interior check.
        let mut factor = twice_z;
        let mut stride = 0;
        let mut taken = None;
        let mut p = Cx::ZERO;
        if model.la && armed && table.starts.at(m) != NONE {
            p = z[m]
                .scale(1)
                .mul_rounded(delta, r)
                .add_rounded(delta.square_rounded(r), r);
            let p_norm = p.cheb();
            tally.prepares += 1;
            let mut row = table.starts.at(m) as usize;
            let mut best = None;
            for _ in 0..table.stages.len() {
                let candidate = &table.rows[row];
                tally.la_tests += 1;
                if candidate.len as usize > max_stride || !dc_norm.lt(candidate.tc()) || !p_norm.lt(candidate.t()) {
                    break;
                }
                best = Some((row, candidate));
                if candidate.coarser == NONE {
                    break;
                }
                row = candidate.coarser as usize;
            }
            match best {
                None if model.latch => {
                    armed = false;
                    tally.disarms += 1;
                }
                Some(row) if row.1.len as usize >= model.min_len => taken = Some(row),
                Some(_) => tally.short += 1,
                None => {}
            }
        }
        let run = (model.bla && (taken.is_none() || model.longest))
            .then(|| bla_lookup(&orbit.bla, m, delta.norm_sq(), max_stride))
            .flatten();
        if let (Some((_, row)), Some((length, ..))) = (taken, run)
            && length > row.len as usize
        {
            taken = None;
            tally.short += 1;
        }
        if let Some((index, row)) = taken {
            factor = row.a().mul_rounded(twice_z, r);
            delta = row.a().mul_rounded(p, r).add_rounded(row.b().mul_rounded(dc, r), r);
            stride = row.len as usize;
            tally.la_rows += 1;
            tally.la_iterations += stride as u64;
            tally.la_by_stage[stage_of(table, index)] += 1;
        }
        if stride == 0 {
            match run {
                Some((run, a, b)) => {
                    factor = a;
                    delta = a.mul_rounded(delta, r).add_rounded(b.mul_rounded(dc, r), r);
                    stride = run;
                    tally.bla_runs += 1;
                    tally.bla_iterations += run as u64;
                }
                None => {
                    delta = z[m]
                        .scale(1)
                        .mul_rounded(delta, r)
                        .add_rounded(delta.square_rounded(r), r)
                        .add_rounded(dc, r);
                    stride = 1;
                    tally.steps += 1;
                }
            }
        }
        if watch && n > 0 {
            contraction.apply(factor, r);
        }
        tally.passes += 1;
        n += stride;
        m += stride;

        let full = z[m].add_rounded(delta, r);
        let full_norm = norm(full);
        if full_norm > bailout {
            tally.iterations += n as u64;
            return (full_norm, n);
        }
        if watch {
            if contraction.settled(n) {
                tally.settled += 1;
                break;
            }
            twice_z = full.scale(1);
        }
        if m + 1 >= len || full.norm_sq().lt(delta.norm_sq()) {
            delta = full;
            m = 0;
            armed = true;
            tally.rebases += 1;
        }
    }
    tally.iterations += max_iterations as u64;
    (0.0, max_iterations)
}
