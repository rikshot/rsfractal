//! A slow model of the perturbation loop with the LA table, for counting passes (`tools/src/bin/la_stats.rs`). It
//! runs in f64, optionally rounding every operation to f32 precision.

use super::{LaTable, MIN_ROW, NONE};
use crate::perturbation::{
    BlaTable, CONTRACTION_BITS, CONTRACTION_START, NO_PEAK, RADIUS_BITS, RADIUS_EXPONENT_SHIFT, ReferenceOrbit,
    coefficient_exponent,
};
use crate::wide::{Cx, Fx, round24};

pub(super) fn stage_of(table: &LaTable, row: usize) -> usize {
    table.stages.iter().position(|range| range.contains(&row)).unwrap_or(0)
}

#[derive(Clone, Copy, Debug)]
pub struct Model {
    pub la: bool,
    pub bla: bool,
    /// After a failed climb, try no rows until the next rebase.
    pub latch: bool,
    pub min_len: usize,
    /// Take the longer of the row and the BLA run, rather than always the row.
    pub longest: bool,
    pub f32: bool,
}

impl Model {
    pub const BLA: Self = Self {
        la: false,
        bla: true,
        latch: false,
        min_len: 0,
        longest: false,
        f32: true,
    };
    /// As in production.
    pub const LA: Self = Self {
        la: true,
        bla: true,
        latch: true,
        min_len: MIN_ROW,
        longest: true,
        f32: true,
    };
}

#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub iterations: u64,
    /// Rows, BLA runs and single steps.
    pub passes: u64,
    pub la_rows: u64,
    pub la_iterations: u64,
    pub la_by_stage: Vec<u64>,
    /// Times `p` was computed.
    pub prepares: u64,
    pub la_tests: u64,
    /// Climbs that failed at the first row.
    pub disarms: u64,
    /// Climbs whose row was too short.
    pub short: u64,
    pub bla_runs: u64,
    pub bla_iterations: u64,
    pub steps: u64,
    pub rebases: u64,
    pub settled: u64,
}

impl Tally {
    pub fn add(&mut self, o: &Self) {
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
        self.settled += o.settled;
    }
}

/// Mirrors `Contraction` in `perturbation.rs`, with a [`Cx`] derivative.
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
        // The mantissa is in `[1, 2)`, so the frexp exponent is one more.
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

/// Unpacks a radius `1.f·2^-e`.
fn bla_radius(word: u32) -> Fx {
    let fraction = (word & ((1 << RADIUS_BITS) - 1)) as f64 / (1u32 << RADIUS_BITS) as f64;
    Fx::normal(1.0 + fraction, -((word >> RADIUS_EXPONENT_SHIFT) as i32))
}

/// Mirrors `BlaTable::lookup`: runs start one past a multiple of their stride.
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

pub fn orbit_values(orbit: &ReferenceOrbit) -> Vec<Cx> {
    orbit.values.iter().map(Cx::from_orbit).collect()
}

/// `(|z|², iterations)` for the pixel `δc = d·2^k0`, where `z` is [`orbit_values`] of `orbit`.
#[allow(clippy::too_many_arguments)]
pub fn iterate(
    orbit: &ReferenceOrbit,
    z: &[Cx],
    table: &LaTable,
    model: &Model,
    d: [f32; 2],
    k0: i32,
    max_iterations: usize,
    bailout: f32,
    tally: &mut Tally,
) -> (f64, usize) {
    let len = z.len();
    if len < 2 {
        tally.iterations += max_iterations as u64;
        return (0.0, max_iterations);
    }
    if tally.la_by_stage.len() < table.stages.len() {
        tally.la_by_stage.resize(table.stages.len(), 0);
    }
    let r: fn(f64) -> f64 = if model.f32 { round24 } else { std::convert::identity };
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

    while n < max_iterations {
        let max_stride = (max_iterations - n).min(len - 1 - m);
        // `∂z_out/∂z_in`, for the interior check.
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
