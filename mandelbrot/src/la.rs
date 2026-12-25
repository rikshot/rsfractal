//! Linear approximation (LAv2, as in Imagina and FractalShark) for the perturbation loops.
//!
//! A row maps the correction at one reference index to a later one: `δ_b = A·p + B·δc` with `p = δ_a·(2·Z_a + δ_a)`,
//! valid while `‖p‖∞ < T` and `‖δc‖∞ < T_c`. Unlike a BLA run, it can start where `Z_a` is near zero.

use bytemuck::{Pod, Zeroable};

use crate::float::{chebyshev, cmul_flushed, frexp_exponent};
use crate::perturbation::{OrbitValue, rescaled_sum, step_terms};
use crate::wide::{Cx, Fx};

pub mod model;

/// A stored bound must never round up.
fn truncate24(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !((1 << (52 - 23)) - 1))
}

/// `log2` of the relative size of the squares dropped: f32's unit roundoff.
const LA_SCALE_LOG2: i32 = -24;

#[derive(Clone, Copy, Debug)]
pub struct LaOptions {
    pub scale_log2: i32,
    /// A span of `ρ` is cut into blocks of `ρ^(1/round(log2(ρ)/root))`. Imagina uses 4, FractalShark 2.
    pub root: f64,
    /// Keep the second half's `T_c` in a composite, which Imagina and FractalShark drop.
    pub restore_tc: bool,
}

impl Default for LaOptions {
    fn default() -> Self {
        Self {
            scale_log2: LA_SCALE_LOG2,
            root: 4.0,
            restore_tc: true,
        }
    }
}

fn block_length(ratio: f64, root: f64) -> usize {
    let nth = (ratio.log2() / root).round().max(1.0);
    (ratio.powf(1.0 / nth).round() as usize).max(2)
}

pub(crate) const NONE: u32 = u32::MAX;

/// A row under construction.
#[derive(Clone, Copy, Debug)]
struct Acc {
    a: Cx,
    b: Cx,
    t: Fx,
    tc: Fx,
    /// Smallest `‖Z‖∞` stepped through, excluding the first.
    min_mag: Fx,
    start: usize,
    len: usize,
}

/// Near-return threshold in stage 0, relative to the smallest `|Z|` so far.
const STEP_RETURN_LOG2: i32 = -6;
/// The same for composites and at the next row's start.
const RETURN_LOG2: i32 = -3;
/// In units. Longer spans are cut to [`block_length`].
const LONGEST_BLOCK: usize = 64;
/// `climb` in `perturbation.wgsl` hard-codes this.
const MAX_STAGES: usize = 64;

impl Acc {
    /// One step, which is exact: `δ_{a+1} = p + δc`.
    fn seed(start: usize) -> Self {
        Self {
            a: Cx::ONE,
            b: Cx::ONE,
            t: Fx::ONE,
            tc: Fx::ONE,
            min_mag: Fx::new(4.0),
            start,
            len: 1,
        }
    }

    /// Extends the row through `z`. The flag is whether `z` is a near-return.
    fn step(&self, z: Cx, scale: Fx) -> (Self, bool) {
        let mz = z.cheb();
        let min_mag = self.min_mag.min(mz);
        let twice = z.scale(1);
        let row = Self {
            t: self.t.min(mz / self.a.cheb() * scale),
            tc: self.tc.min(mz / self.b.cheb() * scale),
            a: twice * self.a,
            b: twice * self.b + Cx::ONE,
            min_mag,
            len: self.len + 1,
            ..*self
        };
        (row, min_mag.lt(self.min_mag.scale(STEP_RETURN_LOG2)))
    }

    /// This row followed by `y`, which starts at `z`. The flag is whether `z` is a near-return. `y`'s `δ²` term is
    /// dropped, so the bounds also keep `δ` there below `scale·|z|`.
    fn composite(&self, y: &Self, z: Cx, scale: Fx, restore_tc: bool) -> (Self, bool) {
        let mz = z.cheb();
        let twice = z.scale(1);
        let a = twice * self.a;
        let b = twice * self.b;
        let mut tc = self.tc.min(mz / self.b.cheb() * scale).min(y.t / b.cheb());
        if restore_tc {
            tc = tc.min(y.tc);
        }
        let reached = mz.min(self.min_mag);
        let row = Self {
            t: self.t.min(mz / self.a.cheb() * scale).min(y.t / a.cheb()),
            tc,
            a: a * y.a,
            b: b * y.a + y.b,
            min_mag: reached.min(y.min_mag),
            len: self.len + y.len,
            ..*self
        };
        (row, reached.lt(self.min_mag.scale(RETURN_LOG2)))
    }

    fn returns_at(&self, z: Cx) -> bool {
        z.cheb().lt(self.min_mag.scale(RETURN_LOG2))
    }
}

/// Stage 0, and whether to build another. Marks near-returns in `returns`. Imagina's `CreateLAFromOrbit`.
fn first_stage(n: usize, z: &impl Fn(usize) -> Cx, options: &LaOptions, returns: &mut [bool]) -> (Vec<Acc>, bool) {
    let scale = Fx::ONE.scale(options.scale_log2);
    let seed_step = |i: usize| Acc::seed(i).step(z(i + 1), scale).0;
    let mut rows = Vec::new();

    // The first near-return sets the period.
    let mut row = seed_step(0);
    let mut i = 2;
    let mut period = 0;
    while i < n {
        let (next, returned) = row.step(z(i), scale);
        if returned {
            period = i;
            returns[i] = true;
            rows.push(row);
            if i + 1 < n {
                row = seed_step(i);
                i += 2;
            } else {
                row = Acc::seed(i);
                i += 1;
            }
            break;
        }
        row = next;
        i += 1;
    }

    let span = if period == 0 {
        if n <= LONGEST_BLOCK {
            rows.push(row);
            return (rows, false);
        }
        row = seed_step(0);
        i = 2;
        block_length(n as f64, options.root)
    } else if period > LONGEST_BLOCK {
        rows.clear();
        row = seed_step(0);
        i = 2;
        block_length(period as f64, options.root)
    } else {
        period
    };

    // Invariant: `i == row.start + row.len`.
    while i < n {
        let (next, returned) = row.step(z(i), scale);
        returns[i] |= returned;
        if returned || row.len >= span {
            rows.push(row);
            if i + 1 >= n || next.returns_at(z(i + 1)) {
                row = Acc::seed(i);
            } else {
                row = seed_step(i);
                i += 1;
            }
        } else {
            row = next;
        }
        i += 1;
    }
    rows.push(row);
    (rows, true)
}

/// The stage above `prev`, and whether to build another. Imagina's `CreateNewLAStage`.
fn next_stage(prev: &[Acc], n: usize, z: &impl Fn(usize) -> Cx, options: &LaOptions) -> Option<(Vec<Acc>, bool)> {
    let count = prev.len();
    if count < 2 {
        return None;
    }
    let scale = Fx::ONE.scale(options.scale_log2);
    let join = |x: &Acc, y: &Acc| x.composite(y, z(y.start), scale, options.restore_tc);
    let pair = |j: usize| join(&prev[j], &prev[j + 1]).0;
    let mut rows = Vec::new();

    let mut row = pair(0);
    let mut j = 2;
    let mut period = 0;
    while j < count {
        let (next, returned) = join(&row, &prev[j]);
        if returned {
            if prev[j].t.is_zero() {
                // Imagina stops the scan here, but without a period the rows would not tile the orbit.
                return None;
            }
            period = row.len;
            rows.push(row);
            if j + 1 >= count || next.returns_at(z(prev[j + 1].start)) {
                row = prev[j];
                j += 1;
            } else {
                row = pair(j);
                j += 2;
            }
            break;
        }
        row = next;
        j += 1;
    }

    let unit = prev[0].len;
    let span = if period == 0 {
        if n / unit <= LONGEST_BLOCK {
            rows.push(row);
            return Some((rows, false));
        }
        row = pair(0);
        j = 2;
        unit * block_length(n as f64 / unit as f64, options.root)
    } else if period > unit * LONGEST_BLOCK {
        rows.clear();
        row = pair(0);
        j = 2;
        unit * block_length(period as f64 / unit as f64, options.root)
    } else {
        period
    };

    while j < count {
        let (next, returned) = join(&row, &prev[j]);
        if returned || row.len >= span {
            rows.push(row);
            if j + 1 >= count || next.returns_at(z(prev[j + 1].start)) {
                row = prev[j];
            } else {
                row = pair(j);
                j += 1;
            }
        } else {
            row = next;
        }
        j += 1;
    }
    rows.push(row);
    Some((rows, true))
}

/// The rows of every stage, and which indices stage 0 found near-returns at.
fn build_stages(len: usize, z: &impl Fn(usize) -> Cx, options: &LaOptions) -> (Vec<Vec<Acc>>, Vec<bool>) {
    let mut returns = vec![false; len];
    if len < 3 {
        return (Vec::new(), returns);
    }
    let n = len - 1;
    let (rows, mut more) = first_stage(n, z, options, &mut returns);
    // The loops rebase at the orbit's end, so it counts as a return.
    returns[n] = true;
    let mut stages = vec![rows];
    while more && stages.len() < MAX_STAGES {
        match next_stage(&stages[stages.len() - 1], n, z, options) {
            Some((rows, again)) if rows.len() < stages[stages.len() - 1].len() => {
                stages.push(rows);
                more = again;
            }
            _ => break,
        }
    }
    (stages, returns)
}

/// The layout must match `Row` in `perturbation.wgsl`. `T` and `T_c` have mantissas in `[½, 1)`; zero admits nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PackedRow {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub a_exp: i32,
    pub b_exp: i32,
    pub t: f32,
    pub t_exp: i32,
    pub tc: f32,
    pub tc_exp: i32,
    pub len: u32,
    /// The row one stage up with the same start, or [`NONE`]. If this row fails, so does that one.
    pub coarser: u32,
}

fn pack_complex(c: Cx) -> ([f32; 2], i32) {
    ([c.re as f32, c.im as f32], c.e)
}

fn pack_bound(t: Fx) -> (f32, i32) {
    if t.is_zero() {
        (0.0, 0)
    } else {
        (truncate24(t.m / 2.0) as f32, t.e + 1)
    }
}

impl PackedRow {
    fn of(acc: &Acc) -> Self {
        let ((a, a_exp), (b, b_exp)) = (pack_complex(acc.a), pack_complex(acc.b));
        let ((t, t_exp), (tc, tc_exp)) = (pack_bound(acc.t), pack_bound(acc.tc));
        Self {
            a,
            b,
            a_exp,
            b_exp,
            t,
            t_exp,
            tc,
            tc_exp,
            len: acc.len as u32,
            coarser: NONE,
        }
    }

    pub fn a(&self) -> Cx {
        Cx::normal(self.a[0] as f64, self.a[1] as f64, self.a_exp)
    }

    pub fn b(&self) -> Cx {
        Cx::normal(self.b[0] as f64, self.b[1] as f64, self.b_exp)
    }

    pub fn t(&self) -> Fx {
        Fx::normal(self.t as f64, self.t_exp)
    }

    pub fn tc(&self) -> Fx {
        Fx::normal(self.tc as f64, self.tc_exp)
    }
}

/// Shorter rows are dropped: a row costs as much as two to three BLA passes.
pub(crate) const MIN_ROW: usize = 8;

/// The kept rows of every stage, stage 0 first.
#[derive(Clone, Debug, Default)]
pub struct LaTable {
    pub rows: Vec<PackedRow>,
    /// Ranges of `rows`.
    pub stages: Vec<std::ops::Range<usize>>,
    pub starts: Starts,
}

/// A bitmap of the indices where a climb may start. An index's rank among the set bits is its position in `first`.
#[derive(Clone, Debug, Default)]
pub struct Starts {
    bits: Vec<u64>,
    /// Set bits before each word.
    ranks: Vec<u32>,
    first: Vec<u32>,
    /// For each word, the first start in or after it, or `u32::MAX`.
    after: Vec<u32>,
}

impl Starts {
    /// `starts` holds `(index, first row)` in increasing order.
    fn new(len: usize, starts: &[(usize, u32)]) -> Self {
        let mut bits = vec![0u64; len.div_ceil(64)];
        for &(index, _) in starts {
            bits[index >> 6] |= 1 << (index & 63);
        }
        let mut ranks = Vec::with_capacity(bits.len());
        let mut count = 0;
        for word in &bits {
            ranks.push(count);
            count += word.count_ones();
        }
        let mut after = vec![u32::MAX; bits.len()];
        let mut next = u32::MAX;
        for (i, word) in bits.iter().enumerate().rev() {
            if *word != 0 {
                next = (i * 64) as u32 + word.trailing_zeros();
            }
            after[i] = next;
        }
        Self {
            bits,
            ranks,
            first: starts.iter().map(|&(_, row)| row).collect(),
            after,
        }
    }

    /// `u32::MAX` if there is none.
    #[inline(always)]
    pub fn next(&self, from: usize) -> usize {
        let word = from >> 6;
        let Some(&bits) = self.bits.get(word) else {
            return u32::MAX as usize;
        };
        let above = bits & (!0u64 << (from & 63));
        if above != 0 {
            (word << 6) + above.trailing_zeros() as usize
        } else {
            self.after.get(word + 1).map_or(u32::MAX, |&next| next) as usize
        }
    }

    #[inline(always)]
    pub fn at(&self, index: usize) -> u32 {
        let Some(&word) = self.bits.get(index >> 6) else {
            return NONE;
        };
        let bit = 1u64 << (index & 63);
        if word & bit == 0 {
            return NONE;
        }
        self.first[(self.ranks[index >> 6] + (word & (bit - 1)).count_ones()) as usize]
    }

    /// `[low bits, high bits, rank, 0]` for every 64 indices, then the first rows. Must match `la_start` in
    /// `perturbation.wgsl`.
    pub fn packed(&self) -> Vec<[u32; 4]> {
        let words = self.bits.iter().zip(&self.ranks);
        let mut packed: Vec<_> = words
            .map(|(&bits, &rank)| [bits as u32, (bits >> 32) as u32, rank, 0])
            .collect();
        packed.extend(self.first.chunks(4).map(|rows| {
            let mut four = [NONE; 4];
            four[..rows.len()].copy_from_slice(rows);
            four
        }));
        packed
    }

    pub fn words(&self) -> usize {
        self.bits.len()
    }

    pub fn bytes(&self) -> usize {
        self.bits.len() * 8 + (self.ranks.len() + self.after.len() + self.first.len()) * 4
    }
}

impl LaTable {
    pub fn build(values: &[OrbitValue], options: &LaOptions) -> Self {
        let z = |i: usize| Cx::from_orbit(&values[i]);
        let (stages, returns) = build_stages(values.len(), &z, options);
        if stages.is_empty() {
            return Self::default();
        }

        // A climb starts only at a near-return, or at zero if the row ends at one. Elsewhere BLA runs reach as far,
        // and taking a row would break the loop's alignment with them.
        let mut table = Self::default();
        let mut first = Vec::new();
        let mut below = vec![NONE; values.len()];
        for accs in &stages {
            let base = table.rows.len();
            for acc in accs {
                let row = table.rows.len() as u32;
                let crosses = returns[acc.start] || (acc.start == 0 && returns[acc.len]);
                if below[acc.start] != NONE {
                    table.rows[below[acc.start] as usize].coarser = row;
                } else if acc.len >= MIN_ROW && crosses {
                    first.push((acc.start, row));
                } else {
                    continue;
                }
                below[acc.start] = row;
                table.rows.push(PackedRow::of(acc));
            }
            table.stages.push(base..table.rows.len());
        }
        first.sort_unstable();
        table.starts = Starts::new(values.len(), &first);
        table.rows.shrink_to_fit();
        table
    }

    pub fn bytes(&self) -> usize {
        self.rows.len() * std::mem::size_of::<PackedRow>() + self.starts.bytes()
    }

    /// The longest row that applies at index `m` to the correction `w·2^k`, for `δc = d0·2^k0` with `dc` its
    /// [`size_of`]. Must match `climb` in `perturbation.wgsl`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pass(
        &self,
        z: &OrbitValue,
        m: usize,
        (w, k): ([f32; 2], i32),
        (d0, k0): ([f32; 2], i32),
        dc: (i32, u32),
        max_stride: usize,
        longer_than: usize,
    ) -> Climb {
        let start = self.starts.at(m);
        if start == NONE {
            return Climb::NoRow;
        }
        // These don't need `p`, so test them first: near an escaping reference they usually fail.
        let first = &self.rows[start as usize];
        if first.len as usize > max_stride || !below(dc, first.tc, first.tc_exp) {
            return Climb::Failed;
        }
        let (p, kp) = rescaled_sum(step_terms(z, w, k), k);
        let size = size_of(p, kp);
        let mut found = None;
        let mut row = start;
        for _ in 0..self.stages.len() {
            let candidate = &self.rows[row as usize];
            if candidate.len as usize > max_stride
                || !below(dc, candidate.tc, candidate.tc_exp)
                || !below(size, candidate.t, candidate.t_exp)
            {
                break;
            }
            found = Some(candidate);
            row = candidate.coarser;
            if row == NONE {
                break;
            }
        }
        match found {
            None => Climb::Failed,
            Some(row) if (row.len as usize) < longer_than => Climb::Shorter,
            Some(row) => {
                let ap = cmul_flushed(row.a, p);
                let bd = cmul_flushed(row.b, d0);
                let (w, k) = rescaled_sum([(ap, row.a_exp + kp), (bd, row.b_exp + k0)], k);
                Climb::Taken(RowPass {
                    stride: row.len as usize,
                    w,
                    k,
                    a: row.a,
                    a_exp: row.a_exp,
                    b: row.b,
                    b_exp: row.b_exp,
                })
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Climb {
    NoRow,
    /// No row there applies.
    Failed,
    /// A row applies, but is shorter than `longer_than`.
    Shorter,
    Taken(RowPass),
}

/// The new correction `w·2^k`, and the row's coefficients.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowPass {
    pub stride: usize,
    pub w: [f32; 2],
    pub k: i32,
    pub a: [f32; 2],
    pub a_exp: i32,
    pub b: [f32; 2],
    pub b_exp: i32,
}

/// The table a loop takes rows from, or `()` for none, so that a loop without one compiles to plain code.
pub(crate) trait Linear: Copy {
    const ON: bool;
    fn table(&self) -> &LaTable;
}

impl Linear for () {
    const ON: bool = false;
    fn table(&self) -> &LaTable {
        unreachable!("a loop without a table asks for none")
    }
}

impl Linear for &LaTable {
    const ON: bool = true;
    #[inline(always)]
    fn table(&self) -> &LaTable {
        self
    }
}

/// `‖v‖∞·2^e` as `(exponent, mantissa bits)`.
#[inline(always)]
pub(crate) fn size_of(v: [f32; 2], e: i32) -> (i32, u32) {
    let largest = chebyshev(v[0], v[1]);
    if largest == 0.0 {
        (i32::MIN, 0)
    } else {
        (frexp_exponent(largest) + e, largest.to_bits() & 0x7F_FFFF)
    }
}

/// Whether `size < t·2^t_exp`, for `t` zero or in `[½, 1)`.
#[inline(always)]
fn below((e, mantissa): (i32, u32), t: f32, t_exp: i32) -> bool {
    t != 0.0 && (e < t_exp || (e == t_exp && mantissa < (t.to_bits() & 0x7F_FFFF)))
}

/// The factor on `∂z/∂z₁` across a row: `A·2·z`.
#[inline(always)]
pub(crate) fn row_factor(row: &RowPass, (twice_z, twice_e): ([f32; 2], i32)) -> ([f32; 2], i32) {
    (cmul_flushed(row.a, twice_z), row.a_exp + twice_e)
}

#[cfg(test)]
mod tests {
    use super::model::{Model, Tally, iterate, orbit_values, stage_of};
    use super::*;
    use crate::mandelbrot::{Mandelbrot, pixel_centre};
    use crate::nucleus::nucleus;
    use crate::perturbation::{
        LoopTally, ReferenceOrbit, complex_from_f64, compute_reference_orbit, tally_perturbation, test_orbit_f64,
    };
    use crate::testing::{RABBIT, close, distance_errors, orbit_of, ready, state, tabled};

    fn stages_of(values: &[OrbitValue], options: &LaOptions) -> (Vec<Vec<Acc>>, Vec<bool>) {
        build_stages(values.len(), &|i| Cx::from_orbit(&values[i]), options)
    }

    #[test]
    fn a_stored_bound_only_shrinks() {
        assert_eq!(truncate24(1.0 + 0.99 * f32::EPSILON as f64), 1.0);
        assert_eq!(truncate24(1.5), 1.5);
    }

    /// The worked example at `c = -1/2` from FractalShark's notes.
    #[test]
    fn the_worked_map_at_minus_one_half() {
        let z = [-0.5, -0.25, -7.0 / 16.0, -79.0 / 256.0].map(|re| Cx::new(re, 0.0));
        let scale = Fx::ONE.scale(-24);
        let mut row = Acc::seed(1);
        for &zi in &z[1..] {
            row = row.step(zi, scale).0;
        }
        assert_eq!(row.a.to_f64(), [-553.0 / 2048.0, 0.0]);
        assert_eq!(row.b.to_f64(), [1337.0 / 2048.0, 0.0]);
        assert_eq!(row.t, scale.scale(-2));
        assert_eq!(row.tc, scale.scale(-2));
        assert_eq!(row.len, 4);

        let first = Acc::seed(1).step(z[1], scale).0;
        let second = Acc::seed(3).step(z[3], scale).0;
        assert_eq!(first.a.to_f64(), [-0.5, 0.0]);
        assert_eq!(first.b.to_f64(), [0.5, 0.0]);
        assert_eq!(second.a.to_f64(), [-79.0 / 128.0, 0.0]);
        assert_eq!(second.b.to_f64(), [49.0 / 128.0, 0.0]);
        let (joined, _) = first.composite(&second, z[2], scale, true);
        assert_eq!(joined.a.to_f64(), [-553.0 / 2048.0, 0.0]);
        assert_eq!(joined.b.to_f64(), [1337.0 / 2048.0, 0.0]);
        assert_eq!(joined.len, 4);
    }

    #[test]
    fn restoring_the_second_halfs_c_bound_only_tightens() {
        let scale = Fx::ONE.scale(-24);
        let x = Acc::seed(0).step(Cx::new(0.5, 0.0), scale).0;
        let y = Acc {
            tc: Fx::ONE.scale(-60),
            ..Acc::seed(2).step(Cx::new(0.25, 0.1), scale).0
        };
        let (dropped, _) = x.composite(&y, Cx::new(0.3, 0.2), scale, false);
        let (kept, _) = x.composite(&y, Cx::new(0.3, 0.2), scale, true);
        assert!(kept.tc.lt(dropped.tc));
        assert_eq!(kept.tc, Fx::ONE.scale(-60));
        assert_eq!(kept.t, dropped.t);
    }

    fn assert_well_formed(values: &[OrbitValue]) {
        let len = values.len();
        let (stages, returns) = stages_of(values, &LaOptions::default());
        let table = LaTable::build(values, &LaOptions::default());
        assert!(!stages.is_empty());
        let mut from = std::collections::HashMap::new();
        for (s, accs) in stages.iter().enumerate() {
            for acc in accs {
                if acc.len >= MIN_ROW && (returns[acc.start] || (acc.start == 0 && returns[acc.len])) {
                    from.entry(acc.start).or_insert(s);
                }
            }
        }
        let mut starts = vec![Vec::new(); stages.len()];
        for (s, accs) in stages.iter().enumerate() {
            let mut at = 0;
            for acc in accs {
                assert_eq!(acc.start, at, "stage {s}");
                assert!(acc.len >= 1);
                at += acc.len;
                if from.get(&acc.start).is_some_and(|&first| s >= first) {
                    starts[s].push(acc.start);
                }
            }
            assert_eq!(at, len - 1, "stage {s} ends at the orbit's end");
            if s > 0 {
                assert!(accs.len() < stages[s - 1].len());
            }
            assert_eq!(table.stages[s].len(), starts[s].len());
        }
        assert_eq!(table.starts.first.len(), from.len());
        for i in 0..len + 70 {
            let next = table.starts.next(i);
            let expected = (i..len)
                .find(|&j| table.starts.at(j) != NONE)
                .unwrap_or(u32::MAX as usize);
            assert_eq!(next, expected, "the start after {i}");
        }
        let start_of = |row: usize| {
            let s = stage_of(&table, row);
            starts[s][row - table.stages[s].start]
        };
        for (i, row) in table.rows.iter().enumerate() {
            assert!(row.len as usize >= MIN_ROW);
            if row.coarser != NONE {
                let up = &table.rows[row.coarser as usize];
                assert_eq!(start_of(row.coarser as usize), start_of(i));
                assert_eq!(stage_of(&table, row.coarser as usize), stage_of(&table, i) + 1);
                assert!(up.len >= row.len);
                assert!(!row.t().lt(up.t()) && !row.tc().lt(up.tc()));
            }
        }
        for i in 0..len + 70 {
            let r = table.starts.at(i);
            if r != NONE {
                assert_eq!(start_of(r as usize), i);
                let end = i + table.rows[r as usize].len as usize;
                assert!(returns[i] || (i == 0 && returns[end]), "a climb from {i}");
            }
        }
        assert!(table.bytes() >= table.rows.len() * 48);
    }

    fn reference(c: (f64, f64), iterations: usize) -> ReferenceOrbit {
        compute_reference_orbit(&complex_from_f64(c.0, c.1, 64), iterations, 4.0, 0.0)
    }

    #[test]
    fn every_stage_tiles_the_orbit() {
        for (c, iterations) in [((-0.75, 0.1), 500), ((0.3, 0.0), 40), (RABBIT, 3000)] {
            assert_well_formed(&reference(c, iterations).values);
        }
        assert!(
            LaTable::build(&orbit_of([0.1, 0.0], 1), &LaOptions::default())
                .rows
                .is_empty()
        );
    }

    #[test]
    fn a_nucleus_cuts_its_rows_at_every_period() {
        let orbit = reference(RABBIT, 3000);
        let (stages, _) = stages_of(&orbit.values, &LaOptions::default());
        assert!(stages[0].iter().take(50).all(|row| row.start % 3 == 0 && row.len == 3));
        // Rows of 3 are too short to keep, and an exact cycle this short gets no table.
        let table = LaTable::build(&orbit.values, &LaOptions::default());
        assert!(table.stages[0].is_empty());
        assert!(orbit.la_table().rows.is_empty() && orbit.la_table().stages.is_empty());
    }

    #[test]
    fn a_long_orbit_without_returns_is_cut_into_blocks() {
        let orbit = reference((-0.75, 0.001), 5000);
        assert!(orbit.values.len() > 65);
        assert_well_formed(&orbit.values);
        let (stages, _) = stages_of(&orbit.values, &LaOptions::default());
        let rows = stages[0].len();
        assert!(rows > 1 && stages[0][0].len > 8, "{rows} rows of {}", stages[0][0].len);
        // Only a climb from zero over the whole orbit is possible.
        let table = LaTable::build(&orbit.values, &LaOptions::default());
        assert!(table.starts.first.len() <= 1 && table.stages[0].is_empty());
        let options = LaOptions {
            root: 2.0,
            ..LaOptions::default()
        };
        let (shorter, _) = stages_of(&orbit.values, &options);
        assert!(shorter[0].len() > rows);
    }

    #[test]
    fn the_table_does_not_depend_on_the_view() {
        let c = complex_from_f64(-0.75, 0.1, 64);
        let narrow = compute_reference_orbit(&c, 500, 4.0, 1e-12);
        let wide = compute_reference_orbit(&c, 500, 4.0, 1e-3);
        let a = LaTable::build(&narrow.values, &LaOptions::default());
        let b = LaTable::build(&wide.values, &LaOptions::default());
        assert_eq!(a.rows.len(), b.rows.len());
        assert!(
            a.rows
                .iter()
                .zip(&b.rows)
                .all(|(x, y)| x.a == y.a && x.t == y.t && x.tc == y.tc)
        );
    }

    #[test]
    fn block_lengths_are_roots_of_the_span() {
        assert_eq!(block_length(396.0, 4.0), 20);
        assert_eq!(block_length(39600.0, 4.0), 14);
        assert_eq!(block_length(81.0, 4.0), 9);
        assert_eq!(block_length(81.0, 2.0), 4);
        assert_eq!(block_length(3.0, 4.0), 3);
    }

    #[test]
    fn a_row_matches_exact_perturbation() {
        let orbit = reference((-0.75, 0.001), 5000);
        let z = orbit_values(&orbit);
        let (stages, _) = stages_of(&orbit.values, &LaOptions::default());
        let mut checked = 0;
        for row in stages.iter().flatten().filter(|row| row.len > 4).step_by(7).take(40) {
            let start = row.start;
            let dc = Cx::new(0.3, 0.2) * Cx::new(row.tc.to_f64() / 64.0, 0.0);
            let d0 = Cx::new(0.1, -0.05) * Cx::new(row.t.to_f64() / 64.0, 0.0);
            let p = z[start].scale(1) * d0 + d0 * d0;
            if !p.cheb().lt(row.t) {
                continue;
            }
            let approx = row.a * p + row.b * dc;
            let mut exact = d0;
            for &zm in &z[start..start + row.len] {
                exact = zm.scale(1) * exact + exact * exact + dc;
            }
            assert!(close(approx, exact.to_f64(), 1e-5), "row at {start} of {}", row.len);
            checked += 1;
        }
        assert!(checked > 10);
    }

    #[test]
    fn every_model_matches_direct_iteration() {
        let (centre, max_iterations, bailout) = ([-0.7436, 0.1318], 2000, 4.0f32);
        let c = complex_from_f64(centre[0], centre[1], 64);
        let orbit = compute_reference_orbit(&c, max_iterations, bailout, 2e-6);
        let z = orbit_values(&orbit);
        let table = LaTable::build(&orbit.values, &LaOptions::default());
        let models = [
            Model::BLA,
            Model::LA,
            Model {
                f32: false,
                ..Model::LA
            },
            Model {
                latch: false,
                min_len: 1,
                ..Model::LA
            },
            Model {
                bla: false,
                ..Model::LA
            },
            Model {
                la: false,
                bla: false,
                f32: false,
                ..Model::LA
            },
        ];
        let mut tallies = vec![Tally::default(); models.len()];
        let mut matched = vec![0; models.len()];
        let k0 = -20;
        let pixels = 24;
        for i in 0..pixels {
            for j in 0..pixels {
                let d = [
                    (i as f32 / pixels as f32 - 0.5) * 2.0,
                    (j as f32 / pixels as f32 - 0.5) * 2.0,
                ];
                let offset = [d[0] as f64 * 2f64.powi(k0), d[1] as f64 * 2f64.powi(k0)];
                let c = [centre[0] + offset[0], centre[1] + offset[1]];
                let truth = test_orbit_f64(c[0], c[1], max_iterations, bailout as f64);
                for (k, model) in models.iter().enumerate() {
                    let (_, n) = iterate(
                        &orbit,
                        &z,
                        &table,
                        model,
                        d,
                        k0,
                        max_iterations,
                        bailout,
                        &mut tallies[k],
                    );
                    matched[k] += (n == truth) as usize;
                }
            }
        }
        for (k, model) in models.iter().enumerate() {
            // Chaotic pixels may differ.
            assert!(
                matched[k] * 100 >= pixels * pixels * 97,
                "{model:?}: {} of {}",
                matched[k],
                pixels * pixels
            );
        }
        assert!(tallies[1].la_rows > 0);
        assert!(tallies[1].passes < tallies[0].passes);
        assert!(tallies[3].la_tests >= tallies[1].la_tests);
        assert_eq!(tallies[5].bla_runs + tallies[5].la_rows, 0);
        let mut sum = Tally::default();
        sum.add(&tallies[0]);
        sum.add(&tallies[1]);
        assert_eq!(sum.passes, tallies[0].passes + tallies[1].passes);
        assert_eq!(sum.la_by_stage.len(), table.stages.len());
    }

    #[test]
    fn the_longer_of_a_row_and_a_run_is_taken() {
        let c = complex_from_f64(-0.75, 0.001, 64);
        let orbit = compute_reference_orbit(&c, 5000, 4.0, 1e-18);
        let z = orbit_values(&orbit);
        // Allow climbs from every long row, not just at near-returns.
        let mut table = LaTable::build(&orbit.values, &LaOptions::default());
        let (stages, _) = stages_of(&orbit.values, &LaOptions::default());
        let long: Vec<&Acc> = stages[0].iter().filter(|acc| acc.len >= MIN_ROW).collect();
        table.rows = long.iter().map(|acc| PackedRow::of(acc)).collect();
        table.stages = std::iter::once(0..long.len()).collect();
        let first: Vec<(usize, u32)> = long.iter().enumerate().map(|(i, acc)| (acc.start, i as u32)).collect();
        table.starts = Starts::new(z.len(), &first);
        let first = Model {
            longest: false,
            ..Model::LA
        };
        // Further out, BLA's runs are longer than the rows that apply.
        let preferred = (-60..-8).step_by(2).any(|k0| {
            let (mut a, mut b) = (Tally::default(), Tally::default());
            let row_first = iterate(&orbit, &z, &table, &first, [0.3, 0.2], k0, 5000, 4.0, &mut a);
            let longest = iterate(&orbit, &z, &table, &Model::LA, [0.3, 0.2], k0, 5000, 4.0, &mut b);
            row_first.1 == longest.1 && b.bla_iterations > a.bla_iterations && b.passes <= a.passes
        });
        assert!(preferred);

        let m = (0..z.len()).find(|&m| table.starts.at(m) != NONE).unwrap();
        let (w, d) = (([0.0f32, 0.0], -64), ([0.3f32, 0.2], -64));
        let pass = |w, d: ([f32; 2], i32), longer_than| {
            table.pass(&orbit.values[m], m, w, d, size_of(d.0, d.1), 5000, longer_than)
        };
        assert!(matches!(pass(w, d, 1), Climb::Taken(row) if row.stride >= MIN_ROW));
        assert!(matches!(pass(w, d, 100_000), Climb::Shorter));
        assert!(matches!(pass(w, ([0.3, 0.2], 10), 1), Climb::Failed));
        assert!(matches!(
            table.pass(&orbit.values[m + 1], m + 1, w, d, size_of(d.0, d.1), 5000, 1),
            Climb::NoRow
        ));

        let picky = Model { min_len: 1000, ..first };
        let mut tally = Tally::default();
        iterate(&orbit, &z, &table, &picky, [0.3, 0.2], -40, 5000, 4.0, &mut tally);
        assert!(tally.short > 0 && tally.la_rows == 0, "{tally:?}");
    }

    #[test]
    fn the_interior_check_settles_pixels_inside() {
        let c = complex_from_f64(-0.1, 0.05, 64);
        let orbit = compute_reference_orbit(&c, 5000, 4.0, 1e-6);
        assert!(orbit.watches_interior());
        let z = orbit_values(&orbit);
        let table = LaTable::build(&orbit.values, &LaOptions::default());
        for model in [Model::BLA, Model::LA] {
            let mut tally = Tally::default();
            let (norm, n) = iterate(&orbit, &z, &table, &model, [0.5, 0.25], -20, 5000, 4.0, &mut tally);
            assert_eq!((norm, n), (0.0, 5000));
            assert_eq!(tally.settled, 1, "{model:?}");
            assert!(tally.passes < 5000);
        }
    }

    #[test]
    fn an_orbit_too_short_draws_nothing() {
        let c = complex_from_f64(10.0, 0.0, 64);
        let orbit = compute_reference_orbit(&c, 100, 4.0, 1e-6);
        assert_eq!(orbit.values.len(), 2);
        let mut tally = Tally::default();
        let z = orbit_values(&orbit)[..1].to_vec();
        let table = LaTable::default();
        assert_eq!(
            iterate(&orbit, &z, &table, &Model::LA, [0.0, 0.0], 0, 100, 4.0, &mut tally),
            (0.0, 100)
        );
    }

    /// `minibrot60` is at 1e-60 and has period 81.
    #[test]
    fn beside_a_deep_minibrot_rows_are_a_period_long() {
        let (width, height) = (32, 18);
        let m = ready("minibrot60", width, height);
        let orbit = m.active_orbit().unwrap();
        let z = orbit_values(orbit);
        assert_well_formed(&orbit.values);
        let (stages, _) = stages_of(&orbit.values, &LaOptions::default());
        let periods = &stages[1];
        assert!(periods.len() > 50);
        assert!(
            periods[..periods.len() - 1]
                .iter()
                .all(|row| row.len == 81 && row.start % 81 == 0)
        );
        let table = orbit.la_table();
        let basis = m.perturbation_basis();
        let (max_iterations, bailout) = (m.max_iterations, m.bailout);
        let (mut with, mut without, mut model) = (LoopTally::default(), LoopTally::default(), Tally::default());
        let (mut as_modelled, mut alike) = (0, 0);
        let pixels = width * height;
        for index in 0..pixels {
            let (x, y) = pixel_centre(index, width);
            let (d, k0) = (basis.at(x, y), basis.scale_exponent);
            let (_, tally) = tally_perturbation(orbit, d, k0, max_iterations, bailout, None, true);
            let rows = tally.iterations as usize;
            with = with.merge(&tally);
            let (_, plain) = tally_perturbation(orbit, d, k0, max_iterations, bailout, None, false);
            without = without.merge(&plain);
            let modelled = iterate(orbit, &z, table, &Model::LA, d, k0, max_iterations, bailout, &mut model).1;
            as_modelled += (rows == modelled) as usize;
            alike += ((rows >= max_iterations) == (plain.iterations as usize >= max_iterations)) as usize;
        }
        assert!(as_modelled * 100 >= pixels * 95, "{as_modelled} of {pixels}");
        assert!(alike * 100 >= pixels * 99, "{alike} of {pixels}");
        assert!(
            with.passes * 5 < without.passes,
            "{} against {}",
            with.passes,
            without.passes
        );
        let (rows, modelled) = (with.rows as f64, model.la_rows as f64);
        assert!((rows / modelled - 1.0).abs() < 0.02, "{rows} rows against {modelled}");
        assert!(with.row_iterations > with.iterations / 2);
    }

    /// At 3e-298 a row's `A` and `B` differ by hundreds of orders of magnitude.
    #[test]
    fn the_distance_through_rows_is_the_exact_loops_beside_a_deep_minibrot() {
        let (errors, tally) = distance_errors(&tabled("minibrot298", 48, 27), true, 5);
        assert!(tally.rows > 1000, "{}", tally.rows);
        assert!(errors.len() > 50, "{}", errors.len());
        let (median, worst) = (errors[errors.len() / 2], errors[errors.len() - 1]);
        assert!(median < 1e-3 && worst < 0.05, "median {median}, worst {worst}");
    }

    #[test]
    fn the_interior_watch_follows_the_rows() {
        let (width, height) = (24, 14);
        let mut m = state("minibrot60");
        m.set_resolution(width, height);
        m.set_zoom(128.0 * m.zoom.x);
        m.max_iterations = 20000;
        m.set_centre(nucleus(&m.centre(), 81).unwrap().c);
        m.update_perturbation_state();
        let orbit = m.active_orbit().unwrap().clone();
        let (re, im) = m.reference_offset();
        assert!(orbit.watches_interior() && re.hypot(im) < 1e-6 * m.zoom.x);
        let basis = m.perturbation_basis();
        let (mut with, mut without, mut alike, mut inside) = (LoopTally::default(), LoopTally::default(), 0, 0);
        for index in 0..width * height {
            let (x, y) = pixel_centre(index, width);
            let (d, k) = (basis.at(x, y), basis.scale_exponent);
            let (_, tally) = tally_perturbation(&orbit, d, k, m.max_iterations, m.bailout, None, true);
            let n = tally.iterations as usize;
            let (_, plain) = tally_perturbation(&orbit, d, k, m.max_iterations, m.bailout, None, false);
            alike += ((n >= m.max_iterations) == (plain.iterations as usize >= m.max_iterations)) as usize;
            inside += (n >= m.max_iterations) as usize;
            with = with.merge(&tally);
            without = without.merge(&plain);
        }
        assert!(alike * 100 >= width * height * 99, "{alike}");
        assert!(inside > 0 && with.rows > 0);
        assert!(
            with.passes * 3 < without.passes * 2,
            "{} against {}",
            with.passes,
            without.passes
        );
    }

    #[test]
    fn the_switch_is_on_unless_turned_off() {
        let mut m = state("minibrot60");
        assert!(m.linear_approximation);
        assert!(!serde_json::to_string(&m).unwrap().contains("linear_approximation"));
        m.set_resolution(32, 18);
        m.update_perturbation_state();
        m.keep_table();
        assert!(m.linear_table().is_some());
        let on = m.escape_data();
        m.linear_approximation = false;
        assert!(m.linear_table().is_none());
        let dump = serde_json::to_string(&m).unwrap();
        assert!(!Mandelbrot::load_state(&dump).unwrap().linear_approximation);
        let off = m.escape_data();
        let alike = off.iter().zip(&on).filter(|(a, b)| a.1 == b.1).count();
        assert!(alike * 100 >= off.len() * 90 && alike < off.len(), "{alike}");

        m.stripes.enabled = true;
        let plain = m.image(1);
        m.linear_approximation = true;
        assert!(m.linear_table().is_none());
        assert_eq!(m.image(1), plain);
    }
}
