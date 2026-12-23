//! Linear approximation v2 — Imagina's `HInfLA`, FractalShark's LAv2 — for
//! both renderers' perturbation loops, which take its rows where they pay
//! ([`crate::mandelbrot::Mandelbrot::linear_table`]).
//!
//! A row maps the correction at the start of a run of reference iterations to
//! the one at its end, `δ_b = A·p + B·δc`, where `p = δ_a·(2·Z_a + δ_a)` is the
//! *exact* first step without its `δc`. That one nonlinear step is what BLA
//! lacks: a BLA run cannot start at a near-return of the reference, where `Z_a`
//! is so small that the step's square term is the whole of it, so beside a
//! minibrot every period costs a run per power of two it spans plus the steps
//! around the return. Rows here start *at* the near-returns, found by the drop
//! of `|Z|` below its minimum so far, and the coarser stages compose the rows
//! below into blocks a period long, or many periods. The loop climbs from a
//! return only, where the runs cannot reach across ([`LaTable::build_from`]),
//! and takes a row where it is at least as long as the run there.
//!
//! A row holds while `‖p‖∞ < T` and `‖δc‖∞ < T_c`, the bounds below which every
//! square it drops stays under `2^-24` of the value it is dropped from.
//! Coefficients and bounds carry exponents of their own ([`Fx`], [`Cx`],
//! [`PackedRow`]).
//!
//! The table is built from the stored, f32-rounded orbit, as the BLA table is,
//! so a row linearises the reference the loops actually iterate. It depends on
//! the orbit alone — `T_c` is tested per pixel — so unlike the BLA table it
//! needs no rebuilding for a wider view, and is built once, the first time a
//! loop asks ([`ReferenceOrbit::la_table`]).
//!
//! [`model`] measures what the table does and costs, apart from the production
//! loop.

use crate::float::{chebyshev, cmul_flushed, frexp_exponent};
use crate::perturbation::{OrbitValue, rescaled_sum, step_terms};
use crate::wide::{Cx, Fx};

pub mod model;

/// `x` cut to 24 significant bits, toward zero: a bound stored as an f32
/// mantissa may only shrink.
fn truncate24(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !((1 << (52 - 23)) - 1))
}

/// The bound every dropped square is held under, relative to the value it is
/// dropped from: f32's unit roundoff, as for the BLA table.
const LA_SCALE_LOG2: i32 = -24;

/// How the table is cut. The defaults are Imagina's, but for `restore_tc`.
#[derive(Clone, Copy, Debug)]
pub struct LaOptions {
    /// `log2` of the scale on both thresholds.
    pub scale_log2: i32,
    /// The root a block length is taken as when no near-return cuts it,
    /// `ρ^(1/round(log2(ρ)/root))`: 4 in Imagina, 2 in FractalShark (shorter
    /// blocks, more of them).
    pub root: f64,
    /// Whether a composite keeps its second half's own `T_c`. Both sources drop
    /// it, which leaves the `B·δc` terms inside the second half unchecked.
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

/// The block length for a span of `ratio` units when no near-return cuts it.
fn block_length(ratio: f64, root: f64) -> usize {
    let nth = (ratio.log2() / root).round().max(1.0);
    (ratio.powf(1.0 / nth).round() as usize).max(2)
}

/// No row: the end of a `coarser` chain, or an orbit index no row starts at.
pub const NONE: u32 = u32::MAX;

/// A row under construction, and the record of a finished one.
#[derive(Clone, Copy, Debug)]
struct Acc {
    a: Cx,
    b: Cx,
    t: Fx,
    tc: Fx,
    /// The least `‖Z‖∞` the row has stepped through, its first `Z` aside:
    /// what a near-return is measured against.
    min_mag: Fx,
    start: usize,
    len: usize,
    /// The row of the stage below this one starts with; for stage 0, unused.
    finer: usize,
}

/// A near-return in a stage-0 scan: `|Z|` under `2^-6` of the least before it.
const STEP_RETURN_LOG2: i32 = -6;
/// A near-return in a composite, or at the next row's start: `2^-3`.
const RETURN_LOG2: i32 = -3;
/// A block longer than this many units is cut to [`block_length`] instead.
const LONGEST_BLOCK: usize = 64;
/// Stages beyond this are not built.
const MAX_STAGES: usize = 64;

impl Acc {
    /// The one-step row at `Z_start`: `δ_{a+1} = p + δc`, exactly.
    fn seed(start: usize) -> Self {
        Self {
            a: Cx::ONE,
            b: Cx::ONE,
            t: Fx::ONE,
            tc: Fx::ONE,
            min_mag: Fx::normal(4.0, 0),
            start,
            len: 1,
            finer: start,
        }
    }

    /// The row carried one step on, through `z`, the next reference value: and
    /// whether `z` is a near-return, which the row must stop short of.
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

    /// This row followed by `y`, which starts at `z`. The junction is
    /// linearised — `y`'s Prepare square is dropped — so the composite holds
    /// only where `δ` at the junction is under `2^-24·|z|`, and where `y`'s own
    /// bounds hold for the `p` and `δc` this row hands it.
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

    /// Whether `z` is a near-return measured against this row.
    fn returns_at(&self, z: Cx) -> bool {
        z.cheb().lt(self.min_mag.scale(RETURN_LOG2))
    }
}

/// Stage 0, stepped along the orbit `z` (`Z_0..=Z_n`): rows that tile `[0, n)`,
/// and whether a stage above is worth building. Imagina's `CreateLAFromOrbit`.
/// Marks in `returns` the indices it found near-returns at.
fn first_stage(z: &[Cx], options: &LaOptions, returns: &mut [bool]) -> (Vec<Acc>, bool) {
    let n = z.len() - 1;
    let scale = Fx::ONE.scale(options.scale_log2);
    let seed_step = |i: usize| Acc::seed(i).step(z[i + 1], scale).0;
    let mut rows = Vec::new();

    // The first near-return is the period the blocks are cut to.
    let mut row = seed_step(0);
    let mut i = 2;
    let mut period = 0;
    while i < n {
        let (next, returned) = row.step(z[i], scale);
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
            // Short and without a return: one row is the whole table.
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

    // Invariant: `i = row.start + row.len`, the next value to step through.
    while i < n {
        let (next, returned) = row.step(z[i], scale);
        returns[i] |= returned;
        if returned || row.len >= span {
            rows.push(row);
            if i + 1 >= n || next.returns_at(z[i + 1]) {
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

/// The stage above `prev`, composed from its rows as stage 0 was stepped from
/// the orbit; `None` where there is nothing to compose. Imagina's
/// `CreateNewLAStage`.
fn next_stage(prev: &[Acc], z: &[Cx], options: &LaOptions) -> Option<(Vec<Acc>, bool)> {
    let n = z.len() - 1;
    let count = prev.len();
    if count < 2 {
        return None;
    }
    let scale = Fx::ONE.scale(options.scale_log2);
    let join = |x: &Acc, y: &Acc| x.composite(y, z[y.start], scale, options.restore_tc);
    let alone = |j: usize| Acc { finer: j, ..prev[j] };
    let pair = |j: usize| Acc {
        finer: j,
        ..join(&prev[j], &prev[j + 1]).0
    };
    let mut rows = Vec::new();

    let mut row = pair(0);
    let mut j = 2;
    let mut period = 0;
    while j < count {
        let (next, returned) = join(&row, &prev[j]);
        if returned {
            if prev[j].t.is_zero() {
                // Imagina stops the scan here; with no period found, a block
                // of everything before it would not tile the orbit.
                return None;
            }
            period = row.len;
            rows.push(row);
            if j + 1 >= count || next.returns_at(z[prev[j + 1].start]) {
                row = alone(j);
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
            if j + 1 >= count || next.returns_at(z[prev[j + 1].start]) {
                row = alone(j);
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

/// Every stage's rows, stage 0 first, as they are built — each stage tiles
/// the orbit — and the indices stage 0 found near-returns at.
fn build_stages(z: &[Cx], options: &LaOptions) -> (Vec<Vec<Acc>>, Vec<bool>) {
    let mut returns = vec![false; z.len()];
    // The first scan steps through Z_1 and Z_2.
    if z.len() < 3 {
        return (Vec::new(), returns);
    }
    let (rows, mut more) = first_stage(z, options, &mut returns);
    // The orbit's end is where the loops rebase, as at a return: one period
    // of a nucleus is back at zero there.
    returns[z.len() - 1] = true;
    let mut stages = vec![rows];
    while more && stages.len() < MAX_STAGES {
        match next_stage(&stages[stages.len() - 1], z, options) {
            // A stage of as many rows as the one below is that stage again.
            Some((rows, again)) if rows.len() < stages[stages.len() - 1].len() => {
                stages.push(rows);
                more = again;
            }
            _ => break,
        }
    }
    (stages, returns)
}

/// One row of the table as both loops read it, 48 bytes: `A` and `B` as f32
/// mantissas over exponents of their own — near a return they differ by
/// hundreds of orders — and the bounds `T`, `T_c` as f32 mantissas in
/// `[½, 1)`, cut toward zero, over theirs. A bound of zero never admits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PackedRow {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub a_exp: i32,
    pub b_exp: i32,
    pub t: f32,
    pub t_exp: i32,
    pub tc: f32,
    pub tc_exp: i32,
    /// Iterations the row covers.
    pub len: u32,
    /// The row one stage up that starts here too, or [`NONE`]. Its bounds are
    /// never wider and its length never shorter, so a climb stops at the
    /// first row that fails.
    pub coarser: u32,
}

/// `c` as an f32 mantissa pair over an exponent.
fn pack_complex(c: Cx) -> ([f32; 2], i32) {
    ([c.re as f32, c.im as f32], c.e)
}

/// `t` as an f32 mantissa in `[½, 1)` over an exponent, cut toward zero.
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

    /// `A` as the measurement loop reads it.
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

/// Rows shorter than this are not kept. A row costs a loop pass about two to
/// three of the BLA's — a Prepare and a two-term evaluate on scales of their
/// own — so a shorter one does not pay for itself against the runs of 2 and
/// 4 BLA covers the same iterations with. The prototype measured it: rows of
/// 3 beside `deep_interior`'s period-3 cycle took 171 passes where BLA took
/// 449, which at that cost is no gain. Not keeping them is also what keeps the
/// table small beside a short cycle: at 2^22 iterations `deep_interior` had
/// 1.3M rows of 3, 152 MB.
pub const MIN_ROW: usize = 8;

/// The whole table: the kept rows of every stage back to back, stage 0 first.
#[derive(Clone, Debug, Default)]
pub struct LaTable {
    pub rows: Vec<PackedRow>,
    /// Each stage's kept rows, as a range of `rows`.
    pub stages: Vec<std::ops::Range<usize>>,
    /// Where a climb starts: the orbit indices it may start at, and at each
    /// the shortest row it tests first ([`Starts`]).
    pub starts: Starts,
}

/// The orbit indices a climb starts at, a bit each, with the count of those
/// before every word of 64: an index's first row is the `rank`-th of
/// `first`. A few percent of an orbit's indices are starts, so this is a
/// sixth of a word per index rather than one — at 2^22 iterations 0.8 MB
/// where a row index per entry was 16 MB — and its lookup is a load, a
/// mask and a population count, which a shader has too.
#[derive(Clone, Debug, Default)]
pub struct Starts {
    bits: Vec<u64>,
    ranks: Vec<u32>,
    first: Vec<u32>,
    /// Per word, the first start in it or after it, or `u32::MAX`: what lets
    /// the loop look for a start only where there is one.
    after: Vec<u32>,
}

impl Starts {
    /// From `(index, first row)` pairs in increasing order of index, over an
    /// orbit `len` long.
    pub fn new(len: usize, starts: &[(usize, u32)]) -> Self {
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

    /// The first start at or after `from`, or `u32::MAX` for none.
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

    /// The row a climb from `index` tests first, or [`NONE`].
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

    /// As the shader binds it, four words at a time: for every 64 indices
    /// their bits, low half first, the starts before them and a zero, and then
    /// every start's first row. `la_start` in `perturbation.wgsl` reads it as
    /// [`Self::at`] does.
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

    /// The words of 64 indices [`Self::packed`] begins with.
    pub fn words(&self) -> usize {
        self.bits.len()
    }

    pub fn len(&self) -> usize {
        self.first.len()
    }

    pub fn is_empty(&self) -> bool {
        self.first.is_empty()
    }

    /// Bytes it holds.
    pub fn bytes(&self) -> usize {
        self.bits.len() * 8 + (self.ranks.len() + self.after.len() + self.first.len()) * 4
    }
}

impl LaTable {
    /// The table for an orbit's stored values.
    pub fn build(values: &[OrbitValue], options: &LaOptions) -> Self {
        let z: Vec<Cx> = values.iter().map(Cx::from_orbit).collect();
        Self::build_from(&z, options)
    }

    /// The table for an orbit already in [`Cx`] form.
    fn build_from(z: &[Cx], options: &LaOptions) -> Self {
        let (stages, returns) = build_stages(z, options);
        if stages.is_empty() {
            return Self::default();
        }

        // A climb starts only at a near-return, or at zero with a row that
        // ends at one: where BLA's runs, whose radii close at a return, cannot
        // reach across. Elsewhere they reach as far, and a row taken there
        // leaves the loop off the runs' alignment — at `floor_i_rot` rows of
        // 29 from zero cost 69% more passes than the step and the run of 256
        // they stood in for. It starts from the shortest row there long
        // enough to pay, and climbs the rows above it, which start there too
        // and are never shorter; no other row is kept.
        let mut lowest: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for (s, accs) in stages.iter().enumerate() {
            for acc in accs {
                let crosses = returns[acc.start] || (acc.start == 0 && returns[acc.start + acc.len]);
                if acc.len >= MIN_ROW && crosses {
                    lowest.entry(acc.start).or_insert(s);
                }
            }
        }
        let mut table = Self::default();
        let mut first = Vec::new();
        let mut kept_below: Vec<u32> = Vec::new();
        for (s, accs) in stages.iter().enumerate() {
            let base = table.rows.len();
            let mut kept = vec![NONE; accs.len()];
            for (i, acc) in accs.iter().enumerate() {
                let Some(&from) = lowest.get(&acc.start) else {
                    continue;
                };
                if s < from {
                    continue;
                }
                kept[i] = table.rows.len() as u32;
                table.rows.push(PackedRow::of(acc));
                if s == from {
                    first.push((acc.start, kept[i]));
                } else if let Some(&below) = kept_below.get(acc.finer).filter(|&&row| row != NONE) {
                    table.rows[below as usize].coarser = kept[i];
                }
            }
            table.stages.push(base..table.rows.len());
            kept_below = kept;
        }
        first.sort_unstable();
        table.starts = Starts::new(z.len(), &first);
        table.rows.shrink_to_fit();
        table
    }

    /// Kept rows in each stage, and their mean length.
    pub fn stage_summary(&self) -> Vec<(usize, f64)> {
        self.stages
            .iter()
            .map(|range| {
                let rows = &self.rows[range.clone()];
                let total: u64 = rows.iter().map(|r| r.len as u64).sum();
                (rows.len(), total as f64 / rows.len().max(1) as f64)
            })
            .collect()
    }

    /// Bytes the table holds.
    pub fn bytes(&self) -> usize {
        self.rows.len() * std::mem::size_of::<PackedRow>() + self.starts.bytes()
    }

    /// The f32 loop's row from reference index `m` for the scaled correction
    /// `(w, k)` beside the pixel's `δc = d0·2^k0`, if one starts there, holds,
    /// fits in `max_stride` and is at least `longer_than` long; or why not.
    ///
    /// Every quantity carries an exponent of its own, so the row applies at any
    /// depth. Prepare, `p = 2·Z·δ + δ²`, is `rescaled_step`'s first two
    /// terms; the evaluate, `δ' = A·p + B·δc`, two more, each on its own
    /// exponent; and every bound is tested as integers on the exponents and
    /// mantissas, as a shader would.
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
        // Its length and `T_c` first, which need no Prepare: beside an
        // escaping reference the one climb from zero is the orbit's whole
        // length, whose `T_c` no pixel is under, and testing it after a
        // Prepare cost `deep10` 5% for every rebase.
        let first = &self.rows[start as usize];
        if first.len as usize > max_stride || !below(dc, first.tc, first.tc_exp) {
            return Climb::Failed;
        }
        // Prepare, `p = 2·Z·δ + δ²`, on a scale of its own.
        let (p, kp) = rescaled_sum(step_terms(z, w, k), k);
        let size = size_of(p, kp);
        let mut found = None;
        let mut row = start;
        // Bounded by the stage count, as the shader's climb would be.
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

/// What [`LaTable::pass`] found.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Climb {
    /// No row starts at this index.
    NoRow,
    /// The first row there does not hold: none above it will.
    Failed,
    /// A row holds, but the BLA run found is longer.
    Shorter,
    Taken(RowPass),
}

/// A row the loop takes: its length, the correction it lands on as `w·2^k`,
/// and its coefficients, for the interior watch's `∂z/∂z₁` and the shading's
/// `∂z/∂c`, which multiply by `A·2·z` and add `B`.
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

/// The table a loop takes rows from, or `()` for none: a parameter of the
/// loop, as its tally, its `∂z/∂c` and its stripes are, so that without it
/// the loop is the one it always was.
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

/// `‖v‖∞·2^e` as `(frexp exponent, mantissa bits)`, for [`below`]; a zero
/// `v` as the least there is.
#[inline(always)]
pub(crate) fn size_of(v: [f32; 2], e: i32) -> (i32, u32) {
    let largest = chebyshev(v[0], v[1]);
    if largest == 0.0 {
        (i32::MIN, 0)
    } else {
        (frexp_exponent(largest) + e, largest.to_bits() & 0x7F_FFFF)
    }
}

/// Whether `size` is below the bound `t·2^t_exp`, `t` in `[½, 1)`: on the
/// exponents, and on the mantissas' bits where those are equal. A bound of
/// zero admits nothing.
#[inline(always)]
fn below((e, mantissa): (i32, u32), t: f32, t_exp: i32) -> bool {
    t != 0.0 && (e < t_exp || (e == t_exp && mantissa < (t.to_bits() & 0x7F_FFFF)))
}

/// The factor a row multiplies `∂z/∂z₁` by, `A·2·z`, with `2·z` as the
/// interior watch holds it, `twice_z·2^twice_e`.
#[inline(always)]
pub(crate) fn row_factor(row: &RowPass, (twice_z, twice_e): ([f32; 2], i32)) -> ([f32; 2], i32) {
    (cmul_flushed(row.a, twice_z), row.a_exp + twice_e)
}

#[cfg(test)]
mod tests {
    use super::model::{AtCandidate, Model, Tally, iterate, orbit_values, select_transform, stage_of, transforms};
    use super::*;
    use crate::mandelbrot::Mandelbrot;
    use crate::perturbation::iterate_carrying;
    use crate::perturbation::{
        LoopTally, ReferenceOrbit, complex_from_f64, compute_reference_orbit, orbit_f64, split_pair,
        tally_perturbation, tally_perturbation_linear,
    };
    use crate::shading::Dzdc;
    use crate::testing::state;

    /// The orbit of `c` in f64, as stored values.
    fn orbit_of(c: [f64; 2], n: usize) -> Vec<OrbitValue> {
        orbit_f64(c[0], c[1]).take(n + 1).map(split_pair).collect()
    }

    fn close(a: Cx, b: [f64; 2], tolerance: f64) -> bool {
        let a = a.to_f64();
        let scale = b[0].abs().max(b[1].abs()).max(1e-300);
        (a[0] - b[0]).abs() <= tolerance * scale && (a[1] - b[1]).abs() <= tolerance * scale
    }

    #[test]
    fn a_stored_bound_only_shrinks() {
        assert_eq!(truncate24(1.0 + 0.99 * f32::EPSILON as f64), 1.0);
        assert_eq!(truncate24(1.5), 1.5);
    }

    /// The single-row map at `c = -1/2` from FractalShark's notes: four updates
    /// from `z_1`, `ZCoeff = -553/2048`, `CCoeff = 1337/2048`, both thresholds
    /// `s/4`; and the same from two two-update rows composed.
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

    /// The composite keeps its second half's own `T_c` only when asked to.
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

    /// FractalShark's AT trace: `A = 16, B = 1, q = 0, δc = 1/16` gives
    /// `w = 0, 1, 2, 5, 26`, stopping at `n = 20` with `δ = 13/8`.
    #[test]
    fn the_worked_transform_trace() {
        let values = orbit_of([0.0, 0.0], 200);
        let orbit = compute_reference_orbit(&complex_from_f64(0.0, 0.0, 64), 200, 4.0, 0.0);
        let z: Vec<Cx> = values.iter().map(Cx::from_orbit).collect();
        let at = AtCandidate {
            stage: 0,
            len: 5,
            ab: Cx::new(16.0, 0.0),
            inv_a: Cx::new(1.0 / 16.0, 0.0),
            ref_c: Cx::ZERO,
            sqr_escape: Fx::new(256.0),
            tc: Fx::ONE,
        };
        let model = Model {
            at: true,
            la: false,
            bla: false,
            ..Model::LA
        };
        let mut tally = Tally::default();
        // δc = 1/16 escapes the transform after four updates; the loop then
        // takes the pixel on from δ = 13/8 at n = 20 and escapes it at once.
        let (norm, n) = iterate(
            &orbit,
            &z,
            &LaTable::default(),
            Some(&at),
            &model,
            [1.0, 0.0],
            -4,
            100,
            4.0,
            &mut tally,
        );
        assert_eq!(tally.at_pixels, 1);
        assert_eq!(tally.at_iterations, 4);
        // z_21 = (13/8)² + 1/16 = 2.703125, past the bailout of 2.
        assert_eq!(n, 21);
        assert_eq!(norm, 2.703125f64 * 2.703125);
    }

    /// Stage 0 tiles the orbit and every stage above tiles it with fewer
    /// rows; the table keeps the rows of [`MIN_ROW`] or more, every `coarser`
    /// link joins kept rows that start together and is no shorter or wider,
    /// and the starts name each start's shortest kept row.
    fn assert_well_formed(z: &[Cx]) {
        let n = z.len() - 1;
        let (stages, returns) = build_stages(z, &LaOptions::default());
        let table = LaTable::build_from(z, &LaOptions::default());
        assert!(!stages.is_empty());
        // The stage each start's climb begins at: its first row long enough
        // that starts at a return, or at zero and ends at one.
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
            assert_eq!(at, n, "stage {s} ends at the orbit's end");
            if s > 0 {
                assert!(accs.len() < stages[s - 1].len());
            }
            assert_eq!(table.stages[s].len(), starts[s].len());
        }
        assert_eq!(table.starts.len(), from.len());
        for i in 0..z.len() + 70 {
            let next = table.starts.next(i);
            let expected = (i..z.len())
                .find(|&j| table.starts.at(j) != NONE)
                .unwrap_or(u32::MAX as usize);
            assert_eq!(next, expected, "the start after {i}");
        }
        assert_eq!(table.starts.is_empty(), from.is_empty());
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
        for i in 0..z.len() + 70 {
            let r = table.starts.at(i);
            if r != NONE {
                assert_eq!(start_of(r as usize), i);
                let end = i + table.rows[r as usize].len as usize;
                assert!(returns[i] || (i == 0 && returns[end]), "a climb from {i}");
            }
        }
        assert_eq!(transforms(z, &LaOptions::default()).len(), stages.len());
        assert!(table.bytes() >= table.rows.len() * 48);
    }

    fn reference(c: [f64; 2], iterations: usize) -> ReferenceOrbit {
        compute_reference_orbit(&complex_from_f64(c[0], c[1], 64), iterations, 4.0, 0.0)
    }

    const RABBIT: [f64; 2] = [-0.1225611668766536, 0.7448617666197446];

    #[test]
    fn every_stage_tiles_the_orbit() {
        // An escaping orbit with no near-return, a short one, and one inside a
        // period-3 bulb, whose returns cut stage 0.
        for (c, iterations) in [([-0.75, 0.1], 500), ([0.3, 0.0], 40), (RABBIT, 3000)] {
            let orbit = reference(c, iterations);
            assert_well_formed(&orbit_values(&orbit));
        }
        // Too short for a row.
        assert!(
            LaTable::build(&orbit_of([0.1, 0.0], 1), &LaOptions::default())
                .rows
                .is_empty()
        );
    }

    #[test]
    fn a_nucleus_cuts_its_rows_at_every_period() {
        // The period-3 nucleus: the orbit returns to zero, to f64's rounding,
        // every three iterations.
        let orbit = reference(RABBIT, 3000);
        let (stages, _) = build_stages(&orbit_values(&orbit), &LaOptions::default());
        assert!(stages[0].iter().take(50).all(|row| row.start % 3 == 0 && row.len == 3));
        // Each too short to keep; and around the exact cycle the reference
        // closes, none is built at all.
        let table = LaTable::build(&orbit.values, &LaOptions::default());
        assert!(table.stages[0].is_empty());
        assert_eq!(orbit.ended_kind(), "cycled");
        assert!(orbit.la_table().rows.is_empty() && orbit.la_table().stages.is_empty());
    }

    #[test]
    fn a_long_orbit_without_returns_is_cut_into_blocks() {
        // Escapes after a long time without a near-return: rows a block long.
        let orbit = reference([-0.75, 0.001], 5000);
        let n = orbit.values.len() - 1;
        assert!(n > 64);
        assert_well_formed(&orbit_values(&orbit));
        let (stages, _) = build_stages(&orbit_values(&orbit), &LaOptions::default());
        let rows = stages[0].len();
        assert!(rows > 1 && stages[0][0].len > 8, "{rows} rows of {}", stages[0][0].len);
        // With nothing to cross, no climb starts but at zero, where only the
        // orbit's whole length ends at a return.
        let table = LaTable::build(&orbit.values, &LaOptions::default());
        assert!(table.starts.len() <= 1 && table.stage_summary()[0].0 == 0);
        // FractalShark's root cuts shorter blocks.
        let options = LaOptions {
            root: 2.0,
            ..LaOptions::default()
        };
        let (shorter, _) = build_stages(&orbit_values(&orbit), &options);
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

    /// `(|z|², n)` by plain f64 iteration of `c`.
    fn direct(c: [f64; 2], max_iterations: usize, bailout: f64) -> (f64, usize) {
        let mut z = [0.0f64, 0.0];
        for n in 1..=max_iterations {
            z = [z[0] * z[0] - z[1] * z[1] + c[0], 2.0 * z[0] * z[1] + c[1]];
            let norm = z[0] * z[0] + z[1] * z[1];
            if norm > bailout {
                return (norm, n);
            }
        }
        (0.0, max_iterations)
    }

    /// A row evaluated in f64 lands where exact perturbation does, to within
    /// its bound: the row's error is the squares it dropped, under `2^-24` of
    /// what they were dropped from.
    #[test]
    fn a_row_matches_exact_perturbation() {
        let orbit = reference([-0.75, 0.001], 5000);
        let z: Vec<Cx> = orbit_values(&orbit);
        let (stages, _) = build_stages(&z, &LaOptions::default());
        let mut checked = 0;
        for row in stages.iter().flatten().filter(|row| row.len > 4).step_by(7).take(40) {
            let start = row.start;
            // An offset well inside both bounds.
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

    /// Every model draws a grid of shallow pixels as plain iteration does:
    /// the approximations stay within their bounds and the loop's rebasing
    /// carries each pixel to its own escape.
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
                let truth = direct(
                    [centre[0] + offset[0], centre[1] + offset[1]],
                    max_iterations,
                    bailout as f64,
                );
                for (k, model) in models.iter().enumerate() {
                    let (_, n) = iterate(
                        &orbit,
                        &z,
                        &table,
                        None,
                        model,
                        d,
                        k0,
                        max_iterations,
                        bailout,
                        &mut tallies[k],
                    );
                    matched[k] += (n == truth.1) as usize;
                }
            }
        }
        for (k, model) in models.iter().enumerate() {
            // Chaotic pixels aside, which f32 and f64 alike may tip.
            assert!(
                matched[k] * 100 >= pixels * pixels * 97,
                "{model:?}: {} of {}",
                matched[k],
                pixels * pixels
            );
        }
        // LA took rows, and fewer passes than BLA alone.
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

    /// Along an orbit without returns BLA's runs reach further than the rows
    /// of a block, and the `longest` model takes them; beside the period-3
    /// nucleus every row is shorter than the design's least, and is left.
    #[test]
    fn the_longer_of_a_row_and_a_run_is_taken() {
        let c = complex_from_f64(-0.75, 0.001, 64);
        let orbit = compute_reference_orbit(&c, 5000, 4.0, 1e-18);
        let z = orbit_values(&orbit);
        // Climbs from every kept row, as though each started at a return.
        let mut table = LaTable::build(&orbit.values, &LaOptions::default());
        let (stages, _) = build_stages(&z, &LaOptions::default());
        let long: Vec<&Acc> = stages[0].iter().filter(|acc| acc.len >= MIN_ROW).collect();
        table.rows = long.iter().map(|acc| PackedRow::of(acc)).collect();
        table.stages = std::iter::once(0..long.len()).collect();
        let first: Vec<(usize, u32)> = long.iter().enumerate().map(|(i, acc)| (acc.start, i as u32)).collect();
        table.starts = Starts::new(z.len(), &first);
        let first = Model {
            longest: false,
            ..Model::LA
        };
        // Close to the reference the orbit's last row takes a pixel to its
        // escape at once; further out only rows of a block hold, while BLA's
        // runs still reach past them.
        let preferred = (-60..-8).step_by(2).any(|k0| {
            let (mut a, mut b) = (Tally::default(), Tally::default());
            let row_first = iterate(&orbit, &z, &table, None, &first, [0.3, 0.2], k0, 5000, 4.0, &mut a);
            let longest = iterate(&orbit, &z, &table, None, &Model::LA, [0.3, 0.2], k0, 5000, 4.0, &mut b);
            row_first.1 == longest.1 && b.bla_iterations > a.bla_iterations && b.passes <= a.passes
        });
        assert!(preferred);

        // The f32 pass sees the same: a row that holds is taken unless the run
        // is longer; past its bounds, or where none starts, it is not.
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

        // Rows shorter than asked for are left to BLA.
        let picky = Model { min_len: 1000, ..first };
        let mut tally = Tally::default();
        iterate(&orbit, &z, &table, None, &picky, [0.3, 0.2], -40, 5000, 4.0, &mut tally);
        assert!(tally.short > 0 && tally.la_rows == 0, "{tally:?}");
    }

    /// Inside the set around an attracting reference the interior check stops
    /// every pixel early, under every model.
    #[test]
    fn the_interior_check_settles_pixels_inside() {
        let c = complex_from_f64(-0.1, 0.05, 64);
        let orbit = compute_reference_orbit(&c, 5000, 4.0, 1e-6);
        assert!(orbit.watches_interior());
        let z = orbit_values(&orbit);
        let table = LaTable::build(&orbit.values, &LaOptions::default());
        for model in [Model::BLA, Model::LA] {
            let mut tally = Tally::default();
            let (norm, n) = iterate(
                &orbit,
                &z,
                &table,
                None,
                &model,
                [0.5, 0.25],
                -20,
                5000,
                4.0,
                &mut tally,
            );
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
            iterate(
                &orbit,
                &z,
                &table,
                None,
                &Model::LA,
                [0.0, 0.0],
                0,
                100,
                4.0,
                &mut tally
            ),
            (0.0, 100)
        );
    }

    /// Beside the minibrot at 1e-60 (`tools/states/minibrot60`, period 81) a
    /// stage cuts the orbit into rows a period long, from its near-returns.
    /// The production loop takes them, in a fifth of its passes without them,
    /// drawing what the model of it here draws and, but for chaotic pixels,
    /// what it drew without them. The f32 gate admits the period as a
    /// transform, which the stricter one turns down.
    #[test]
    fn beside_a_deep_minibrot_rows_are_a_period_long() {
        let (width, height) = (32, 18);
        let mut m = state("minibrot60");
        m.set_resolution(width, height);
        m.update_perturbation_state();
        let orbit = m.active_orbit().unwrap().clone();
        let z = orbit_values(&orbit);
        assert_well_formed(&z);
        let (stages, _) = build_stages(&z, &LaOptions::default());
        let periods = &stages[1];
        assert!(periods.len() > 50);
        assert!(
            periods[..periods.len() - 1]
                .iter()
                .all(|row| row.len == 81 && row.start % 81 == 0)
        );
        let table = orbit.la_table();
        let zoom = (m.zoom.x, m.zoom.y);
        let transforms = transforms(&z, &LaOptions::default());
        let at = select_transform(&transforms, [0.0, 0.0], zoom, width, 0.0).expect("a transform");
        assert_eq!((at.len, at.stage), (81, 1));
        assert!(select_transform(&transforms, [0.0, 0.0], zoom, width, 1.0).is_none());

        let basis = m.perturbation_basis(width as f64, height as f64);
        let (max_iterations, bailout) = (m.max_iterations, m.bailout);
        let (mut with, mut without, mut model) = (LoopTally::default(), LoopTally::default(), Tally::default());
        let (mut as_modelled, mut alike) = (0, 0);
        let pixels = width * height;
        for index in 0..pixels {
            let (x, y) = ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5);
            let (d, k0) = (basis.at(x, y), basis.scale_exponent);
            let (_, rows, tally) = tally_perturbation_linear(&orbit, d, k0, max_iterations, bailout, None);
            with = with.merge(&tally);
            let plain = tally_perturbation(&orbit, d, k0, max_iterations, bailout, None);
            without = without.merge(&plain);
            let modelled = iterate(
                &orbit,
                &z,
                table,
                None,
                &Model::LA,
                d,
                k0,
                max_iterations,
                bailout,
                &mut model,
            )
            .1;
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
        // The loop takes the rows the model takes, to within the pixels
        // whose rounding differs.
        let (rows, modelled) = (with.rows as f64, model.la_rows as f64);
        assert!((rows / modelled - 1.0).abs() < 0.02, "{rows} rows against {modelled}");
        assert!(with.row_iterations > with.iterations / 2);
    }

    /// Beside the minibrot at 3e-298, where the reference passes as close to
    /// zero as the pixels do and a row's `A` and `B` are hundreds of orders
    /// apart, the distance estimate through the rows is the exact loop's.
    #[test]
    fn the_distance_through_rows_is_the_exact_loops_beside_a_deep_minibrot() {
        let (width, height) = (48, 27);
        let mut m = state("minibrot298");
        m.set_resolution(width, height);
        m.update_perturbation_state();
        let orbit = m.active_orbit().unwrap().clone();
        let exact = orbit.without_bla();
        assert!(exact.bla.levels() == 0);
        let table = orbit.la_table();
        let (basis, params) = (
            m.perturbation_basis(width as f64, height as f64),
            m.shading_params(width as f64),
        );
        let mut differences = Vec::new();
        let mut rows = 0;
        for index in (0..width * height).step_by(5) {
            let (x, y) = ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5);
            let (d, k) = (basis.at(x, y), basis.scale_exponent);
            let (mut with, mut without) = (Dzdc::default(), Dzdc::default());
            let mut tally = LoopTally::default();
            let (a, n) = iterate_carrying(
                &orbit,
                d,
                k,
                m.max_iterations,
                m.bailout,
                &mut tally,
                (&mut with, &mut ()),
                table,
                None,
            );
            let (b, p) = iterate_carrying(
                &exact,
                d,
                k,
                m.max_iterations,
                m.bailout,
                &mut (),
                (&mut without, &mut ()),
                (),
                None,
            );
            rows += tally.rows;
            if n == p && n < m.max_iterations && (a / b - 1.0).abs() < 0.05 {
                differences.push((with.log2_distance(a, &params) - without.log2_distance(b, &params)).abs());
            }
        }
        assert!(rows > 1000, "{rows}");
        differences.sort_by(f32::total_cmp);
        let (median, worst) = (differences[differences.len() / 2], differences[differences.len() - 1]);
        assert!(differences.len() > 50, "{}", differences.len());
        assert!(median < 1e-3 && worst < 0.05, "median {median}, worst {worst}");
    }

    /// Around one period of a nucleus, which the loop watches for settling,
    /// a row multiplies `∂z/∂z₁` by `A·2·z`: the pixels inside settle as they
    /// do without rows, in about half the passes.
    #[test]
    fn the_interior_watch_follows_the_rows() {
        let (width, height) = (24, 14);
        let mut m = state("minibrot60");
        m.set_resolution(width, height);
        // Out to where the whole minibrot is in the frame, nucleus and all.
        (m.zoom.x, m.zoom.y) = (m.zoom.x * 128.0, m.zoom.y * 128.0);
        m.max_iterations = 20000;
        assert!(m.place_reference_at_nucleus(true));
        let orbit = m.active_orbit().unwrap().clone();
        assert!(orbit.watches_interior() && orbit.values.len() == 82);
        let basis = m.perturbation_basis(width as f64, height as f64);
        let (mut with, mut without, mut alike, mut inside) = (LoopTally::default(), LoopTally::default(), 0, 0);
        for index in 0..width * height {
            let (x, y) = ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5);
            let (d, k) = (basis.at(x, y), basis.scale_exponent);
            let (_, n, tally) = tally_perturbation_linear(&orbit, d, k, m.max_iterations, m.bailout, None);
            let plain = tally_perturbation(&orbit, d, k, m.max_iterations, m.bailout, None);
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

    /// The view's switch: on, a dump does not mention it and the loop takes
    /// rows where they pay, as beside this minibrot; off, it survives a dump
    /// and the loop takes none. A frame with stripes, whose sums have nothing
    /// for a row, draws as with it off.
    #[test]
    fn the_switch_is_on_unless_turned_off() {
        let mut m = state("minibrot60");
        assert!(m.linear_approximation);
        assert!(!serde_json::to_string(&m).unwrap().contains("linear_approximation"));
        m.set_resolution(32, 18);
        m.update_perturbation_state();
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
        let mut plain = vec![0u8; 32 * 18 * 4];
        m.render(&mut plain);
        m.linear_approximation = true;
        assert!(m.linear_table().is_none());
        let mut striped = vec![0u8; 32 * 18 * 4];
        m.render(&mut striped);
        assert_eq!(striped, plain);
    }
}
