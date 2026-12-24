//! Skips the iterations that neighbouring pixels of a deep view have in common.
//!
//! While pixels stay together, `δ_n` is a power series in their distance from a centre. One series serves the whole
//! view for as long as it converges, then one per quarter, and so on down to tiles of [`TILE`] pixels, whose series
//! each pixel starts from. Must match `start_of` in `reference.wgsl` bit for bit.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::float::{cmul_flushed, exponent_f64, flush, fma, pow2};
use crate::jumps::{Cell, EXTENT, JUMP_TERMS, Jumping, spread_of};
use crate::kept::unless_taken;
use crate::perturbation::{OrbitValue, cmul, norm_sqr_f64, split_pair, unsplit};
use crate::wide::ldexp;

/// Terms a pixel evaluates.
pub const TERMS: usize = if cfg!(target_arch = "wasm32") { 8 } else { 16 };

/// Further terms, only for estimating the truncation error.
const DROPPED: usize = 2;

/// The orders of the series for the loops that step, and for pixels that jump, which have less to gain from many terms.
const LONG: usize = TERMS + DROPPED;
const SHORT: usize = JUMP_TERMS + DROPPED;

/// Largest truncation error relative to the first term: an eighth of f32's unit roundoff.
const LEAST: f64 = 1.0 / (1u64 << 27) as f64;

/// The least `|z|²` and `|∂z/∂u|²` that a tile is carried on with, well inside f64's range.
const SMALLEST: f64 = 1e-240;

/// Fewer iterations are not worth skipping.
const SHORTEST: usize = 8;

/// Pixels a side. In a browser the main thread has to work the tiles out alone, so there are fewer.
pub const TILE: usize = if cfg!(target_arch = "wasm32") { 256 } else { 64 };

/// The most iterations that all tiles of a size carry on together. Inside the set they could go on for the whole
/// budget.
const WORK: usize = 1 << 18;

const KEPT: usize = 16;

/// Where the pixels of a tile start. A pixel at `u = (δc - centre's δc)/2^k0` has
/// `δ = 2^exponent · (centre + Σ bⱼ·u^j)`.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Start {
    pub centre: [f32; 2],
    pub exponent: i32,
    /// The index in the reference orbit, which a rebase of the whole tile sets back to zero.
    pub index: u32,
    /// Iterations done. Zero if there is no head start.
    pub skip: u32,
    /// How far apart neighbouring pixels are there: see [`crate::jumps`].
    pub spread: i32,
    padding: [u32; 2],
    /// `bⱼ`, starting at `j = 1`.
    pub terms: [[f32; 2]; TERMS],
    /// `j·bⱼ`, for the derivative.
    pub slopes: [[f32; 2]; TERMS],
}

/// A point's start, and its distance from the start's centre over `2^k0`.
#[derive(Clone, Copy, Debug)]
pub struct Head<'a> {
    pub(crate) start: &'a Start,
    pub(crate) u: [f32; 2],
    /// If the view uses them.
    pub(crate) jumping: Option<Jumping<'a>>,
}

/// The starts of a view's tiles, row by row.
#[derive(Debug, PartialEq)]
pub struct Starts {
    /// Tiles in a row.
    pub across: usize,
    pub tiles: Vec<Start>,
    /// The same starts for [`crate::jumps`], if the view jumps. A pixel is at `2^power` times its distance from the tile's centre
    /// there.
    pub cells: Vec<Cell>,
    pub power: i32,
    /// The exponent of the squared distance between two pixels in a cell's units.
    pub spread: i32,
}

impl Starts {
    /// The tile of a point of the view, in pixels, and the point's distance from its centre.
    #[inline(always)]
    pub(crate) fn at(&self, x: f32, y: f32) -> (usize, [f32; 2]) {
        const SIDE: f32 = TILE as f32;
        // Points just outside the view belong to the tiles at its edge.
        let cell = |v: f32, count: usize| ((v / SIDE).max(0.0) as usize).min(count - 1);
        let (column, row) = (cell(x, self.across), cell(y, self.tiles.len() / self.across));
        let from = |v: f32, cell: usize| v - (cell as f32 + 0.5) * SIDE;
        (row * self.across + column, [from(x, column), from(y, row)])
    }

    /// Whether every tile has a start.
    pub(crate) fn complete(&self) -> bool {
        self.tiles.iter().all(|tile| tile.skip > 0)
    }

    /// Iterations skipped, on average.
    pub fn mean_skip(&self) -> f64 {
        self.tiles.iter().map(|tile| tile.skip as f64).sum::<f64>() / self.tiles.len() as f64
    }
}

/// How a view's pixels lie in the plane, relative to the reference and over `2^k0`: pixel `(x, y)` is at
/// `origin + x·step_x + y·step_y`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    pub(crate) k0: i32,
    pub(crate) step_x: [f64; 2],
    pub(crate) step_y: [f64; 2],
    pub(crate) origin: [f64; 2],
    pub(crate) size: (usize, usize),
}

impl Grid {
    fn at(&self, x: f64, y: f64) -> [f64; 2] {
        [0, 1].map(|part| self.origin[part] + x * self.step_x[part] + y * self.step_y[part])
    }

    /// The largest `|δc|/2^k0` in any tile, even outside the view, as a tile's series is around its centre. With a
    /// pixel to spare for an anti-aliasing subframe's jitter.
    fn reach(&self) -> f64 {
        let end = |side: usize| side.next_multiple_of(TILE) as f64 + 1.0;
        let (across, down) = (end(self.size.0), end(self.size.1));
        [(-1.0, -1.0), (across, -1.0), (-1.0, down), (across, down)]
            .map(|(x, y)| norm_sqr_f64(self.at(x, y)).sqrt())
            .into_iter()
            .fold(0.0, f64::max)
    }

    fn key(&self, limit: usize) -> GridKey {
        let bits = |v: [f64; 2]| v.map(f64::to_bits);
        (self.k0, bits(self.step_x), bits(self.origin), self.size, limit)
    }
}

/// `step_y` follows from `step_x`.
type GridKey = (i32, [u64; 2], [u64; 2], (usize, usize), usize);

/// The reference orbit to about 48 bits: with 24 the errors of thousands of steps would add up.
#[derive(Clone, Copy)]
pub(crate) struct Precise<'a> {
    pub values: &'a [OrbitValue],
    pub tails: &'a [[f32; 2]],
}

impl Precise<'_> {
    fn len(&self) -> usize {
        self.values.len()
    }

    #[inline(always)]
    fn at(&self, m: usize) -> [f64; 2] {
        let (z, tail) = (unsplit(self.values[m]), self.tails[m]);
        [z[0] + tail[0] as f64, z[1] + tail[1] as f64]
    }
}

#[derive(Debug, Default)]
pub(crate) struct HeadStarts(Mutex<Kept>);

/// What the pixels of a view do from their starts on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Loops {
    /// Follow the reference.
    Following,
    /// Jump, for which the starts are also cells. `landing` is from [`crate::jumps::Limits`].
    Jumping { landing: i32 },
    /// Iterate on their own, so a start is `z` itself, not its distance from the reference.
    Direct,
}

/// The starts of a view without a reference, from an orbit in f64 around its centre.
#[derive(Debug)]
pub(crate) struct Shallow {
    c: [f64; 2],
    limit: usize,
    values: Vec<OrbitValue>,
    tails: Vec<[f32; 2]>,
    starts: HeadStarts,
}

static LAST: Mutex<Option<Arc<Shallow>>> = Mutex::new(None);

impl Shallow {
    pub(crate) fn of(c: [f64; 2], limit: usize) -> Arc<Self> {
        if let Some(last) = unless_taken(&LAST)
            && let Some(last) = last.as_ref().filter(|last| (last.c, last.limit) == (c, limit))
        {
            return last.clone();
        }
        let (mut values, mut tails, mut z) = (Vec::new(), Vec::new(), [0.0f64; 2]);
        while values.len() <= limit && norm_sqr_f64(z) < 1e10 {
            let value = split_pair(z);
            let held = unsplit(value);
            values.push(value);
            tails.push([0, 1].map(|part| (z[part] - held[part]) as f32));
            z = [(z[0] - z[1]) * (z[0] + z[1]) + c[0], 2.0 * z[0] * z[1] + c[1]];
        }
        let shallow = Arc::new(Self {
            c,
            limit,
            values,
            tails,
            starts: HeadStarts::default(),
        });
        if let Some(mut last) = unless_taken(&LAST) {
            *last = Some(shallow.clone());
        }
        shallow
    }

    pub(crate) fn starts(&self, bailout: f32, grid: &Grid) -> Option<Arc<Starts>> {
        let orbit = Precise {
            values: &self.values,
            tails: &self.tails,
        };
        self.starts.tiles(orbit, bailout, grid, self.limit, Loops::Direct)
    }
}

#[derive(Debug, Default)]
struct Kept {
    starts: Vec<(GridKey, Loops, Option<Arc<Starts>>)>,
    long: Landings<LONG>,
    short: Landings<SHORT>,
}

impl HeadStarts {
    /// The start of every tile of a view, at most `max_iterations` in.
    pub(crate) fn tiles(
        &self,
        values: Precise,
        bailout: f32,
        grid: &Grid,
        max_iterations: usize,
        loops: Loops,
    ) -> Option<Arc<Starts>> {
        let kept = || unless_taken(&self.0);
        let key = grid.key(max_iterations);
        if let Some(kept) = kept()
            && let Some((.., starts)) = kept
                .starts
                .iter()
                .find(|(of, for_loops, _)| (*of, *for_loops) == (key, loops))
        {
            return starts.clone();
        }
        // Pixels that jump have to land within the table of jumps.
        let bailout = match loops {
            Loops::Jumping { .. } => (EXTENT * EXTENT) as f32,
            _ => bailout,
        };
        let view = (values, bailout, grid.k0, grid.reach(), max_iterations);
        let long = || {
            let whole = self.landing::<LONG>(view, |kept| &mut kept.long);
            // A shallow view may have no start of its own, only its tiles.
            let whole = whole.or_else(|| (loops == Loops::Direct).then(|| Landing::none(grid)))?;
            let split = Cluster::of(&whole, grid.k0).split(values, bailout, grid, max_iterations, loops);
            Some(split.0)
        };
        let starts = match loops {
            Loops::Following | Loops::Direct => long(),
            Loops::Jumping { landing } => {
                let whole = self.landing::<SHORT>(view, |kept| &mut kept.short);
                let split =
                    whole.map(|whole| Cluster::of(&whole, grid.k0).split(values, bailout, grid, max_iterations, loops));
                split.and_then(|(starts, cells)| {
                    // Where pixels are too close to jump from there, they follow the reference from a longer start.
                    let close = starts.tiles.iter().any(|tile| tile.spread < landing);
                    let starts = if close { long()? } else { starts };
                    Some(Starts { cells, ..starts })
                })
            }
        };
        let starts = starts.map(Arc::new);
        if let Some(mut kept) = kept() {
            push(&mut kept.starts, (key, loops, starts.clone()));
        }
        starts
    }

    /// One start for every `|δc|` up to `2^k0·reach`, around the reference itself.
    pub(crate) fn whole(
        &self,
        values: Precise,
        bailout: f32,
        k0: i32,
        reach: f64,
        max_iterations: usize,
    ) -> Option<Start> {
        let landing = self.landing::<LONG>((values, bailout, k0, reach, max_iterations), |kept| &mut kept.long)?;
        Some(Cluster::of(&landing, k0).start(reach, 0.0))
    }

    /// `reach` is rounded up to a power of two, so that a zoom can reuse a landing for several frames.
    fn landing<const N: usize>(
        &self,
        (values, bailout, k0, reach, max_iterations): (Precise, f32, i32, f64, usize),
        landings: impl Fn(&mut Kept) -> &mut Landings<N>,
    ) -> Option<Landing<N>> {
        if !(f64::MIN_POSITIVE..1e6).contains(&reach) {
            return None;
        }
        let (reach, limit) = (reach.log2().ceil() as i32, max_iterations.saturating_sub(1));
        // Keep `2^(k0 + reach)` well inside f64's range.
        if !(-1000..=100).contains(&(k0 + reach)) {
            return None;
        }
        let kept = || unless_taken(&self.0);
        let from = kept().and_then(|mut kept| landings(&mut kept).nearest(k0 + reach, limit));
        let landing = Landing::find(values, k0 + reach, limit, bailout, from.as_ref())?;
        if let Some(mut kept) = kept() {
            landings(&mut kept).keep(landing);
        }
        Some(landing)
    }
}

fn push<T>(kept: &mut Vec<T>, item: T) {
    if kept.len() >= KEPT {
        kept.remove(0);
    }
    kept.push(item);
}

/// `terms` one iteration on, for `ε' = twice·ε + ε²`. The caller adds what `δc` contributes.
#[inline(always)]
pub(crate) fn stepped<const N: usize>(terms: &[[f64; 2]; N], twice: [f64; 2]) -> [[f64; 2]; N] {
    std::array::from_fn(|j| {
        let mut sum = cmul(twice, terms[j]);
        // The `ε²` part: every pair whose powers add up to this one's.
        for i in 0..j / 2 {
            let pair = cmul(terms[i], terms[j - 1 - i]);
            sum = [sum[0] + 2.0 * pair[0], sum[1] + 2.0 * pair[1]];
        }
        if j % 2 == 1 {
            let pair = cmul(terms[j / 2], terms[j / 2]);
            sum = [sum[0] + pair[0], sum[1] + pair[1]];
        }
        sum
    })
}

/// Points that still move together: `δ = delta + Σ termsⱼ·u^j`, where `u` is a point's distance from `centre`. Both are
/// over `2^k0`.
#[derive(Clone, Copy, Debug)]
struct Cluster<const N: usize> {
    centre: [f64; 2],
    delta: [f64; 2],
    terms: [[f64; 2]; N],
    /// The index in the reference orbit.
    m: usize,
    n: usize,
}

impl<const N: usize> Cluster<N> {
    fn of(landing: &Landing<N>, k0: i32) -> Self {
        let down = k0 - landing.reach;
        Self {
            centre: [0.0; 2],
            delta: [0.0; 2],
            terms: std::array::from_fn(|j| landing.e[j].map(|part| ldexp(part, down * (j as i32 + 1)))),
            m: landing.n,
            n: landing.n,
        }
    }

    /// The same points seen from another centre.
    fn moved(&self, centre: [f64; 2]) -> Self {
        let shift = [centre[0] - self.centre[0], centre[1] - self.centre[1]];
        // Horner's method on polynomials: `sum = sum·(u + shift) + term`.
        let mut constant = [0.0; 2];
        let mut sum = [[0.0; 2]; N];
        for term in self.terms.iter().rev().chain([&self.delta]) {
            for j in (0..N).rev() {
                let lower = if j == 0 { constant } else { sum[j - 1] };
                let moved = cmul(sum[j], shift);
                sum[j] = [moved[0] + lower[0], moved[1] + lower[1]];
            }
            let moved = cmul(constant, shift);
            constant = [moved[0] + term[0], moved[1] + term[1]];
        }
        Self {
            centre,
            delta: constant,
            terms: sum,
            ..*self
        }
    }

    /// Iterates for as long as the terms stand for every point within `radius` and the first outweighs the others, up to
    /// `limit` iterations in.
    fn carry_on(mut self, values: Precise, bailout: f32, k0: i32, radius: f64, limit: usize) -> Self {
        let scale = pow2(k0);
        let c = self.centre.map(|part| part * scale);
        // Compared as squares.
        let allowed = LEAST * LEAST;
        let powers: [f64; N] = std::array::from_fn(|j| radius.powi(j as i32));
        while self.n < limit {
            let z = values.at(self.m);
            let full = [z[0] + self.delta[0], z[1] + self.delta[1]];
            let mut terms = stepped(&self.terms, full.map(|part| 2.0 * part));
            terms[0][0] += scale;
            let step = cmul([z[0] + full[0], z[1] + full[1]], self.delta);
            let delta = [step[0] + c[0], step[1] + c[1]];

            let first = norm_sqr_f64(terms[0]);
            let dropped = |j: usize| norm_sqr_f64(terms[j]) * powers[j] * powers[j];
            // At least the size of all terms after the first together.
            let rest: f64 = (1..N)
                .map(|j| (terms[j][0].abs() + terms[j][1].abs()) * powers[j])
                .sum();
            let next = values.at(self.m + 1);
            let full = [next[0] + delta[0], next[1] + delta[1]];
            let size = norm_sqr_f64(full);
            // No point may escape.
            let largest = 2.0 * (size + 2.25 * first * radius * radius);
            // Beside a deep minibrot the orbit returns so close to zero that the squares would underflow.
            let held = first > SMALLEST && size > SMALLEST;
            let holds = held
                && largest < bailout as f64
                && rest * rest <= 0.25 * first
                && (N - DROPPED..N).all(|j| dropped(j) <= allowed * first);
            if !holds {
                break;
            }
            (self.terms, self.delta) = (terms, delta);
            (self.m, self.n) = (self.m + 1, self.n + 1);
            if size < norm_sqr_f64(delta) || self.m + 1 >= values.len() {
                (self.delta, self.m) = (full, 0);
            }
        }
        self
    }

    /// The starts of a view's tiles, by halving the view until they are small enough, and the same as cells.
    fn split(
        self,
        values: Precise,
        bailout: f32,
        grid: &Grid,
        max_iterations: usize,
        loops: Loops,
    ) -> (Starts, Vec<Cell>) {
        let (width, height) = grid.size;
        let pixel = norm_sqr_f64(grid.step_x).sqrt();
        let limit = max_iterations.saturating_sub(1);
        let mut side = TILE;
        while side < width.max(height) {
            side *= 2;
        }
        let (mut across, mut clusters) = (1, vec![self]);
        loop {
            // Half a tile's diagonal, and a few pixels for points just outside.
            let radius = (side as f64 * std::f64::consts::FRAC_1_SQRT_2 + 3.0) * pixel;
            // The first level only covers what the whole view's series already does.
            if side == TILE || clusters.len() > 1 || side < width.max(height) {
                let (columns, rows) = (width.div_ceil(side).max(1), height.div_ceil(side).max(1));
                let longest = (WORK / (columns * rows)).max(SHORTEST);
                let carried = |index: usize| {
                    let (x, y) = (index % columns, index / columns);
                    let parent: &Self = match clusters.len() {
                        1 => &clusters[0],
                        _ => &clusters[y / 2 * across + x / 2],
                    };
                    let middle = |cell: usize| (cell as f64 + 0.5) * side as f64;
                    let limit = limit.min(parent.n + longest);
                    parent
                        .moved(grid.at(middle(x), middle(y)))
                        .carry_on(values, bailout, grid.k0, radius, limit)
                };
                let count = 0..columns * rows;
                // A browser's main thread must not wait for others.
                clusters = if cfg!(target_arch = "wasm32") {
                    count.map(carried).collect()
                } else {
                    count.into_par_iter().map(carried).collect()
                };
                across = columns;
            }
            if side == TILE {
                break;
            }
            side /= 2;
        }
        let radius = TILE as f64 * pixel;
        // Half a tile is between a half and one in the cells' units.
        let power = -1 - exponent_f64(0.5 * radius);
        let starts = Starts {
            across,
            tiles: match loops {
                Loops::Direct => clusters
                    .iter()
                    .map(|cluster| cluster.alone(values).start(radius, pixel))
                    .collect(),
                _ => clusters.iter().map(|cluster| cluster.start(radius, pixel)).collect(),
            },
            cells: Vec::new(),
            power,
            spread: spread_of(ldexp(pixel, power)),
        };
        let cell = |cluster: &Self| {
            let (z, delta) = (values.at(cluster.m), cluster.delta);
            let scaled = |j: usize| cluster.terms[j].map(|part| ldexp(part, -power * (j as i32 + 1)));
            Cell::new(
                [z[0] + delta[0], z[1] + delta[1]],
                cluster.n as u32,
                std::array::from_fn(scaled),
            )
        };
        (starts, clusters.iter().map(cell).collect())
    }

    /// With `z` itself, not its distance from the reference.
    fn alone(&self, values: Precise) -> Self {
        let z = values.at(self.m);
        Self {
            delta: [z[0] + self.delta[0], z[1] + self.delta[1]],
            m: 0,
            ..*self
        }
    }

    /// Zero past the terms that pixels evaluate.
    fn kept_term(&self, j: usize) -> [f64; 2] {
        self.terms[..N - DROPPED].get(j).copied().unwrap_or_default()
    }

    /// For points up to `radius` away, `pixel` apart.
    fn start(&self, radius: f64, pixel: f64) -> Start {
        let largest = norm_sqr_f64(self.delta)
            .sqrt()
            .max(norm_sqr_f64(self.terms[0]).sqrt() * radius);
        let exponent = exponent_f64(largest);
        let narrow = |part: f64| flush(ldexp(part, -exponent) as f32);
        Start {
            centre: self.delta.map(narrow),
            exponent,
            index: self.m as u32,
            skip: self.n as u32,
            spread: spread_of(norm_sqr_f64(self.terms[0]).sqrt() * pixel),
            padding: [0; 2],
            terms: std::array::from_fn(|j| self.kept_term(j).map(narrow)),
            slopes: std::array::from_fn(|j| self.kept_term(j).map(|part| narrow((j + 1) as f64 * part))),
        }
    }
}

/// A start `n` iterations in for `|δc|` up to `2^reach`. The coefficient of `δc^j` is stored times `2^(reach·j)`.
#[derive(Clone, Copy, Debug)]
struct Landing<const N: usize> {
    reach: i32,
    n: usize,
    e: [[f64; 2]; N],
}

/// Recent landings. Scaling by a power of two is exact, so a search can continue from a landing for a larger reach and
/// give the same result to the bit.
#[derive(Debug, Default)]
struct Landings<const N: usize>(Vec<Landing<N>>);

impl<const N: usize> Landings<N> {
    fn nearest(&self, reach: i32, limit: usize) -> Option<Landing<N>> {
        let serves = |landing: &&Landing<N>| landing.reach >= reach && landing.n <= limit;
        let nearest = self.0.iter().filter(serves);
        nearest
            .min_by_key(|landing| (landing.reach, std::cmp::Reverse(landing.n)))
            .copied()
    }

    fn keep(&mut self, landing: Landing<N>) {
        let known = |kept: &Landing<N>| (kept.reach, kept.n) == (landing.reach, landing.n);
        if !self.0.iter().any(known) {
            push(&mut self.0, landing);
        }
    }
}

impl<const N: usize> Landing<N> {
    /// Before the first iteration.
    fn none(grid: &Grid) -> Self {
        Self {
            reach: grid.k0,
            n: 0,
            e: [[0.0; 2]; N],
        }
    }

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
    fn find(values: Precise, reach: i32, limit: usize, bailout: f32, from: Option<&Self>) -> Option<Self> {
        let reach_c = pow2(reach);
        let mut landing = from.map(|from| from.scaled(reach));
        // Scaled by the reach, so that their sizes compare. Underflow to zero is harmless.
        let mut e = landing.map_or([[0.0; 2]; N], |landing| landing.e);
        let limit = limit.min(values.len().saturating_sub(2));
        for n in landing.map_or(0, |landing| landing.n) + 1..=limit {
            let z = values.at(n - 1);
            let twice = [2.0 * z[0], 2.0 * z[1]];
            let mut next = stepped(&e, twice);
            next[0][0] += reach_c;
            e = next;

            let size = |v: [f64; 2]| v[0].hypot(v[1]);
            let sizes = e.map(size);
            let first = sizes[0];
            let dropped: f64 = sizes[N - DROPPED..].iter().sum();
            if 2.0 * dropped > LEAST * first || !dropped.is_finite() {
                break;
            }
            let (at, largest) = (size(values.at(n)), sizes.iter().sum::<f64>());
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

impl Start {
    /// The starting `δ`, over `2^exponent`.
    #[inline(always)]
    pub(crate) fn correction(&self, u: [f32; 2]) -> [f32; 2] {
        let [re, im] = cmul_flushed(u, horner(&self.terms, u));
        [flush(self.centre[0] + re), flush(self.centre[1] + im)]
    }

    /// The starting `∂z/∂c`, over `2^(exponent - k0)`.
    #[inline(always)]
    pub(crate) fn slope(&self, u: [f32; 2]) -> [f32; 2] {
        horner(&self.slopes, u)
    }
}

/// `Σ cⱼ·u^(j-1)`.
#[inline(always)]
pub(crate) fn horner<const N: usize>(terms: &[[f32; 2]; N], u: [f32; 2]) -> [f32; 2] {
    let mut q = terms[N - 1];
    for c in terms[..N - 1].iter().rev() {
        q = [
            flush(fma(u[0], q[0], fma(-u[1], q[1], c[0]))),
            flush(fma(u[0], q[1], fma(u[1], q[0], c[1]))),
        ];
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Random, orbit_of, state};

    /// The orbit as it is, without tails.
    fn exact(values: &[OrbitValue]) -> Precise<'_> {
        static NONE: [[f32; 2]; 20_000] = [[0.0; 2]; 20_000];
        let tails = if values.len() <= NONE.len() {
            &NONE[..values.len()]
        } else {
            vec![[0.0; 2]; values.len()].leak()
        };
        Precise { values, tails }
    }

    fn landing(values: &[OrbitValue], k0: i32, limit: usize) -> Option<Landing<LONG>> {
        Landing::find(exact(values), k0 + 1, limit, 65536.0, None)
    }

    /// `z_n` and `∂z/∂c` of the point at `dc` from the reference, by the exact recurrence.
    fn iterated(values: &[OrbitValue], dc: [f64; 2], n: usize) -> ([f64; 2], [f64; 2]) {
        let (mut delta, mut slope, mut m) = ([0.0; 2], [0.0; 2], 0);
        for _ in 0..n {
            let z = unsplit(values[m]);
            let full = [z[0] + delta[0], z[1] + delta[1]];
            let next = cmul(full.map(|part| 2.0 * part), slope);
            slope = [next[0] + 1.0, next[1]];
            let step = cmul([z[0] + full[0], z[1] + full[1]], delta);
            delta = [step[0] + dc[0], step[1] + dc[1]];
            m += 1;
            let z = unsplit(values[m]);
            let full = [z[0] + delta[0], z[1] + delta[1]];
            if norm_sqr_f64(full) < norm_sqr_f64(delta) {
                (delta, m) = (full, 0);
            }
        }
        let z = unsplit(values[m]);
        ([z[0] + delta[0], z[1] + delta[1]], slope)
    }

    fn grid(k0: i32, size: (usize, usize)) -> Grid {
        let step = 2.0 / size.0 as f64;
        let turned = [step * 0.8, step * 0.6];
        Grid {
            k0,
            step_x: turned,
            step_y: [-turned[1], turned[0]],
            origin: [-0.3, -1.1],
            size,
        }
    }

    #[test]
    fn a_pixel_starts_where_iterating_takes_it() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 20_000);
        let mut random = Random::new();
        for k0 in [-14, -20, -30, -40] {
            let view = grid(k0, (640, 400));
            let whole = HeadStarts::default()
                .whole(exact(&values), 65536.0, k0, view.reach(), 20_000)
                .expect("a deep view has a head start");
            let starts = HeadStarts::default()
                .tiles(exact(&values), 65536.0, &view, 20_000, Loops::Following)
                .unwrap();
            assert_eq!(
                (starts.across, starts.tiles.len()),
                (640 / TILE, 640 / TILE * 400usize.div_ceil(TILE))
            );
            assert!(starts.tiles.iter().all(|tile| tile.skip >= whole.skip));
            assert!(
                starts.mean_skip() > whole.skip as f64 + 5.0,
                "2^{k0}: {}",
                starts.mean_skip()
            );
            for _ in 0..200 {
                let (x, y) = (random.below(640) as f32 + 0.5, random.below(400) as f32 + 0.5);
                let (tile, e) = starts.at(x, y);
                let start = &starts.tiles[tile];
                assert!(e.iter().all(|part| part.abs() <= 0.5 * TILE as f32));
                let across = |step: [f64; 2], down: [f64; 2]| {
                    [0, 1].map(|part| (e[0] as f64 * step[part] + e[1] as f64 * down[part]) as f32)
                };
                let u = across(view.step_x, view.step_y);
                let dc = view.at(x as f64, y as f64).map(|part| part * pow2(k0));
                let (z, slope) = iterated(&values, dc, start.skip as usize);
                let near = |got: [f32; 2], exponent: i32, base: [f64; 2], want: [f64; 2], size: f64| {
                    let got = [0, 1].map(|part| base[part] + ldexp(got[part] as f64, exponent));
                    (got[0] - want[0]).hypot(got[1] - want[1]) <= 1e-5 * size
                };
                let reference = unsplit(values[start.index as usize]);
                assert!(
                    near(
                        start.correction(u),
                        start.exponent,
                        reference,
                        z,
                        z[0].hypot(z[1]).max(1.0)
                    ),
                    "2^{k0}, {x} {y}"
                );
                let size = slope[0].hypot(slope[1]);
                assert!(
                    near(start.slope(u), start.exponent - k0, [0.0; 2], slope, size),
                    "2^{k0}, {x} {y}"
                );
            }
        }
    }

    #[test]
    fn a_landing_carried_on_is_the_one_walked_to() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let mut kept = Landings::<LONG>::default();
        let mut carried = |k0, limit| {
            let landing = Landing::find(
                exact(&values),
                k0 + 1,
                limit,
                65536.0,
                kept.nearest(k0 + 1, limit).as_ref(),
            )?;
            kept.keep(landing);
            assert!(kept.0.len() <= KEPT);
            Some(Cluster::of(&landing, k0).start(2.0, 1.0))
        };
        let fresh = |k0, limit| landing(&values, k0, limit).map(|landing| Cluster::of(&landing, k0).start(2.0, 1.0));
        for k0 in (-990..=-14).rev().step_by(7).chain([-400, -20, -30, -950]) {
            assert_eq!(carried(k0, 3000), fresh(k0, 3000), "2^{k0}");
        }
        assert_eq!(carried(-950, 700), fresh(-950, 700));
    }

    #[test]
    fn it_lands_inside_the_budget_and_the_orbit() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 3000);
        let skip = |values: &[OrbitValue], k0, limit| landing(values, k0, limit).map(|landing| landing.n);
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

        for limit in [100, 1100, 1200] {
            let starts = HeadStarts::default()
                .tiles(
                    exact(&values),
                    65536.0,
                    &grid(-200, (200, 100)),
                    limit,
                    Loops::Following,
                )
                .unwrap();
            assert!(starts.tiles.iter().all(|tile| (tile.skip as usize) < limit));
        }
    }

    /// Inside the set the pixels never drift apart, so only the work limit stops a tile.
    #[test]
    fn tiles_inside_the_set_stop() {
        let values = orbit_of([-0.1, 0.05], 2_000_000);
        let together = Cluster {
            centre: [0.0; 2],
            delta: [0.0; 2],
            terms: [[0.0; 2]; LONG],
            m: 0,
            n: 0,
        };
        let (starts, _) = together.split(
            exact(&values),
            65536.0,
            &grid(-40, (640, 400)),
            2_000_000,
            Loops::Following,
        );
        assert!(starts.tiles.iter().all(|tile| (tile.skip as usize) < 4 * WORK));
    }

    /// Regression test: the squares underflowed, and points that escape were drawn as inside.
    #[test]
    fn head_starts_change_no_count_beside_minibrots() {
        for name in ["minibrot60", "minibrot298"] {
            let m = crate::testing::ready(name, 1280, 720);
            let (orbit, basis) = (m.active_orbit().unwrap(), m.perturbation_basis());
            let (mut skipped, mut differ, mut passes) = (0, 0, [0, 0]);
            let points = (0..16).flat_map(|x| (0..9).map(move |y| (x as f32 * 80.0 + 20.5, y as f32 * 80.0 + 20.5)));
            for (x, y) in points {
                let count = |head| {
                    let (d, k) = (basis.at(x, y), basis.scale_exponent);
                    crate::perturbation::tally_perturbation(orbit, d, k, m.max_iterations, m.bailout, head, true).1
                };
                let (with, without) = (count(basis.head(x, y)), count(None));
                skipped += basis.head(x, y).map_or(0, |head| head.start.skip);
                differ += (with.iterations.abs_diff(without.iterations) > 2) as usize;
                passes = [passes[0] + with.passes, passes[1] + without.passes];
            }
            assert!(skipped > 0 && differ <= 5, "{name}: {differ} of 144 differ");
            assert!(passes[0] < 2 * passes[1], "{name}: {passes:?}");
        }
    }

    #[test]
    fn a_view_keeps_its_starts_and_has_none_with_stripes() {
        let mut m = state("deep10");
        m.update_perturbation_state();
        let starts = m.perturbation_basis().starts.expect("a head start");
        assert!(Arc::ptr_eq(&starts, &m.perturbation_basis().starts.unwrap()));
        assert_eq!(starts.across, m.width.div_ceil(TILE));
        // Points just outside belong to the nearest tile.
        assert_eq!(starts.at(-1.0, -1.0).0, 0);
        assert_eq!(starts.at(1e6, 1e6).0, starts.tiles.len() - 1);
        m.stripes.enabled = true;
        assert!(m.perturbation_basis().starts.is_none());
    }
}
