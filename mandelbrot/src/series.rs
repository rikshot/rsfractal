//! Skips the iterations that neighbouring pixels of a deep view have in common.
//!
//! While pixels stay together, `δ_n` is a power series in their distance from a centre. One series serves the whole
//! view for as long as it converges, then one per quarter, and so on down to tiles of [`TILE`] pixels, whose series
//! each pixel starts from. Must match `start_of` in `reference.wgsl` bit for bit.

use std::sync::{Arc, Mutex};

use rayon::prelude::*;

use crate::float::{cmul_flushed, exponent_f64, flush, fma, pow2};
use crate::jumps::{Cell, EXTENT, JUMP_TERMS, Jumping, over, spread_of};
use crate::kept::unless_taken;
use crate::perturbation::{OrbitValue, SMALL, cmul, norm_sqr_f64, scale_exponent_for, split_pair, unsplit};
use crate::returns::Map;
use crate::stripes::{STRIPE_TERMS, StripeSetup, StripeStart, TileStep};
use crate::wide::ldexp;

/// Terms a pixel evaluates.
pub const TERMS: usize = 16;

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

/// Pixels a side.
pub const TILE: usize = 64;

/// The smallest tiles that a thread carries on after [`spare_this_thread`]. Smaller ones start where these end.
const SPARING_TILE: usize = 256;

/// The most iterations that all tiles of a size carry on together. Inside the set they could go on for the whole
/// budget.
const WORK: usize = 1 << 18;

/// The same after [`spare_this_thread`].
const SPARING_WORK: usize = 1 << 16;

thread_local! {
    static SPARED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Gives the tiles that this thread works out shorter head starts from now on, for a web page's own thread, which has no
/// help and must not take long. Never where the benchmark is flown, as its route would change.
pub fn spare_this_thread() {
    SPARED.set(true);
}

/// About how many steps of a series a return is worth.
const RETURN_COST: usize = 16;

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
    /// One for each of the `cells`, if they have stripes.
    pub stripes: Vec<StripeStart>,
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
    /// From the steps and the first pixel, for a view that reaches `half` to its sides.
    pub(crate) fn of(frame: [(f64, f64); 3], half: (f64, f64), width: f64, height: f64) -> Self {
        let k0 = scale_exponent_for(half.0.abs().max(half.1.abs()));
        let [step_x, step_y, origin] = frame.map(|(re, im)| [re * pow2(-k0), im * pow2(-k0)]);
        Self {
            k0,
            step_x,
            step_y,
            origin,
            size: (width as usize, height as usize),
        }
    }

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

    /// Whether its pixels are less than one away from the other's.
    pub(crate) fn is_within_a_pixel(&self, other: &Self) -> bool {
        let same = (self.k0, self.step_x, self.step_y, self.size) == (other.k0, other.step_x, other.step_y, other.size);
        let off = [0, 1].map(|part| self.origin[part] - other.origin[part]);
        same && norm_sqr_f64(off) < norm_sqr_f64(self.step_x)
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
    pub smallest: &'a [(usize, [f64; 2])],
}

impl Precise<'_> {
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    #[inline(always)]
    pub(crate) fn at(&self, m: usize) -> [f64; 2] {
        let (z, tail) = (unsplit(self.values[m]), self.tails[m]);
        if z[0].abs().max(z[1].abs()) < SMALL as f64
            && let Ok(at) = self.smallest.binary_search_by_key(&m, |(index, _)| *index)
        {
            return self.smallest[at].1;
        }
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
    Jumping { landing: i32, stripes: Option<StripeSetup> },
    /// Go on from an inner view. Few need a start, so it needn't be long.
    Leaving,
    /// Follow the reference from return to return, or jump over the returns, for which the starts are also cells.
    Returning { jumping: bool },
    /// Iterate on their own, so a start is `z` itself, not its distance from the reference.
    Direct,
}

/// The starts of a view without a reference, from an orbit in f64 around its centre.
#[derive(Debug)]
pub(crate) struct Shallow {
    c: [f64; 2],
    limit: usize,
    bailout: f32,
    values: Vec<OrbitValue>,
    tails: Vec<[f32; 2]>,
    starts: HeadStarts,
}

static LAST: Mutex<Option<Arc<Shallow>>> = Mutex::new(None);

impl Shallow {
    pub(crate) fn of(c: [f64; 2], limit: usize, bailout: f32) -> Arc<Self> {
        if let Some(last) = unless_taken(&LAST)
            && let Some(last) = last
                .as_ref()
                .filter(|last| (last.c, last.limit, last.bailout) == (c, limit, bailout))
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
            bailout,
            values,
            tails,
            starts: HeadStarts::default(),
        });
        if let Some(mut last) = unless_taken(&LAST) {
            *last = Some(shallow.clone());
        }
        shallow
    }

    pub(crate) fn starts(&self, grid: &Grid) -> Option<Arc<Starts>> {
        let orbit = Precise {
            values: &self.values,
            tails: &self.tails,
            smallest: &[],
        };
        self.starts
            .tiles(orbit, self.bailout, grid, self.limit, (Loops::Direct, true))
    }
}

type StartsKey = (GridKey, Loops);

/// A view's starts, for a [`HeadStarts`] that may have dropped them since.
#[derive(Clone, Debug)]
pub struct KeptStarts(StartsKey, Arc<Starts>);

#[derive(Debug, Default)]
struct Kept {
    starts: Vec<(StartsKey, Option<Arc<Starts>>)>,
    long: Landings<LONG>,
    short: Landings<SHORT>,
    /// [`HeadStarts::whole_at_returns`] for this `k0` and reach.
    whole: Option<(i32, i32, Cluster<LONG>)>,
    whole_short: Option<(i32, i32, Cluster<SHORT>)>,
}

impl HeadStarts {
    /// The start of every tile of an inner view with a [`Map`].
    pub(crate) fn returns(&self, map: &Map, grid: &Grid, max_iterations: usize, jumping: bool) -> Option<Arc<Starts>> {
        let key = (grid.key(max_iterations), Loops::Returning { jumping });
        if let Some(starts) = self.kept(key) {
            return starts;
        }
        let starts = self
            .at_returns(map, grid, max_iterations, |kept| &mut kept.whole)
            .starts();
        let cells = jumping.then(|| {
            let tiles = self.at_returns(map, grid, max_iterations, |kept| &mut kept.whole_short);
            tiles.cells(|m| map.value(m))
        });
        let cells = cells.unwrap_or_default();
        self.keep(key, Some(Arc::new(Starts { cells, ..starts })))
    }

    fn at_returns<const N: usize>(
        &self,
        map: &Map,
        grid: &Grid,
        max_iterations: usize,
        whole: impl Fn(&mut Kept) -> &mut Option<(i32, i32, Cluster<N>)>,
    ) -> Tiles<N> {
        let scale = pow2(grid.k0);
        let whole = self.whole_at_returns(map, grid, max_iterations, whole);
        whole.split(grid, max_iterations, |cluster, radius, limit| {
            // A return costs more than a step.
            let limit = limit.min(cluster.n + (limit - cluster.n).div_ceil(RETURN_COST));
            map.carry_on(cluster, scale, radius, limit)
        })
    }

    /// The start of every tile of a view, at most `max_iterations` in.
    pub(crate) fn tiles(
        &self,
        values: Precise,
        bailout: f32,
        grid: &Grid,
        max_iterations: usize,
        (loops, shallow): (Loops, bool),
    ) -> Option<Arc<Starts>> {
        let key = (grid.key(max_iterations), loops);
        if let Some(starts) = self.kept(key) {
            return starts;
        }
        // Pixels that jump have to land within the table of jumps.
        let bailout = match loops {
            Loops::Jumping { .. } | Loops::Leaving => (EXTENT * EXTENT) as f32,
            _ => bailout,
        };
        let view = (values, bailout, grid.k0, grid.reach(), max_iterations);
        let long = || {
            let whole = self.landing::<LONG>(view, |kept| &mut kept.long);
            // A shallow view may have no start of its own, only its tiles.
            let whole = whole.or_else(|| shallow.then(|| Landing::none(grid)))?;
            let tiles = Cluster::of(&whole, grid.k0).split(grid, max_iterations, |cluster, radius, limit| {
                cluster.carry_on(values, bailout, grid.k0, radius, limit)
            });
            Some(match loops {
                Loops::Direct => tiles.alone(values).starts(),
                _ => tiles.starts(),
            })
        };
        let starts = match loops {
            Loops::Following | Loops::Direct | Loops::Returning { .. } => long(),
            Loops::Leaving => {
                let whole = self.landing::<SHORT>(view, |kept| &mut kept.short)?;
                let tiles = Cluster::of(&whole, grid.k0).split(grid, max_iterations, |cluster, _, _| cluster);
                Some(Starts {
                    cells: tiles.cells(|m| values.at(m)),
                    ..tiles.starts()
                })
            }
            Loops::Jumping { landing, stripes } => {
                let whole = self.landing::<SHORT>(view, |kept| &mut kept.short);
                whole.and_then(|whole| {
                    let tiles = Cluster::of(&whole, grid.k0).split(grid, max_iterations, |cluster, radius, limit| {
                        cluster.carry_on(values, bailout, grid.k0, radius, limit)
                    });
                    let starts = tiles.starts();
                    // Where pixels are too close to jump from there, they follow the reference from a longer start.
                    let close = starts.tiles.iter().any(|tile| tile.spread < landing);
                    let starts = if close { long()? } else { starts };
                    Some(Starts {
                        cells: tiles.cells(|m| values.at(m)),
                        stripes: stripes.map_or_else(Vec::new, |setup| tiles.stripes(values, grid.k0, &setup)),
                        ..starts
                    })
                })
            }
        };
        self.keep(key, starts.map(Arc::new))
    }

    /// The start of a whole view, around the reference. Goes on from that of a larger view.
    fn whole_at_returns<const N: usize>(
        &self,
        map: &Map,
        grid: &Grid,
        limit: usize,
        of: impl Fn(&mut Kept) -> &mut Option<(i32, i32, Cluster<N>)>,
    ) -> Cluster<N> {
        let k0 = grid.k0;
        // As a power of two, so that it seldom changes.
        let reach = k0 + exponent_f64(grid.reach()) + 1;
        let kept = unless_taken(&self.0).and_then(|mut kept| *of(&mut kept));
        let larger = kept.filter(|(_, of, cluster)| *of >= reach && cluster.n < limit);
        let from = match larger {
            Some((old, of, cluster)) if of == reach => return cluster.scaled(k0 - old),
            Some((old, _, cluster)) => cluster.scaled(k0 - old),
            None => Cluster::of(&Landing::none(grid), k0),
        };
        let whole = map.carry_on(from, pow2(k0), pow2(reach - k0), limit.saturating_sub(1));
        if let Some(mut kept) = unless_taken(&self.0) {
            *of(&mut kept) = Some((k0, reach, whole));
        }
        whole
    }

    fn kept(&self, key: StartsKey) -> Option<Option<Arc<Starts>>> {
        let kept = unless_taken(&self.0)?;
        let mut starts = kept.starts.iter();
        starts.find(|(of, _)| *of == key).map(|(_, starts)| starts.clone())
    }

    fn keep(&self, key: StartsKey, starts: Option<Arc<Starts>>) -> Option<Arc<Starts>> {
        if let Some(mut kept) = unless_taken(&self.0) {
            push(&mut kept.starts, (key, starts.clone()));
        }
        starts
    }

    pub(crate) fn lend(&self, starts: &Arc<Starts>) -> Option<KeptStarts> {
        let kept = unless_taken(&self.0)?;
        let is_it = |(key, kept): &(StartsKey, Option<Arc<Starts>>)| {
            let kept = kept.as_ref().filter(|kept| Arc::ptr_eq(kept, starts))?;
            Some(KeptStarts(*key, kept.clone()))
        };
        kept.starts.iter().find_map(is_it)
    }

    pub(crate) fn take_back(&self, KeptStarts(key, starts): &KeptStarts) {
        if self.kept(*key).is_none() {
            self.keep(*key, Some(starts.clone()));
        }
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

/// One of the two.
fn square_root([re, im]: [f64; 2]) -> [f64; 2] {
    let larger = (0.5 * (re.hypot(im) + re.abs())).sqrt();
    let other = if larger > 0.0 { 0.5 * im / larger } else { 0.0 };
    if re < 0.0 { [other, larger] } else { [larger, other] }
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

/// How many of a cluster's returns to the start of the reference are kept.
const REBASES_KEPT: usize = 16;

/// Points that still move together: `δ = delta + Σ termsⱼ·u^j`, where `u` is a point's distance from `centre`. Both are
/// over `2^k0`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cluster<const N: usize> {
    pub centre: [f64; 2],
    pub delta: [f64; 2],
    pub terms: [[f64; 2]; N],
    /// The index in the reference orbit.
    pub m: usize,
    pub n: usize,
    /// The indices from which it went back to the start of the reference, the last one first.
    pub rebased_from: [Option<u32>; REBASES_KEPT],
    /// The steps that it made together with the reference.
    pub followed: usize,
    pub sides: Sides,
}

/// Which way from zero the last points of a cluster were: right, up, left or down. That tells the two roots of a point
/// apart for all of the cluster, as it never reaches as far as zero.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Sides([u64; Self::STEPS / 32]);

impl Sides {
    const STEPS: usize = 512;

    fn keep(&mut self, n: usize, [re, im]: [f64; 2]) {
        let side = match re.abs() >= im.abs() {
            true => 2 * (re < 0.0) as u64,
            false => 1 + 2 * (im < 0.0) as u64,
        };
        let (word, bit) = (n / 32 % self.0.len(), 2 * (n % 32));
        self.0[word] = self.0[word] & !(3 << bit) | side << bit;
    }

    fn at(&self, n: usize) -> [f64; 2] {
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
            [(self.0[n / 32 % self.0.len()] >> (2 * (n % 32)) & 3) as usize]
    }
}

impl<const N: usize> Cluster<N> {
    /// Walks back from here. Backwards the points come closer together with every step, so this is stable.
    fn stripes(&self, values: Precise, k0: i32, pixel: f64, setup: &StripeSetup) -> StripeStart {
        /// More steps than this take longer than they save.
        const FARTHEST: usize = 2048;
        /// The largest term that may be left out, in pixels.
        const LEFT_OUT: f64 = 1.0 / (1u32 << 12) as f64;
        let radius = 0.5 * TILE as f64 * pixel * 2f64.sqrt();
        let size = |v: [f64; 2]| norm_sqr_f64(v).sqrt();
        let c = self.centre.map(|part| ldexp(part, k0));
        let mut terms: [_; STRIPE_TERMS + 1] =
            std::array::from_fn(|j| if j == 0 { self.delta } else { self.terms[j - 1] });
        let mut back = Vec::with_capacity(setup.steps.min(self.n));
        let (mut m, mut left) = (self.m, self.rebased_from.iter().flatten());
        for n in (self.n.saturating_sub(setup.steps + FARTHEST)..self.n).rev() {
            if back.len() >= setup.steps && back.last().is_some_and(|step: &TileStep| step.whole) {
                break;
            }
            // All pixels start from zero.
            if n == 0 {
                back.push(TileStep {
                    terms: Default::default(),
                    z: [0.0; 2],
                    size: 0.0,
                    whole: true,
                    index: 0,
                });
                break;
            }
            if m == 0 {
                // Its distance from where it was in the reference before it went back to the start.
                let Some(before) = left.next() else { break };
                let z = values.at(*before as usize);
                (terms[0], m) = ([terms[0][0] - z[0], terms[0][1] - z[1]], *before as usize);
            }
            m -= 1;
            let reference = values.at(m);
            let side = match n < self.followed {
                true => reference,
                false if self.n - n > Sides::STEPS => break,
                false => self.sides.at(n),
            };
            let moved = [terms[0][0] - c[0], terms[0][1] - c[1]];
            let square = cmul(reference, reference);
            let root = square_root([square[0] + moved[0], square[1] + moved[1]]);
            let opposite = root[0] * side[0] + root[1] * side[1] < 0.0;
            let z = if opposite { root.map(|part| -part) } else { root };
            // z² = reference² + moved, and the same for the terms, whose squares add up.
            terms[0] = cmul(moved, over([reference[0] + z[0], reference[1] + z[1]]));
            terms[1][0] -= ldexp(1.0, k0);
            let half = over(z.map(|part| 2.0 * part));
            for j in 1..terms.len() {
                let mut sum = terms[j];
                for i in 1..j {
                    let pair = cmul(terms[i], terms[j - i]);
                    sum = [sum[0] - pair[0], sum[1] - pair[1]];
                }
                terms[j] = cmul(sum, half);
            }
            let left_out = size(terms[STRIPE_TERMS]) * radius.powi(STRIPE_TERMS as i32);
            back.push(TileStep {
                terms,
                z,
                size: radius * size(terms[1]) / size(z),
                whole: left_out <= LEFT_OUT * pixel * size(terms[1]),
                index: m as u32,
            });
        }
        StripeStart::find(self.n, &back, setup)
    }

    fn of(landing: &Landing<N>, k0: i32) -> Self {
        let down = k0 - landing.reach;
        Self {
            centre: [0.0; 2],
            delta: [0.0; 2],
            terms: std::array::from_fn(|j| landing.e[j].map(|part| ldexp(part, down * (j as i32 + 1)))),
            m: landing.n,
            n: landing.n,
            rebased_from: [None; REBASES_KEPT],
            followed: landing.n,
            sides: Sides::default(),
        }
    }

    /// The same points for distances over `2^by` more.
    fn scaled(mut self, by: i32) -> Self {
        self.centre = self.centre.map(|part| ldexp(part, -by));
        for (j, term) in (1..).zip(&mut self.terms) {
            *term = term.map(|part| ldexp(part, by * j));
        }
        self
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

    pub(crate) fn powers(radius: f64) -> [f64; N] {
        std::array::from_fn(|j| radius.powi(j as i32))
    }

    /// Whether the terms stand for every point within the radius of these `powers`, and none escapes. `size` is the `|z|²`
    /// of the centre.
    pub(crate) fn holds(terms: &[[f64; 2]; N], powers: &[f64; N], size: f64, bailout: f64) -> bool {
        // Compared as squares.
        let allowed = LEAST * LEAST;
        let first = norm_sqr_f64(terms[0]);
        let dropped = |j: usize| norm_sqr_f64(terms[j]) * powers[j] * powers[j];
        // At least the size of all terms after the first together.
        let rest: f64 = (1..N)
            .map(|j| (terms[j][0].abs() + terms[j][1].abs()) * powers[j])
            .sum();
        let radius = powers[1];
        let largest = 2.0 * (size + 2.25 * first * radius * radius);
        // Beside a deep minibrot the orbit returns so close to zero that the squares would underflow.
        let held = first > SMALLEST && size > SMALLEST;
        held && largest < bailout
            && rest * rest <= 0.25 * first
            && (N - DROPPED..N).all(|j| dropped(j) <= allowed * first)
    }

    /// Iterates for as long as the terms stand for every point within `radius` and the first outweighs the others, up to
    /// `limit` iterations in.
    fn carry_on(mut self, values: Precise, bailout: f32, k0: i32, radius: f64, limit: usize) -> Self {
        let scale = pow2(k0);
        let c = self.centre.map(|part| part * scale);
        let powers = Self::powers(radius);
        while self.n < limit {
            let z = values.at(self.m);
            let full = [z[0] + self.delta[0], z[1] + self.delta[1]];
            self.sides.keep(self.n, full);
            let mut terms = stepped(&self.terms, full.map(|part| 2.0 * part));
            terms[0][0] += scale;
            let step = cmul([z[0] + full[0], z[1] + full[1]], self.delta);
            let delta = [step[0] + c[0], step[1] + c[1]];

            let next = values.at(self.m + 1);
            let full = [next[0] + delta[0], next[1] + delta[1]];
            let size = norm_sqr_f64(full);
            if !Self::holds(&terms, &powers, size, bailout as f64) {
                break;
            }
            (self.terms, self.delta) = (terms, delta);
            (self.m, self.n) = (self.m + 1, self.n + 1);
            if size < norm_sqr_f64(delta) || self.m + 1 >= values.len() {
                self.rebased_from.rotate_right(1);
                (self.rebased_from[0], self.delta, self.m) = (Some(self.m as u32), full, 0);
            }
        }
        self
    }

    /// The view's tiles, by halving it until they are small enough. `carry` takes a cluster on, for points up to a radius
    /// from its centre and up to so many iterations in.
    fn split(self, grid: &Grid, max_iterations: usize, carry: impl Fn(Self, f64, usize) -> Self + Sync) -> Tiles<N> {
        let (width, height) = grid.size;
        let pixel = norm_sqr_f64(grid.step_x).sqrt();
        let limit = max_iterations.saturating_sub(1);
        let mut side = TILE;
        while side < width.max(height) {
            side *= 2;
        }
        let (mut across, mut clusters) = (1, vec![self]);
        let spared = SPARED.get();
        loop {
            // Half a tile's diagonal, and a few pixels for points just outside.
            let radius = (side as f64 * std::f64::consts::FRAC_1_SQRT_2 + 3.0) * pixel;
            // The first level only covers what the whole view's series already does.
            if side == TILE || clusters.len() > 1 || side < width.max(height) {
                let (columns, rows) = (width.div_ceil(side).max(1), height.div_ceil(side).max(1));
                let longest = match spared {
                    true if side < SPARING_TILE => 0,
                    true => (SPARING_WORK / (columns * rows)).max(SHORTEST),
                    false => (WORK / (columns * rows)).max(SHORTEST),
                };
                let carried = |index: usize| {
                    let (x, y) = (index % columns, index / columns);
                    let parent: &Self = match clusters.len() {
                        1 => &clusters[0],
                        _ => &clusters[y / 2 * across + x / 2],
                    };
                    let middle = |cell: usize| (cell as f64 + 0.5) * side as f64;
                    let limit = limit.min(parent.n + longest);
                    carry(parent.moved(grid.at(middle(x), middle(y))), radius, limit)
                };
                clusters = (0..columns * rows).into_par_iter().map(carried).collect();
                across = columns;
            }
            if side == TILE {
                break;
            }
            side /= 2;
        }
        Tiles {
            across,
            clusters,
            pixel,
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

/// A view's tiles, row by row, and how far apart its pixels are over `2^k0`.
struct Tiles<const N: usize> {
    across: usize,
    clusters: Vec<Cluster<N>>,
    pixel: f64,
}

impl<const N: usize> Tiles<N> {
    fn power(&self) -> i32 {
        // Half a tile is between a half and one in the cells' units.
        -1 - exponent_f64(0.5 * TILE as f64 * self.pixel)
    }

    fn starts(&self) -> Starts {
        let start = |cluster: &Cluster<N>| cluster.start(TILE as f64 * self.pixel, self.pixel);
        Starts {
            across: self.across,
            tiles: self.clusters.iter().map(start).collect(),
            cells: Vec::new(),
            power: self.power(),
            spread: spread_of(ldexp(self.pixel, self.power())),
            stripes: Vec::new(),
        }
    }

    fn stripes(&self, values: Precise, k0: i32, setup: &StripeSetup) -> Vec<StripeStart> {
        let clusters = self.clusters.par_iter();
        clusters
            .map(|cluster| cluster.stripes(values, k0, self.pixel, setup))
            .collect()
    }

    /// With `z` itself, not its distance from the reference.
    fn alone(mut self, values: Precise) -> Self {
        for Cluster { delta, m, .. } in &mut self.clusters {
            let z = values.at(*m);
            (*delta, *m) = ([z[0] + delta[0], z[1] + delta[1]], 0);
        }
        self
    }

    fn cells(&self, values: impl Fn(usize) -> [f64; 2]) -> Vec<Cell> {
        let power = self.power();
        let cell = |cluster: &Cluster<N>| {
            let (z, delta) = (values(cluster.m), cluster.delta);
            let scaled = |j: usize| cluster.terms[j].map(|part| ldexp(part, -power * (j as i32 + 1)));
            Cell::new(
                [z[0] + delta[0], z[1] + delta[1]],
                cluster.n as u32,
                std::array::from_fn(scaled),
            )
        };
        self.clusters.iter().map(cell).collect()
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
    use crate::perturbation::PINNED;
    use crate::stripes::Stripes;
    use crate::testing::{Random, orbit_of, state};

    /// The orbit as it is, without tails.
    fn exact(values: &[OrbitValue]) -> Precise<'_> {
        static NONE: [[f32; 2]; 20_000] = [[0.0; 2]; 20_000];
        let tails = if values.len() <= NONE.len() {
            &NONE[..values.len()]
        } else {
            vec![[0.0; 2]; values.len()].leak()
        };
        Precise {
            values,
            tails,
            smallest: &[],
        }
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
        starts_are_right(|starts, whole| assert!(starts.mean_skip() > whole.skip as f64 + 5.0));
        // The test's own thread.
        spare_this_thread();
        starts_are_right(|starts, whole| {
            let skips = |x: usize, y: usize| starts.tiles[y * starts.across + x].skip;
            assert!((0..4).all(|i| skips(i, i) == skips(0, 0)), "where the larger tile ends");
            assert!(starts.mean_skip() > whole.skip as f64);
        });
        SPARED.set(false);
    }

    fn starts_are_right(check: impl Fn(&Starts, &Start)) {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 20_000);
        let mut random = Random::new();
        for k0 in [-14, -20, -30, -40] {
            let view = grid(k0, (640, 400));
            let whole = HeadStarts::default()
                .whole(exact(&values), 65536.0, k0, view.reach(), 20_000)
                .expect("a deep view has a head start");
            let starts = HeadStarts::default()
                .tiles(exact(&values), 65536.0, &view, 20_000, (Loops::Following, false))
                .unwrap();
            assert_eq!(
                (starts.across, starts.tiles.len()),
                (640 / TILE, 640 / TILE * 400usize.div_ceil(TILE))
            );
            assert!(starts.tiles.iter().all(|tile| tile.skip >= whole.skip));
            check(&starts, &whole);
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
                    (Loops::Following, false),
                )
                .unwrap();
            assert!(starts.tiles.iter().all(|tile| (tile.skip as usize) < limit));
        }
    }

    /// The start of a tile's stripes, against iterating its pixels one by one.
    #[test]
    fn stripes_start_where_iterating_takes_them() {
        let values = orbit_of([-0.743_643_9, 0.131_825_9], 20_000);
        let mut random = Random::new();
        for (k0, memory) in [(-14, 8.0), (-20, 24.0), (-30, 24.0), (-40, 8.0)] {
            let setup = Stripes {
                enabled: true,
                density: 5,
                blend: 1.0,
                memory,
            }
            .setup(65536.0)
            .unwrap();
            let view = grid(k0, (640, 400));
            let loops = Loops::Jumping {
                landing: -36,
                stripes: Some(setup),
            };
            let starts = HeadStarts::default()
                .tiles(exact(&values), 65536.0, &view, 20_000, (loops, false))
                .unwrap();
            assert!(starts.stripes.iter().all(|start| start.after > 0), "2^{k0}");
            let (mut worst, mut worst_sum) = (0f64, 0f64);
            for _ in 0..200 {
                let (x, y) = (random.below(640) as f32 + 0.5, random.below(400) as f32 + 0.5);
                let (tile, e) = starts.at(x, y);
                let start = &starts.stripes[tile];
                let u: [f64; 2] = [0, 1].map(|part| e[0] as f64 * view.step_x[part] + e[1] as f64 * view.step_y[part]);
                let dc = view.at(x as f64, y as f64).map(|part| part * pow2(k0));
                let n = start.after as usize - 1;
                let (z, slope) = iterated(&values, dc, n);
                let terms = start.terms.map(|term| term.map(|part| ldexp(part as f64, PINNED)));
                let add = |a: [f64; 2], b: [f64; 2]| [a[0] + b[0], a[1] + b[1]];
                let delta = terms.iter().rev().fold([0.0; 2], |sum, term| add(cmul(sum, u), *term));
                let got = add(unsplit(values[start.index as usize]), delta);
                // In pixels.
                let pixel = pow2(k0) * norm_sqr_f64(view.step_x).sqrt() * slope[0].hypot(slope[1]);
                let off = (got[0] - z[0]).hypot(got[1] - z[1]) / pixel.max(1e-300);
                worst = worst.max(off);
                let sums = (n.saturating_sub(3 * setup.steps)..n).fold([0.0; 2], |[sum, weight], n| {
                    let (z, _) = iterated(&values, dc, n + 1);
                    let term = 0.5 + 0.5 * (setup.density as f64 * z[1].atan2(z[0])).sin();
                    let (alpha, beta) = (setup.alpha as f64, setup.beta as f64);
                    [beta * sum + alpha * term, beta * weight + alpha]
                });
                let of = |sums: [f64; 2]| if sums[1] > 0.0 { sums[0] / sums[1] } else { 0.0 };
                let counts = (setup.beta as f64).powi((starts.tiles[tile].skip as usize - n) as i32);
                worst_sum = worst_sum.max(counts * (of(sums) - of(start.sums.map(f64::from))).abs());
            }
            assert!(
                worst < 1e-3 && worst_sum < 1.0 / 4096.0,
                "2^{k0}, memory {memory}: {worst:e} pixels, {worst_sum:e}"
            );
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
            rebased_from: [None; REBASES_KEPT],
            followed: 0,
            sides: Sides::default(),
        };
        let grid = grid(-40, (640, 400));
        let tiles = together.split(&grid, 2_000_000, |cluster, radius, limit| {
            cluster.carry_on(exact(&values), 65536.0, grid.k0, radius, limit)
        });
        assert!(tiles.clusters.iter().all(|cluster| cluster.n < 4 * WORK));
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
    fn a_view_keeps_its_starts() {
        let mut m = state("deep10");
        m.update_perturbation_state();
        let starts = m.perturbation_basis().starts.expect("a head start");
        assert!(Arc::ptr_eq(&starts, &m.perturbation_basis().starts.unwrap()));
        assert_eq!(starts.across, m.width.div_ceil(TILE));
        // Even after others have pushed them out.
        let lent = m.work_out_ahead().expect("its starts");
        let mut other = m.clone();
        for _ in 0..=KEPT {
            other.max_iterations -= 1;
            other.perturbation_basis();
        }
        m.take_back(&lent);
        assert!(Arc::ptr_eq(&starts, &m.perturbation_basis().starts.unwrap()));
        // Points just outside belong to the nearest tile.
        assert_eq!(starts.at(-1.0, -1.0).0, 0);
        assert_eq!(starts.at(1e6, 1e6).0, starts.tiles.len() - 1);
        // Stripes need every step unless the view jumps.
        m.stripes.enabled = true;
        assert!(
            m.perturbation_basis()
                .starts
                .is_some_and(|starts| !starts.stripes.is_empty())
        );
        m.keep_table();
        assert!(m.perturbation_basis().starts.is_none());
    }
}
