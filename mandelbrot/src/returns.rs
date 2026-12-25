//! A large minibrot is a slightly bent copy of the set. From one return next to zero to the next, a pixel's `ζ` (see
//! [`crate::ladder`]) goes to `ζ² + c' + Σ hᵢⱼ·ζ²ⁱ·τʲ`, with `i + j ≥ 2`, where `τ` is its `c'` minus the reference's.
//! [`Map`] holds the `hᵢⱼ`.
//!
//! In views too small for f32, pixels follow the reference and iterate their distance `δ` from its `ζ`. With `ω` the
//! difference of the two `ζ²`, `δ` becomes `ω + τ` plus the difference of the sums.

use std::sync::{Arc, Mutex};

use crate::black::{Black, Family};
use crate::cells::{Layout, Split, WIDE};
use crate::float::{chebyshev, cmul_flushed, exponent_f64, flush, fma, ldexp, norm_sq, pow2};
use crate::jumps::{Bend, JumpKey, Jumps, Limits, PATIENCE, Place, STEP_BITS, Spread, add, along, least_spread, over};
use crate::kept::unless_taken;
use crate::perturbation::{cmul, norm_sqr_f64, scale_by};
use crate::series::{Cluster, Grid, HeadStarts, Precise, Starts, stepped};
use crate::shading::{Dzdc, Track};

/// The highest `i + j`.
pub const MOST: usize = 8;

/// The bailout. No point of the minibrot goes farther than `|ζ| = 2`, and the others can go on without the map.
pub(crate) const BAILOUT: f32 = 4.0;

/// The largest error of the terms left out, in pixels.
const TOLERANCE: f64 = 1.0 / 1024.0;

/// How many pixels a point may be off after a return, as it is held to `2^-32`, and the bend to `2^-24` of itself.
const ROUNDING: f64 = 1.0 / 2048.0;

/// The largest error of `δ`, of itself, by the terms left out where pixels follow the reference.
const TOLERANCE_OF_OFFSETS: f64 = 1.0 / (1u32 << 22) as f64;

/// Smaller views aren't worth a search for black areas.
const LEAST_FOR_BLACK: usize = 128;

/// Pixels closer than this could underflow.
const CLOSEST: f64 = 1e-30;

/// A point never escapes if a disc around an earlier point of its orbit maps into itself. These are the radii to try.
const RADII: [f32; 4] = [1.0 / 32.0, 1.0 / 512.0, 1.0 / 8192.0, 1.0 / 262144.0];

/// How much of the radius may be used, to have room for rounding.
const USED: f32 = 0.95;

/// Brent's cycle detection, with discs around the earlier point.
struct Trap {
    old: [f32; 2],
    /// How large the discs have become since then, at most.
    radii: [f32; 4],
    power: u32,
    left: u32,
}

impl Trap {
    fn new(at: [f32; 2]) -> Self {
        Self {
            old: at,
            radii: RADII,
            power: 1,
            left: 1,
        }
    }

    /// After a step to `at` with this slope. True if the point stays for ever.
    #[inline(always)]
    fn closes(&mut self, at: [f32; 2], slope: [f32; 2], curve: f32) -> bool {
        let grows = norm_sq(slope[0], slope[1]).sqrt();
        self.radii = self.radii.map(|radius| (grows + curve * radius) * radius);
        let off = norm_sq(at[0] - self.old[0], at[1] - self.old[1]).sqrt();
        if (0..RADII.len()).any(|i| off + self.radii[i] <= USED * RADII[i]) {
            return true;
        }
        self.left -= 1;
        if self.left == 0 {
            *self = Self {
                power: 2 * self.power,
                left: 2 * self.power,
                ..Self::new(at)
            };
        }
        false
    }
}

type Terms = [[[f32; 2]; MOST + 1]; MOST + 1];

#[derive(Debug)]
pub struct Map {
    /// The reference's `c'`.
    origin: [f64; 2],
    /// The highest `i + j` that matters.
    pub degree: usize,
    /// `hᵢⱼ`
    terms: Terms,
    /// At least half the map's second derivative in `ζ`.
    pub curve: f32,
    /// The reference's `ζ` after each return if pixels follow it, else empty.
    reference: Vec<[f32; 2]>,
    /// What rounding it to f32 left out.
    tails: Vec<[f32; 2]>,
    /// `reference` in f64.
    precise: Vec<[f64; 2]>,
    /// The terms in f64.
    way: Series,
    starts: HeadStarts,
    /// The black of the last view, for its pixels.
    black: Mutex<Option<(Grid, Arc<Black>)>>,
    /// The largest `|τ|` the map is good for.
    reach: f64,
    jumps: Mutex<Option<Arc<Jumps>>>,
}

/// The terms up to one more than [`MOST`], by degree and then by the power of `τ`.
pub(crate) type Series = [[[f64; 2]; MOST + 2]; MOST + 2];

/// The way of `z₁ = c + u + δc` through the steps of the reference up to `period`, as a series in `v` and `τ`, for
/// `u = by_v·v` and `δc = by_c·τ`.
fn series(orbit: Precise, period: usize, by_v: [f64; 2], by_c: [f64; 2]) -> Series {
    let mut terms = Series::default();
    terms[1][0] = by_v;
    terms[1][1] = by_c;
    for n in 1..period {
        let twice = orbit.at(n).map(|part| 2.0 * part);
        let mut next = Series::default();
        for degree in 1..next.len() {
            for j in 0..=degree {
                let mut sum = cmul(twice, terms[degree][j]);
                // Every pair twice, but the square of the middle one.
                for first in 1..=degree / 2 {
                    let second = degree - first;
                    let doubled = if first == second { 1.0 } else { 2.0 };
                    for of_first in j.saturating_sub(second)..=j.min(first) {
                        let product = cmul(terms[first][of_first], terms[second][j - of_first]);
                        sum = [sum[0] + doubled * product[0], sum[1] + doubled * product[1]];
                    }
                }
                next[degree][j] = sum;
            }
        }
        next[1][1] = [next[1][1][0] + by_c[0], next[1][1][1] + by_c[1]];
        terms = next;
    }
    terms
}

/// The most that the terms of each degree are for these `|v|` and `|τ|`.
fn sizes(series: &Series, v: f64, tau: f64) -> [f64; MOST + 2] {
    std::array::from_fn(|degree| {
        let term = |j: usize| norm_sqr_f64(series[degree][j]).sqrt() * v.powi((degree - j) as i32) * tau.powi(j as i32);
        if degree < 2 { 0.0 } else { (0..=degree).map(term).sum() }
    })
}

/// The terms of a degree from two to `degree`.
fn bent(series: &Series, degree: usize) -> Terms {
    let mut terms = Terms::default();
    for (i, terms) in terms.iter_mut().enumerate() {
        for (j, term) in terms.iter_mut().enumerate() {
            if (2..=degree).contains(&(i + j)) {
                *term = series[i + j][j].map(|part| flush(part as f32));
            }
        }
    }
    terms
}

/// `Σ termsᵢⱼ·vⁱ·τʲ` with its slopes in `v` and `τ`.
#[inline(always)]
fn bend_at(own: &[[f32; 2]; MOST + 1], own_slopes: &[[f32; 2]; MOST + 1], degree: usize, v: [f32; 2]) -> [[f32; 2]; 3] {
    let (mut bend, mut by_v, mut by_tau) = ([0.0; 2], [0.0; 2], [0.0; 2]);
    for i in (0..=degree).rev() {
        by_v = along(v, by_v, bend);
        bend = along(v, bend, own[i]);
        by_tau = along(v, by_tau, own_slopes[i]);
    }
    [bend, by_v, by_tau]
}

/// The terms of each `vⁱ` for one `τ`, and their slopes in it.
fn for_pixel(terms: &Terms, degree: usize, tau: [f32; 2]) -> [[[f32; 2]; MOST + 1]; 2] {
    let mut own = [[[0.0; 2]; MOST + 1]; 2];
    for i in 0..=degree {
        let (mut sum, mut slope) = ([0.0; 2], [0.0; 2]);
        for j in (0..=degree - i).rev() {
            slope = along(tau, slope, sum);
            sum = along(tau, sum, terms[i][j]);
        }
        (own[0][i], own[1][i]) = (sum, slope);
    }
    own
}

/// Where the pixels of a view are, as `c' = x·step_x + y·step_y + origin`, in two parts. The first has so few digits that
/// f32 makes no error in it.
#[derive(Clone, Debug, PartialEq)]
pub struct Places {
    /// The steps and the origin.
    pub exact: [[f32; 2]; 3],
    pub rest: [[f32; 2]; 3],
    /// The same for `τ`, in one part.
    pub tau: [[f32; 2]; 3],
    /// Where the pixels start that follow the reference, for steps over `2^unit`.
    pub starts: Option<Arc<Starts>>,
    pub unit_steps: [[f32; 2]; 2],
    pub unit: i32,
    pub black: Option<Arc<Black>>,
    pub jumping: Option<JumpingReturns>,
}

/// What pixels need that jump over returns.
#[derive(Clone, Debug)]
pub struct JumpingReturns {
    pub jumps: Arc<Jumps>,
    /// From the jumps' `c'` to `τ = 0`.
    pub offset: [f32; 2],
    pub limits: Limits,
}

/// A pixel's own `c'`, also from that of the table of jumps, and the terms of its return map.
struct OwnReturns {
    c: Split,
    off: [f32; 2],
    terms: [[f32; 2]; MOST + 1],
    slopes: [[f32; 2]; MOST + 1],
}

impl OwnReturns {
    fn of(map: &Map, places: &Places, jumping: &JumpingReturns, x: f32, y: f32) -> Self {
        let (c, tau) = places.at(jumping.jumps.key.layout(), x, y);
        let [terms, slopes] = for_pixel(&map.terms, map.degree, tau);
        Self {
            c,
            off: [0, 1].map(|part| tau[part] + jumping.offset[part]),
            terms,
            slopes,
        }
    }
}

/// Where [`Map::walk`] ends.
enum Walked {
    /// With this `|ζ|²` after so many returns.
    Left(f32, usize),
    Stays,
    /// Too close to its neighbours to go on from here.
    Close(Split, usize, Spread),
}

fn square([re, im]: [f32; 2]) -> [f32; 2] {
    [flush(fma(re - im, re + im, 0.0)), flush(2.0 * re * im)]
}

/// `x·step_x + y·step_y + origin`
#[inline(always)]
fn place([step_x, step_y, origin]: [[f32; 2]; 3], x: f32, y: f32) -> [f32; 2] {
    [0, 1].map(|part| fma(x, step_x[part], fma(y, step_y[part], origin[part])))
}

impl PartialEq for JumpingReturns {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.jumps, &other.jumps) && (self.offset, self.limits) == (other.offset, other.limits)
    }
}

impl Places {
    /// The grid is of `τ`.
    pub(crate) fn of(map: &Map, grid: &Grid, max: usize, jumps: Option<&Arc<Jumps>>) -> Self {
        let scale = pow2(grid.k0);
        let [step_x, step_y, origin] = [grid.step_x, grid.step_y, grid.origin].map(|v| v.map(|part| part * scale));
        let steps = [step_x, step_y];
        let size = grid.size.0.max(grid.size.1) as f64;
        let absolute = [0, 1].map(|part| origin[part] + map.origin[part]);
        let largest = |v: [f64; 2]| v[0].abs().max(v[1].abs());
        let reach = (largest(steps[0]) + largest(steps[1])) * size + largest(absolute);
        // Pixels are at halves.
        let digit = pow2(exponent_f64(reach) + 1 - 22);
        let frame = [steps[0], steps[1], absolute];
        let exact = frame.map(|v| v.map(|part| (part / digit).round() * digit));
        let rest = [0, 1, 2].map(|i| [0, 1].map(|part| flush((frame[i][part] - exact[i][part]) as f32)));
        let starts = map.starts(grid, max, jumps.is_some());
        let whole = starts.as_ref().is_some_and(|starts| starts.complete());
        let jumping = jumps.filter(|_| whole).map(|jumps| JumpingReturns {
            jumps: jumps.clone(),
            offset: [0, 1].map(|part| (map.origin[part] - jumps.key.c[part]) as f32),
            limits: Limits::of(grid.size.0 as f64, false),
        });
        Self {
            exact: exact.map(|v| v.map(|part| part as f32)),
            rest,
            tau: [steps[0], steps[1], origin].map(|v| v.map(|part| flush(part as f32))),
            starts,
            unit_steps: [grid.step_x, grid.step_y].map(|v| v.map(|part| flush(part as f32))),
            unit: grid.k0,
            black: map.black(grid),
            jumping,
        }
    }

    /// A pixel's `c'` and `τ`.
    #[inline(always)]
    fn at(&self, layout: &Layout, x: f32, y: f32) -> (Split, [f32; 2]) {
        let (base, exact) = layout.settled([0.0; 2], place(self.exact, x, y));
        let [step_x, step_y, origin] = self.rest;
        let origin = [0, 1].map(|part| origin[part] + exact[part]);
        ((base, place([step_x, step_y, origin], x, y)), place(self.tau, x, y))
    }
}

impl Map {
    /// For the return after `period` steps with the slope `a`, where `by_c` takes a `δc` to a `τ`, for `|τ|` up to
    /// `reach` and pixels `apart` in `c'`. `None` if the series is too long or f32 too coarse.
    pub(crate) fn new(
        orbit: Precise,
        period: usize,
        a: [f64; 2],
        by_c: [f64; 2],
        reach: f64,
        apart: f64,
    ) -> Option<Self> {
        let mut way = series(orbit, period, over(cmul(a, a)), over(by_c));
        for term in way.iter_mut().flatten() {
            *term = cmul(a, *term);
        }
        let bends = sizes(&way, BAILOUT as f64, reach);
        let left_out = |sizes: &[f64; MOST + 2], degree: usize| sizes[degree + 1..].iter().sum::<f64>();
        let enough = |sizes: &[f64; MOST + 2], allowed: f64| (2..=MOST).find(|d| left_out(sizes, *d) <= allowed);
        let rounding = 2f64.powi(-32) + bends.iter().sum::<f64>() * 2f64.powi(-24);
        let alone = enough(&bends, TOLERANCE * apart).filter(|_| rounding <= ROUNDING * apart);
        let (degree, precise): (_, Vec<_>) = match alone {
            Some(degree) => (degree, Vec::new()),
            None if apart >= CLOSEST => {
                // The slope of a term is at most its degree times larger, for `|v|` and `|τ|` of at least one.
                let mut slopes = sizes(&way, BAILOUT as f64, reach.max(1.0));
                slopes
                    .iter_mut()
                    .enumerate()
                    .for_each(|(degree, size)| *size *= degree as f64);
                let values = (period..orbit.len()).step_by(period).map(|n| cmul(a, orbit.at(n)));
                (
                    enough(&slopes, TOLERANCE_OF_OFFSETS)?,
                    std::iter::once([0.0; 2]).chain(values).collect(),
                )
            }
            None => return None,
        };
        // `½·f'' = 1 + ∂E/∂v + 2·v·∂²E/∂v²`, for the bend `E`, a little beyond the bailout.
        let curve = (2..=degree).flat_map(|degree| (0..degree).map(move |j| (degree, j)));
        let curve = curve.map(|(degree, j)| {
            let i = (degree - j) as f64;
            let size = norm_sqr_f64(way[degree][j]).sqrt() * reach.powi(j as i32);
            size * i * (2.0 * i - 1.0) * (1.1 * BAILOUT as f64).powi((degree - j) as i32 - 1)
        });
        let curve = 1.0 + curve.sum::<f64>();
        Some(Self {
            origin: cmul(a, orbit.at(period)),
            degree,
            terms: bent(&way, degree),
            curve: curve as f32,
            reference: precise
                .iter()
                .map(|value| value.map(|part| flush(part as f32)))
                .collect(),
            tails: precise
                .iter()
                .map(|value| value.map(|part| (part - flush(part as f32) as f64) as f32))
                .collect(),
            precise,
            way,
            starts: HeadStarts::default(),
            black: Mutex::default(),
            jumps: Mutex::default(),
            reach,
        })
    }

    /// The table of jumps over returns with this key, if it is the last one.
    pub(crate) fn kept_jumps(&self, key: &JumpKey) -> Option<Arc<Jumps>> {
        let last = unless_taken(&self.jumps)?.clone()?;
        (last.key == *key).then_some(last)
    }

    /// Takes about a tenth of a second unless the table is kept.
    pub(crate) fn make_jumps(&self, key: &JumpKey) -> Arc<Jumps> {
        self.kept_jumps(key).unwrap_or_else(|| {
            let jumps = Jumps::of_returns(key, &self.bend(key.c));
            if let Some(mut last) = unless_taken(&self.jumps) {
                *last = Some(jumps.clone());
            }
            jumps
        })
    }

    /// Of a view of this `radius` around this `τ`.
    pub(crate) fn jump_key(&self, tau: [f64; 2], radius: f64) -> Option<JumpKey> {
        let c = [0, 1].map(|part| self.origin[part] + tau[part]);
        self.follows().then(|| JumpKey::of(c, radius, BAILOUT))?
    }

    /// Whether these jumps serve that view.
    pub(crate) fn jumps_serve(&self, jumps: &Jumps, tau: [f64; 2], radius: f64) -> bool {
        let c = [0, 1].map(|part| self.origin[part] + tau[part]);
        jumps.key.holds(c, radius, BAILOUT)
    }

    /// What a table of jumps over the returns needs, around this `c'`.
    pub(crate) fn bend(&self, c: [f64; 2]) -> Bend {
        let tau = [c[0] - self.origin[0], c[1] - self.origin[1]];
        let mut bend = Bend {
            first: Default::default(),
            later: Default::default(),
            within: (BAILOUT as f64).sqrt(),
        };
        let choose = |n: usize, k: usize| (0..k).fold(1.0, |product, i| product * (n - i) as f64 / (i + 1) as f64);
        for (degree, terms) in self.way.iter().enumerate().take(self.degree + 1).skip(2) {
            for (j, term) in terms.iter().enumerate().take(degree + 1) {
                let i = degree - j;
                // (v - s·δ)^i·(τ + δ)^j, where s is 1 for a first return, and 0 for a later one.
                for by_tau in 0..=j.min(3) {
                    let power = (0..j - by_tau).fold(*term, |product, _| cmul(product, tau));
                    let with = power.map(|part| part * choose(j, by_tau));
                    bend.later[by_tau][i] = add(bend.later[by_tau][i], with);
                    for by_v in 0..=i.min(3 - by_tau) {
                        let sign = if by_v % 2 == 1 { -1.0 } else { 1.0 };
                        let with = with.map(|part| part * sign * choose(i, by_v));
                        let sum = &mut bend.first[by_tau + by_v][i - by_v];
                        *sum = add(*sum, with);
                    }
                }
            }
        }
        // c' itself. In a first return the cell's variable has it.
        bend.later[1][0][0] += 1.0;
        bend
    }

    /// The returns of the reference, if pixels follow it.
    pub fn returns(&self) -> usize {
        self.reference.len().saturating_sub(1)
    }

    /// Where the pixels of a view start that follow the reference.
    pub(crate) fn starts(&self, grid: &Grid, max: usize, jumping: bool) -> Option<Arc<Starts>> {
        self.follows().then(|| self.starts.returns(self, grid, max, jumping))?
    }

    /// Of the reference that pixels follow.
    pub(crate) fn value(&self, m: usize) -> [f64; 2] {
        self.precise[m]
    }

    /// As [`Cluster::carry_on`], from return to return.
    pub(crate) fn carry_on<const N: usize>(
        &self,
        mut cluster: Cluster<N>,
        scale: f64,
        radius: f64,
        limit: usize,
    ) -> Cluster<N> {
        let tau = cluster.centre.map(|part| part * scale);
        let powers = Cluster::<N>::powers(radius);
        // The terms of each `vⁱ` as series in the distance from the centre.
        let terms: Vec<[[f64; 2]; MOST + 1]> = (0..=self.degree)
            .map(|i| {
                let mut series = [[0.0; 2]; MOST + 1];
                for j in (0..=self.degree - i).rev() {
                    // Times `τ + scale·u`, and the next term.
                    let term = if i + j < 2 { [0.0; 2] } else { self.way[i + j][j] };
                    for k in (0..=MOST).rev() {
                        let lower = if k == 0 {
                            term
                        } else {
                            series[k - 1].map(|part| part * scale)
                        };
                        let moved = cmul(series[k], tau);
                        series[k] = [moved[0] + lower[0], moved[1] + lower[1]];
                    }
                }
                series
            })
            .collect();
        while cluster.n < limit {
            let near = self.precise[cluster.m];
            let full = [near[0] + cluster.delta[0], near[1] + cluster.delta[1]];
            // How far `ζ²` is from the reference's, and from the centre's.
            let omega = cmul([near[0] + full[0], near[1] + full[1]], cluster.delta);
            let apart = stepped(&cluster.terms, full.map(|part| 2.0 * part));
            let (v_near, v) = (cmul(near, near), cmul(full, full));

            // The centre, by its distance: see [`Self::follow`].
            let (mut at_near, mut differ, mut with_tau) = ([0.0; 2], [0.0; 2], [0.0; 2]);
            for i in (0..=self.degree).rev() {
                if i > 0 {
                    at_near = add(cmul(at_near, v_near), if i < 2 { [0.0; 2] } else { self.way[i][0] });
                    differ = add(cmul(differ, v), at_near);
                }
                let term = (1..=self.degree - i).rev().fold([0.0; 2], |sum, j| {
                    add(cmul(sum, tau), if i + j < 2 { [0.0; 2] } else { self.way[i + j][j] })
                });
                with_tau = add(cmul(with_tau, v), term);
            }
            let delta = add(add(omega, cmul(omega, differ)), add(tau, cmul(tau, with_tau)));

            // The other points, as a series: the bend by Horner's method, whose constant only the centre needs.
            let mut bend = [[0.0; 2]; N];
            let mut constant = [0.0; 2];
            for series in terms.iter().rev() {
                let mut next = [[0.0; 2]; N];
                for j in 0..N {
                    let mut sum = add(cmul(bend[j], v), cmul(constant, apart[j]));
                    for k in 0..j {
                        sum = add(sum, cmul(bend[k], apart[j - 1 - k]));
                    }
                    next[j] = add(sum, series.get(j + 1).copied().unwrap_or_default());
                }
                (bend, constant) = (next, add(cmul(constant, v), series[0]));
            }
            let mut terms: [_; N] = std::array::from_fn(|j| add(apart[j], bend[j]));
            terms[0][0] += scale;

            let next = self.precise[cluster.m + 1];
            let full = [next[0] + delta[0], next[1] + delta[1]];
            let size = norm_sqr_f64(full);
            if !Cluster::holds(&terms, &powers, size, BAILOUT as f64) {
                break;
            }
            (cluster.terms, cluster.delta) = (terms, delta);
            (cluster.m, cluster.n) = (cluster.m + 1, cluster.n + 1);
            if size < norm_sqr_f64(delta) || cluster.m + 1 >= self.precise.len() {
                (cluster.delta, cluster.m) = (full, 0);
            }
        }
        cluster
    }

    /// The black areas of a view, whose grid is of `τ`. Subframes, which are moved by less than a pixel, share them.
    fn black(&self, grid: &Grid) -> Option<Arc<Black>> {
        if grid.size.0.min(grid.size.1) < LEAST_FOR_BLACK {
            return None;
        }
        let last = unless_taken(&self.black).and_then(|last| last.clone());
        if let Some((of, black)) = &last
            && of.is_within_a_pixel(grid)
        {
            return Some(black.clone());
        }
        let last = last.as_ref().map(|(_, black)| &**black);
        let black = Arc::new(Black::find(self.family(), &self.absolute(grid), last)?);
        if let Some(mut last) = unless_taken(&self.black) {
            *last = Some((*grid, black.clone()));
        }
        Some(black)
    }

    /// For the black areas of a view.
    pub(crate) fn family(&self) -> Family<'_> {
        Family {
            way: &self.way,
            degree: self.degree,
            origin: self.origin,
        }
    }

    /// The `c'` of a view's pixels, from their `τ`.
    pub(crate) fn absolute(&self, grid: &Grid) -> Grid {
        let scale = pow2(-grid.k0);
        Grid {
            origin: [0, 1].map(|part| grid.origin[part] + self.origin[part] * scale),
            ..*grid
        }
    }

    /// Whether pixels follow the reference.
    pub fn follows(&self) -> bool {
        !self.reference.is_empty()
    }

    /// Whether it also serves a smaller view.
    pub(crate) fn serves(&self, reach: f64, apart: f64) -> bool {
        self.follows() && reach <= self.reach && apart >= CLOSEST
    }

    /// Two terms to a word, and a row for each `i`. Then the reference, two values to a word, and its tails.
    pub fn words(&self) -> Vec<[u32; 4]> {
        let rows = self.reference.len().div_ceil(2 * WORDS_ACROSS);
        let mut words = vec![[0; 4]; WORDS_ACROSS * (MOST + 1 + 2 * rows)];
        let mut put = |row: usize, values: &[[f32; 2]]| {
            for (at, value) in values.iter().enumerate() {
                words[row * WORDS_ACROSS + at / 2][at % 2 * 2..][..2].copy_from_slice(&value.map(f32::to_bits));
            }
        };
        for (i, terms) in self.terms.iter().enumerate() {
            put(i, terms);
        }
        put(MOST + 1, &self.reference);
        put(MOST + 1 + rows, &self.tails);
        words
    }

    /// `|ζ|²` and the returns until it is above [`BAILOUT`], and `∂ζ/∂c'` in `dz`. Must match `returns.wgsl` bit for bit.
    pub(crate) fn iterate(&self, places: &Places, x: f32, y: f32, max: usize, dz: &mut Dzdc) -> (f32, usize) {
        if places.black.as_ref().is_some_and(|black| black.covers(x, y)) {
            return (0.0, max);
        }
        if let Some(jumping) = &places.jumping {
            let mut slope = Dzdc::default();
            if let Some(found) = self.jump(places, jumping, x, y, max, &mut slope) {
                *dz = slope;
                return found;
            }
        }
        match self.follows() {
            true => self.follow(places, x, y, max, dz),
            false => self.run::<true>(places, x, y, max, dz),
        }
    }

    /// The returns that a pixel makes one by one if it doesn't jump, without those before its start.
    pub(crate) fn returns_made(&self, places: &Places, x: f32, y: f32, max: usize) -> usize {
        if places.black.as_ref().is_some_and(|black| black.covers(x, y)) {
            return 0;
        }
        let skip = places
            .starts
            .as_ref()
            .map_or(0, |starts| starts.tiles[starts.at(x, y).0].skip);
        self.follow(places, x, y, max, &mut Dzdc::default())
            .1
            .saturating_sub(skip as usize)
    }

    /// Jumps over returns, and takes them one by one where it can't. `None` if the pixel comes too close to its
    /// neighbours. Must match `returns_jump.wgsl` bit for bit.
    fn jump(
        &self,
        places: &Places,
        jumping: &JumpingReturns,
        x: f32,
        y: f32,
        max: usize,
        dz: &mut Dzdc,
    ) -> Option<(f32, usize)> {
        let JumpingReturns { jumps, limits, .. } = jumping;
        let layout = jumps.key.layout();
        let starts = places.starts.as_ref()?;
        let (tile, e) = starts.at(x, y);
        let first = &starts.cells[tile];
        let [step_x, step_y] = places.unit_steps;
        let u = [0, 1].map(|part| fma(e[0], step_x[part], e[1] * step_y[part]));
        let unit = u.map(|part| ldexp(part, starts.power));
        let mut spread = Spread::of(starts.spread).times(first.growth(unit));
        let (at, n);
        if spread.exponent >= limits.landing {
            (at, n) = (first.jump(layout, unit), first.head as usize);
            dz.start(first.slope(unit), starts.power - places.unit);
        } else {
            // The start for following the reference is a longer one.
            let start = &starts.tiles[tile];
            if start.spread < limits.landing {
                return None;
            }
            let off = start.correction(u).map(|part| scale_by(part, start.exponent));
            let m = start.index as usize;
            at = layout.settled_beside(self.reference[m], off, self.tails[m]);
            n = start.skip as usize;
            spread = Spread::of(start.spread);
            dz.start(start.slope(u), start.exponent - places.unit);
        }

        let own = OwnReturns::of(self, places, jumping, x, y);
        match self.walk(&own, jumping, (at, n, spread), max, dz) {
            Walked::Left(size, n) => Some((size, n)),
            Walked::Stays => Some((0.0, max)),
            Walked::Close(..) => None,
        }
    }

    /// Jumps from this point on, after `n` returns, with neighbours that far away.
    #[inline(always)]
    fn walk(
        &self,
        OwnReturns { c, off, terms, slopes }: &OwnReturns,
        JumpingReturns { jumps, limits, .. }: &JumpingReturns,
        (mut at, mut n, mut spread): (Split, usize, Spread),
        max: usize,
        dz: &mut Dzdc,
    ) -> Walked {
        let layout = jumps.key.layout();
        while n < max {
            if let Some(Place { cell, u, across, by_c }) = jumps.cell(at, *off, true) {
                let inside = spread.times(norm_sq(across[0], across[1]));
                let next = inside.times(cell.growth(u));
                let landed = cell.jump(layout, u);
                let least = least_spread(layout, chebyshev(landed.0[0], landed.0[1]), limits.landing);
                if inside.exponent >= limits.apart && next.exponent >= least {
                    dz.jump(cell.slope(u), across, by_c);
                    (at, spread) = (landed, next);
                    n += (cell.head & STEP_BITS) as usize;
                    continue;
                }
            }
            let full = [0, 1].map(|part| at.0[part] + at.1[part]);
            let v = square(full);
            let [bend, by_v, by_tau] = bend_at(terms, slopes, self.degree, v);
            let slope = cmul_flushed(full.map(|part| 2.0 * part), [1.0 + by_v[0], by_v[1]]);
            let landed = layout.squared(at, (c.0, [0, 1].map(|part| c.1[part] + bend[part])));
            let next = spread.times(norm_sq(slope[0], slope[1]));
            let full = [0, 1].map(|part| landed.0[part] + landed.1[part]);
            let size = norm_sq(full[0], full[1]);
            let least = least_spread(layout, chebyshev(landed.0[0], landed.0[1]), limits.landing);
            if size <= BAILOUT && next.exponent < least {
                return Walked::Close(at, n, spread);
            }
            dz.run(slope, [1.0 + by_tau[0], by_tau[1]], 0);
            (at, n, spread) = (landed, n + 1, next);
            if size > BAILOUT {
                dz.at(full);
                return Walked::Left(size, n);
            }
        }
        Walked::Stays
    }

    /// Follows the reference, and jumps where it can.
    fn follow(&self, places: &Places, x: f32, y: f32, max: usize, dz: &mut Dzdc) -> (f32, usize) {
        let tau = place(places.tau, x, y);
        // The terms with τ, over τ, for each `i`.
        let with_tau: [[f32; 2]; MOST + 1] = std::array::from_fn(|i| {
            let powers = (1..=self.degree.saturating_sub(i)).rev();
            powers.fold([0.0; 2], |sum, j| along(tau, sum, self.terms[i][j]))
        });
        let (mut off, mut m, mut n) = ([0.0; 2], 0, 0);
        let mut spread = Spread::of(i32::MIN / 2);
        if let Some(starts) = &places.starts {
            let (tile, e) = starts.at(x, y);
            let tile = &starts.tiles[tile];
            let [step_x, step_y] = places.unit_steps;
            let u = [0, 1].map(|part| fma(e[0], step_x[part], e[1] * step_y[part]));
            if tile.skip > 0 {
                off = tile.correction(u).map(|part| scale_by(part, tile.exponent));
                (m, n) = (tile.index as usize, tile.skip as usize);
                spread.exponent = tile.spread;
                dz.start(tile.slope(u), tile.exponent - places.unit);
            }
        }
        let mut full = [0, 1].map(|part| self.reference[m][part] + off[part]);
        let mut trap = Trap::new(full);
        let own = (places.jumping.as_ref()).map(|jumping| (OwnReturns::of(self, places, jumping, x, y), jumping));
        // From which spread to try to jump.
        let mut ready = own.as_ref().map_or(i32::MAX, |(_, jumping)| jumping.limits.landing);
        while n < max {
            if let Some((own, jumping)) = own.as_ref().filter(|_| spread.exponent >= ready) {
                let layout = jumping.jumps.key.layout();
                let at = layout.settled_beside(self.reference[m], off, self.tails[m]);
                match self.walk(own, jumping, (at, n, spread), max, dz) {
                    Walked::Left(size, n) => return (size, n),
                    Walked::Stays => break,
                    Walked::Close(at, returns, close) => {
                        (off, m) = ([0, 1].map(|part| at.0[part] + at.1[part]), 0);
                        (full, n, spread) = (off, returns, close);
                        trap = Trap::new(full);
                        ready = spread.exponent + PATIENCE;
                    }
                }
            }
            n += 1;
            let near = self.reference[m];
            let (v_near, v) = (square(near), square(full));
            // The terms without τ: how they differ from the reference's, over ω, and their slope. And those with it.
            let (mut at_near, mut differ) = ([0.0; 2], [0.0; 2]);
            let (mut at, mut by_v, mut by_tau) = ([0.0; 2], [0.0; 2], [0.0; 2]);
            for i in (1..=self.degree).rev() {
                let term = self.terms[i][0];
                at_near = along(v_near, at_near, term);
                differ = along(v, differ, at_near);
                by_v = along(v, by_v, at);
                at = along(v, at, term);
                by_tau = along(v, by_tau, with_tau[i]);
            }
            by_v = along(v, by_v, at);
            by_tau = along(v, by_tau, with_tau[0]);
            by_tau = [1.0 + by_tau[0], by_tau[1]];

            let slope = cmul_flushed(full.map(|part| 2.0 * part), [1.0 + by_v[0], by_v[1]]);
            dz.run(slope, by_tau, 0);
            spread = spread.times(norm_sq(slope[0], slope[1]));
            let omega = cmul_flushed([0, 1].map(|part| fma(2.0, near[part], off[part])), off);
            off = along(tau, by_tau, along(omega, differ, omega));
            m += 1;
            full = [0, 1].map(|part| self.reference[m][part] + off[part]);
            let size = norm_sq(full[0], full[1]);
            if size > BAILOUT {
                dz.at(full);
                return (size, n);
            }
            if trap.closes(full, slope, self.curve) {
                break;
            }
            if size < norm_sq(off[0], off[1]) || m + 1 >= self.reference.len() {
                (off, m) = (full, 0);
            }
        }
        (0.0, max)
    }

    /// `PROVES` that points stay, or else goes on to the end.
    fn run<const PROVES: bool>(&self, places: &Places, x: f32, y: f32, max: usize, dz: &mut Dzdc) -> (f32, usize) {
        let (c, tau) = places.at(&WIDE, x, y);
        let [own, own_slopes] = for_pixel(&self.terms, self.degree, tau);
        let mut z: Split = ([0.0; 2], [0.0; 2]);
        let mut full = [0.0; 2];
        let mut trap = Trap::new(full);
        for n in 1..=max {
            let v = square(full);
            let [bend, by_v, by_tau] = bend_at(&own, &own_slopes, self.degree, v);
            let twice = full.map(|part| 2.0 * part);
            let slope = cmul_flushed(twice, [1.0 + by_v[0], by_v[1]]);
            dz.run(slope, [1.0 + by_tau[0], by_tau[1]], 0);
            z = WIDE.squared(z, (c.0, [0, 1].map(|part| c.1[part] + bend[part])));
            full = [0, 1].map(|part| z.0[part] + z.1[part]);
            let size = norm_sq(full[0], full[1]);
            if size > BAILOUT {
                dz.at(full);
                return (size, n);
            }
            if trap.closes(full, slope, self.curve) && PROVES {
                break;
            }
        }
        (0.0, max)
    }
}

/// Words in a row of [`Map::words`].
pub const WORDS_ACROSS: usize = 256;

#[cfg(test)]
mod tests {
    use rayon::prelude::*;

    use super::*;
    use crate::mandelbrot::{PIXEL_CENTRE, pixel_centre};
    use crate::testing::{Random, SEAHORSE, minibrot};

    /// Subframes for anti-aliasing share the black areas of the frame.
    #[test]
    fn black_areas_are_black_for_moved_subframes_too() {
        let m = minibrot(SEAHORSE.into(), 1e-4, 6.5e-6, 300, (1280, 720));
        let inner = &m.inner().expect("by a minibrot").view;
        inner.returns(PIXEL_CENTRE);
        for jitter in [(0.49, 0.49), (-0.49, 0.49), (0.49, -0.49), (-0.49, -0.49)] {
            let (map, mut places) = inner.returns(jitter).expect("bent");
            let black = places.black.take().expect("black areas");
            let escape = |index: &usize| {
                let (x, y) = pixel_centre(*index, 1280);
                black.covers(x, y) && map.iterate(&places, x, y, 20_000, &mut Dzdc::default()).1 < 20_000
            };
            let count = (0..1280 * 720).into_par_iter().step_by(3).filter(escape).count();
            assert_eq!(count, 0, "{jitter:?}");
        }
    }

    /// Jumps of several returns against making them one by one, for points and `c'` all over the table's range.
    #[test]
    fn a_jump_lands_where_the_returns_do() {
        for (radius, view, zoom) in [(1e-4, 6.5e-6, 1e-5), (1e-6, 1e-6, 1e-8), (1e-4, 6.5e-6, 1e-14)] {
            let m = minibrot(SEAHORSE.into(), radius, view, 300, (320, 180));
            let map = m.inner().expect("by a minibrot").ladder.map.clone().expect("bent");
            let centre = [-0.743_643_9, 0.131_825_9];
            let key = JumpKey::of(centre, zoom, BAILOUT).unwrap();
            let jumps = Jumps::of_returns(&key, &map.bend(key.c));
            let mut random = Random::new();
            let mut signed = move || 2.0 * random.unit() - 1.0;
            let reach = pow2(key.reach);
            let (mut jumped, mut returns, mut worst, mut worst_slope) = (0, 0, 0f64, 0f64);
            for index in 0..4000 {
                let near = pow2(-(index % 20));
                let z = [1.4 * signed() * near, 1.4 * signed() * near];
                let off = [0.7 * reach * signed(), 0.7 * reach * signed()].map(|part| part as f32);
                let Some((steps, landed, slope)) = jumps.landing(z, off) else {
                    continue;
                };
                let c = [0, 1].map(|part| key.c[part] + off[part] as f64);
                let tau = [0, 1].map(|part| c[part] - map.origin[part]);
                let (mut at, mut by_z) = (z, [1.0, 0.0]);
                for _ in 0..steps {
                    let v = cmul(at, at);
                    let (mut bend, mut by_v) = ([0.0; 2], [1.0, 0.0]);
                    for (degree, terms) in map.way.iter().enumerate().take(map.degree + 1).skip(2) {
                        for (j, term) in terms.iter().enumerate().take(degree + 1) {
                            let with_tau = (0..j).fold(*term, |product, _| cmul(product, tau));
                            let lower = (1..degree - j).fold(with_tau, |product, _| cmul(product, v));
                            if degree > j {
                                bend = add(bend, cmul(lower, v));
                                by_v = add(by_v, lower.map(|part| part * (degree - j) as f64));
                            } else {
                                bend = add(bend, with_tau);
                            }
                        }
                    }
                    by_z = cmul(cmul(at.map(|part| 2.0 * part), by_v), by_z);
                    at = add(add(v, c), bend);
                }
                let far = |a: [f64; 2], b: [f64; 2]| norm_sqr_f64([a[0] - b[0], a[1] - b[1]]).sqrt();
                // In units of the cell, and what holding a point in f32 would cost.
                let width = norm_sqr_f64(slope.1).sqrt();
                worst = worst.max(far(landed, at) / (width + 1.0));
                worst_slope = worst_slope.max(far(slope.0, by_z) / norm_sqr_f64(by_z).sqrt().max(1e-3));
                (jumped, returns) = (jumped + 1, returns + steps);
            }
            assert!(
                jumped > 3500 && returns > 10 * jumped,
                "{zoom:e}: {jumped} jump, over {returns} returns"
            );
            assert!(
                worst < 1e-6 && worst_slope < 1e-4,
                "{zoom:e}: off by {worst:e}, slopes by {worst_slope:e}"
            );
        }
    }

    /// By a disc within itself, or as part of a black area.
    #[test]
    fn points_proven_to_stay_do() {
        const RETURNS: usize = 10_000;
        let (width, height) = (1280, 720);
        // Every so many pixels each way.
        const APART: usize = 5;
        let mut both = [0; 2];
        for (radius, view) in [(1e-4, 6.5e-6), (1e-6, 3.3e-6), (1e-6, 1e-6)] {
            let m = minibrot(SEAHORSE.into(), radius, view, 300, (width, height));
            let inner = &m.inner().expect("by a minibrot").view;
            let (map, places) = inner.returns(PIXEL_CENTRE).expect("bent");
            assert!(!map.follows());
            let black = places.black.as_ref().expect("black areas");
            let made = |index: usize| {
                let (x, y) = pixel_centre(index, width / APART);
                let (x, y) = (x * APART as f32, y * APART as f32);
                let mut dz = Dzdc::default();
                let stays = map.run::<false>(&places, x, y, RETURNS, &mut dz).1 == RETURNS;
                let proven = map.run::<true>(&places, x, y, RETURNS, &mut dz).1 == RETURNS;
                assert_eq!(proven, stays, "pixel {index} of the view {view}");
                let found = black.covers(x, y);
                assert!(stays || !found, "pixel {index} of the view {view} isn't black");
                [stays as usize, found as usize]
            };
            let counted = (0..width / APART * (height / APART))
                .into_par_iter()
                .map(made)
                .reduce(|| [0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
            both = [both[0] + counted[0], both[1] + counted[1]];
        }
        let [stay, found] = both;
        assert!(stay > 5000 && 2 * found > stay, "{stay} stay, {found} found");
    }
}
