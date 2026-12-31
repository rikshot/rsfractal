//! Finds the black areas of a view, so that their pixels needn't be iterated.
//!
//! In a component of the set the orbit of zero is drawn to a cycle, whose multiplier `λ` is a smooth function of `c`. A
//! point is inside just where `|λ| < 1`. So each tile of the view gets a series for `λ`, from the cycle at its centre.

use std::collections::{HashSet, VecDeque};

use rayon::prelude::*;

use crate::float::{flush, fma, norm_sq};
use crate::jumps::{add, along, over};
use crate::perturbation::{cmul, norm_sqr_f64};
use crate::returns::Series as Way;
use crate::series::Grid;

type C = [f64; 2];

/// The terms of `λ` that pixels evaluate, and those worked out.
const TERMS: usize = 6;
const ORDER: usize = TERMS + 2;

/// A series in a point's distance from its tile's centre, where the corners are at about one.
type Series = [C; ORDER];

/// Pixels a side. In a browser the main thread has to look alone, so there are fewer tiles.
pub const TILE: usize = if cfg!(target_arch = "wasm32") { 256 } else { 64 };

/// The longest cycle to look for.
const LONGEST: usize = 256;

/// The side of the squares to start with, in tiles.
const SQUARE: usize = 8;

/// Tiles between seeds.
const SEEDS: usize = 4;

/// The largest error of the series in a tile, as a part of how far `λ` moves from pixel to pixel.
const TOLERANCE: f64 = 0.125;

/// The terms of a [`crate::returns::Map`], and the `c'` of its reference.
#[derive(Clone, Copy)]
pub(crate) struct Family<'a> {
    pub way: &'a Way,
    pub degree: usize,
    pub origin: C,
}

fn sub(a: C, b: C) -> C {
    [a[0] - b[0], a[1] - b[1]]
}

fn size(a: C) -> f64 {
    norm_sqr_f64(a).sqrt()
}

/// `a·b`, up to so many terms.
fn product(a: &Series, b: &Series, terms: usize) -> Series {
    let mut product = Series::default();
    for (n, term) in product[..terms].iter_mut().enumerate() {
        *term = (0..=n).fold([0.0; 2], |sum, j| add(sum, cmul(a[j], b[n - j])));
    }
    product
}

fn quotient(a: &Series, b: &Series, terms: usize) -> Series {
    let mut quotient = Series::default();
    for n in 0..terms {
        let rest = (0..n).fold(a[n], |rest, j| sub(rest, cmul(quotient[j], b[n - j])));
        quotient[n] = cmul(rest, over(b[0]));
    }
    quotient
}

impl Family<'_> {
    /// A step, and its slope.
    fn step(&self, z: C, c: C) -> (C, C) {
        let v = cmul(z, z);
        let (mut bend, mut by_v) = ([0.0; 2], [0.0; 2]);
        let Self { way, degree, origin } = *self;
        let tau = sub(c, origin);
        for i in (0..=degree).rev() {
            by_v = add(cmul(by_v, v), bend);
            let from = 2usize.saturating_sub(i);
            let term = (from..=degree - i)
                .rev()
                .fold([0.0; 2], |sum, j| add(cmul(sum, tau), way[i + j][j]));
            let term = (0..from).fold(term, |term, _| cmul(term, tau));
            bend = add(cmul(bend, v), term);
        }
        let twice = [2.0 * z[0], 2.0 * z[1]];
        (add(add(v, c), bend), add(twice, cmul(twice, by_v)))
    }

    /// The same for all points of a tile.
    fn step_series(&self, z: &Series, c: &Series, bends: &[Series], terms: usize) -> (Series, Series) {
        let v = product(z, z, terms);
        let (mut bend, mut by_v) = (Series::default(), Series::default());
        for term in bends.iter().rev() {
            by_v = product(&by_v, &v, terms);
            bend.iter()
                .zip(&mut by_v)
                .for_each(|(bend, by_v)| *by_v = add(*by_v, *bend));
            bend = product(&bend, &v, terms);
            term.iter()
                .zip(&mut bend)
                .for_each(|(term, bend)| *bend = add(*bend, *term));
        }
        by_v[0][0] += 1.0;
        let twice = z.map(|term| [2.0 * term[0], 2.0 * term[1]]);
        let next = std::array::from_fn(|n| add(add(v[n], c[n]), bend[n]));
        (next, product(&twice, &by_v, terms))
    }

    /// The bend's terms of each `vⁱ` in a tile.
    fn terms(&self, c: &Series) -> Vec<Series> {
        let Self { way, degree, origin } = *self;
        let mut tau = *c;
        tau[0] = sub(tau[0], origin);
        let of = |i: usize| {
            (0..=degree - i).rev().fold(Series::default(), |sum, j| {
                let mut sum = product(&sum, &tau, ORDER);
                if i + j >= 2 {
                    sum[0] = add(sum[0], way[i + j][j]);
                }
                sum
            })
        };
        (0..=degree).map(of).collect()
    }

    /// The point of the cycle of this length near `z`, and its multiplier.
    fn cycle(&self, mut z: C, c: C, period: usize) -> Option<(C, C)> {
        for _ in 0..12 {
            let (mut at, mut slope) = (z, [1.0, 0.0]);
            for _ in 0..period {
                let (next, by_z) = self.step(at, c);
                (at, slope) = (next, cmul(slope, by_z));
            }
            if norm_sqr_f64(at) > 16.0 || !slope[0].is_finite() {
                return None;
            }
            let off = cmul(sub(at, z), over(sub(slope, [1.0, 0.0])));
            z = sub(z, off);
            if size(off) < 1e-13 {
                return Some((z, slope));
            }
        }
        None
    }

    /// The cycle that a point inside is drawn to, and its length.
    fn settled(&self, c: C) -> Option<(C, usize)> {
        let (mut z, mut closest) = ([0.0; 2], f64::INFINITY);
        // Lengths of cycles are among the steps after which the orbit is closer to zero than before.
        for period in 1..=LONGEST {
            z = self.step(z, c).0;
            let near = norm_sqr_f64(z);
            if near > 16.0 {
                return None;
            }
            if near < closest {
                closest = near;
                if let Some((cycle, multiplier)) = self.cycle(z, c, period)
                    && size(multiplier) < 1.0
                {
                    return Some((cycle, period));
                }
            }
        }
        None
    }

    /// `λ` in a tile around `c`, which reaches as far as `reach`, and the cycle's point there.
    fn multiplier(&self, near: C, c: C, reach: f64, period: usize) -> Option<(Series, Series)> {
        let (z, _) = self.cycle(near, c, period)?;
        let mut cs = Series::default();
        (cs[0], cs[1]) = (c, [reach, 0.0]);
        let bends = self.terms(&cs);
        let mut start = Series::default();
        start[0] = z;
        // Newton's method on series doubles the terms that are right.
        let mut terms = 1;
        loop {
            terms = (2 * terms).min(ORDER + 1);
            let used = terms.min(ORDER);
            let (mut at, mut slope) = (start, Series::default());
            slope[0] = [1.0, 0.0];
            for _ in 0..period {
                let (next, by_z) = self.step_series(&at, &cs, &bends, used);
                (at, slope) = (next, product(&slope, &by_z, used));
            }
            if terms > ORDER {
                return Some((slope, start));
            }
            let mut less = slope;
            less[0][0] -= 1.0;
            let off = quotient(&std::array::from_fn(|n| sub(at[n], start[n])), &less, used);
            start = std::array::from_fn(|n| sub(start[n], off[n]));
        }
    }
}

/// Where the black of a tile is.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Tile {
    /// One if all of it is black, two if the series tells, else zero.
    pub kind: u32,
    /// `|λ|² - 1` at the centre, with some room for errors.
    pub level: f32,
    /// What takes a distance in pixels to one in the series: `x·step_x + y·step_y`.
    pub step_x: [f32; 2],
    pub step_y: [f32; 2],
    /// `λ` at the centre, and the other terms.
    pub terms: [[f32; 2]; TERMS + 1],
}

/// The black areas of a view, by its tiles, row by row.
#[derive(Debug, PartialEq)]
pub struct Black {
    pub across: usize,
    pub tiles: Vec<Tile>,
    /// A point of each component and its cycle, for the next view.
    seeds: Vec<Seed>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Seed {
    c: C,
    z: C,
    period: usize,
}

/// A view's tiles, as the search needs them.
struct Frame {
    steps: [C; 2],
    origin: C,
    across: usize,
    down: usize,
}

/// A square of tiles, from its first one on.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Square {
    x: usize,
    y: usize,
    side: usize,
}

impl Frame {
    /// At so many tiles from the first pixel.
    fn at(&self, x: f64, y: f64) -> C {
        let [step_x, step_y] = self.steps;
        let side = TILE as f64;
        [0, 1].map(|part| self.origin[part] + side * (x * step_x[part] + y * step_y[part]))
    }

    fn pixel(&self) -> f64 {
        size(self.steps[0])
    }

    fn centre(&self, square: Square) -> C {
        let half = 0.5 * square.side as f64;
        self.at(square.x as f64 + half, square.y as f64 + half)
    }

    /// The square that a point is in, or the nearest.
    fn square_of(&self, c: C) -> Square {
        let off = sub(c, self.origin);
        let along = |step: C, count: usize| {
            let tiles = (off[0] * step[0] + off[1] * step[1]) / norm_sqr_f64(step) / TILE as f64;
            (tiles.max(0.0) as usize).min(count - 1) / SQUARE * SQUARE
        };
        Square {
            x: along(self.steps[0], self.across),
            y: along(self.steps[1], self.down),
            side: SQUARE,
        }
    }

    fn covers(&self, square: Square) -> bool {
        square.x < self.across && square.y < self.down
    }
}

impl Black {
    /// For the pixels of `grid`, which is of `c`. `last` is of a view before it. `None` if there is nothing to gain.
    pub(crate) fn find(family: Family, grid: &Grid, last: Option<&Self>) -> Option<Self> {
        let scale = crate::float::pow2(grid.k0);
        let [step_x, step_y, origin] = [grid.step_x, grid.step_y, grid.origin].map(|v| v.map(|part| part * scale));
        let frame = Frame {
            steps: [step_x, step_y],
            origin,
            across: grid.size.0.div_ceil(TILE).max(1),
            down: grid.size.1.div_ceil(TILE).max(1),
        };
        let (across, down) = (frame.across, frame.down);
        let mut tiles = vec![Tile::default(); across * down];
        let mut kept = Vec::new();
        let mut look_from = |seed: Seed, tiles: &mut Vec<Tile>| {
            // From square to square next to each other.
            let first = frame.square_of(seed.c);
            let mut seen = HashSet::from([first]);
            let mut edge = VecDeque::from([(first, seed.z)]);
            let mut any = false;
            while !edge.is_empty() {
                let looked: Vec<_> = edge
                    .par_iter()
                    .map(|(square, near)| (*square, family.look(&frame, *square, *near, seed)))
                    .collect();
                edge.clear();
                for (square, found) in looked {
                    let Some((next, found)) = found else { continue };
                    for (x, y, tile) in found {
                        let old = &mut tiles[y * across + x];
                        if old.kind != 1 && tile.kind != 0 {
                            *old = tile;
                        }
                        any |= tile.kind != 0;
                    }
                    let side = square.side as i64;
                    for (dx, dy) in [(side, 0), (-side, 0), (0, side), (0, -side)] {
                        let (Ok(x), Ok(y)) = (
                            usize::try_from(square.x as i64 + dx),
                            usize::try_from(square.y as i64 + dy),
                        ) else {
                            continue;
                        };
                        let beside = Square { x, y, ..square };
                        if frame.covers(beside) && seen.insert(beside) {
                            edge.push_back((beside, next(frame.centre(beside))));
                        }
                    }
                }
            }
            if any {
                kept.push(seed);
            }
        };
        for seed in last.map_or(&[][..], |last| &last.seeds) {
            look_from(*seed, &mut tiles);
        }
        let places = (SEEDS / 2..down)
            .step_by(SEEDS)
            .flat_map(|y| (SEEDS / 2..across).step_by(SEEDS).map(move |x| (x, y)));
        let places: Vec<_> = places.filter(|(x, y)| tiles[y * across + x].kind == 0).collect();
        let seeds: Vec<_> = places
            .into_par_iter()
            .filter_map(|(x, y)| {
                let c = frame.at(x as f64 + 0.5, y as f64 + 0.5);
                let (z, period) = family.settled(c)?;
                Some(((x, y), Seed { c, z, period }))
            })
            .collect();
        for ((x, y), seed) in seeds {
            if tiles[y * across + x].kind == 0 {
                look_from(seed, &mut tiles);
            }
        }
        (!kept.is_empty()).then_some(Self {
            across,
            tiles,
            seeds: kept,
        })
    }

    /// Whether this pixel is known to be inside.
    #[inline]
    pub(crate) fn covers(&self, x: f32, y: f32) -> bool {
        const SIDE: f32 = TILE as f32;
        let cell = |v: f32, count: usize| ((v / SIDE).max(0.0) as usize).min(count - 1);
        let (column, row) = (cell(x, self.across), cell(y, self.tiles.len() / self.across));
        let tile = &self.tiles[row * self.across + column];
        tile.kind == 1
            || tile.kind == 2 && {
                let (x, y) = (x - (column as f32 + 0.5) * SIDE, y - (row as f32 + 0.5) * SIDE);
                let u = [0, 1].map(|part| fma(x, tile.step_x[part], flush(y * tile.step_y[part])));
                let off = tile.terms[1..]
                    .iter()
                    .rev()
                    .fold([0.0; 2], |sum, term| along(u, sum, *term));
                let off = crate::float::cmul_flushed(u, off);
                // |λ + off|² - |λ|²
                let [re, im] = tile.terms[0];
                let more = fma(2.0 * re + off[0], off[0], (2.0 * im + off[1]) * off[1]);
                norm_sq(u[0], u[1]) <= 1.1 && tile.level + more < 0.0
            }
    }
}

/// Tiles by their place, and the cycle's point at a place nearby.
type Looked<'a> = (Box<dyn Fn(C) -> C + Send + 'a>, Vec<(usize, usize, Tile)>);

impl Family<'_> {
    /// The tiles of a square that are in the component of `seed`, at least in part. `None` if there are none.
    fn look<'a>(&self, frame: &Frame, square: Square, near: C, seed: Seed) -> Option<Looked<'a>> {
        if !frame.covers(square) {
            return None;
        }
        let c = frame.centre(square);
        // From the centre to a corner.
        let reach = std::f64::consts::FRAC_1_SQRT_2 * (square.side * TILE) as f64 * frame.pixel();
        let found = self
            .multiplier(near, c, reach, seed.period)
            .or_else(|| self.multiplier(seed.z, c, reach, seed.period));
        let next = found.map(|(_, start)| {
            move |at: C| {
                let u = sub(at, c).map(|part| part / reach);
                start[..4]
                    .iter()
                    .rev()
                    .fold([0.0; 2], |sum, term| add(cmul(sum, u), *term))
            }
        });
        let near = |at: C| next.as_ref().map_or(seed.z, |next| next(at));
        let sizes = found.map(|(multiplier, _)| multiplier.map(size));
        if let Some(sizes) = sizes {
            let rest: f64 = sizes[1..].iter().sum();
            // Too far off on all sides.
            if sizes[0] - rest >= 1.0 {
                return None;
            }
            if sizes[0] + 1.5 * rest < 0.999 {
                let tile = Tile {
                    kind: 1,
                    ..Tile::default()
                };
                let places = (square.y..(square.y + square.side).min(frame.down))
                    .flat_map(|y| (square.x..(square.x + square.side).min(frame.across)).map(move |x| (x, y, tile)));
                return Some((Box::new(next?), places.collect()));
            }
        }
        if square.side > 1 {
            let side = square.side / 2;
            let parts: Vec<_> = [(0, 0), (side, 0), (0, side), (side, side)]
                .into_par_iter()
                .filter_map(|(dx, dy)| {
                    let part = Square {
                        x: square.x + dx,
                        y: square.y + dy,
                        side,
                    };
                    let near = near(frame.centre(part));
                    Some(self.look(frame, part, near, seed)?.1)
                })
                .collect();
            let tiles = parts.concat();
            let near_seed = move |_| seed.z;
            return (!tiles.is_empty()).then(|| match next {
                Some(next) => (Box::new(next) as _, tiles),
                None => (Box::new(near_seed) as _, tiles),
            });
        }
        let ((multiplier, _), sizes) = (found?, sizes?);
        // The terms left out, as if they went on like the last two, against a pixel's part of the first.
        let left_out = 4.0 * (sizes[ORDER - 2] + sizes[ORDER - 1]);
        let step = sizes[1] * frame.pixel() / reach;
        if left_out > TOLERANCE * step.max(1e-4) {
            return None;
        }
        let narrow = |v: C| v.map(|part| part as f32);
        let part = |v: C| narrow(v.map(|part| part / reach));
        let tile = Tile {
            kind: 2,
            level: (norm_sqr_f64(multiplier[0]) - 1.0 + 4.0 * left_out + 3.0 * step) as f32,
            step_x: part(frame.steps[0]),
            step_y: part(frame.steps[1]),
            terms: std::array::from_fn(|n| narrow(multiplier[n])),
        };
        Some((Box::new(next?), vec![(square.x, square.y, tile)]))
    }
}
