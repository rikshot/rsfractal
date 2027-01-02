//! Finds the black areas of a view, so that their pixels needn't be iterated.
//!
//! In a component of the set the orbit of zero is drawn to a cycle, whose multiplier `λ` is a smooth function of `c`. A
//! point is inside just where `|λ| < 1`. So each tile of the view gets a series for `λ`, from the cycle at its centre.

use std::collections::HashSet;

use rayon::prelude::*;

use crate::float::{along, flush, fma, norm_sq};
use crate::plane::{add, cmul, norm_sqr_f64, over, size, sub, times};
use crate::returns::Way;
use crate::series::{Grid, tile_at};

type C = [f64; 2];

/// The terms of `λ` that pixels evaluate, and those worked out.
const TERMS: usize = 6;
const ORDER: usize = TERMS + 2;

/// A series in a point's distance from its tile's centre, where the corners are at about one.
type Series = [C; ORDER];

/// Pixels a side. In a browser the page's own thread may have to look alone (see
/// [`crate::series::spare_this_thread`]), and the shader needs one size for all threads.
pub(crate) const TILE: usize = if cfg!(target_arch = "wasm32") { 256 } else { 64 };

/// The longest cycle to look for.
const LONGEST: usize = 256;

/// Points of a cycle that are closer than this are the same.
const SAME: f64 = 1e-9;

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
            let terms = (0..=degree - i).rev();
            let term = terms.fold([0.0; 2], |sum, j| add(cmul(sum, tau), way[i + j][j]));
            bend = add(cmul(bend, v), term);
        }
        let twice = times(z, 2.0);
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
        let twice = z.map(|term| times(term, 2.0));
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
                sum[0] = add(sum[0], way[i + j][j]);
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

    /// The length of the cycle through `z`. It divides `period`.
    fn length(&self, z: C, c: C, period: usize) -> usize {
        let mut at = z;
        let returns = |_: &usize| {
            at = self.step(at, c).0;
            size(sub(at, z)) < SAME
        };
        (1..period).find(returns).unwrap_or(period)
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
                    return Some((cycle, self.length(cycle, c, period)));
                }
            }
        }
        None
    }

    /// `λ` in a tile around `c`, which reaches as far as `reach`, and the cycle's point there.
    fn multiplier(&self, near: C, c: C, reach: f64, period: usize) -> Option<(Series, Series)> {
        let (z, _) = self.cycle(near, c, period)?;
        // A shorter cycle, run through several times, is another component's. Its `λ` is a high power here, and the first
        // terms of that are zero far past the component's edge.
        if self.length(z, c, period) < period {
            return None;
        }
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
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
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
#[derive(Debug)]
pub struct Black {
    pub across: usize,
    pub tiles: Vec<Tile>,
    /// A point of each component and its cycle, for the next view.
    seeds: Vec<Seed>,
}

#[derive(Clone, Copy, Debug)]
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
        let [step_x, step_y, origin] = grid.frame();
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
            let mut edge = vec![(first, seed.z)];
            let mut any = false;
            while !edge.is_empty() {
                let looked: Vec<_> = edge
                    .par_iter()
                    .map(|(square, near)| (*square, family.look(&frame, *square, *near, seed)))
                    .collect();
                edge.clear();
                for (square, found) in looked {
                    let Some((nearby, found)) = found else { continue };
                    any = true;
                    for (x, y, tile) in found {
                        let old = &mut tiles[y * across + x];
                        if old.kind != 1 {
                            *old = tile;
                        }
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
                            edge.push((beside, nearby.at(frame.centre(beside))));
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
        let (tile, [x, y]) = tile_at(TILE as f32, self.across, self.tiles.len(), x, y);
        let tile = &self.tiles[tile];
        tile.kind == 1
            || tile.kind == 2 && {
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

/// The cycle's point around a square: by its series in the distance from `c` over `reach`, or else the seed's.
#[derive(Clone, Copy)]
struct Nearby {
    c: C,
    reach: f64,
    start: Option<Series>,
    seed: C,
}

impl Nearby {
    fn at(&self, c: C) -> C {
        let Some(start) = &self.start else { return self.seed };
        let u = sub(c, self.c).map(|part| part / self.reach);
        start[..4]
            .iter()
            .rev()
            .fold([0.0; 2], |sum, term| add(cmul(sum, u), *term))
    }
}

/// Tiles by their place, never none.
type Looked = (Nearby, Vec<(usize, usize, Tile)>);

impl Family<'_> {
    /// The tiles of a square that are in the component of `seed`, at least in part. `None` if there are none.
    fn look(&self, frame: &Frame, square: Square, near: C, seed: Seed) -> Option<Looked> {
        if !frame.covers(square) {
            return None;
        }
        let c = frame.centre(square);
        // From the centre to a corner.
        let reach = std::f64::consts::FRAC_1_SQRT_2 * (square.side * TILE) as f64 * frame.pixel();
        let found = self
            .multiplier(near, c, reach, seed.period)
            .or_else(|| self.multiplier(seed.z, c, reach, seed.period));
        let nearby = Nearby {
            c,
            reach,
            start: found.map(|(_, start)| start),
            seed: seed.z,
        };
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
                return Some((nearby, places.collect()));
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
                    Some(self.look(frame, part, nearby.at(frame.centre(part)), seed)?.1)
                })
                .collect();
            let tiles = parts.concat();
            return (!tiles.is_empty()).then_some((nearby, tiles));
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
        Some((nearby, vec![(square.x, square.y, tile)]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A search that came from a small bulb of period 60 painted the large one of period 2 black, with all around it.
    #[test]
    fn a_shorter_cycle_is_another_components() {
        // z² + c itself.
        let family = Family {
            way: &Way::default(),
            degree: 2,
            origin: [0.0; 2],
        };
        let (centre, reach) = ([-1.0, 0.0], 0.35);
        let (multiplier, _) = family.multiplier([0.0; 2], centre, reach, 2).expect("the cycle 0, -1");
        // λ = 4(c + 1)
        assert!(size(multiplier[0]) < 1e-9 && (multiplier[1][0] - 4.0 * reach).abs() < 1e-9);
        assert!(family.multiplier([0.0; 2], centre, reach, 60).is_none());
        let (_, length) = family.settled([-1.1, 0.05]).expect("inside the bulb");
        assert_eq!(length, 2);
    }
}
