//! Beside a deep minibrot, a view is a shallow view in other units. A pixel comes back close to zero once a period, and
//! neighbours stay too close together to jump. But from one return to the next it only goes from `z` to
//! `L + a·(z² + κ·δc)`, for the same `L`, `a` and `κ`. With `ζ = a·z` that is `ζ² + c'`, for the `c' = a·L + a²·κ·δc` of
//! the pixel. So the view has an inner one, of the `c'`, which any of the loops can draw. Once `ζ` escapes, [`Ladder`]
//! has a rung for every size of `z² + κ·δc`, which takes the pixel to where the jumps can go on.

use std::sync::Arc;

use dashu::complex::CBig;
use rayon::prelude::*;

use crate::cells::{DEEP, Layout, Split};
use crate::float::{chebyshev, cmul_flushed, exponent_f64, flush, fma, frexp_exponent, ldexp, norm_sq, pow2};
use crate::jumps::{EXTENT, JUMP_TERMS, RUNGS, Spread, WIDEST_RUNG, add, along, over};
use crate::mandelbrot::with_precision;
use crate::perturbation::{cmul, complex_from_f64};
use crate::returns::Map;
use crate::series::{Precise, horner, stepped};
use crate::wide;

const ORDER: usize = JUMP_TERMS + 2;

/// The largest error of a rung, of its first term.
const TOLERANCE: f64 = 1.0 / (1u32 << 25) as f64;

/// Smaller squares than this are too small for the table of jumps, which has its own rungs for others.
const SMALLEST: i32 = WIDEST_RUNG - RUNGS as i32 + 2;

/// A path that ends closer to zero than `2^NEXT_TO_ZERO` counts as a return.
const NEXT_TO_ZERO: i32 = -10;

/// How much larger `|z|²` may be than the squared distance between neighbours for one f32 to hold `z`: this is an error of
/// `2^-9` pixels.
const HELD: i32 = 30;

/// The most rungs that a pixel climbs. Must match `ladder.wgsl`.
const MOST_RUNGS: usize = 1000;

/// Shorter periods aren't worth it.
const SHORTEST: usize = 8;

/// Where the points `w`, for `|w| ≤ 2^e`, are after `steps` steps: at `base + 2^exponent·(rest + Σ termsⱼ·(w/2^e)^j)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Rung {
    base: [f32; 2],
    exponent: i32,
    steps: u32,
    rest: [f32; 2],
    padding: [u32; 2],
    terms: [[f32; 2]; JUMP_TERMS],
}

#[derive(Debug)]
pub struct Ladder {
    /// The iterations from one return to the next.
    pub period: u32,
    /// `a²·κ`, which takes a `δc` to a `δc'`, as a number and a power of two.
    pub by_c: ([f64; 2], i32),
    kappa: [f32; 2],
    /// `1/a²`, `1/a` and `a·κ`, as numbers and powers of two.
    back: ([f32; 2], i32),
    root: ([f32; 2], i32),
    slope: ([f32; 2], i32),
    /// How bent the minibrot is: about the size of the `ζ⁴` term next to `ζ²`.
    bend: f64,
    /// If that matters in this view.
    pub map: Option<Arc<Map>>,
    /// The exponent `e` of the first rung.
    lowest: i32,
    rungs: Vec<Rung>,
}

/// One period of a reference in a minibrot.
#[derive(Clone, Copy)]
struct Round {
    period: usize,
    a: ([f64; 2], i32),
    kappa: [f64; 2],
    bend: f64,
    /// How far the view's `c'` are from the reference's.
    reach: f64,
}

/// A rung before it is packed: the landing and the terms as they are.
struct Found {
    steps: usize,
    land: [f64; 2],
    terms: [[f64; 2]; JUMP_TERMS],
}

fn size(v: [f64; 2]) -> f64 {
    v[0].hypot(v[1])
}

impl Found {
    fn returns(&self) -> bool {
        size(self.land) + self.terms.iter().map(|term| size(*term)).sum::<f64>() < pow2(NEXT_TO_ZERO)
    }
}

/// The longest way of the points within `2^e` of `c`, up to the next return.
fn way(orbit: Precise, e: i32) -> Found {
    let half = pow2(e);
    let mut terms = [[0.0; 2]; ORDER];
    terms[0][0] = half;
    let (mut slope, mut converged) = ([1.0, 0.0], false);
    let (mut radius, mut widest) = (1.5 * half, half);
    let kept = |terms: &[[f64; 2]; ORDER]| std::array::from_fn(|j| terms[j]);
    let mut found = Found {
        steps: 1,
        land: orbit.at(1),
        terms: kept(&terms),
    };
    for n in 1..orbit.len() - 1 {
        let z = orbit.at(n);
        // Squaring a disc with zero in it would fold it over.
        if size(z) < 2.0 * radius {
            break;
        }
        let twice = z.map(|part| 2.0 * part);
        terms = stepped(&terms, twice);
        slope = cmul(slope, twice);
        // After a return the pixel's own `c` would count anew.
        let small = size(slope) * TOLERANCE > 1.0 || slope.iter().any(|part| !part.is_finite());
        if converged && !small {
            break;
        }
        converged |= small;
        let sizes: [f64; ORDER] = std::array::from_fn(|j| size(terms[j]) * 2f64.powf(0.5 * j as f64));
        radius = std::f64::consts::SQRT_2 * sizes.iter().sum::<f64>();
        let land = orbit.at(n + 1);
        let dropped: f64 = sizes[JUMP_TERMS..].iter().sum();
        if !(dropped <= TOLERANCE * sizes[0] && size(land) + radius <= EXTENT) {
            break;
        }
        // Land where the pixels are far apart.
        widest = sizes[0].max(widest);
        if 2.0 * sizes[0] >= widest {
            found = Found {
                steps: n + 1,
                land,
                terms: kept(&terms),
            };
        }
    }
    found
}

impl Rung {
    fn pack(found: &Found) -> Self {
        let largest = found
            .terms
            .iter()
            .map(|term| size(*term))
            .fold(size(found.land), f64::max);
        let exponent = if found.returns() { exponent_f64(largest) + 1 } else { 0 };
        let narrow = |v: [f64; 2]| v.map(|part| flush(wide::ldexp(part, -exponent) as f32));
        let (base, rest) = if found.returns() {
            ([0.0; 2], narrow(found.land))
        } else {
            let near = found.land.map(|part| part as f32);
            DEEP.settled(near, [0, 1].map(|part| (found.land[part] - near[part] as f64) as f32))
        };
        Self {
            base,
            exponent,
            steps: found.steps as u32,
            rest,
            padding: [0; 2],
            terms: found.terms.map(narrow),
        }
    }

    fn returns(&self) -> bool {
        self.base == [0.0; 2]
    }
}

/// A pixel that has left the minibrot, `n` iterations after its last return.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Out {
    pub n: usize,
    pub at: Split,
    /// `∂z/∂c`, as a number and a power of two.
    pub slope: ([f32; 2], i32),
    /// Whether its neighbours are too close for one f32 to tell them apart well.
    pub coarse: bool,
}

/// `v = mantissa·2^exponent`, with the larger part in `[½, 1)`.
fn split_exponent(v: [f64; 2]) -> ([f64; 2], i32) {
    let exponent = exponent_f64(v[0].abs().max(v[1].abs())) + 1;
    (v.map(|part| wide::ldexp(part, -exponent)), exponent)
}

/// The exponents of `|ζ|²` at which a pixel leaves, the least and the most. From the last one on `c'` no longer matters
/// to f32.
const OUT: std::ops::RangeInclusive<i32> = 4..=36;

/// How many pixels the bend may move a point with every return, or else the view needs a [`Map`]. [`Ladder::bailout`]
/// allows for up to 16 times as much.
const MOVED: f64 = 1.0 / 65536.0;

/// The same for leaving the minibrot, which a point only does once.
const MOVED_LEAVING: f64 = 1.0 / 1024.0;

/// Not worth a [`Map`] beyond this: it would have too many terms.
const MOST_BENT: f64 = 0.3;

/// How many returns to try, from the longest period on.
const TRIES: usize = 6;

/// A view can be so many times wider than the minibrot.
const WIDEST: f64 = 64.0;

/// The returns of a reference that are worth a try, from the shortest period on.
fn rounds(orbit: Precise, radius: f64) -> Vec<Round> {
    // Scaled so that nothing overflows.
    let first = exponent_f64(radius);
    let half = pow2(first);
    // The first two terms of a series in a point's distance over `half`. The second is held over `half` once more, as
    // it would be too small in a deep view.
    let (mut first_term, mut second_term, mut kappa) = ([half, 0.0], [0.0; 2], [1.0, 0.0]);
    let mut found = Vec::new();
    for n in 1..orbit.len() - 1 {
        let z = orbit.at(n);
        let a = size(first_term) / half;
        // How far `c'` reaches, and that of the reference.
        let reach = size(first_term) * a * size(kappa) * (radius / half);
        if !(reach <= WIDEST && first_term != [0.0; 2]) {
            break;
        }
        if n >= SHORTEST && size(z) * a <= 2.5 + 2.0 * reach {
            let bend = size(second_term) / size(first_term) / a / a;
            if bend * reach.powi(2).max(pow2(4)) <= MOST_BENT {
                let (a, exponent) = split_exponent(first_term);
                found.push(Round {
                    period: n,
                    a: (a, exponent - first),
                    kappa,
                    bend,
                    reach,
                });
            }
        }
        let twice = z.map(|part| 2.0 * part);
        second_term = add(
            cmul(twice, second_term),
            cmul(first_term, first_term.map(|part| part / half)),
        );
        first_term = cmul(twice, first_term);
        let part = over(first_term.map(|part| part / half));
        kappa = [kappa[0] + part[0], kappa[1] + part[1]];
    }
    found
}

impl Ladder {
    /// For pixels at most `radius` from the reference and `pixel` apart. `None` unless they return next to zero. Takes one
    /// of the `kept` ladders of the orbit if it is the same.
    pub(crate) fn build<'a>(
        orbit: Precise,
        radius: f64,
        pixel: f64,
        kept: impl Iterator<Item = &'a Arc<Self>> + Clone,
    ) -> Option<Arc<Self>> {
        if orbit.len() < 3 || !pixel.is_normal() {
            return None;
        }
        let works = |round: Round| {
            let apart = round.reach / radius * pixel;
            let flat = round.bend * round.reach.powi(2).max(pow2(4)) <= MOVED * apart;
            let (a, a_exp) = round.a;
            if flat {
                return Some((round, None));
            }
            // The bend of a smaller one can't matter.
            let a = (a_exp < 256).then(|| a.map(|part| wide::ldexp(part, a_exp)))?;
            let by_c = cmul(cmul(a, a), round.kappa);
            let same = kept.clone().find(|ladder| {
                let serves = |map: &Arc<Map>| map.serves(round.reach, apart);
                ladder.period as usize == round.period && ladder.map.as_ref().is_some_and(serves)
            });
            let map = match same {
                Some(ladder) => ladder.map.clone(),
                None => Map::new(orbit, round.period, a, by_c, round.reach, apart).map(Arc::new),
            };
            Some((round, Some(map?)))
        };
        let (round, map) = rounds(orbit, radius).into_iter().rev().take(TRIES).find_map(works)?;
        let Round {
            period,
            a: (a, a_exp),
            kappa,
            bend,
            ..
        } = round;
        let is_same = |ladder: &&Arc<Self>| {
            let same_map = match (&ladder.map, &map) {
                (None, None) => true,
                (Some(old), Some(new)) => Arc::ptr_eq(old, new),
                _ => false,
            };
            ladder.period as usize == period && same_map
        };
        if let Some(same) = kept.clone().find(is_same) {
            return Some(same.clone());
        }
        let square = cmul(a, a);
        let narrow = |v: [f64; 2]| v.map(|part| part as f32);
        // `|ζ²/a²|` of a pixel that leaves is at least this.
        let lowest = 1 - 2 * a_exp;
        // The rungs leave out how the bend changes with `c`.
        let last = match bend * radius <= MOVED_LEAVING * pixel {
            true => WIDEST_RUNG,
            false => lowest - 1,
        };
        let rungs = (lowest..=last)
            .into_par_iter()
            .map(|e| Rung::pack(&way(orbit, e)))
            .collect();
        Some(Arc::new(Self {
            period: period as u32,
            by_c: (cmul(square, kappa), 2 * a_exp),
            kappa: narrow(kappa),
            back: (narrow(over(square)), -2 * a_exp),
            root: (narrow(over(a)), -a_exp),
            slope: (narrow(cmul(a, kappa)), a_exp),
            bend,
            map,
            lowest,
            rungs,
        }))
    }

    /// The bailout of an inner view for pixels this far apart.
    pub(crate) fn bailout(&self, pixel: f64) -> f32 {
        let (by_c, exponent) = self.by_c;
        let apart = size(by_c) * wide::ldexp(pixel, exponent);
        let out = (MOVED * apart / self.bend.max(f64::MIN_POSITIVE)).log2().floor() as i32;
        // Few different ones, as each needs a reference of its own.
        pow2(out.div_euclid(8).clamp(0, 4) * 8 + OUT.start()) as f32
    }

    /// What a return costs, in exact steps.
    pub(crate) fn cost(&self) -> u64 {
        self.map.as_ref().map_or(1, |map| 2 * map.degree as u64 + 3)
    }

    /// The `c'` of `centre`, the reference, to this many bits.
    pub fn origin(&self, centre: &CBig, precision: usize) -> CBig {
        let mut z = centre.clone();
        let mut a = complex_from_f64(1.0, 0.0, precision);
        let two = complex_from_f64(2.0, 0.0, precision);
        let round = |z: &CBig| with_precision(z.clone(), precision);
        for _ in 1..self.period {
            a = a * &two * round(&z);
            z = &z * &z + centre;
        }
        a * round(&z)
    }

    /// For `ladder.wgsl`.
    pub fn words(&self) -> Vec<[u32; 4]> {
        let word = |([re, im], exponent): ([f32; 2], i32), more: i32| {
            [re.to_bits(), im.to_bits(), exponent as u32, more as u32]
        };
        let mut words = vec![
            word(self.back, self.lowest),
            word((self.kappa, self.period as i32), self.rungs.len() as i32),
            word(self.root, 0),
            word(self.slope, 0),
        ];
        words.extend_from_slice(bytemuck::cast_slice(&self.rungs));
        words
    }

    /// Where a pixel goes from `ζ`, which has escaped, with `∂ζ/∂c'` and its `δc`, both as a number and a power of two.
    /// `spread` is the exponent of the squared distance to its neighbours, in units of `δc`, and `landing` as in
    /// [`crate::jumps::Limits`]. The jumps go on in a table of this `layout`. `None` if there is no way out for it.
    pub(crate) fn leave(
        &self,
        zeta: [f32; 2],
        (by_inner, exponent): ([f32; 2], i32),
        (d0, k0): ([f32; 2], i32),
        (spread, landing): (i32, i32),
        layout: &Layout,
    ) -> Option<Out> {
        let spread_of = |([re, im], exponent): ([f32; 2], i32)| {
            let start = Spread {
                mantissa: 1.0,
                exponent: spread + 2 * (exponent + k0),
            };
            start.times(norm_sq(re, im)).exponent
        };
        // z² + κ·δc, as u·2^e.
        let own = cmul_flushed(self.kappa, d0);
        let with_own = |square: [f32; 2], e: i32| {
            let scale = ldexp(1.0, k0 - e);
            [0, 1].map(|part| flush(fma(own[part], scale, square[part])))
        };
        let square = |[re, im]: [f32; 2]| [fma(re - im, re + im, 0.0), 2.0 * re * im];
        let mut e = self.back.1;
        let twice = cmul_flushed(zeta.map(|part| 2.0 * part), by_inner);
        let mut u = with_own(cmul_flushed(self.back.0, square(zeta)), e);
        let by_inner_sq = [twice[0] + ldexp(1.0, -exponent), twice[1]];
        // `∂u/∂c`, and `z` with its own slope.
        let (mut by_u, mut by_u_e) = (cmul_flushed(self.kappa, by_inner_sq), exponent);
        let mut z = (cmul_flushed(self.root.0, zeta), self.root.1);
        let mut slope = (cmul_flushed(self.slope.0, by_inner), exponent + self.slope.1);
        let mut n = 0;
        // Every rung leads to a far larger scale.
        for _ in 0..MOST_RUNGS {
            let up = frexp_exponent(chebyshev(u[0], u[1]));
            // From here the pixel can go on by itself.
            let here = || {
                let (z, z_e) = z;
                let size = frexp_exponent(norm_sq(z[0], z[1])) + 2 * z_e;
                let z = z.map(|part| ldexp(part, z_e));
                (e + up >= SMALLEST).then(|| Out {
                    n,
                    at: if e + up < WIDEST_RUNG {
                        ([0.0; 2], z)
                    } else {
                        layout.settled([0.0; 2], z)
                    },
                    slope,
                    coarse: size > spread_of(slope) + HELD,
                })
            };
            let at = usize::try_from(e + up - self.lowest).ok();
            let Some(rung) = at.and_then(|at| self.rungs.get(at)) else {
                return here();
            };
            let u_in = u.map(|part| ldexp(part, -up));
            let landed = along(u_in, horner(&rung.terms, u_in), rung.rest);
            let terms: [_; JUMP_TERMS] = std::array::from_fn(|j| rung.terms[j].map(|part| (j + 1) as f32 * part));
            let by_c = cmul_flushed(horner(&terms, u_in), by_u);
            let shift = frexp_exponent(chebyshev(by_c[0], by_c[1]));
            // `u_in` is z² over 2^(e + up), and what comes out over 2^exponent.
            let next = (
                by_c.map(|part| ldexp(part, -shift)),
                by_u_e + rung.exponent - e - up + shift,
            );
            let steps = rung.steps as usize;
            if !rung.returns() {
                if spread_of(next) < landing {
                    return here();
                }
                return Some(Out {
                    n: n + steps,
                    at: layout.settled(rung.base, landed),
                    slope: next,
                    coarse: false,
                });
            }
            (n, slope) = (n + steps, next);
            // Next to zero once more, on a larger scale.
            z = (landed, rung.exponent);
            e = 2 * rung.exponent;
            u = with_own(square(landed), e);
            by_u_e = slope.1 + rung.exponent;
            let by_c = cmul_flushed(landed.map(|part| 2.0 * part), slope.0);
            let one = ldexp(1.0, -by_u_e);
            by_u = [0, 1].map(|part| flush(fma(self.kappa[part], one, by_c[part])));
        }
        None
    }
}
