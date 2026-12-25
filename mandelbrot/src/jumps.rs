//! Makes a deep pixel's iterations a hundred or so at a time.
//!
//! In a deep view all pixels have nearly the same `c`. Once a pixel is far enough from its neighbours, it only iterates
//! `f(z) = z² + c` from a point of its own. [`Jumps`] divides the plane into cells, and holds for each a power series of
//! `f` applied as many times over as the series allows. Must match `jump.wgsl` bit for bit.

use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::cells::{DEEP, Layout, Split, UNIT, WIDE, power};
use crate::float::{self, chebyshev, cmul_flushed, exponent_f64, flush, fma, frexp_exponent, ldexp, norm_sq, pow2};
use crate::kept::unless_taken;
use crate::ladder::Out;
use crate::perturbation::{PINNED, Tally, cmul, scale_by};
use crate::returns::MOST;
use crate::series::{Head, horner, stepped};
use crate::shading::Track;
use crate::stripes::{Stripe, StripeStart};

pub const JUMP_TERMS: usize = 8;

const ORDER: usize = JUMP_TERMS + 2;

/// Half a side of the smallest table's largest square.
pub(crate) const EXTENT: f64 = 2.0625;

/// The largest error of a jump.
const TOLERANCE: f64 = 1.0 / (1u32 << 25) as f64;

/// The longest jump. Inside the set they could go on for ever.
const LONGEST: u32 = 1024;

/// Entries for points next to zero, each for squares half as large as the one before.
pub const RUNGS: usize = 45;

/// The square of a point next to zero, moved by its `c`, is below `2^WIDEST_RUNG`.
pub(crate) const WIDEST_RUNG: i32 = -8;

/// log2 of the range of `c` that a table serves. With a wider one its jumps are too short, and a narrower one doesn't
/// make them longer.
const REACH: std::ops::RangeInclusive<i32> = -45..=-9;

/// Up to the first of these ranges the pixels' `c` hardly matter to a jump, and up to the second [`Shift::more`] doesn't.
const REACH_OF_DEEP: i32 = -42;
const REACH_WITHOUT_MORE: i32 = -18;

const SHIFT_WORDS: usize = 3;
const MORE_SHIFT_WORDS: usize = 5;

/// The most that a pixel's `c` may move it within a cell.
const MOST_SHIFT: f64 = 1.0;

/// The largest error of a shift.
const SHIFT_TOLERANCE: f64 = 1.0 / (1u32 << 17) as f64;

/// Below this range tables are this many powers of two apart, as a narrower one hardly has longer jumps.
const REACH_OF_STEPS: i32 = -24;
const REACH_STEP: i32 = 3;

/// The layout of tables with so many words of [`Shift`] a cell.
pub fn layout_for(shift_words: usize) -> &'static Layout {
    if shift_words == MORE_SHIFT_WORDS { &WIDE } else { &DEEP }
}

/// When pixels may jump, as exponents of the squared distance between neighbours.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Limits {
    /// The least distance to jump with, in the cell's units: a jump rounds to a fraction of the cell.
    pub apart: i32,
    /// The least distance to land with, in the plane: a point is held to a fixed precision.
    pub landing: i32,
    /// Whether pixels escape step by step, for an inner view, which needs `z` itself.
    pub steps_out: bool,
}

impl Limits {
    /// Keeps the rounding below what following the reference would add up to, which is less in a small view.
    pub(crate) fn of(width: f64, steps_out: bool) -> Self {
        let smaller = (2.0 * (FULL_WIDTH / width.max(1.0)).log2()).ceil().max(0.0) as i32;
        Self {
            apart: -24 + smaller,
            landing: -36 + smaller,
            steps_out,
        }
    }
}

/// The width of a view in pixels from which on the limits stay the same.
const FULL_WIDTH: f64 = 2560.0;

/// `2^PINNED`, the scale of the exact steps, as in `alone.wgsl`.
const S: f32 = 1.0 / (1u32 << -PINNED) as f32;
const S_INVERSE: f32 = (1u32 << -PINNED) as f32;
const LEAST_SQ: f32 = 1.0 / (1u64 << 54) as f32;
const LEAST_START_SQ: f32 = 1.0 / (1u64 << 52) as f32;

/// How much larger `|z|²` may be than the spread for a pixel to go back to following the reference, where one f32 has to
/// hold `z`.
const REBASED: i32 = 23;

/// How much wider a pixel's spread has to get before trying a jump again.
pub(crate) const PATIENCE: i32 = 4;

const KEPT: usize = 4;

/// The parts of a cell's `head`.
pub(crate) const STEP_BITS: u32 = 0x7FF;
pub(crate) const ESCAPES: u32 = 0x800;
pub(crate) const SCALE: u32 = 0xFFFF_F000;

/// Below this bailout `log |z|` doesn't double exactly enough.
pub(crate) const LEAST_BAILOUT: f32 = 4096.0;

/// What a table depends on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JumpKey {
    pub(crate) c: [f64; 2],
    pub(crate) reach: i32,
    bailout: f32,
}

impl JumpKey {
    /// `None` if the view, `radius` around `centre`, is too wide for a table.
    pub(crate) fn of(centre: [f64; 2], radius: f64, bailout: f32) -> Option<Self> {
        if !radius.is_normal() {
            return None;
        }
        let reach = (radius.log2().ceil() as i32 + 1).max(*REACH.start());
        let reach = match reach < REACH_OF_STEPS {
            true => reach + (REACH_OF_STEPS - reach).rem_euclid(REACH_STEP),
            false => reach,
        };
        // Rounded, so that nearby views share a table.
        let grid = pow2(reach - 1);
        REACH.contains(&reach).then(|| Self {
            c: centre.map(|part| (part / grid).round() * grid),
            reach,
            bailout,
        })
    }

    /// How the table divides the plane.
    pub fn layout(&self) -> &'static Layout {
        layout_for(self.shift_words())
    }

    /// The words of each cell's [`Shift`] in the table.
    pub fn shift_words(&self) -> usize {
        if self.reach <= REACH_OF_DEEP {
            0
        } else if self.reach <= REACH_WITHOUT_MORE {
            SHIFT_WORDS
        } else {
            MORE_SHIFT_WORDS
        }
    }

    /// Whether the table also serves this view.
    pub(crate) fn holds(&self, centre: [f64; 2], radius: f64, bailout: f32) -> bool {
        let off = (centre[0] - self.c[0]).hypot(centre[1] - self.c[1]);
        off + radius <= pow2(self.reach) && self.bailout == bailout
    }
}

/// What a pixel needs to jump, besides its place in its tile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Jumping<'a> {
    pub jumps: &'a Jumps,
    /// Where the pixels of the tile start.
    pub cell: &'a Cell,
    /// From [`crate::series::Starts`].
    pub power: i32,
    pub spread: i32,
    /// From the jumps' `c` to the reference.
    pub offset: [f32; 2],
    pub limits: Limits,
    /// Where the pixel left a minibrot, if it comes from an inner view.
    pub out: Option<Out>,
    /// If the view has stripes.
    pub stripes: Option<&'a StripeStart>,
}

/// `f` applied `steps` times is `base + rest + Σ termsⱼ·u^j`.
///
/// `u` is how far a point is from the cell's centre after one step, times `scale`. So the first step is exact, also for
/// the pixel's own `c`, and `z` and `-z` give the same `u`.
///
/// If all of a cell escapes, that is instead `log |z| / log B` after `steps` steps, whose real part is the logarithm of
/// the distance from zero, for the bailout radius `B`. From there on it only doubles with every step, so it tells when
/// the point crossed `B` and how far.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Cell {
    /// `base` in units of `2^UNIT` from `-32768`, 16 bits a part.
    pub(crate) base: u32,
    /// The steps, whether all of the cell escapes, and the scale: see [`STEP_BITS`]. Without steps the cell can't be used.
    /// For the start of a tile, all of it is the steps.
    pub(crate) head: u32,
    pub(crate) rest: [f32; 2],
    pub(crate) terms: [[f32; 2]; JUMP_TERMS],
}

#[derive(Debug, PartialEq)]
pub struct Jumps {
    pub key: JumpKey,
    /// The largest square's cells row by row, from the real axis up, then the rungs, then the smaller squares. Each may
    /// have its [`Shift`] after it.
    pub words: Vec<[u32; 4]>,
}

/// How far a pixel's `u` moves for the distance `δ` of its `c` from the table's.
///
/// With `c + δ` a point goes where the point `h` from it goes with `c`. That moves the start of the jump, not its end,
/// so what the series of `h` leaves out isn't magnified.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Shift {
    /// The coefficients of `δ·u^j` and `δ²·u^j`.
    pub(crate) first: [[f32; 2]; 4],
    pub(crate) second: [[f32; 2]; 2],
    /// Those of `δ·u⁴`, `δ²·u²`, `δ²·u³` and `δ³`. Only the widest tables have them.
    pub(crate) more: [[f32; 2]; 4],
}

pub(crate) const CELL_WORDS: usize = size_of::<Cell>() / size_of::<[u32; 4]>();

/// A cell, where in it to jump from, and how far a move of `z` and one of `c` move that.
pub(crate) struct Place<'a> {
    pub(crate) cell: &'a Cell,
    pub(crate) u: [f32; 2],
    pub(crate) across: [f32; 2],
    pub(crate) by_c: [f32; 2],
}

/// The last few tables, some of which may still be in the making.
static LAST: Mutex<Vec<(JumpKey, Making)>> = Mutex::new(Vec::new());

type Making = Arc<OnceLock<Arc<Jumps>>>;

impl Jumps {
    /// The table if it is one of the last few.
    pub(crate) fn kept(key: &JumpKey) -> Option<Arc<Self>> {
        let last = unless_taken(&LAST)?;
        last.iter().find(|(of, _)| of == key)?.1.get().cloned()
    }

    /// Takes some milliseconds unless the table is kept. In a browser, not for the main thread.
    pub(crate) fn of(key: &JumpKey) -> Arc<Self> {
        let build = || Arc::new(Self::build_apart(key, None));
        Self::making(key).map_or_else(build, |making| making.get_or_init(build).clone())
    }

    /// For the returns of a bent minibrot, where a step is a return.
    pub(crate) fn of_returns(key: &JumpKey, bend: &Bend) -> Arc<Self> {
        Arc::new(Self::build_apart(key, Some(bend)))
    }

    /// Where the table is or will be. `None` if another thread has the list right now.
    fn making(key: &JumpKey) -> Option<Making> {
        let mut last = unless_taken(&LAST)?;
        if let Some((_, making)) = last.iter().find(|(of, _)| of == key) {
            return Some(making.clone());
        }
        if last.len() >= KEPT {
            last.remove(0);
        }
        let making = Making::default();
        last.push((*key, making.clone()));
        Some(making)
    }

    /// Apart from the threads that work on a frame, which would have to wait for all of it.
    #[cfg(not(target_arch = "wasm32"))]
    fn build_apart(key: &JumpKey, bend: Option<&Bend>) -> Self {
        static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
        let pool = POOL.get_or_init(|| {
            let threads = std::thread::available_parallelism().map_or(1, |threads| threads.get().div_ceil(2));
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()
        });
        match pool {
            Some(pool) => pool.install(|| Self::build(key, bend)),
            None => Self::build(key, bend),
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn build_apart(key: &JumpKey, bend: Option<&Bend>) -> Self {
        Self::build(key, bend)
    }

    fn build(key: &JumpKey, bend: Option<&Bend>) -> Self {
        let stride = CELL_WORDS + key.shift_words();
        let layout = key.layout();
        let (large, small) = (layout.large(), layout.small());
        let mut words = vec![[0; 4]; (large + RUNGS + layout.levels * small) * stride];
        words.par_chunks_mut(stride).enumerate().for_each(|(index, words)| {
            let around = |index: usize, cells: usize, level: i32| {
                let width = pow2(layout.width_at(level));
                let (x, y) = (index % cells, index / cells);
                let at = [(x as f64 + 0.5 - 0.5 * cells as f64) * width, (y as f64 + 0.5) * width];
                // A corner is √2 half widths from the centre.
                let half = 0.5 * width;
                let square = half * (2.0 * at[0].hypot(at[1]) + 2f64.sqrt() * half);
                Cell::build(key, bend, at, square + pow2(key.reach) / 2f64.sqrt())
            };
            let (cell, shift) = if index < large {
                around(index, layout.cells, -1)
            } else if let Some(index) = index.checked_sub(large + RUNGS) {
                around(index % small, layout.near_cells, (index / small) as i32)
            } else {
                Cell::build(key, bend, [0.0; 2], pow2(WIDEST_RUNG - (index - large) as i32))
            };
            let (first, second) = words.split_at_mut(CELL_WORDS);
            first.copy_from_slice(bytemuck::cast_slice(&[cell]));
            second.copy_from_slice(&bytemuck::cast_slice(&[shift])[..second.len()]);
        });
        Self { key: *key, words }
    }

    /// The rest of a pixel's iterations, like [`crate::perturbation::iterate_carrying`]. `None` if the pixel comes too
    /// close to the reference for the scale used here.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run<T: Tally, D: Track>(
        &self,
        (reference, tails): (&[[f32; 2]], &[[f32; 2]]),
        Head { start, u, .. }: Head,
        Jumping {
            cell,
            power,
            spread,
            offset,
            limits,
            out,
            ..
        }: Jumping,
        (d0, k0): ([f32; 2], i32),
        (max_iterations, bailout, last): (usize, f32, usize),
        tally: &mut T,
        dz: &mut D,
    ) -> Option<End> {
        let d = d0.map(|part| scale_by(part, k0 - PINNED));
        let layout = self.key.layout();
        let c = split_near(layout, reference[1], tails[1], d);
        let off = off_of((d0, k0), offset);

        // The first jump takes all of a tile's pixels from zero to where it ends.
        let unit = u.map(|part| ldexp(part, power));
        let pixels = spread - 2 * power;
        let mut n = cell.head as usize;
        let mut at = cell.jump(layout, unit);
        let mut z = [0, 1].map(|part| at.0[part] + at.1[part]);
        let mut spread = Spread::of(spread).times(cell.growth(unit));
        // Whether the pixel jumps, or follows the reference: z = from + S·w.
        let mut apart = spread.exponent >= limits.landing;
        if !apart {
            n = start.skip as usize;
            spread = Spread::of(start.spread);
        }
        // The spread from which to try a jump, and the exact steps since the last test for it. The GPU makes them four
        // at a time.
        let (mut ready, mut phase) = (limits.landing.max(spread.exponent), 0);
        let mut w = start.correction(u).map(|part| scale_by(part, start.exponent - PINNED));
        let mut m = start.index as usize;
        let mut from = reference[m];
        if !apart {
            z = [0, 1].map(|part| flush(fma(S, w[part], from[part])));
            if out.is_none() && norm_sq(w[0], w[1]) < LEAST_START_SQ {
                return None;
            }
        }
        let mut size = norm_sq(z[0], z[1]);
        if D::ON {
            if apart {
                dz.start(cell.slope(unit), power - k0);
            } else {
                dz.start(start.slope(u), start.exponent - k0);
            }
        }
        if let Some(Out {
            n: before,
            at: left,
            slope,
            ..
        }) = out
        {
            (n, at) = (before, left);
            let ([re, im], exponent) = slope;
            spread = Spread::of(pixels + 2 * (exponent + k0)).times(norm_sq(re, im));
            apart = true;
            z = [0, 1].map(|part| at.0[part] + at.1[part]);
            size = norm_sq(z[0], z[1]);
            if D::ON {
                dz.start([re, im], exponent);
            }
        }
        if n > last {
            return Some(End::Later);
        }
        let before = |apart: bool, z: [f32; 2], (w, m): ([f32; 2], usize), n: usize| match apart {
            true => Some(End::Before {
                w: z.map(|part| part * S_INVERSE),
                m: 0,
                n,
            }),
            false => Some(End::Before { w, m, n }),
        };
        while n < max_iterations {
            if n >= last {
                return before(apart, z, (w, m), n);
            }
            let trying = !apart && phase == 0 && spread.exponent >= ready;
            if trying {
                at = split_near(layout, from, tails[m], w);
            }
            let (mut steps, mut jumping) = (1, apart);
            if apart || trying {
                let place = self.cell(at, off, D::ON);
                if last < usize::MAX
                    && let Some(Place { cell, .. }) = &place
                    && (cell.head & ESCAPES != 0 || n + (cell.head & STEP_BITS) as usize > last)
                {
                    return before(apart, z, (w, m), n);
                }
                // In the smooth region outside it doesn't matter how close the neighbours are.
                if let Some(Place { cell, u, across, by_c }) = &place
                    && cell.head & ESCAPES != 0
                {
                    if limits.steps_out {
                        let c = [0, 1].map(|part| flush(fma(S, d[part], reference[1][part])));
                        while n < max_iterations && size <= bailout {
                            dz.at(z);
                            dz.step();
                            let [re, im] = z;
                            z = [flush(fma(re - im, re + im, c[0])), flush(fma(2.0 * re, im, c[1]))];
                            size = norm_sq(z[0], z[1]);
                            tally.jump(1, true);
                            n += 1;
                        }
                        dz.at(z);
                        return Some(End::Done(size, n));
                    }
                    let (steps, size, slope) = cell.escape(*u, bailout, D::ON);
                    dz.jump(slope, *across, *by_c);
                    dz.at([1.0, 0.0]);
                    tally.jump(steps, true);
                    return Some(End::Done(size, (n + steps).min(max_iterations)));
                }
                let mut next = spread.times(4.0 * size);
                // A single step rounds as little as holding the point does.
                let steps_exactly = next.exponent >= limits.landing
                    && (place.is_none() || apart && frexp_exponent(size) > spread.exponent + REBASED);
                let place = place.filter(|Place { cell, u, across, .. }| {
                    let inside = spread.times(norm_sq(across[0], across[1]));
                    let landing = inside.times(cell.growth(*u));
                    let (base, _) = cell.jump(layout, *u);
                    let size = chebyshev(base[0], base[1]);
                    let lands = landing.exponent >= least_spread(layout, size, limits.landing);
                    let jumps = inside.exponent >= limits.apart && lands;
                    if jumps {
                        next = landing;
                    }
                    jumps
                });
                jumping = place.is_some() || steps_exactly;
                if !jumping {
                    if apart {
                        // z is small enough here for one f32 to hold it.
                        (w, m, from) = (z.map(|part| part * S_INVERSE), 0, [0.0; 2]);
                    }
                    (apart, phase) = (false, 0);
                    ready = spread.exponent + PATIENCE;
                    continue;
                }
                apart = true;
                spread = next;
                if let Some(Place { cell, u, across, by_c }) = place {
                    if D::ON {
                        dz.jump(cell.slope(u), across, by_c);
                    }
                    at = cell.jump(layout, u);
                    steps = (cell.head & STEP_BITS) as usize;
                } else {
                    if D::ON {
                        dz.at(z);
                        dz.step();
                    }
                    at = layout.squared(at, c);
                }
                z = [0, 1].map(|part| at.0[part] + at.1[part]);
                size = norm_sq(z[0], z[1]);
            } else {
                spread = spread.times(4.0 * size);
                if D::ON {
                    dz.at(z);
                    dz.step();
                }
                let t = [flush(from[0] + z[0]), flush(from[1] + z[1])];
                w = [
                    flush(fma(t[0], w[0], fma(-t[1], w[1], d[0]))),
                    flush(fma(t[0], w[1], fma(t[1], w[0], d[1]))),
                ];
                m += 1;
                from = reference[m];
                z = [0, 1].map(|part| flush(fma(S, w[part], from[part])));
                size = norm_sq(z[0], z[1]);
                let w_sq = norm_sq(w[0], w[1]);
                if w_sq < LEAST_SQ {
                    return None;
                }
                if size < w_sq * (S * S) || m + 1 >= reference.len() {
                    (w, m, from) = (z.map(|part| part * S_INVERSE), 0, [0.0; 2]);
                }
                phase = (phase + 1) % 4;
            }
            n += steps;
            tally.jump(steps, jumping);
            if size > bailout {
                dz.at(z);
                return Some(End::Done(size, n.min(max_iterations)));
            }
        }
        Some(End::Done(0.0, max_iterations))
    }

    /// [`Self::run`] with stripes, whose sum needs every step, but only the last ones matter. So a pixel jumps until it
    /// escapes, then once more, to where those begin.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_striped<T: Tally, D: Track, P: Stripe>(
        &self,
        orbit: (&[[f32; 2]], &[[f32; 2]]),
        head: Head,
        jumping: Jumping,
        (d0, k0): ([f32; 2], i32),
        budget: (usize, f32),
        tally: &mut T,
        (dz, stripes): (&mut D, &mut P),
    ) -> Option<(f32, usize)> {
        let (max_iterations, bailout) = budget;
        let run = |last, tally: &mut T, dz: &mut D| {
            let place = (d0, k0);
            self.run(orbit, head, jumping, place, (max_iterations, bailout, last), tally, dz)
        };
        let End::Done(size, count) = run(usize::MAX, tally, dz)? else {
            return None;
        };
        if count >= max_iterations {
            return Some((size, count));
        }
        let (mut w, mut m, mut n) = match run(count.saturating_sub(stripes.steps()), tally, &mut D::default())? {
            End::Before { w, m, n } => (w, m, n),
            _ => {
                let start = jumping.stripes.filter(|start| start.after > 0)?;
                stripes.start(start.sums);
                let (last, terms) = start.terms.split_last().expect("at least one");
                let w = terms.iter().rev().fold(*last, |sum, term| along(head.u, sum, *term));
                (w.map(flush), start.index as usize, start.after as usize - 1)
            }
        };
        let (reference, _) = orbit;
        let d = d0.map(|part| scale_by(part, k0 - PINNED));
        let mut from = reference[m];
        let mut z = [0, 1].map(|part| flush(fma(S, w[part], from[part])));
        // The path may escape a little sooner or later than before.
        let until = max_iterations.min(count + stripes.steps());
        loop {
            let t = [flush(from[0] + z[0]), flush(from[1] + z[1])];
            w = [
                flush(fma(t[0], w[0], fma(-t[1], w[1], d[0]))),
                flush(fma(t[0], w[1], fma(t[1], w[0], d[1]))),
            ];
            (m, n) = (m + 1, n + 1);
            from = reference[m];
            z = [0, 1].map(|part| flush(fma(S, w[part], from[part])));
            let norm = norm_sq(z[0], z[1]);
            stripes.pass(0, 1, || z);
            tally.jump(1, false);
            if norm > bailout || n >= until {
                stripes.end(norm);
                return Some((size, count));
            }
            if norm < norm_sq(w[0], w[1]) * (S * S) || m + 1 >= reference.len() {
                (w, m, from) = (z.map(|part| part * S_INVERSE), 0, [0.0; 2]);
            }
        }
    }

    /// For tests: the steps of the jump from `z`, where it lands, and the slope across `z` and across the cell.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn landing(&self, z: [f64; 2], off: [f32; 2]) -> Option<(usize, [f64; 2], ([f64; 2], [f64; 2]))> {
        let layout = self.key.layout();
        let base = z.map(|part| part as f32);
        let rest = [0, 1].map(|part| (z[part] - base[part] as f64) as f32);
        let Place { cell, u, across, .. } = self.cell(layout.settled(base, rest), off, true)?;
        if cell.head & ESCAPES != 0 {
            return None;
        }
        let (base, rest) = cell.jump(layout, u);
        let slope = cell.slope(u).map(f64::from);
        let landed = [0, 1].map(|part| base[part] as f64 + rest[part] as f64);
        Some((
            (cell.head & STEP_BITS) as usize,
            landed,
            (cmul(slope, across.map(f64::from)), slope),
        ))
    }

    /// Where to jump from. `off` is the pixel's `c` from the table's. Without `slopes` it leaves out what only shading
    /// needs.
    #[inline(always)]
    pub(crate) fn cell(&self, at: Split, off: [f32; 2], slopes: bool) -> Option<Place<'_>> {
        let layout = self.key.layout();
        let (base, [x, y]) = at;
        // z² less the base's square, plus the rest of c.
        let twice = [fma(2.0, base[0], x), fma(2.0, base[1], y)];
        let square = along([x, y], twice, off);
        let index = index_of(layout, base, square)?;
        let stride = CELL_WORDS + self.key.shift_words();
        let (cell, shift) = self.words[index * stride..][..stride].split_at(CELL_WORDS);
        let cell: &Cell = &bytemuck::cast_slice(cell)[0];
        if cell.head & STEP_BITS == 0 {
            return None;
        }
        let scale = f32::from_bits(cell.head & SCALE);
        let u = square.map(|part| part * scale);
        let across = [0, 1].map(|part| fma(2.0, base[part], 2.0 * at.1[part]) * scale);
        let place = Place {
            cell,
            u,
            across,
            by_c: [scale, 0.0],
        };
        if shift.is_empty() {
            return Some(place);
        }
        let mut words = [[0; 4]; size_of::<Shift>() / size_of::<[u32; 4]>()];
        words[..shift.len()].copy_from_slice(shift);
        Some(bytemuck::cast::<_, Shift>(words).applied(place, off, slopes))
    }
}

/// Where [`Jumps::run`] ends.
pub(crate) enum End {
    /// `|z|²` at the escape, or 0, and the steps until then.
    Done(f32, usize),
    /// After `n` steps, before the next jump would pass the last step it may make. The pixel is at `S·w` from the
    /// reference's index `m`.
    Before { w: [f32; 2], m: usize, n: usize },
    /// Its tile starts later than that.
    Later,
}

impl Shift {
    /// Where in the cell to jump from with the table's `c`.
    #[inline(always)]
    fn applied<'a>(&self, place: Place<'a>, off: [f32; 2], slopes: bool) -> Place<'a> {
        let times = |v: [f32; 2], by: f32| v.map(|part| part * by);
        let u = place.u;
        let [k0, k1, k2, k3] = self.first;
        let [m0, m1] = self.second;
        let [k4, m2, m3, n0] = self.more;
        let k = along(u, along(u, along(u, along(u, k4, k3), k2), k1), k0);
        let m = along(u, along(u, along(u, m3, m2), m1), along(off, n0, m0));
        let moved = along(along(off, m, k), off, u);
        if !slopes {
            return Place { u: moved, ..place };
        }
        // By u and by c.
        let dk = along(
            u,
            along(u, along(u, times(k4, 4.0), times(k3, 3.0)), times(k2, 2.0)),
            k1,
        );
        let dm = along(u, along(u, times(m3, 3.0), times(m2, 2.0)), m1);
        let stretch = along(along(off, dm, dk), off, [1.0, 0.0]);
        let twice = [times(m3, 2.0), times(m2, 2.0), times(m1, 2.0)];
        let last = along(off, times(n0, 3.0), times(m0, 2.0));
        let by_c = along(off, along(u, along(u, along(u, twice[0], twice[1]), twice[2]), last), k);
        Place {
            u: moved,
            across: cmul_flushed(stretch, place.across),
            by_c: along(stretch, place.by_c, by_c),
            ..place
        }
    }
}

/// Finds a cell's [`Shift`].
struct Motion {
    reach: f64,
    /// [`JumpKey::shift_words`]
    words: usize,
    /// The coefficients of `δ`, `δ²` and `δ³`, as series in `u`.
    first: Short,
    second: Short,
    third: [f64; 2],
}

/// What a return of a bent minibrot adds to `ζ² + c'`: polynomials in `ζ²`, for the table's `c'`, and the first three
/// coefficients of how they change with `c'`.
pub(crate) struct Bend {
    /// For the first return of a jump, of which the cell gives `ζ² + c'`, not `ζ²`.
    pub first: [Polynomial; 4],
    /// For the others, with the change of `c'` itself.
    pub later: [Polynomial; 4],
    /// How far from zero a point may be before it leaves.
    pub within: f64,
}

/// By the power.
pub(crate) type Polynomial = [[f64; 2]; MOST + 1];

/// The first `N` terms of the polynomial of a series, whose constant term comes first.
fn composed<const N: usize>(polynomial: &Polynomial, series: &[[f64; 2]]) -> [[f64; 2]; N] {
    let degree = polynomial.iter().rposition(|term| *term != [0.0; 2]);
    (0..=degree.unwrap_or(0)).rev().fold([[0.0; 2]; N], |sum, power| {
        let mut sum: [_; N] = product(&sum, series);
        sum[0] = add(sum[0], polynomial[power]);
        sum
    })
}

/// The first terms of a series in `u`.
type Short = [[f64; 2]; 6];

pub(crate) fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn times(a: [f64; 2], by: f64) -> [f64; 2] {
    a.map(|part| part * by)
}

/// The first `N` terms of `a·b`, of which `a` and `b` have at least as many.
fn product<const N: usize>(a: &[[f64; 2]], b: &[[f64; 2]]) -> [[f64; 2]; N] {
    let (a, b) = (&a[..N], &b[..N]);
    std::array::from_fn(|n| (0..=n).fold([0.0; 2], |sum, j| add(sum, cmul(a[j], b[n - j]))))
}

/// `1/v`
pub(crate) fn over(v: [f64; 2]) -> [f64; 2] {
    let norm = v[0] * v[0] + v[1] * v[1];
    [v[0] / norm, -v[1] / norm]
}

fn inverse<const N: usize>(a: &[[f64; 2]; N]) -> [[f64; 2]; N] {
    let first = over(a[0]);
    let mut inverse = [[0.0; 2]; N];
    inverse[0] = first;
    for n in 1..N {
        let sum = (1..=n).fold([0.0; 2], |sum, j| add(sum, cmul(a[j], inverse[n - j])));
        inverse[n] = times(cmul(sum, first), -1.0);
    }
    inverse
}

/// `√2^j`, as the corners of a cell are √2 from its centre.
const POWERS: [f64; 17] = {
    let mut powers = [1.0; 17];
    let mut j = 1;
    while j < powers.len() {
        powers[j] = if j == 1 {
            std::f64::consts::SQRT_2
        } else {
            2.0 * powers[j - 2]
        };
        j += 1;
    }
    powers
};

fn size(v: [f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// The most that each term is in the cell.
fn sizes(series: &Short) -> [f64; 6] {
    std::array::from_fn(|j| size(series[j]) * POWERS[j])
}

impl Motion {
    fn new(key: &JumpKey) -> Self {
        Self {
            reach: pow2(key.reach),
            words: key.shift_words(),
            first: Short::default(),
            second: Short::default(),
            third: [0.0; 2],
        }
    }

    /// Takes in a step to `F(u) = z + Σ termsⱼ·u^j`. False if the shift leaves out too much from there on.
    fn step<const N: usize>(&mut self, terms: &[[f64; 2]; N]) -> bool {
        match self.words {
            0 => {
                // The first term will do to tell that the shift doesn't matter.
                self.first[0] = add(self.first[0], over(terms[0]));
                return self.size() <= SHIFT_TOLERANCE;
            }
            // One term more than the table has of each series.
            SHIFT_WORDS => self.add_step::<5, 3>(terms),
            _ => self.add_step::<6, 5>(terms),
        }
        self.left_out() <= SHIFT_TOLERANCE
    }

    /// With `h` the shift, `F(u + h)` has to move by `δ`, so `h` grows by the `e` with
    /// `F'(u + h)·e + F''(u + h)·e²/2 + F‴·e³/6 = δ`. `A` and `B` are the terms needed of `first` and `second`.
    fn add_step<const A: usize, const B: usize>(&mut self, terms: &[[f64; 2]]) {
        let slope: [_; A] = std::array::from_fn(|j| times(terms[j], (j + 1) as f64));
        let bend: [_; B] = std::array::from_fn(|j| times(terms[j + 1], ((j + 1) * (j + 2)) as f64));
        let twist = times(terms[2], 6.0);

        let one = inverse(&slope);
        let one_sq: [_; B] = product(&one, &one);
        let inner: [_; B] = product(&self.first, &one);
        let inner: [_; B] = std::array::from_fn(|j| add(inner[j], times(one_sq[j], 0.5)));
        let two = product::<B>(&product::<B>(&bend, &one), &inner).map(|part| times(part, -1.0));

        let (k, m, e, f, e_sq) = (self.first[0], self.second[0], one[0], two[0], one_sq[0]);
        let bent = add(add(cmul(k, f), cmul(m, e)), cmul(e, f));
        let twisted = add(
            times(cmul(cmul(k, k), e), 0.5),
            add(times(cmul(k, e_sq), 0.5), times(cmul(e_sq, e), 1.0 / 6.0)),
        );
        let three = times(cmul(e, add(cmul(bend[0], bent), cmul(twist, twisted))), -1.0);

        for (sum, term) in self.first.iter_mut().zip(one) {
            *sum = add(*sum, term);
        }
        for (sum, term) in self.second.iter_mut().zip(two) {
            *sum = add(*sum, term);
        }
        self.third = add(self.third, three);
    }

    /// [`Self::step`] to an `F` that a pixel's `δ` moves by `δ·q + δ²·r + δ³·t`, with `q` and `r` series in `u`.
    fn step_by<const N: usize>(&mut self, terms: &[[f64; 2]; N], q: &Short, r: &[[f64; 2]; 5], t: [f64; 2]) -> bool {
        if self.words == 0 {
            self.first[0] = add(self.first[0], cmul(q[0], over(terms[0])));
            return self.size() <= SHIFT_TOLERANCE;
        }
        // `h` grows by the `e` with `F'·e + F''·e²/2 + F‴·e³/6 = δ·q + δ²·r + δ³·t`, all at `u + h`. That is
        // `δ·a + δ²·b + δ³·d`, which the old `h` moves.
        let slope: Short = std::array::from_fn(|j| times(terms[j], (j + 1) as f64));
        let bend: [_; 5] = std::array::from_fn(|j| times(terms[j + 1], ((j + 1) * (j + 2)) as f64));
        let one = inverse(&slope);
        let a: Short = product(q, &one);
        let a_sq: [_; 5] = product(&a, &a);
        let bent: [_; 5] = product(&bend, &a_sq);
        let left: [_; 5] = std::array::from_fn(|j| add(r[j], times(bent[j], -0.5)));
        let b: [_; 5] = product(&left, &one);
        let cubic = add(cmul(bend[0], cmul(a[0], b[0])), cmul(terms[2], cmul(a[0], a_sq[0])));
        let d = cmul(one[0], add(t, times(cubic, -1.0)));

        let a_slope: [_; 5] = std::array::from_fn(|j| times(a[j + 1], (j + 1) as f64));
        let moved: [_; 5] = product(&a_slope, &self.first);
        let (k, m) = (self.first[0], self.second[0]);
        let three = add(add(cmul(a[1], m), cmul(a[2], cmul(k, k))), add(cmul(b[1], k), d));
        for (sum, term) in self.first.iter_mut().zip(a) {
            *sum = add(*sum, term);
        }
        for (j, sum) in self.second.iter_mut().take(5).enumerate() {
            *sum = add(*sum, add(moved[j], b[j]));
        }
        self.third = add(self.third, three);
        self.left_out() <= SHIFT_TOLERANCE
    }

    /// How much larger the terms that a jump drops can be where the shift takes a point.
    fn farther(&self) -> f64 {
        (1.0 + self.size() / std::f64::consts::SQRT_2).powi(JUMP_TERMS as i32 + 1)
    }

    /// The most that a point's `u` moves.
    fn size(&self) -> f64 {
        self.reach * sizes(&self.first).iter().sum::<f64>()
    }

    /// About the most that a point's `u` can miss.
    fn left_out(&self) -> f64 {
        if self.size() > MOST_SHIFT {
            return f64::INFINITY;
        }
        let (first, second) = (sizes(&self.first), sizes(&self.second));
        let third = size(self.third);
        let of = |sizes: &[f64]| sizes.iter().sum::<f64>();
        if self.words == SHIFT_WORDS {
            return self.reach * (of(&first[4..]) + self.reach * (of(&second[2..]) + self.reach * third));
        }
        // What the next terms of `δ³` and `δ⁴` add, going by the ones before.
        let next = (self.reach * third + second[1]) / second[0].max(f64::MIN_POSITIVE);
        self.reach * (of(&first[5..]) + self.reach * (of(&second[4..]) + self.reach * third * next))
    }

    fn shift(&self) -> Shift {
        let narrow = |v: &[f64; 2]| v.map(|part| flush(part as f32));
        Shift {
            first: std::array::from_fn(|j| narrow(&self.first[j])),
            second: std::array::from_fn(|j| narrow(&self.second[j])),
            more: [&self.first[4], &self.second[2], &self.second[3], &self.third].map(narrow),
        }
    }
}

impl Cell {
    /// The points `z + Σ termsⱼ·u^j`, `steps` steps in.
    pub(crate) fn new(z: [f64; 2], steps: u32, terms: [[f64; 2]; JUMP_TERMS]) -> Self {
        let narrow = |v: [f64; 2]| v.map(|part| flush(part as f32));
        // Any base near the point will do, as it settles where the jump lands.
        let [re, im] = z.map(|part| part as f32);
        let base = DEEP.settled([re, im], [0.0; 2]).0.map(|part| part as f64);
        let halves = base.map(|part| part * pow2(-UNIT));
        let place = halves.map(|part| (part as i32 + 32768) as u32);
        Self {
            base: place[0] | place[1] << 16,
            head: steps,
            rest: narrow([0, 1].map(|part| z[part] - base[part])),
            terms: terms.map(narrow),
        }
    }

    /// The cell around `at`, whose points the first step takes at most `√2·half` from where it takes `at`.
    fn build(key: &JumpKey, bend: Option<&Bend>, at: [f64; 2], half: f64) -> (Self, Shift) {
        let scale = f32::from_bits(((1.0 / half) as f32).to_bits() & SCALE);
        let after = [
            (at[0] - at[1]) * (at[0] + at[1]) + key.c[0],
            2.0 * at[0] * at[1] + key.c[1],
        ];
        let half = 1.0 / scale as f64;
        let (cell, shift) = match bend {
            Some(bend) => Self::returning(key, bend, at, half),
            None => Self::escaping(key, after, half).unwrap_or_else(|| Self::series(key, after, half)),
        };
        let head = cell.head | scale.to_bits();
        (Self { head, ..cell }, shift)
    }

    /// The longest jump of a disc around `z`, whose points are `half·u` from it for `|u| ≤ √2`, one step in.
    fn series(key: &JumpKey, mut z: [f64; 2], half: f64) -> (Self, Shift) {
        let mut terms = [[0.0; 2]; ORDER];
        terms[0][0] = half;
        let mut motion = Motion::new(key);
        let extent = key.layout().extent();
        let (mut radius, mut widest) = (size([half, half]), half);
        let mut found = <(Self, Shift)>::default();
        if z[0].abs().max(z[1].abs()) + radius <= extent {
            found.0 = Self::new(z, 1, std::array::from_fn(|j| terms[j]));
        }
        for steps in 2..=LONGEST {
            // Squaring a cell with zero in it would fold it over.
            if size(z) < 2.0 * radius {
                break;
            }
            let twice = z.map(|part| 2.0 * part);
            terms = stepped(&terms, twice);
            z = [(z[0] - z[1]) * (z[0] + z[1]) + key.c[0], twice[0] * z[1] + key.c[1]];

            let sizes: [f64; ORDER] = std::array::from_fn(|j| size(terms[j]) * POWERS[j + 1]);
            let moved = motion.step(&terms);
            // The shift takes a point out of the cell.
            let farther = motion.farther();
            let dropped = sizes[JUMP_TERMS..].iter().sum::<f64>() * farther;
            radius = sizes.iter().sum::<f64>();
            if !(dropped <= TOLERANCE && moved && z[0].abs().max(z[1].abs()) + radius <= extent) {
                break;
            }
            // Land where the pixels are far apart, unless they only ever get closer.
            let width = size(terms[0]);
            widest = width.max(widest);
            if 2.0 * width >= widest || steps == LONGEST {
                found = (Self::new(z, steps, std::array::from_fn(|j| terms[j])), motion.shift());
            }
        }
        found
    }

    /// [`Self::series`] for returns, which end before any point could leave.
    fn returning(key: &JumpKey, bend: &Bend, at: [f64; 2], half: f64) -> (Self, Shift) {
        let mut motion = Motion::new(key);
        let mut widest = 0.0;
        let mut found = <(Self, Shift)>::default();
        // ζ² as a series, the constant term first. The first return starts from that.
        let mut square = [[0.0; 2]; ORDER + 1];
        (square[0], square[1][0]) = (cmul(at, at), half);
        for steps in 1..=LONGEST {
            let [own, by_c, by_c2, by_c3] = if steps == 1 { &bend.first } else { &bend.later };
            let bent = composed::<{ ORDER + 1 }>(own, &square);
            let mut next: [_; ORDER + 1] = std::array::from_fn(|j| add(square[j], bent[j]));
            next[0] = add(next[0], key.c);
            let (z, terms): (_, [_; ORDER]) = (next[0], std::array::from_fn(|j| next[j + 1]));

            let sizes: [f64; ORDER] = std::array::from_fn(|j| size(terms[j]) * POWERS[j + 1]);
            let moved = motion.step_by(
                &terms,
                &composed::<6>(by_c, &square),
                &composed::<5>(by_c2, &square),
                composed::<1>(by_c3, &square)[0],
            );
            let dropped = sizes[JUMP_TERMS..].iter().sum::<f64>() * motion.farther();
            let radius = sizes.iter().sum::<f64>();
            if !(dropped <= TOLERANCE && moved && size(z) + radius <= bend.within) {
                break;
            }
            let width = size(terms[0]);
            widest = width.max(widest);
            if 2.0 * width >= widest || steps == LONGEST {
                found = (Self::new(z, steps, std::array::from_fn(|j| terms[j])), motion.shift());
            }
            // Squaring a cell with zero in it would fold it over.
            if size(z) < 2.0 * radius {
                break;
            }
            square = product(&next, &next);
        }
        found
    }

    /// The cell if all of it escapes, and smoothly.
    fn escaping(key: &JumpKey, mut z: [f64; 2], half: f64) -> Option<(Self, Shift)> {
        const ORDER: usize = 16;
        let radius = (key.bailout as f64).sqrt();
        let mut terms = [[0.0; 2]; ORDER];
        terms[0][0] = half;
        let mut motion = Motion::new(key);
        let mut moved = true;
        // Farther from the set than this it takes few steps.
        for steps in 1..=64 {
            if steps > 1 {
                let twice = z.map(|part| 2.0 * part);
                terms = stepped(&terms, twice);
                z = [(z[0] - z[1]) * (z[0] + z[1]) + key.c[0], twice[0] * z[1] + key.c[1]];
                moved = motion.step(&terms);
            }
            let sizes: [f64; ORDER] = std::array::from_fn(|j| size(terms[j]) * POWERS[j + 1]);
            let others: f64 = sizes.iter().sum();
            if !(moved && sizes[ORDER - 1] + sizes[ORDER - 2] <= TOLERANCE * TOLERANCE.sqrt() * size(z)) {
                return None;
            }
            if size(z) - others <= 1.01 * radius {
                continue;
            }
            // The series of log z = l, from l'·z = z'.
            let mut log = [[0.0; 2]; ORDER];
            let over = |v: [f64; 2]| {
                let norm = z[0] * z[0] + z[1] * z[1];
                [(v[0] * z[0] + v[1] * z[1]) / norm, (v[1] * z[0] - v[0] * z[1]) / norm]
            };
            for n in 0..ORDER {
                let mut sum = terms[n].map(|part| (n + 1) as f64 * part);
                for j in 0..n {
                    let product = cmul(log[j], terms[n - 1 - j]);
                    sum = [0, 1].map(|part| sum[part] - (j + 1) as f64 * product[part]);
                }
                log[n] = over(sum).map(|part| part / (n + 1) as f64);
            }
            let farther = motion.farther();
            let dropped = (JUMP_TERMS..ORDER).map(|j| size(log[j]) * POWERS[j + 1]).sum::<f64>() * farther;
            if dropped > TOLERANCE {
                return None;
            }
            let narrow = |part: f64| flush((part / radius.ln()) as f32);
            let cell = Self {
                base: 0,
                head: steps | ESCAPES,
                rest: [narrow(size(z).ln()), 0.0],
                terms: std::array::from_fn(|j| log[j].map(narrow)),
            };
            return Some((cell, motion.shift()));
        }
        None
    }

    /// For a cell that escapes: the steps until the point does, `|z|²` then, and `∂z/∂z` across them, turned so that the
    /// last `z` is a positive number.
    #[inline(always)]
    pub(crate) fn escape(&self, u: [f32; 2], bailout: f32, slope: bool) -> (usize, f32, [f32; 2]) {
        let log = float::log2(bailout);
        let [log_then, _] = along(u, horner(&self.terms, u), self.rest);
        // How often the logarithm has doubled since the escape, and what it was then.
        let bits = log_then.to_bits();
        let doubled = (bits >> 23) as i32 - 127;
        let then = f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000);
        let steps = ((self.head & STEP_BITS) as i32 - doubled).max(1) as usize;
        let slope = if slope {
            // ∂z = z·∂(log z), with log z = then·log B and |z| = B^then.
            let scale = float::exp2(fma(log, 0.5 * then, float::log2(std::f32::consts::LN_2 / 2.0 * log)));
            self.slope(u).map(|part| ldexp(part * scale, -doubled))
        } else {
            [0.0; 2]
        };
        (steps, float::exp2(log * then), slope)
    }

    #[inline(always)]
    pub(crate) fn jump(&self, layout: &Layout, u: [f32; 2]) -> Split {
        let base = [self.base & 0xFFFF, self.base >> 16].map(|place| (place as f32 - 32768.0) * power(UNIT));
        layout.settled(base, along(u, horner(&self.terms, u), self.rest))
    }

    /// How far a jump takes neighbours apart in units of `u`, squared. The slope of the first two terms will do.
    #[inline(always)]
    pub(crate) fn growth(&self, u: [f32; 2]) -> f32 {
        let slope = along(u, self.terms[1].map(|part| 2.0 * part), self.terms[0]);
        norm_sq(slope[0], slope[1])
    }

    /// The series' slope.
    #[inline(always)]
    pub(crate) fn slope(&self, u: [f32; 2]) -> [f32; 2] {
        let terms: [_; JUMP_TERMS] = std::array::from_fn(|j| self.terms[j].map(|part| (j + 1) as f32 * part));
        horner(&terms, u)
    }
}

/// `c0 + u·c1`
#[inline(always)]
pub(crate) fn along(u: [f32; 2], c1: [f32; 2], c0: [f32; 2]) -> [f32; 2] {
    [
        flush(fma(u[0], c1[0], fma(-u[1], c1[1], c0[0]))),
        flush(fma(u[0], c1[1], fma(u[1], c1[0], c0[1]))),
    ]
}

/// A pixel's `c` from the table's, for its `d0·2^k0` from the reference.
#[inline(always)]
pub(crate) fn off_of((d0, k0): ([f32; 2], i32), offset: [f32; 2]) -> [f32; 2] {
    [0, 1].map(|part| flush(fma(S, scale_by(d0[part], k0 - PINNED), offset[part])))
}

/// The point `z + tail + S·w`.
#[inline(always)]
fn split_near(layout: &Layout, z: [f32; 2], tail: [f32; 2], w: [f32; 2]) -> Split {
    let width = power(layout.width);
    let whole = z.map(|part| (part * power(-layout.width)).floor() + 0.5);
    let off = [0, 1].map(|part| fma(-whole[part], width, z[part]));
    layout.settled(
        whole.map(|part| part * width),
        [0, 1].map(|part| flush(fma(S, w[part], off[part] + tail[part]))),
    )
}

/// The cell around a point, if there is one. Next to zero that is a rung, by the size of its `square`.
#[inline(always)]
pub(crate) fn index_of(layout: &Layout, base: [f32; 2], square: [f32; 2]) -> Option<usize> {
    if base == [0.0; 2] {
        let rung = WIDEST_RUNG - frexp_exponent(chebyshev(square[0], square[1]));
        return Some(layout.large() + Some(rung.max(0) as usize).filter(|rung| *rung < RUNGS)?);
    }
    let (level, index) = layout.index_of(base)?;
    Some(match level < 0 {
        true => index,
        false => layout.large() + RUNGS + level as usize * layout.small() + index,
    })
}

/// The least spread to land with this far from zero: a smaller cell holds a point more precisely, and next to zero
/// anything will do.
#[inline(always)]
pub(crate) fn least_spread(layout: &Layout, size: f32, landing: i32) -> i32 {
    if size < power(layout.finest()) {
        return i32::MIN;
    }
    landing + 2 * (layout.width_at(layout.level_of(size)) - PRECISE)
}

/// The width of the cells that [`Limits::landing`] is for.
const PRECISE: i32 = -7;

/// The square of a pixel's distance from its neighbours in the plane, as `mantissa·2^exponent`.
#[derive(Clone, Copy)]
pub(crate) struct Spread {
    pub mantissa: f32,
    pub exponent: i32,
}

impl Spread {
    pub(crate) fn of(exponent: i32) -> Self {
        Self {
            mantissa: 1.0,
            exponent,
        }
    }

    #[inline(always)]
    pub(crate) fn times(self, growth: f32) -> Self {
        let bits = (self.mantissa * growth).to_bits();
        Self {
            mantissa: f32::from_bits(bits & 0x007F_FFFF | 0x3F80_0000),
            exponent: self.exponent + (bits >> 23) as i32 - 127,
        }
    }
}

/// The exponent of [`Spread`] for pixels this far apart.
pub(crate) fn spread_of(distance: f64) -> i32 {
    exponent_f64(distance * distance)
}

#[cfg(test)]
mod tests {
    use std::sync::OnceLock;

    use super::*;
    use crate::perturbation::norm_sqr_f64;
    use crate::testing::Random;

    const BAILOUT: f32 = 65536.0;

    /// A table of each kind, in the seahorse valley: with the whole shift, some of it, and none.
    fn tables() -> &'static [Jumps] {
        static TABLES: OnceLock<Vec<Jumps>> = OnceLock::new();
        TABLES.get_or_init(|| {
            let of = |radius| Jumps::build(&JumpKey::of([-0.7436439, 0.1318259], radius, BAILOUT).unwrap(), None);
            [1e-5, 1e-8, 1e-20].map(of).into()
        })
    }

    /// `n` steps of `z² + c`, and `∂z/∂z` and `∂z/∂c` across them.
    fn iterated(mut z: [f64; 2], c: [f64; 2], n: usize) -> ([f64; 2], [f64; 2], [f64; 2]) {
        let (mut by_z, mut by_c) = ([1.0, 0.0], [0.0; 2]);
        for _ in 0..n {
            let twice = z.map(|part| 2.0 * part);
            by_z = cmul(twice, by_z);
            by_c = add(cmul(twice, by_c), [1.0, 0.0]);
            z = add([(z[0] - z[1]) * (z[0] + z[1]), twice[0] * z[1]], c);
        }
        (z, by_z, by_c)
    }

    /// A point as the loops hold it.
    fn split(jumps: &Jumps, z: [f64; 2]) -> Split {
        let base = z.map(|part| part as f32);
        let rest = [0, 1].map(|part| (z[part] - base[part] as f64) as f32);
        jumps.key.layout().settled(base, rest)
    }

    fn whole((base, rest): Split) -> [f64; 2] {
        [0, 1].map(|part| base[part] as f64 + rest[part] as f64)
    }

    fn apart(a: [f64; 2], b: [f64; 2]) -> f64 {
        size([a[0] - b[0], a[1] - b[1]])
    }

    /// Points all over the square, more of them close to zero, each with a `c` anywhere in the table's range.
    fn cases(jumps: &Jumps, count: usize) -> Vec<([f64; 2], [f32; 2], [f64; 2])> {
        let mut random = Random::new();
        let mut signed = move || 2.0 * random.unit() - 1.0;
        let reach = pow2(jumps.key.reach);
        (0..count)
            .map(|index| {
                let near = pow2(-((index % 24) as i32));
                let z = [2.0 * signed() * near, 2.0 * signed() * near];
                let off = [0.7 * reach * signed(), 0.7 * reach * signed()].map(|part| part as f32);
                (z, off, add(jumps.key.c, off.map(|part| part as f64)))
            })
            .collect()
    }

    #[test]
    fn a_jump_lands_where_the_steps_do() {
        for jumps in tables() {
            let (mut jumped, mut longest) = (0, 0);
            for (z, off, c) in cases(jumps, 4000) {
                let Some(place) = jumps.cell(split(jumps, z), off, true) else {
                    continue;
                };
                if place.cell.head & ESCAPES != 0 {
                    continue;
                }
                let steps = (place.cell.head & STEP_BITS) as usize;
                let (exact, by_z, by_c) = iterated(z, c, steps);
                // What the shift leaves out is in units of the cell, so it grows with the jump.
                let slope = place.cell.slope(place.u).map(|part| part as f64);
                let allowed = 2.0 * TOLERANCE + (SHIFT_TOLERANCE + 1e-6) * size(slope);
                let missed = apart(whole(place.cell.jump(jumps.key.layout(), place.u)), exact);
                assert!(missed <= allowed, "{z:?} by {steps}: {missed:e} of {allowed:e}");

                let across = cmul(slope, place.across.map(|part| part as f64));
                assert!(
                    apart(across, by_z) <= 1e-3 * size(by_z) + 1e-6,
                    "{across:?} for {by_z:?}"
                );
                // Deep tables leave this out, as there `∂z/∂c` is far larger by the first jump.
                let moved = cmul(slope, place.by_c.map(|part| part as f64));
                let wide = jumps.key.shift_words() > 0;
                assert!(
                    !wide || apart(moved, by_c) <= 2e-2 * size(by_c),
                    "{moved:?} for {by_c:?}"
                );
                (jumped, longest) = (jumped + 1, steps.max(longest));
            }
            assert!(jumped > 500 && longest > 40, "{jumped} jumped, at most {longest} steps");
        }
    }

    #[test]
    fn a_cell_that_escapes_knows_when_and_how_far() {
        for jumps in tables() {
            let mut escaped = 0;
            for (z, off, c) in cases(jumps, 4000) {
                let Some(place) = jumps
                    .cell(split(jumps, z), off, true)
                    .filter(|place| place.cell.head & ESCAPES != 0)
                else {
                    continue;
                };
                let (steps, norm, _) = place.cell.escape(place.u, BAILOUT, true);
                let exact = (1..100)
                    .map(|n| iterated(z, c, n).0)
                    .position(|z| norm_sqr_f64(z) > BAILOUT as f64);
                let exact = exact.expect("it escapes") + 1;
                let size = |n: usize, norm: f64| n as f64 - (0.5 * norm.log2()).log2();
                let truth = size(exact, norm_sqr_f64(iterated(z, c, exact).0));
                // At the very bailout the count may differ, but not where on the scale the point is.
                assert!(steps.abs_diff(exact) <= 1, "{z:?}: {steps} for {exact}");
                assert!((size(steps, norm as f64) - truth).abs() < 1e-4, "{z:?}");
                escaped += 1;
            }
            assert!(escaped > 100, "{escaped}");
        }
    }

    /// Where the squares of cells meet, and on the borders between cells.
    #[test]
    fn points_on_an_edge_jump_as_well_as_others() {
        for jumps in tables() {
            for edge in (1..=12).flat_map(|k| [pow2(-k), -pow2(-k)]) {
                for other in [0.0, 0.3 * edge, -0.7 * edge, edge] {
                    for z in [[edge, other], [other, edge]] {
                        let Some((steps, landed, _)) = jumps.landing(z, [0.0; 2]) else {
                            continue;
                        };
                        let (exact, by_z, _) = iterated(z, jumps.key.c, steps);
                        let missed = apart(landed, exact);
                        assert!(missed <= 1e-6 * size(by_z).max(1.0), "{z:?} by {steps}: {missed:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn opposite_points_go_the_same_way() {
        for jumps in tables() {
            for (z, off, _) in cases(jumps, 1000) {
                let [there, back] = [z, z.map(|part| -part)].map(|z| jumps.cell(split(jumps, z), off, false));
                let (Some(there), Some(back)) = (there, back) else {
                    continue;
                };
                // A point on the edge of its cell can fall on either side.
                if there.cell == back.cell {
                    assert_eq!(there.u, back.u, "{z:?}");
                }
            }
        }
    }

    #[test]
    fn every_point_that_stays_has_a_cell() {
        for jumps in tables() {
            for (z, off, _) in cases(jumps, 4000) {
                assert!(
                    size(z) > 2.0 || jumps.cell(split(jumps, z), off, false).is_some(),
                    "{z:?}"
                );
            }
        }
        // The orbit of c = -2 stays at 2, where the filled Julia set ends.
        let tip = Jumps::build(&JumpKey::of([-2.0, 0.0], 1e-20, BAILOUT).unwrap(), None);
        assert!(tip.cell(split(&tip, [2.0, 0.0]), [0.0; 2], false).is_some());
    }

    #[test]
    fn a_table_serves_the_view_it_was_made_for_and_closer_ones() {
        let mut random = Random::new();
        for _ in 0..2000 {
            let centre = [0, 1].map(|_| 4.0 * random.unit() - 2.0);
            let radius = 0.5f64.powf(8.0 + 60.0 * random.unit());
            let Some(key) = JumpKey::of(centre, radius, BAILOUT) else {
                assert!(radius.log2() > *REACH.end() as f64 - 1.5, "{radius:e}");
                continue;
            };
            assert!(key.holds(centre, radius, BAILOUT) && key.holds(centre, 0.1 * radius, BAILOUT));
            assert!(!key.holds(centre, radius, 2.0 * BAILOUT) && !key.holds(centre, pow2(key.reach + 1), BAILOUT));
            assert!(key.shift_words() == 0 || key.reach > REACH_OF_DEEP);
        }
        for radius in [0.0, f64::NAN, f64::INFINITY] {
            assert!(JumpKey::of([0.0; 2], radius, BAILOUT).is_none());
        }
        assert!(JumpKey::of([-0.75, 0.0], 1e-300, BAILOUT).is_some());
    }

    #[test]
    fn the_same_table_is_made_once() {
        let key = JumpKey::of([-0.1, 0.651], 1e-30, BAILOUT).unwrap();
        let tables: Vec<_> = std::thread::scope(|scope| {
            let asking: Vec<_> = (0..3).map(|_| scope.spawn(|| Jumps::of(&key))).collect();
            asking.into_iter().map(|asked| asked.join().unwrap()).collect()
        });
        assert!(tables.iter().all(|table| **table == *tables[0]));
    }
}
