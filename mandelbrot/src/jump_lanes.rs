//! [`Jumps::run`] for many pixels side by side, as long as they only jump. The others are handed back. Must match it bit
//! for bit.

use crate::cells::{UNIT, place_of, power};
use crate::float::{chebyshev, flush, fma, ldexp, norm_sq};
use crate::jumps::{
    CELL_WORDS, Cell, ESCAPES, JUMP_TERMS, Jumping, Jumps, Limits, SCALE, STEP_BITS, Shift, index_of, least_spread,
};
use crate::lanes::Found;

const LANES: usize = 8;

type Reals = [f32; LANES];
type Points = [Reals; 2];

#[inline(always)]
fn each<T>(f: impl FnMut(usize) -> T) -> [T; LANES] {
    std::array::from_fn(f)
}

/// `c0 + u·c1`, as in jumps.rs.
#[inline(always)]
fn along(u: &Points, c1: &Points, c0: &Points) -> Points {
    let inner = [
        each(|l| fma(-u[1][l], c1[1][l], c0[0][l])),
        each(|l| fma(u[1][l], c1[0][l], c0[1][l])),
    ];
    [
        each(|l| flush(fma(u[0][l], c1[0][l], inner[0][l]))),
        each(|l| flush(fma(u[0][l], c1[1][l], inner[1][l]))),
    ]
}

/// A pixel, from the start of its tile.
pub(crate) struct Pixel<'a> {
    pub index: usize,
    /// Its place in the tile, over `2^k0`.
    pub u: [f32; 2],
    /// Its `c` from the table's.
    pub off: [f32; 2],
    pub jumping: Jumping<'a>,
}

struct Lane<'a> {
    index: usize,
    /// `None` for the first jump, whose cell is the tile's.
    word: Option<usize>,
    first: &'a Cell,
    n: usize,
    /// The word and point some jumps ago, to find cycles, and after how many jumps to take the next.
    old: (Option<usize>, [u32; 2]),
    jumps: u32,
    renew: u32,
}

/// Hands each pixel to `done`, or `None` if it has to go through [`Jumps::run`]. After `patience` jumps it is late.
pub(crate) fn run<'a>(
    table: &Jumps,
    mut pixels: impl Iterator<Item = Pixel<'a>>,
    limits: Limits,
    max_iterations: usize,
    bailout: f32,
    patience: u32,
    mut done: impl FnMut(usize, Option<Found>),
) {
    let stride = CELL_WORDS + table.key.shift_words();
    let layout = table.key.layout();
    let finest = power(layout.finest());
    let mut lanes: [Option<Lane>; LANES] = [const { None }; LANES];
    let zero = [[0.0; LANES]; 2];
    // As in table.wgsl: how far a point is from its cell's centre after one step, and the slope of that.
    let (mut square, mut twice, mut off) = (zero, zero, zero);
    let (mut mantissa, mut exponent) = ([1.0; LANES], [0; LANES]);
    let idle = Cell::default();
    loop {
        let mut live = false;
        for l in 0..LANES {
            if lanes[l].is_none()
                && let Some(Pixel {
                    index,
                    u,
                    off: at,
                    jumping,
                }) = pixels.next()
            {
                let unit = u.map(|part| ldexp(part, jumping.power));
                for part in 0..2 {
                    (square[part][l], off[part][l]) = (unit[part], at[part]);
                }
                (twice[0][l], twice[1][l]) = (1.0, 0.0);
                (mantissa[l], exponent[l]) = (1.0, jumping.spread);
                lanes[l] = Some(Lane {
                    index,
                    word: None,
                    first: jumping.cell,
                    n: 0,
                    old: (None, [0; 2]),
                    jumps: 0,
                    renew: 8,
                });
            }
            live |= lanes[l].is_some();
        }
        if !live {
            return;
        }

        let cells: [&Cell; LANES] = each(|l| match &lanes[l] {
            None => &idle,
            Some(Lane { word: None, first, .. }) => first,
            Some(Lane { word: Some(word), .. }) => &bytemuck::cast_slice(&table.words[*word..][..CELL_WORDS])[0],
        });
        let starts: [bool; LANES] = each(|l| lanes[l].as_ref().is_none_or(|lane| lane.word.is_none()));
        let scale = each(|l| {
            if starts[l] {
                1.0
            } else {
                f32::from_bits(cells[l].head & SCALE)
            }
        });
        let mut u = square.map(|part| each(|l| part[l] * scale[l]));
        let across = twice.map(|part| each(|l| part[l] * scale[l]));
        if stride > CELL_WORDS {
            let mut shifts = [Shift::default(); LANES];
            for l in 0..LANES {
                if let Some(Lane { word: Some(word), .. }) = &lanes[l] {
                    let words = &table.words[*word + CELL_WORDS..*word + stride];
                    bytemuck::cast_slice_mut::<_, [u32; 4]>(&mut shifts[l..=l])[..words.len()].copy_from_slice(words);
                }
            }
            u = shifted(&shifts, &u, &off, stride > CELL_WORDS + 3);
        }

        let term = |j: usize| [0, 1].map(|part| each(|l| cells[l].terms[j][part]));
        let mut q = term(JUMP_TERMS - 1);
        for j in (0..JUMP_TERMS - 1).rev() {
            q = along(&u, &q, &term(j));
        }
        let rest = [0, 1].map(|part| each(|l| cells[l].rest[part]));
        let landed = along(&u, &q, &rest);

        let twice_second = term(1).map(|part| part.map(|v| 2.0 * v));
        let slope = along(&u, &twice_second, &term(0));
        let times = |(mantissa, exponent): (Reals, [i32; LANES]), growth: Reals| {
            let bits = each(|l| (mantissa[l] * growth[l]).to_bits());
            (
                each(|l| f32::from_bits(bits[l] & 0x007F_FFFF | 0x3F80_0000)),
                each(|l| exponent[l] + (bits[l] >> 23) as i32 - 127),
            )
        };
        let inside = times((mantissa, exponent), each(|l| norm_sq(across[0][l], across[1][l])));
        let next = times(inside, each(|l| norm_sq(slope[0][l], slope[1][l])));

        // Where that is: `settled`, `place_of`.
        let base = [0, 16].map(|by| each(|l| ((cells[l].base >> by & 0xFFFF) as f32 - 32768.0) * power(UNIT)));
        let z = [0, 1].map(|part| each(|l| base[part][l] + landed[part][l]));
        let sizes = each(|l| chebyshev(z[0][l], z[1][l]));
        let near = each(|l| sizes[l] < finest);
        let halves = each(|l| layout.width_at(layout.level_of(sizes[l])) - 1);
        let half = each(|l| power(halves[l]));
        let per_half = each(|l| power(-halves[l]));
        let place = z.map(|part| each(|l| place_of(part[l] * (0.5 * per_half[l]))));
        let at = [0, 1].map(|part| each(|l| if near[l] { 0.0 } else { place[part][l] * half[l] }));
        let left = [0, 1].map(|part| {
            let moved = each(|l| fma(base[part][l], per_half[l], -place[part][l]));
            let left = each(|l| fma(moved[l], half[l], landed[part][l]));
            each(|l| if near[l] { z[part][l] } else { left[l] })
        });
        let doubled = [0, 1].map(|part| each(|l| fma(2.0, at[part][l], left[part][l])));
        let new_square = along(&left, &doubled, &off);
        let new_twice = [0, 1].map(|part| each(|l| fma(2.0, at[part][l], 2.0 * left[part][l])));

        for l in 0..LANES {
            let Some(lane) = &mut lanes[l] else { continue };
            let cell = cells[l];
            let start = lane.word.is_none();
            let mut result = None;
            if !start && cell.head & ESCAPES != 0 {
                let (steps, size, _) = cell.escape([u[0][l], u[1][l]], bailout, false);
                let n = lane.n + steps;
                let escaped = n < max_iterations;
                result = Some(Some(if escaped {
                    Found::Escaped(size, n)
                } else {
                    Found::Inside
                }));
            } else {
                let least = match start {
                    true => limits.landing,
                    false => least_spread(layout, sizes[l], limits.landing),
                };
                let lands = next.1[l] >= least;
                let steps = if start { cell.head } else { cell.head & STEP_BITS } as usize;
                lane.n += steps;
                let square = [new_square[0][l], new_square[1][l]];
                lane.word = index_of(layout, [at[0][l], at[1][l]], square).map(|index| index * stride);
                let jumped = steps > 0 && lands && (start || inside.1[l] >= limits.apart);
                if !jumped {
                    result = Some(None);
                } else if lane.n >= max_iterations {
                    result = Some(Some(Found::Inside));
                } else if lane.word.is_none() {
                    result = Some(None);
                } else {
                    let now = (lane.word, square.map(f32::to_bits));
                    lane.jumps += 1;
                    if now == lane.old {
                        // The same point again: it never escapes.
                        result = Some(Some(Found::Inside));
                    } else if lane.jumps >= patience {
                        result = Some(Some(Found::Late));
                    } else if lane.jumps == lane.renew {
                        (lane.old, lane.renew) = (now, 2 * lane.renew);
                    }
                }
            }
            if let Some(result) = result {
                done(lane.index, result);
                lanes[l] = None;
            }
        }
        (square, twice) = (new_square, new_twice);
        (mantissa, exponent) = next;
    }
}

/// [`Shift::applied`] without the slopes.
#[inline(always)]
fn shifted(shifts: &[Shift; LANES], u: &Points, off: &Points, more: bool) -> Points {
    let first = |j: usize| [0, 1].map(|part| each(|l| shifts[l].first[j][part]));
    let second = |j: usize| [0, 1].map(|part| each(|l| shifts[l].second[j][part]));
    let further = |j: usize| [0, 1].map(|part| each(|l| shifts[l].more[j][part]));
    let (mut k3, mut m0, mut m1) = (first(3), second(0), second(1));
    if more {
        k3 = along(u, &further(0), &k3);
        m0 = along(off, &further(3), &m0);
        m1 = along(u, &along(u, &further(2), &further(1)), &m1);
    }
    let k = along(u, &along(u, &along(u, &k3, &first(2)), &first(1)), &first(0));
    let m = along(u, &m1, &m0);
    along(&along(off, &m, &k), off, u)
}
