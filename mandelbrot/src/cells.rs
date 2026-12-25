//! How the table of [`crate::jumps`] divides the plane, and points held in two parts, as the centre of a cell and the
//! rest.

use crate::float::{chebyshev, flush, fma, frexp_exponent};

/// A point as the centre of a cell near it and the rest.
pub(crate) type Split = ([f32; 2], [f32; 2]);

/// What `Cell::base` counts in, as a power of two. Half as wide as any cell, or less.
pub const UNIT: i32 = -13;

/// Squares of cells around zero, each half as large as the one before and with cells half as wide, as squaring moves
/// points apart by less there. As `f(-z) = f(z)`, only the upper halves are stored. The table has to fit the GPU's cache.
///
/// Widths are powers of two, for exact arithmetic, and given as their exponents.
#[derive(Debug, PartialEq)]
pub struct Layout {
    /// Along each side of the largest square. It has to hold every point that doesn't escape, so `|z| ≤ 2`, with room for
    /// the whole cell that a jump lands with.
    pub cells: usize,
    pub width: i32,
    /// The same for the smaller squares, of which the first reaches `2^near` from zero.
    pub near_cells: usize,
    pub near: i32,
    pub levels: usize,
}

/// For wide views, where smaller cells near zero wouldn't give longer jumps.
pub static WIDE: Layout = Layout {
    cells: 528,
    width: -7,
    near_cells: 0,
    near: 0,
    levels: 0,
};

/// For deep views.
pub static DEEP: Layout = Layout {
    cells: 272,
    width: -6,
    near_cells: 64,
    near: -1,
    levels: 7,
};

impl Layout {
    /// Half a side of the largest square.
    pub(crate) fn extent(&self) -> f64 {
        0.5 * self.cells as f64 * power(self.width) as f64
    }

    /// The cells of the largest square.
    pub fn large(&self) -> usize {
        self.cells * self.cells / 2
    }

    /// The cells of a smaller square.
    pub fn small(&self) -> usize {
        self.near_cells * self.near_cells / 2
    }

    /// The square for points this far from zero, by the larger part. Negative for the largest square.
    #[inline(always)]
    pub(crate) fn level_of(&self, size: f32) -> i32 {
        (self.near - frexp_exponent(size)).min(self.levels as i32 - 1)
    }

    /// The width of the cells there.
    #[inline(always)]
    pub(crate) fn width_at(&self, level: i32) -> i32 {
        match level < 0 {
            true => self.width,
            false => self.near + 1 - self.near_cells.trailing_zeros() as i32 - level,
        }
    }

    /// The width of the cells next to zero.
    #[inline(always)]
    pub fn finest(&self) -> i32 {
        self.width_at(self.levels as i32 - 1)
    }

    /// The cell around a base that isn't zero: its square, and its place there.
    #[inline(always)]
    pub(crate) fn index_of(&self, base: [f32; 2]) -> Option<(i32, usize)> {
        let level = self.level_of(chebyshev(base[0], base[1]));
        let cells = if level < 0 { self.cells } else { self.near_cells };
        let side = cells as f32;
        // Below the real axis a point uses the cell of its opposite.
        let sign = if base[1] < 0.0 { -1.0 } else { 1.0 };
        let per_cell = power(-self.width_at(level));
        let [x, y] = base.map(|part| fma(sign * part, per_cell, 0.5 * side));
        let inside = x >= 0.0 && x < side && y < side;
        inside.then(|| (level, (y as usize - cells / 2) * cells + x as usize))
    }

    /// The same point, split around the cell it is in.
    #[inline(always)]
    pub(crate) fn settled(&self, base: [f32; 2], rest: [f32; 2]) -> Split {
        self.settled_beside(base, rest, [0.0; 2])
    }

    /// With a tail that is too small to matter for which cell it is, or next to zero.
    #[inline(always)]
    pub(crate) fn settled_beside(&self, base: [f32; 2], rest: [f32; 2], tail: [f32; 2]) -> Split {
        let z = [0, 1].map(|part| base[part] + rest[part]);
        let size = chebyshev(z[0], z[1]);
        if size < power(self.finest()) {
            return ([0.0; 2], z);
        }
        let half = self.width_at(self.level_of(size)) - 1;
        let (wide, per_half) = (power(half), power(-half));
        // The cell's centre, in half cells. A point on an edge belongs to the cell farther from zero, as its square does.
        let place = z.map(|part| place_of(part * (0.5 * per_half)));
        // By how many of them the base moves.
        let moved = [0, 1].map(|part| fma(base[part], per_half, -place[part]));
        (
            place.map(|part| part * wide),
            [0, 1].map(|part| fma(moved[part], wide, rest[part] + tail[part])),
        )
    }

    /// `z² + c`. What the bases alone give is exact.
    #[inline(always)]
    pub(crate) fn squared(&self, (base, rest): Split, (c_base, c_rest): Split) -> Split {
        // The square of a base near zero has more digits than fit beside those of c.
        let near = chebyshev(base[0], base[1]) < NEAR_ZERO;
        let ([bx, by], [rx, ry]) = match near {
            true => ([0.0; 2], [0, 1].map(|part| base[part] + rest[part])),
            false => (base, rest),
        };
        let (bx2, by2) = (2.0 * bx, 2.0 * by);
        let exact = [fma(bx, bx, fma(-by, by, c_base[0])), fma(bx2, by, c_base[1])];
        let moved = [
            flush(fma(bx2, rx, fma(-by2, ry, fma(rx - ry, rx + ry, c_rest[0])))),
            flush(fma(bx2, ry, fma(by2, rx, fma(2.0 * rx, ry, c_rest[1])))),
        ];
        self.settled(exact, moved)
    }
}

/// From here on the sum of a base's square and one of c is exact.
const NEAR_ZERO: f32 = 1.0 / 16.0;

/// The centre of the cell from zero that holds a point, in half cells, if the point is in cells.
#[inline(always)]
pub(crate) fn place_of(cells: f32) -> f32 {
    2.0 * cells.trunc() + if cells < 0.0 { -1.0 } else { 1.0 }
}

/// `2^e`, for `e` from -126 to 127.
#[inline(always)]
pub(crate) fn power(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}
