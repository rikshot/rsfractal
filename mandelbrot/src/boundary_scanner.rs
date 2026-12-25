//! Fast rendering: traces the outline of the pixels that reach the iteration cap
//! and fills it, instead of iterating each of them.
//!
//! The capped region has no holes: each `z_k` is a polynomial in `c`, so by the
//! maximum modulus principle nothing escapes inside a closed curve of capped
//! points. Only an escaping channel thinner than a pixel can be missed.
//!
//! The frame holds the working state, one word per pixel: a marker, then the
//! palette position's f32 bits, or the colour if the frame is shaded.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::mandelbrot::{Mandelbrot, Sampler, pixel_centre};
use crate::shading::{ShadingParams, Track};
use crate::stripes::Stripe;

struct BitVec {
    data: Vec<u64>,
}

impl BitVec {
    fn new(size: usize) -> Self {
        Self {
            data: vec![0; size.div_ceil(64)],
        }
    }

    #[inline]
    fn get(&self, index: usize) -> bool {
        let (word, bit) = (index / 64, index % 64);
        self.data[word] & (1 << bit) != 0
    }

    #[inline]
    fn set(&mut self, index: usize) {
        let (word, bit) = (index / 64, index % 64);
        self.data[word] |= 1 << bit;
    }
}

/// Not computed yet. The markers are NaNs that [`position_bits`] never returns.
pub(crate) const UNSET: u32 = u32::MAX;

pub(crate) const CAPPED: u32 = u32::MAX - 1;

/// Escaped, with its palette position still to be computed.
pub(crate) const ESCAPED: u32 = u32::MAX - 2;

/// Palette positions are computed in batches, because doing it between orbits is slower.
const POSITION_BATCH: usize = 64;

/// Makes all NaNs the same one, so that none is mistaken for a marker.
#[inline]
pub(crate) fn position_bits(position: f32) -> u32 {
    if position.is_nan() { f32::NAN } else { position }.to_bits()
}

#[inline]
fn capped(pixel: u32) -> bool {
    pixel == CAPPED
}

/// Shading happens during tracing because it needs `∂z/∂c`, which isn't stored.
pub(crate) struct Shaded<'a> {
    pub lut: &'a [[f32; 4]],
    pub params: ShadingParams,
}

/// Zeroes alpha so that no colour is mistaken for a marker; [`opaque`] restores
/// it.
#[inline]
fn shaded_bits([r, g, b, a]: [u8; 4]) -> u32 {
    debug_assert_eq!(a, 0xFF, "the palette is opaque");
    u32::from_ne_bytes([r, g, b, 0])
}

#[inline]
pub(crate) fn opaque(bits: u32) -> u32 {
    let [r, g, b, _] = bits.to_ne_bytes();
    u32::from_ne_bytes([r, g, b, 0xFF])
}

/// Half-open: `x0..x1` by `y0..y1`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tile {
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
}

impl Tile {
    /// Clockwise from the top-left corner, each pixel once.
    pub(crate) fn edge(&self, width: usize) -> impl Iterator<Item = usize> {
        let Tile { x0, x1, y0, y1 } = *self;
        let bottom = if y1 - y0 > 1 { x0..x1 - 1 } else { x0..x0 };
        let left = if x1 - x0 > 1 { y0 + 1..y1 - 1 } else { y0..y0 };
        (x0..x1)
            .map(move |x| y0 * width + x)
            .chain((y0 + 1..y1).map(move |y| y * width + x1 - 1))
            .chain(bottom.rev().map(move |x| (y1 - 1) * width + x))
            .chain(left.rev().map(move |y| y * width + x0))
    }

    fn interior(&self, width: usize) -> impl Iterator<Item = usize> {
        let Tile { x0, x1, y0, y1 } = *self;
        (y0 + 1..y1 - 1).flat_map(move |y| (x0 + 1..x1 - 1).map(move |x| y * width + x))
    }
}

/// Computes one tile of `frame`. Neighbouring tiles share their edge pixels; a race
/// only means that both compute the same value. The caller must set the edges to
/// [`UNSET`] before any tile starts.
pub(crate) struct BoundaryScanner<'a, D: Track, S: Stripe> {
    mandelbrot: &'a Mandelbrot,
    sampler: &'a Sampler<'a>,
    frame: &'a [AtomicU32],
    shaded: &'a Shaded<'a>,
    /// Every pixel's stripe sum before its first iteration.
    start: S,
    tile: Tile,
    queued: BitVec,
    queue: VecDeque<usize>,
    /// `(index, |z|², iterations, ∂z/∂c, stripe sum)` of [`ESCAPED`] pixels.
    escaped: Vec<(usize, f32, usize, D, S)>,
    iterated: usize,
}

impl<'a, D: Track, S: Stripe> BoundaryScanner<'a, D, S> {
    pub(crate) fn new(
        mandelbrot: &'a Mandelbrot,
        sampler: &'a Sampler<'a>,
        frame: &'a [AtomicU32],
        shaded: &'a Shaded<'a>,
        start: S,
        tile: Tile,
    ) -> Self {
        let (width, height) = (tile.x1 - tile.x0, tile.y1 - tile.y0);
        Self {
            mandelbrot,
            sampler,
            frame,
            shaded,
            start,
            tile,
            queued: BitVec::new(width * height),
            queue: VecDeque::with_capacity((width + height) * 2),
            escaped: Vec::with_capacity(POSITION_BATCH),
            iterated: 0,
        }
    }

    #[inline]
    fn local_index(&self, index: usize) -> usize {
        let width = self.mandelbrot.width;
        let (x, y) = (index % width, index / width);
        (y - self.tile.y0) * (self.tile.x1 - self.tile.x0) + (x - self.tile.x0)
    }

    fn add_queue(&mut self, index: usize) {
        let local_index = self.local_index(index);
        if self.queued.get(local_index) {
            return;
        }
        self.queued.set(local_index);
        self.queue.push_back(index);
    }

    #[inline]
    fn peek(&self, index: usize) -> u32 {
        self.frame[index].load(Ordering::Relaxed)
    }

    #[inline]
    fn store(&self, index: usize, pixel: u32) {
        self.frame[index].store(pixel, Ordering::Relaxed);
    }

    /// Iterates the pixel unless a tile already has.
    fn load(&mut self, index: usize) -> u32 {
        let known = self.peek(index);
        if known != UNSET {
            return known;
        }
        self.iterated += 1;
        let (x, y) = pixel_centre(index, self.mandelbrot.width);
        let mut stripes = self.start;
        let pixel = match self
            .mandelbrot
            .sample_carrying::<D, S>(self.sampler, x, y, &mut stripes)
        {
            (_, iterations, _) if iterations >= self.mandelbrot.max_iterations => CAPPED,
            (norm_sq, iterations, dz) => {
                if self.escaped.len() == POSITION_BATCH {
                    self.place_escaped();
                }
                self.escaped.push((index, norm_sq, iterations, dz, stripes));
                ESCAPED
            }
        };
        self.store(index, pixel);
        pixel
    }

    /// Queues the neighbours across the outline, so that the queue walks along it.
    fn scan(&mut self, index: usize) {
        let width = self.mandelbrot.width;
        let Tile { x0, x1, y0, y1 } = self.tile;
        let x = index % width;
        let y = index / width;
        let center = capped(self.load(index));
        let ll = x > x0;
        let rr = x + 1 < x1;
        let uu = y > y0;
        let dd = y + 1 < y1;
        let l = ll && capped(self.load(index - 1)) != center;
        let r = rr && capped(self.load(index + 1)) != center;
        let u = uu && capped(self.load(index - width)) != center;
        let d = dd && capped(self.load(index + width)) != center;
        if l {
            self.add_queue(index - 1);
        }
        if r {
            self.add_queue(index + 1);
        }
        if u {
            self.add_queue(index - width);
        }
        if d {
            self.add_queue(index + width);
        }
        if (uu && ll) && (l || u) {
            self.add_queue(index - width - 1);
        }
        if (uu && rr) && (r || u) {
            self.add_queue(index - width + 1);
        }
        if (dd && ll) && (l || d) {
            self.add_queue(index + width - 1);
        }
        if (dd && rr) && (r || d) {
            self.add_queue(index + width + 1);
        }
    }

    fn place_escaped(&mut self) {
        for (index, norm_sq, iterations, dz, stripes) in &self.escaped {
            let bits = match dz.dzdc() {
                Some(dz) => {
                    let Shaded { lut, params } = self.shaded;
                    shaded_bits(
                        self.mandelbrot
                            .shade(lut, params, *norm_sq, *iterations, Some(dz), stripes),
                    )
                }
                None => position_bits(self.mandelbrot.position(*norm_sq, *iterations, stripes)),
            };
            self.store(*index, bits);
        }
        self.escaped.clear();
    }

    fn drain(&mut self) {
        while let Some(index) = self.queue.pop_front() {
            self.scan(index);
        }
    }

    /// Returns how many pixels it iterated. With `sketched`, only those still [`UNSET`] need work.
    pub(crate) fn run(mut self, sketched: bool) -> usize {
        let width = self.mandelbrot.width;
        let Tile { x0, x1, y0, y1 } = self.tile;
        if sketched {
            let unset = |index: usize| self.peek(index) == UNSET;
            if !(y0..y1).any(|y| (y * width + x0..y * width + x1).any(unset)) {
                return 0;
            }
        } else {
            for index in self.tile.interior(width) {
                self.store(index, UNSET);
            }
        }

        // Every outline that enters the tile crosses its edge, so start where the edge
        // changes sides.
        let edge: Vec<usize> = self.tile.edge(width).collect();
        for &index in &edge {
            self.load(index);
        }
        for (i, &index) in edge.iter().enumerate() {
            let next = edge[(i + 1) % edge.len()];
            if capped(self.peek(index)) != capped(self.peek(next)) {
                self.add_queue(index);
                self.add_queue(next);
            }
        }
        self.drain();

        // A pixel still unset is on the same side of every traced outline as its left
        // neighbour, which is always known by now.
        for y in y0..y1 {
            for x in x0 + 1..x1 {
                let index = y * width + x;
                if self.peek(index) != UNSET {
                    continue;
                }
                if capped(self.peek(index - 1)) {
                    self.store(index, CAPPED);
                } else if capped(self.load(index)) {
                    // An island in an escaped region, such as a minibrot.
                    self.add_queue(index);
                    self.drain();
                }
            }
        }
        self.place_escaped();
        self.iterated
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_position_is_a_marker() {
        let nans = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(UNSET),
            f32::from_bits(CAPPED),
            f32::from_bits(ESCAPED),
            f32::from_bits(0x7F80_0001),
        ];
        for position in nans.into_iter().chain([0.0, -0.0, 0.5, 1.0, 1.0000001, f32::INFINITY]) {
            let bits = position_bits(position);
            assert!(bits != UNSET && bits != ESCAPED && !capped(bits), "{position}");
            if !position.is_nan() {
                assert_eq!(f32::from_bits(bits), position);
            }
        }
        let markers = [UNSET, CAPPED, ESCAPED];
        for (i, marker) in markers.iter().enumerate() {
            assert!(f32::from_bits(*marker).is_nan() && !markers[i + 1..].contains(marker));
        }
        assert!(capped(CAPPED) && !capped(UNSET) && !capped(ESCAPED));
    }

    #[test]
    fn the_edge_and_the_interior_cover_the_tile_once() {
        let width = 20;
        for (x0, x1, y0, y1) in [(0, 1, 0, 1), (3, 4, 2, 9), (2, 9, 5, 6), (0, 2, 0, 2), (4, 20, 1, 10)] {
            let tile = Tile { x0, x1, y0, y1 };
            let on_edge = |x: usize, y: usize| x == x0 || x == x1 - 1 || y == y0 || y == y1 - 1;
            let pixels = |edge: bool| -> Vec<usize> {
                (y0..y1)
                    .flat_map(|y| (x0..x1).map(move |x| (x, y)))
                    .filter(|&(x, y)| on_edge(x, y) == edge)
                    .map(|(x, y)| y * width + x)
                    .collect()
            };
            let mut edge: Vec<usize> = tile.edge(width).collect();
            edge.sort_unstable();
            assert_eq!(edge, pixels(true), "{x0}..{x1} x {y0}..{y1}");
            assert_eq!(
                tile.interior(width).collect::<Vec<_>>(),
                pixels(false),
                "{x0}..{x1} x {y0}..{y1}"
            );
        }
    }
}
