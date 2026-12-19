//! Fast quality's shortcut: the pixels that never escape are found by tracing
//! the outline of their region and filling it, rather than by iterating each
//! one to the cap.
//!
//! Only that region is filled. An escaped pixel's colour comes from its own
//! `|z|`, which no neighbour can stand in for, so every escaped pixel is
//! iterated and Fast draws Smooth's image. What it saves is the capped pixels,
//! which are the expensive ones: each costs the whole iteration budget.
//!
//! Filling is sound because the capped region has no holes. A point is capped
//! where `|z_k| <= R` for every `k` below the cap, and each `z_k = P_k(c)` is a
//! polynomial in `c`: by the maximum modulus principle, no `|P_k|` can exceed
//! `R` anywhere inside a curve on which none of them does. A closed outline of
//! capped pixels therefore holds only capped pixels, and the fill is wrong only
//! where an escaping channel narrower than a pixel slips between two samples
//! of the outline.
//!
//! The reverse does not hold: a capped region can sit inside an escaped one, as
//! a minibrot does whenever the filaments joining it to the rest are finer than
//! a pixel. Those are found when the escaped pixels around them are iterated,
//! and traced from there.
//!
//! The tracing keeps its state in the frame it draws, each pixel's RGBA viewed
//! as one atomic word: [`UNSET`] until the pixel is worked out, then
//! [`CAPPED`], or for an escaped pixel the bits of its palette position, which
//! is all its colour depends on. A pass over the whole frame turns those into
//! colours once the tracing is done. Fast needs no memory beyond the frame,
//! where a separate result per pixel cost twice the frame again: two gigabytes
//! at the largest size a state may ask for.
//!
//! Neither the position nor the colour is worked out the moment a pixel
//! escapes. Each is a short chain of dependent arithmetic, and squeezed in
//! between two orbits they cost a deep Fast render a tenth of its time; in a
//! run of their own, each starts before the last is done. So the positions are
//! worked out a batch at a time within a tile, and the colours row by row once
//! the tracing is over.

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

/// A pixel not yet worked out. No marker is a palette position: a position
/// is never below zero, and the markers are NaNs with the sign set, which
/// arithmetic does not produce and [`position_bits`] takes out.
pub(crate) const UNSET: u32 = u32::MAX;

/// A pixel that reached the cap.
pub(crate) const CAPPED: u32 = u32::MAX - 1;

/// A pixel that escaped, until its palette position is worked out.
pub(crate) const ESCAPED: u32 = u32::MAX - 2;

/// Escaped pixels a tile gathers before it works out their palette positions.
const POSITION_BATCH: usize = 64;

/// What an escaped pixel holds until it is coloured: its palette position,
/// with every NaN made the one NaN, so none is mistaken for a marker. The
/// palette reads every NaN alike.
#[inline]
pub(crate) fn position_bits(position: f32) -> u32 {
    if position.is_nan() { f32::NAN } else { position }.to_bits()
}

#[inline]
fn capped(pixel: u32) -> bool {
    pixel == CAPPED
}

/// What a shaded frame's tracing shades each escaped pixel with: the
/// `∂z/∂c` the shading reads exists only while the pixel is iterated, so it is
/// shaded in the tracing, not in the colour pass after it.
pub(crate) struct Shaded<'a> {
    pub lut: &'a [[f32; 4]],
    pub params: ShadingParams,
}

/// A shaded pixel's colour as the tracing leaves it: its alpha byte zero, so
/// that no colour is mistaken for a marker, all of which have that byte at
/// 0xFF or within three of it. [`opaque`] puts it back.
#[inline]
fn shaded_bits([r, g, b, a]: [u8; 4]) -> u32 {
    debug_assert_eq!(a, 0xFF, "the palette is opaque");
    u32::from_ne_bytes([r, g, b, 0])
}

/// A pixel [`shaded_bits`] left, made opaque again.
#[inline]
pub(crate) fn opaque(bits: u32) -> u32 {
    let [r, g, b, _] = bits.to_ne_bytes();
    u32::from_ne_bytes([r, g, b, 0xFF])
}

/// A rectangle of pixels, half-open: `x0..x1` by `y0..y1`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tile {
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
}

impl Tile {
    /// The tile's edge in a frame `width` pixels wide, clockwise from its
    /// top-left corner, each pixel once: a tile one pixel high or wide has no
    /// bottom row or left column apart from its top row or right column.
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

    /// The pixels inside the edge, which no other tile touches.
    fn interior(&self, width: usize) -> impl Iterator<Item = usize> {
        let Tile { x0, x1, y0, y1 } = *self;
        (y0 + 1..y1 - 1).flat_map(move |y| (x0 + 1..x1 - 1).map(move |x| y * width + x))
    }
}

/// Works out every pixel of one tile into `frame`, which the tiles beside it
/// share: a pixel on a common edge is iterated by whichever tile gets to it
/// first, and read by the other. A race only means both iterate it, to the
/// same answer.
///
/// The edge has to be [`UNSET`] before any tile sharing it starts, so it is
/// left to the caller; the interior is the tile's alone, and the tile clears
/// it as it starts, while it is about to be used.
///
/// Where `D` carries `∂z/∂c`, an escaped pixel is shaded by `shaded` where it
/// would be placed on the palette, and left as its colour.
pub(crate) struct BoundaryScanner<'a, D: Track, S: Stripe, F: Fn() -> S> {
    mandelbrot: &'a Mandelbrot,
    sampler: &'a Sampler<'a>,
    frame: &'a [AtomicU32],
    shaded: &'a Shaded<'a>,
    /// A pixel's stripe sum before its first iteration: `()` for none.
    start: &'a F,
    tile: Tile,
    queued: BitVec,
    queue: VecDeque<usize>,
    /// Escaped pixels this tile has iterated and not yet placed on the
    /// palette, as `(index, |z|², iterations, ∂z/∂c, stripe sum)`.
    escaped: Vec<(usize, f32, usize, D, S)>,
    /// Pixels this tile iterated rather than filled or read from a neighbour.
    iterated: usize,
}

impl<'a, D: Track, S: Stripe, F: Fn() -> S> BoundaryScanner<'a, D, S, F> {
    pub(crate) fn new(
        mandelbrot: &'a Mandelbrot,
        sampler: &'a Sampler<'a>,
        frame: &'a [AtomicU32],
        (shaded, start): (&'a Shaded<'a>, &'a F),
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

    /// The pixel, iterated if no tile has yet.
    fn load(&mut self, index: usize) -> u32 {
        let known = self.peek(index);
        if known != UNSET {
            return known;
        }
        self.iterated += 1;
        let (x, y) = pixel_centre(index, self.mandelbrot.width);
        let mut stripes = (self.start)();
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

    /// Loads the pixel and its four neighbours, and queues every neighbour on
    /// the other side of the capped region's outline: so the queue walks along
    /// that outline, keeping to pixels beside it.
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

    /// Replaces each escaped pixel waiting in [`Self::escaped`] with its
    /// palette position, or where it is shaded with its colour.
    fn place_escaped(&mut self) {
        for (index, norm_sq, iterations, dz, stripes) in &self.escaped {
            let bits = match dz.dzdc() {
                Some(dz) => {
                    let Shaded { lut, params } = self.shaded;
                    shaded_bits(
                        self.mandelbrot
                            .shade_with(lut, params, *norm_sq, *iterations, dz, stripes),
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

    /// Fills in every pixel of the tile, and returns how many it iterated.
    pub(crate) fn run(mut self) -> usize {
        let width = self.mandelbrot.width;
        let Tile { x0, x1, y0, y1 } = self.tile;
        for index in self.tile.interior(width) {
            self.store(index, UNSET);
        }

        // Every outline that enters the tile crosses its edge, so tracing starts
        // where the edge changes sides. An edge that never does is a tile wholly
        // inside one region, or around an island that the fill below finds.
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

        // In reading order, a pixel not yet known lies on the same side of every
        // traced outline as its left neighbour, which is always known: the left
        // column is part of the edge, and this pass has been through the rest.
        for y in y0..y1 {
            for x in x0 + 1..x1 {
                let index = y * width + x;
                if self.peek(index) != UNSET {
                    continue;
                }
                if capped(self.peek(index - 1)) {
                    self.store(index, CAPPED);
                } else if capped(self.load(index)) {
                    // An island: trace its outline, so its inside is filled.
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

    /// No palette position, not even a NaN or a negative zero, is taken for
    /// a marker, and the markers are told apart.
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
