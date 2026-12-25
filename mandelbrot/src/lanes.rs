//! The direct loop for many pixels side by side. Iterating only one, a core spends most of its time waiting, as each
//! step needs the one before.

use crate::float::{fma, norm_sq};

/// Pixels at a time: as many as the registers hold.
const LANES: usize = if cfg!(target_arch = "wasm32") { 8 } else { 24 };

/// Steps between tests for an escape.
const BLOCK: usize = 16;

/// A pixel to iterate: its `c`, and where it starts.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Point {
    pub index: usize,
    pub c: [f32; 2],
    pub z: [f32; 2],
    pub iterations: usize,
}

/// How a pixel ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Found {
    /// With `|z|²` and the iterations.
    Escaped(f32, usize),
    /// It reached the budget, or would.
    Inside,
    /// It has taken too long and is left for later.
    Late,
}

impl Found {
    /// `|z|²` and the iterations, which are the budget for a pixel inside.
    pub(crate) fn counted(self, max_iterations: usize) -> (f32, usize) {
        match self {
            Self::Escaped(norm_sq, iterations) => (norm_sq, iterations),
            _ => (0.0, max_iterations),
        }
    }
}

/// What `Mandelbrot::iterate_inner` does, for each of the points, in any order. After `patience` more iterations than a
/// point came with, it is late.
pub(crate) fn iterate(
    mut points: impl Iterator<Item = Point>,
    max_iterations: usize,
    bailout: f32,
    patience: usize,
    mut done: impl FnMut(usize, Found),
) {
    let mut lanes = Lanes::default();
    let mut taken = [const { None }; LANES];
    let mut live = 0;
    for (lane, taken) in taken.iter_mut().enumerate() {
        *taken = points.next();
        lanes.start(lane, taken.as_ref(), max_iterations, patience);
        live += taken.is_some() as usize;
    }
    while live > 0 {
        let before = (lanes.re, lanes.im);
        lanes.steps();
        if !lanes.any_ends(bailout) {
            lanes.renew_old();
            continue;
        }
        for (lane, taken) in taken.iter_mut().enumerate() {
            let Some(point) = taken else {
                lanes.start(lane, None, max_iterations, patience);
                continue;
            };
            if !lanes.ends(lane, bailout) {
                continue;
            }
            let settled = lanes.re[lane] == lanes.old_re[lane] && lanes.im[lane] == lanes.old_im[lane];
            let found = if settled {
                Found::Inside
            } else {
                // The block again, step by step.
                let ([mut re, mut im], mut n) = ([before.0[lane], before.1[lane]], lanes.iterations[lane] - BLOCK);
                let mut norm = norm_sq(re, im);
                let end = max_iterations.min(lanes.iterations[lane]);
                while norm <= bailout && n < end {
                    (re, im) = step(re, im, lanes.c_re[lane], lanes.c_im[lane]);
                    norm = norm_sq(re, im);
                    n += 1;
                }
                match (norm <= bailout, n < max_iterations) {
                    (false, true) => Found::Escaped(norm, n),
                    (true, true) => Found::Late,
                    _ => Found::Inside,
                }
            };
            done(point.index, found);
            *taken = points.next();
            live -= taken.is_none() as usize;
            lanes.start(lane, taken.as_ref(), max_iterations, patience);
        }
    }
}

#[inline(always)]
fn step(re: f32, im: f32, c_re: f32, c_im: f32) -> (f32, f32) {
    (fma(re - im, re + im, c_re), fma(2.0 * re, im, c_im))
}

struct Lanes {
    re: [f32; LANES],
    im: [f32; LANES],
    c_re: [f32; LANES],
    c_im: [f32; LANES],
    /// `z` some blocks ago, to find cycles as `mandelbrot.wgsl` does.
    old_re: [f32; LANES],
    old_im: [f32; LANES],
    iterations: [usize; LANES],
    /// The iterations at which to take the next `old`, and at which to stop.
    renew: [usize; LANES],
    stop: [usize; LANES],
}

impl Default for Lanes {
    fn default() -> Self {
        let zero = [0.0; LANES];
        Self {
            re: zero,
            im: zero,
            c_re: zero,
            c_im: zero,
            old_re: zero,
            old_im: zero,
            iterations: [0; LANES],
            renew: [0; LANES],
            stop: [0; LANES],
        }
    }
}

impl Lanes {
    /// A lane without a point stays at zero, and never ends.
    fn start(&mut self, lane: usize, point: Option<&Point>, max_iterations: usize, patience: usize) {
        let Point { c, z, iterations, .. } = point.copied().unwrap_or_default();
        [self.re[lane], self.im[lane]] = z;
        [self.c_re[lane], self.c_im[lane]] = c;
        // Not a value that a lane without a point has.
        (self.old_re[lane], self.old_im[lane]) = (f32::NAN, f32::NAN);
        (self.iterations[lane], self.renew[lane]) = (iterations, iterations + BLOCK);
        self.stop[lane] = max_iterations.min(iterations.saturating_add(patience));
    }

    #[inline(always)]
    fn steps(&mut self) {
        for _ in 0..BLOCK {
            for lane in 0..LANES {
                let (re, im) = step(self.re[lane], self.im[lane], self.c_re[lane], self.c_im[lane]);
                (self.re[lane], self.im[lane]) = (re, im);
            }
        }
    }

    /// Counts the steps. Whether any lane escaped, reached the budget or closed a cycle.
    #[inline(always)]
    fn any_ends(&mut self, bailout: f32) -> bool {
        let mut ends = false;
        for lane in 0..LANES {
            self.iterations[lane] += BLOCK;
            ends |= self.ends(lane, bailout);
        }
        ends
    }

    /// Once out, a point only gets farther, up to infinity or NaN.
    #[inline(always)]
    fn ends(&self, lane: usize, bailout: f32) -> bool {
        let inside = norm_sq(self.re[lane], self.im[lane]) <= bailout;
        let settled = self.re[lane] == self.old_re[lane] && self.im[lane] == self.old_im[lane];
        !inside | settled | (self.iterations[lane] >= self.stop[lane])
    }

    #[inline(always)]
    fn renew_old(&mut self) {
        for lane in 0..LANES {
            if self.iterations[lane] >= self.renew[lane] {
                (self.old_re[lane], self.old_im[lane]) = (self.re[lane], self.im[lane]);
                // The time between them doubles, so that it exceeds any cycle's length.
                self.renew[lane] = 2 * self.iterations[lane];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;

    /// One point on its own, as `Mandelbrot::iterate_inner` goes about it.
    fn alone(point: &Point, max_iterations: usize, bailout: f32) -> (f32, usize) {
        let ([mut re, mut im], mut n) = (point.z, point.iterations);
        while norm_sq(re, im) <= bailout && n < max_iterations {
            (re, im) = step(re, im, point.c[0], point.c[1]);
            n += 1;
        }
        (norm_sq(re, im), n)
    }

    #[test]
    fn every_point_gets_what_it_would_alone() {
        let mut random = Random::new();
        for (count, max_iterations, bailout) in [
            (0, 100, 4.0),
            (1, 1, 4.0),
            (5, 7, 65536.0),
            (3000, 1003, 65536.0),
            (700, 5000, 1e18),
        ] {
            let mut part = || (3.0 * random.unit() - 2.0) as f32;
            let points: Vec<Point> = (0..count)
                .map(|index| {
                    let c = [part(), 0.5 * part()];
                    // Some are on their way already.
                    let started = Point {
                        index,
                        c,
                        ..Point::default()
                    };
                    let (z, iterations) = if index % 3 == 0 && max_iterations > 2 {
                        (c, 1)
                    } else {
                        ([0.0; 2], 0)
                    };
                    Point {
                        z,
                        iterations,
                        ..started
                    }
                })
                .collect();
            for patience in [usize::MAX, 40] {
                let mut results = vec![None; count];
                iterate(
                    points.iter().copied(),
                    max_iterations,
                    bailout,
                    patience,
                    |index, found| {
                        assert!(results[index].replace(found).is_none(), "{index} came twice");
                    },
                );
                for (point, result) in points.iter().zip(results) {
                    let (norm, n) = alone(point, max_iterations, bailout);
                    let expected = if n < max_iterations {
                        Found::Escaped(norm, n)
                    } else {
                        Found::Inside
                    };
                    let found = result.expect("every point comes back");
                    let late = found == Found::Late && n - point.iterations >= patience;
                    assert!(late || found == expected, "{point:?}: {found:?} for {expected:?}");
                }
            }
        }
    }
}
