//! Draws a frame in pieces, for web pages: their main thread can't wait for the
//! GPU, and a browser takes the GPU away if one submission runs for seconds.
//! The result is the same as drawing it whole, to the bit.

use std::sync::{Arc, OnceLock};

use super::{Frame, MandelbrotRenderer, Planes, Region};

/// Target time for a piece: short enough to react quickly when the view
/// changes.
const PIECE_MS: f64 = 40.0;

/// Cap on a piece's pixels × max iterations, in case it is all interior.
const LARGEST_WORK: f64 = (1u64 << 34) as f64;

const LEAST_PIXELS: f64 = 1024.0;

/// Minimum height of a piece, except at the bottom edge. It covers part of the
/// width if it would be too big.
const STRIP: u32 = 16;

pub(super) struct Pieces {
    /// Returns milliseconds, from any origin.
    clock: fn() -> f64,
    /// The size to aim for next.
    pixels: f64,
    /// `None` before the frame has begun.
    stage: Option<Stage>,
    sent: Option<Sent>,
}

enum Stage {
    Iterate(Cut),
    Count,
    Colour,
}

struct Sent {
    at: f64,
    finished: Arc<OnceLock<f64>>,
    /// Zero if it iterates none.
    pixels: f64,
}

#[derive(Clone, Copy)]
struct Cut {
    size: (u32, u32),
    x: u32,
    y: u32,
    strip: u32,
}

impl Cut {
    fn new(size: (u32, u32)) -> Self {
        Self {
            size,
            x: 0,
            y: 0,
            strip: 0,
        }
    }

    fn done(&self) -> bool {
        self.y >= self.size.1
    }

    /// About `pixels` of what is left: whole rows, or part of a strip.
    fn next(&mut self, pixels: f64) -> Option<Region> {
        let (width, height) = self.size;
        if width == 0 || self.done() {
            return None;
        }
        if self.x == 0 {
            let rows = (pixels / width as f64) as u32;
            self.strip = rows.max(STRIP).min(height - self.y);
        }
        let columns = (pixels / self.strip as f64).clamp(1.0, width as f64) as u32;
        let region = Region {
            x: self.x,
            y: self.y,
            width: columns.min(width - self.x),
            height: self.strip,
        };
        self.x += region.width;
        if self.x == width {
            (self.x, self.y) = (0, self.y + self.strip);
        }
        Some(region)
    }
}

impl Pieces {
    pub(super) fn new(clock: fn() -> f64) -> Self {
        Self {
            clock,
            pixels: LEAST_PIXELS,
            stage: None,
            sent: None,
        }
    }

    /// The GPU still finishes a piece it already has.
    pub(super) fn restart(&mut self) {
        self.stage = None;
    }

    /// Submits the next piece if the GPU has finished the last one. Returns
    /// true once the frame is on screen.
    pub(super) fn advance(
        &mut self,
        renderer: &mut MandelbrotRenderer,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        frame: &Frame,
    ) -> bool {
        if !self.take_finished() {
            return false;
        }
        // The submission with these counts has finished, so this doesn't wait.
        if renderer.histogram.lags() {
            renderer.histogram.settle(device, queue);
        }
        let Some(mut stage) = self.stage.take().or_else(|| Self::begin(renderer, device, frame)) else {
            return true;
        };
        let iterated = matches!(stage, Stage::Iterate(_));
        if let Stage::Iterate(cut) = &mut stage {
            let Some(planes) = Self::planes(renderer, frame) else {
                return true;
            };
            let most = LARGEST_WORK / frame.uniforms.max_iterations().max(1) as f64;
            if let Some(region) = cut.next(self.pixels.min(most).max(LEAST_PIXELS)) {
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.iterate(queue, &mut encoder, planes, &frame.uniforms, Some(region), None);
                if cut.done()
                    && frame.index == 0
                    && let Some(anchor) = &mut renderer.anchor
                {
                    anchor.escapes = Some(frame.uniforms.clone());
                }
                // With no histogram to count, the last piece also finishes the
                // frame.
                let last = cut.done() && renderer.uncounted(frame).is_none();
                if last {
                    renderer.finish(device, queue, &mut encoder, frame, None);
                }
                queue.submit(std::iter::once(encoder.finish()));
                queue.on_submitted_work_done(self.note(region.width as f64 * region.height as f64));
                if !last {
                    self.stage = Some(stage);
                }
                return last;
            }
            stage = Stage::Count;
        }
        if matches!(stage, Stage::Count)
            && let Some(mode) = renderer.uncounted(frame)
            && let Some(anchor) = &mut renderer.anchor
        {
            anchor.counted = Some(mode);
            if !renderer.histogram.keeps(device, queue, mode) {
                let mut encoder = device.create_command_encoder(&Default::default());
                let follows = iterated && renderer.histogram.follows(mode);
                if follows {
                    renderer.finish(device, queue, &mut encoder, frame, None);
                }
                let planes = &renderer.anchor.as_ref().expect("counted above").planes;
                renderer
                    .histogram
                    .send(device, queue, encoder, planes, (mode, !follows), self.note(0.0));
                if !follows {
                    self.stage = Some(Stage::Colour);
                }
                return follows;
            }
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.finish(device, queue, &mut encoder, frame, None);
        queue.submit(std::iter::once(encoder.finish()));
        queue.on_submitted_work_done(self.note(0.0));
        true
    }

    /// `None` for a subframe that can't be drawn.
    fn begin(renderer: &mut MandelbrotRenderer, device: &wgpu::Device, frame: &Frame) -> Option<Stage> {
        if frame.index > 0 {
            if !renderer.prepare_refinement(device, &frame.uniforms) {
                return None;
            }
        } else if renderer.fit_anchor(device, frame) {
            return Some(Stage::Count);
        }
        Some(Stage::Iterate(Cut::new(frame.size)))
    }

    fn planes<'a>(renderer: &'a MandelbrotRenderer, frame: &Frame) -> Option<&'a Planes> {
        match frame.index {
            0 => renderer.anchor.as_ref().map(|anchor| &anchor.planes),
            _ => renderer.scratch.as_ref(),
        }
    }

    /// Returns a callback for when the GPU has finished the submission.
    fn note(&mut self, pixels: f64) -> impl FnOnce() + Send + use<> {
        let finished = Arc::new(OnceLock::new());
        let (clock, done) = (self.clock, Arc::clone(&finished));
        self.sent = Some(Sent {
            at: clock(),
            finished,
            pixels,
        });
        move || {
            let _ = done.set(clock());
        }
    }

    /// Returns false while the GPU is busy.
    fn take_finished(&mut self) -> bool {
        let Some(Sent { at, finished, pixels }) = &self.sent else {
            return true;
        };
        let Some(&then) = finished.get() else {
            return false;
        };
        if *pixels > 0.0 {
            self.pixels = resized(self.pixels, *pixels, then - at);
        }
        self.sent = None;
        true
    }
}

/// The next piece's size, after one of `pixels` pixels (meant to be `asked`)
/// took `ms`.
fn resized(asked: f64, pixels: f64, ms: f64) -> f64 {
    // A sliver at the end of a row or frame is mostly overhead, so it only
    // counts if it was slow.
    if pixels < 0.5 * asked && ms <= PIECE_MS {
        return asked;
    }
    // Grow at most fourfold, since the next piece may be much slower.
    let in_time = pixels / ms.max(0.1) * PIECE_MS;
    in_time.min(4.0 * pixels).max(LEAST_PIXELS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_piece_is_sized_by_the_last_ones_time() {
        assert_eq!(resized(1e5, 1e5, PIECE_MS), 1e5);
        assert_eq!(resized(1e5, 1e5, 2.0 * PIECE_MS), 5e4);
        assert_eq!(resized(1e5, 1e5, 0.5 * PIECE_MS), 2e5);
        assert_eq!(resized(1e5, 1e5, 0.0), 4e5);
        for sliver in [1.0, 16.0, 255.0, 256.0, 1023.0] {
            assert_eq!(resized(1e5, sliver, 1.0), 1e5);
            assert_eq!(resized(LEAST_PIXELS, sliver, 10.0 * PIECE_MS), LEAST_PIXELS);
        }
        assert_eq!(resized(1e5, 4096.0, 2.0 * PIECE_MS), 2048.0);
    }

    #[test]
    fn a_frame_is_cut_into_every_pixel_once() {
        for size @ (width, height) in [(1, 1), (640, 360), (33, 100), (2000, 3), (5, 1000)] {
            for sizes in [&[1.0][..], &[1024.0], &[100.0, 5000.0, 7.0], &[1e12]] {
                let mut cut = Cut::new(size);
                let mut covered = vec![0u8; (width * height) as usize];
                let mut regions = 0;
                while let Some(Region {
                    x,
                    y,
                    width: w,
                    height: h,
                }) = cut.next(sizes[regions % sizes.len()])
                {
                    assert!(w > 0 && h > 0 && x + w <= width && y + h <= height);
                    for row in y..y + h {
                        covered[(row * width + x) as usize..][..w as usize]
                            .iter_mut()
                            .for_each(|n| *n += 1);
                    }
                    regions += 1;
                }
                assert!(covered.iter().all(|&n| n == 1), "{size:?} by {sizes:?}");
                if sizes == [1e12] {
                    assert_eq!(regions, 1);
                }
            }
        }
        assert_eq!(Cut::new((0, 10)).next(100.0), None);
    }
}
