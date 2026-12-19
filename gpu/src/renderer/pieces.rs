//! A frame drawn a piece at a time, without ever waiting for the GPU.
//!
//! A web page can do neither of the things a window's frame does: wait for the
//! GPU, as the histogram's counts are waited for, since a browser's main thread
//! may not block; nor hand it a whole frame however long that takes, since a
//! browser gives up a page's GPU once a submission runs for seconds, as a deep
//! view can on a phone. So the iteration is cut into regions, each submitted by
//! itself once the one before has finished, and whatever comes after waits its
//! turn the same way. The image is the one [`FractalResources::draw`] draws, to
//! the bit.
//!
//! [`FractalResources::draw`]: super::FractalResources::draw

use std::sync::{Arc, OnceLock};

use super::{Frame, FrameContent, MandelbrotRenderer, Planes, Region, Uniforms};

/// How long a piece should take, in milliseconds: short enough that a change of
/// the view, which is acted on between pieces, is felt at once, and long enough
/// that the gaps between them are a small part of the frame.
const PIECE_MS: f64 = 40.0;

/// The most a piece may cover in pixels times the frame's budget, whatever the
/// last ones took: the next can be all interior where they were all exterior. A
/// slow phone's GPU runs some 5 billion iterations a second, so a piece that
/// runs its whole budget in every pixel takes it three seconds, and one on a
/// desktop a fraction of one.
const LARGEST_WORK: f64 = (1u64 << 34) as f64;

/// The fewest pixels worth a submission.
const LEAST_PIXELS: f64 = 1024.0;

/// The height of the strips a frame is cut into where a piece is smaller than
/// its whole width times this.
const STRIP: u32 = 16;

/// The state of a frame being drawn in pieces, and the size the next is cut to.
pub(super) struct Pieces {
    /// The time in milliseconds, from any origin.
    clock: fn() -> f64,
    /// Pixels the last measured piece would have drawn in [`PIECE_MS`].
    pixels: f64,
    /// Where the frame is; `None` for one not begun.
    stage: Option<Stage>,
    sent: Option<Sent>,
}

/// What a frame still needs done.
enum Stage {
    Iterate(Cut),
    /// The iterated frame's escapes counted for the histogram.
    Count,
    Colour,
}

/// A submission the GPU has not been seen to finish.
struct Sent {
    /// When it was made, and when it finished.
    at: f64,
    finished: Arc<OnceLock<f64>>,
    /// The pixels iterated by it, if any.
    pixels: f64,
}

/// The part of a frame not yet cut off it, from the top left on.
#[derive(Clone, Copy)]
struct Cut {
    size: (u32, u32),
    x: u32,
    y: u32,
    /// The height of the strip `x` is in.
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

    /// The next region, of about `pixels`: whole rows where that is more than a
    /// strip of them, and otherwise part of a strip.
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
    /// Nothing to draw yet. `clock` is the time in milliseconds, from any
    /// origin.
    pub(super) fn new(clock: fn() -> f64) -> Self {
        Self {
            clock,
            pixels: LEAST_PIXELS,
            stage: None,
            sent: None,
        }
    }

    /// Has the next [`Self::advance`] begin its frame from the start. The piece
    /// the GPU has of the one before runs to its end.
    pub(super) fn restart(&mut self) {
        self.stage = None;
    }

    /// Takes `frame` as far as it goes without waiting: takes up what the GPU
    /// has finished, and sends the next piece. True once the frame is finished,
    /// and on show; until then, ask again once the GPU may have done its piece.
    pub(super) fn advance(
        &mut self,
        renderer: &mut MandelbrotRenderer,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        Frame { width, height, content }: &Frame,
    ) -> bool {
        let size = (*width, *height);
        if !self.take_finished() {
            return false;
        }
        // Counts, whose submission is then finished too, so this does not wait:
        // also those of a frame given up since, as their buffer has to be free
        // for the next.
        renderer.histogram.settle(device, queue);
        let Some(mut stage) = self
            .stage
            .take()
            .or_else(|| Self::begin(renderer, device, size, content))
        else {
            return true;
        };
        if let Stage::Iterate(cut) = &mut stage {
            let Some((uniforms, planes)) = Self::iterated(renderer, content) else {
                return true;
            };
            let most = LARGEST_WORK / uniforms.max_iterations().max(1) as f64;
            if let Some(region) = cut.next(self.pixels.min(most).max(LEAST_PIXELS)) {
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.iterate(queue, &mut encoder, planes, uniforms, Some(region), None);
                // With nothing to count there is nothing to wait for either: a
                // frame of one piece is shown at once.
                let last = cut.done() && renderer.uncounted(content).is_none();
                if last {
                    renderer.finish(device, queue, &mut encoder, size, content);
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
            && let Some(mode) = renderer.uncounted(content)
        {
            renderer.counted = Some(mode);
            if !renderer.histogram.keeps(device, queue, mode) {
                let Some(anchor) = &renderer.anchor else {
                    return true;
                };
                let encoder = device.create_command_encoder(&Default::default());
                let submission = renderer.histogram.send(device, queue, encoder, anchor, self.note(0.0));
                renderer.histogram.pending = Some((mode, submission));
                self.stage = Some(Stage::Colour);
                return false;
            }
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.finish(device, queue, &mut encoder, size, content);
        queue.submit(std::iter::once(encoder.finish()));
        queue.on_submitted_work_done(self.note(0.0));
        true
    }

    /// The first stage of `content`, its planes made; `None` for one that is
    /// shown at once, or that cannot be drawn.
    fn begin(
        renderer: &mut MandelbrotRenderer,
        device: &wgpu::Device,
        size: (u32, u32),
        content: &FrameContent,
    ) -> Option<Stage> {
        match content {
            FrameContent::Gpu { uniforms, .. } => {
                renderer.fit_anchor(device, size, uniforms);
                Some(Stage::Iterate(Cut::new(size)))
            }
            FrameContent::Subframe { uniforms, .. } => renderer
                .prepare_refinement(device, uniforms)
                .then(|| Stage::Iterate(Cut::new(size))),
            // Only after a frame of the same escapes at this size.
            FrameContent::Recolour(_) => renderer
                .anchor
                .as_ref()
                .is_some_and(|anchor| anchor.size() == size)
                .then_some(Stage::Count),
            FrameContent::Cpu(_) => Some(Stage::Colour),
        }
    }

    /// The uniforms `content` is iterated from, and the planes it goes into.
    fn iterated<'a>(renderer: &'a MandelbrotRenderer, content: &'a FrameContent) -> Option<(&'a Uniforms, &'a Planes)> {
        match content {
            FrameContent::Gpu { uniforms, .. } => Some((uniforms, renderer.anchor.as_ref()?)),
            FrameContent::Subframe { uniforms, .. } => Some((uniforms, renderer.scratch.as_ref()?)),
            _ => None,
        }
    }

    /// Notes a submission that iterates `pixels`, if any: what is to be called
    /// once the GPU has finished it.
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

    /// Whether the GPU has nothing of ours left to do. What its last piece took
    /// sets the size of the next.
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

/// How many pixels the next piece is to have, after one that was to have `asked`
/// had `pixels` and took `ms`.
fn resized(asked: f64, pixels: f64, ms: f64) -> f64 {
    // What is left at the end of a row or a frame can be a sliver, whose time is
    // mostly the submission's own: it counts only if it was slow.
    if pixels < 0.5 * asked && ms <= PIECE_MS {
        return asked;
    }
    // At most four times the last: one piece's speed says little of the next's,
    // and a few quick ones reach a whole frame all the same.
    let in_time = pixels / ms.max(0.1) * PIECE_MS;
    in_time.min(4.0 * pixels).max(LEAST_PIXELS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next piece is sized to take its time, by what the last one took, and
    /// grows at most fourfold. A sliver left at the end of a frame, however
    /// small, neither shrinks it nor is out of its bounds.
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
        // A slow one counts whatever its size.
        assert_eq!(resized(1e5, 4096.0, 2.0 * PIECE_MS), 2048.0);
    }

    /// The regions cover the frame, each pixel once, whatever the size asked
    /// for from one to the next; and one large enough is all of it.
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
