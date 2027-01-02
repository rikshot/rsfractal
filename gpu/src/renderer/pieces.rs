//! Draws a frame in pieces, for web pages: their main thread can't wait for the
//! GPU, and a browser takes the GPU away if one submission runs for seconds.
//! The result is the same as drawing it whole, to the bit.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use rsfractal_mandelbrot::mandelbrot::Place;

use super::{Frame, MandelbrotRenderer, Planes, Points, Region};

/// How much work the GPU may have at a time: little enough to react quickly when the view changes.
const PIECE_MS: f64 = 40.0;

/// The most pieces under way. With only one, the GPU would wait for the next screen refresh after each, and Firefox tells
/// that one is done a refresh late.
const UNDER_WAY: usize = 8;

/// The same for frames that reuse points.
const MOVING_UNDER_WAY: usize = 2;

/// Cap on a piece's pixels × max iterations, in case it is all interior.
const LARGEST_WORK: f64 = (1u64 << 34) as f64;

/// A frame needs no cap if it is known to take less than this.
const SHORT_MS: f64 = 200.0;

/// What a frame takes besides its iteration: the colours, and until the page hears of it.
const REST_MS: f64 = 3.0;

const LEAST_PIXELS: f64 = 1024.0;

/// Minimum height of a piece, except at the bottom edge. It covers part of the
/// width if it would be too big.
const STRIP: u32 = 16;

pub(super) struct Pieces {
    /// Returns milliseconds, from any origin.
    clock: fn() -> f64,
    /// About what the GPU iterates in [`PIECE_MS`].
    pixels: f64,
    /// `None` before the frame has begun.
    stage: Option<Stage>,
    /// What the GPU hasn't finished, oldest first.
    sent: VecDeque<Sent>,
    /// When it finished the last one.
    free_since: f64,
    /// How long the finished pieces of the last plain frame took.
    taken: f64,
    /// The last plain frame timed, and how long it took.
    timed: Option<(View, f64)>,
}

/// What decides how long a frame takes.
struct View {
    size: (u32, u32),
    place: Place,
    max_iterations: u32,
    shaded: bool,
    striped: bool,
}

impl View {
    fn of(frame: &Frame) -> Self {
        Self {
            size: frame.size,
            place: frame.place.clone(),
            max_iterations: frame.uniforms.max_iterations(),
            shaded: frame.uniforms.variant.shaded,
            striped: frame.uniforms.variant.striped,
        }
    }

    /// The most time it can take, if a `timed` view took `ms`. `None` if it shows much that wasn't in that one, which
    /// may be all interior.
    fn at_most(&self, timed: &Self, ms: f64) -> Option<f64> {
        let (scale, unseen) = self.place.compared_to(&timed.place);
        let alike = (self.shaded, self.striped) == (timed.shaded, timed.striped);
        // The slowest part may fill all of it now.
        let slower =
            scale.max(1.0).powi(2) * (self.max_iterations as f64 / timed.max_iterations.max(1) as f64).max(1.0);
        (alike && unseen * self.max_iterations as f64 <= LARGEST_WORK).then_some(ms * slower)
    }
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
    part: Part,
}

/// What a submission is part of.
enum Part {
    /// A piece of a plain frame, and its view if it is the last.
    Plain {
        first: bool,
        ends: Option<View>,
    },
    /// A frame that reuses points, with so many new ones.
    Moving {
        points: usize,
    },
    Other,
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
            sent: VecDeque::new(),
            free_since: 0.0,
            taken: 0.0,
            timed: None,
        }
    }

    /// The GPU still finishes the pieces it already has.
    pub(super) fn restart(&mut self) {
        self.stage = None;
    }

    /// Whether giving up the frame would waste work.
    pub(super) fn begun(&self) -> bool {
        self.stage.is_some()
    }

    /// Submits as many pieces as the GPU has time for. Returns true once the
    /// frame is on its way to the screen.
    pub(super) fn advance(
        &mut self,
        renderer: &mut MandelbrotRenderer,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        frame: &Frame,
    ) -> bool {
        self.take_finished(renderer);
        // Reading counts that aren't back yet would wait for them.
        if renderer.histogram.pending.is_some() && !self.sent.is_empty() {
            return false;
        }
        if renderer.histogram.lags() {
            renderer.histogram.settle(device, queue);
        }
        // The last frame stays on show until the page has compiled what this one needs.
        #[cfg(target_arch = "wasm32")]
        if self.stage.is_none() && !renderer.ready(&frame.uniforms) {
            return false;
        }
        if self.stage.is_none()
            && let Some(shown) = self.show_moving(renderer, (device, queue), frame)
        {
            return shown;
        }
        let Some(mut stage) = self
            .stage
            .take()
            .or_else(|| Self::begin(renderer, (device, queue), frame))
        else {
            return true;
        };
        let iterated = matches!(stage, Stage::Iterate(_));
        while let Stage::Iterate(cut) = &mut stage {
            let Some(planes) = Self::planes(renderer, frame) else {
                return true;
            };
            let spare = self.pixels - self.sent.iter().map(|sent| sent.pixels).sum::<f64>();
            let busy = self.sent.len() >= UNDER_WAY || (!self.sent.is_empty() && spare < 0.25 * self.pixels);
            if busy && !cut.done() {
                self.stage = Some(stage);
                return false;
            }
            let most = self.most_pixels(frame);
            let Some(region) = cut.next(spare.min(most).max(LEAST_PIXELS)) else {
                stage = Stage::Count;
                break;
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            let points = match planes.tiles {
                Some(_) => Points::Tiles(region.y, region.height),
                None => Points::In(region),
            };
            renderer.iterate(queue, &mut encoder, planes, &frame.uniforms, points, None);
            let done = cut.done();
            if done
                && frame.index == 0
                && let Some(anchor) = &mut renderer.anchor
            {
                anchor.escapes = Some(frame.uniforms.clone());
            }
            // With no histogram to count, the last piece also finishes the
            // frame.
            let last = done && renderer.uncounted(frame).is_none();
            if last {
                renderer.finish(device, queue, &mut encoder, frame, None);
            }
            queue.submit(std::iter::once(encoder.finish()));
            let part = match frame.index {
                0 => Part::Plain {
                    first: (region.x, region.y) == (0, 0),
                    ends: done.then(|| View::of(frame)),
                },
                _ => Part::Other,
            };
            queue.on_submitted_work_done(self.note(region.width as f64 * region.height as f64, part));
            if last {
                return true;
            }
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
                renderer.histogram.send(
                    device,
                    queue,
                    encoder,
                    planes,
                    (mode, !follows),
                    self.note(0.0, Part::Other),
                );
                if !follows {
                    self.stage = Some(Stage::Colour);
                }
                return follows;
            }
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.finish(device, queue, &mut encoder, frame, None);
        queue.submit(std::iter::once(encoder.finish()));
        queue.on_submitted_work_done(self.note(0.0, Part::Other));
        true
    }

    /// Draws a frame that reuses points. It is paced to be short, so it isn't
    /// cut. `None` if it has to be drawn like others.
    fn show_moving(
        &mut self,
        renderer: &mut MandelbrotRenderer,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        frame: &Frame,
    ) -> Option<bool> {
        renderer.reuses(device, queue, frame)?;
        if self.sent.len() >= MOVING_UNDER_WAY {
            return Some(false);
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.show(device, queue, &mut encoder, frame, None);
        queue.submit(std::iter::once(encoder.finish()));
        let points = renderer.moving_points().expect("just drawn");
        queue.on_submitted_work_done(self.note(0.0, Part::Moving { points }));
        Some(true)
    }

    /// `None` for a subframe that can't be drawn.
    fn begin(
        renderer: &mut MandelbrotRenderer,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        frame: &Frame,
    ) -> Option<Stage> {
        renderer.drop_lattice();
        if frame.index > 0 {
            if !renderer.prepare_refinement(device, queue, frame) {
                return None;
            }
        } else if renderer.fit_anchor(device, frame) {
            return Some(Stage::Count);
        }
        // Tiles are cut as rows of 64 pixels.
        let tiles = Self::planes(renderer, frame).and_then(|planes| planes.tiles);
        Some(Stage::Iterate(Cut::new(tiles.map_or(frame.size, |tiles| (64, tiles)))))
    }

    fn planes<'a>(renderer: &'a MandelbrotRenderer, frame: &Frame) -> Option<&'a Planes> {
        match frame.index {
            0 => renderer.anchor.as_ref().map(|anchor| &anchor.planes),
            _ => renderer.scratch.as_ref(),
        }
    }

    /// The most pixels in a piece.
    fn most_pixels(&self, frame: &Frame) -> f64 {
        let timed = self.timed.as_ref();
        match timed.and_then(|(timed, ms)| View::of(frame).at_most(timed, *ms)) {
            Some(ms) if ms < SHORT_MS => f64::INFINITY,
            _ => LARGEST_WORK / frame.uniforms.max_iterations().max(1) as f64,
        }
    }

    /// Returns a callback for when the GPU has finished the submission.
    fn note(&mut self, pixels: f64, part: Part) -> impl FnOnce() + Send + use<> {
        let finished = Arc::new(OnceLock::new());
        let (clock, done) = (self.clock, Arc::clone(&finished));
        self.sent.push_back(Sent {
            at: clock(),
            finished,
            pixels,
            part,
        });
        move || {
            let _ = done.set(clock());
        }
    }

    /// Learns from what the GPU has finished how fast it is.
    fn take_finished(&mut self, renderer: &mut MandelbrotRenderer) {
        let (mut pixels, mut ms, mut full) = (0.0, 0.0, true);
        while let Some(&then) = self.sent.front().and_then(|sent| sent.finished.get()) {
            let sent = self.sent.pop_front().expect("just seen");
            // It may have waited for the ones before it.
            let took = then - sent.at.max(self.free_since);
            self.free_since = then;
            if sent.pixels > 0.0 {
                (pixels, ms) = (pixels + sent.pixels, ms + took);
            }
            match sent.part {
                Part::Plain { first, ends } => {
                    // The frame before may have been given up.
                    if first {
                        self.taken = 0.0;
                    }
                    self.taken += took;
                    if let Some(view) = ends {
                        renderer.exact_took((self.taken - REST_MS).max(0.0), view.size);
                        self.timed = Some((view, self.taken.max(1.0)));
                    }
                }
                Part::Moving { points } => {
                    if let Some(lattice) = &mut renderer.lattice {
                        lattice.took(points, took - REST_MS);
                    }
                }
                // A subframe has less to do than its plain frame, perhaps nothing.
                Part::Other => full = false,
            }
        }
        if pixels > 0.0 {
            let most = if full { f64::INFINITY } else { self.pixels };
            self.pixels = resized(self.pixels, pixels, ms).min(most);
        }
    }
}

/// How many pixels to give the GPU at a time, after `pixels` (meant to be
/// `asked`) took `ms`.
fn resized(asked: f64, pixels: f64, ms: f64) -> f64 {
    let in_time = pixels / ms.max(0.1) * PIECE_MS;
    // A sliver at the end of a row or frame is mostly overhead, so it only
    // counts against the size if it was slow.
    if in_time < asked && pixels < 0.5 * asked && ms <= PIECE_MS {
        return asked;
    }
    // Grow at most fourfold, since the next piece may be much slower.
    in_time.min(4.0 * asked).max(LEAST_PIXELS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColourParams;
    use crate::testing::{gpu, resources, seahorse};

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
        // Many pieces are capped at much less than the GPU has time for.
        assert_eq!(resized(1e5, 1e4, 1.0), 4e5);
    }

    #[test]
    fn a_frame_like_the_last_is_known_to_be_as_short() {
        let mut m = seahorse(1e-12, 640, 360, 200_000);
        let view = |m: &rsfractal_mandelbrot::mandelbrot::Mandelbrot| View::of(&Frame::of(m, ColourParams::of(m), 0));
        let timed = view(&m);
        assert_eq!(timed.at_most(&timed, 10.0), Some(10.0));
        m.zoom_toward(0.5, 0.5, 0.5);
        m.max_iterations *= 2;
        let slower = view(&m).at_most(&timed, 10.0).expect("all of it was seen");
        assert!((slower - 80.0).abs() < 1e-6, "{slower}");
        m.pan(1000.0, 0.0);
        assert_eq!(view(&m).at_most(&timed, 10.0), None, "the rest may be inside");
        m.pan(-1000.0, 0.0);
        m.shading.relief = true;
        assert_eq!(view(&m).at_most(&timed, 10.0), None);
    }

    /// Moving frames are short, but a slow GPU must not get more and more of them.
    #[test]
    fn a_page_leaves_moving_frames_out_that_the_gpu_has_no_time_for() {
        let (device, queue) = gpu();
        let mut resources = resources(&device, &queue);
        let mut m = seahorse(1e-3, 96, 64, 2000);
        assert!(resources.renderer.sync(&device, &queue, &m));
        resources.put(Frame::of(&m, ColourParams::of(&m), 0));
        resources.drawn(&device, &queue);
        let mut pieces = Pieces::new(|| 0.0);
        let mut next = |pieces: &mut Pieces| {
            m.zoom_toward(0.4, 0.6, 0.96);
            let frame = Frame::of(&m, ColourParams::of(&m), 0).moving(&m);
            pieces.advance(&mut resources.renderer, (&device, &queue), &frame)
        };
        let first = pieces.note(0.0, Part::Other);
        assert!(next(&mut pieces));
        let second = pieces.note(0.0, Part::Other);
        assert!(!next(&mut pieces));
        first();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert!(next(&mut pieces), "only one is left");
        second();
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
