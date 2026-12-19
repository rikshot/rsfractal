//! A render apart from the page: the view the UI thread edits, the job that
//! renders it on the thread pool, and the queue that keeps one render in
//! flight. Plain Rust, so it is tested natively.

use rsfractal_mandelbrot::antialias::Refinement;
use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::flight::Flight;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PIXEL_CENTRE, ReferenceUpdate};

use crate::geometry::Geometry;

/// The largest frame a still view is anti-aliased at, in pixels: a little over
/// 4K UHD. The sums take twelve bytes a pixel and the subframe four more, in a
/// heap of a gigabyte that an 8K frame already takes an eighth of; past this
/// the frame stays plain rather than risk the renderer running out.
const MAX_REFINED_AREA: usize = 1 << 23;

/// The view as the UI thread holds it.
///
/// The native viewer brings the perturbation state up to date on its UI thread
/// before every frame. The page's UI thread cannot: a reference search runs for
/// up to seconds, and the browser forbids the UI thread from blocking on the
/// pool it would run on. So the update is split. Every edit brings the
/// high-precision centre up to date at once, which is all the next move needs
/// to land exactly; the reference is left to the render, which hands back the
/// one it used, and what its search found out, so that the next render starts
/// from it rather than searching again.
///
/// It also says what the next render is to draw ([`Self::due`]): a plain frame
/// of a changed view; the benchmark flight's next step, which runs on the pool
/// with the render, since its steering searches for references too; or the
/// next anti-aliased subframe of a view that holds still.
pub struct View {
    mandelbrot: Mandelbrot,
    /// Bumped whenever the reference is dropped on purpose, so a render that
    /// started before cannot hand the dropped one back: see
    /// [`Self::new_epoch`].
    epoch: u64,
    /// Bumped by every change to what a frame of the view shows.
    version: u64,
    /// The version of the view the frame on show was drawn from, and how many
    /// subframes are averaged into it: one for a plain frame.
    shown: Option<(u64, usize)>,
    /// The frame on show's sums, kept from one subframe to the next and from
    /// one view to the next; away while a render refines the frame.
    refinement: Refinement,
    /// While a pointer is down: a change is likely on its way, and a subframe
    /// started now would hold its frame up.
    held: bool,
    flying: Flying,
    /// The flight's readout: from when it set off until the view changes,
    /// so the score stays to be read once the flight is stopped.
    benchmark: Option<Benchmark>,
    /// The render last started, to be stopped if it is no longer wanted.
    started: Option<Started>,
}

/// A render started, as the view keeps it.
struct Started {
    cancel: Cancel,
    /// Whether it draws a subframe, which any change makes worthless.
    subframe: bool,
}

/// The benchmark flight, as the view holds it.
enum Flying {
    No,
    /// Waiting for its next step.
    Here(Box<Flight>),
    /// A render has it, to take its next step.
    Away,
}

/// What the benchmark flight has done: the steps flown, the page's time for
/// them, and what the last step's probe saw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Benchmark {
    /// When it set off, and when its last frame landed, by [`now`].
    started: f64,
    landed: f64,
    pub frames: u64,
    /// The last probe's escape count near the top of what escaped.
    pub deepest: usize,
    /// The last probe's share of samples at the cap. A probe with nothing
    /// escaping is all of it at the cap.
    pub capped: f64,
}

impl Benchmark {
    fn new(now: f64) -> Self {
        Self {
            started: now,
            landed: now,
            frames: 0,
            deepest: 0,
            capped: 0.0,
        }
    }

    /// From setting off to the last frame.
    pub fn seconds(&self) -> f64 {
        (self.landed - self.started).max(0.0) / 1e3
    }

    /// The benchmark's score: frames flown per second, on average.
    pub fn rate(&self) -> f64 {
        self.frames as f64 / self.seconds().max(1e-3)
    }

    fn landed(&mut self, flight: &Flight, now: f64) {
        self.frames = flight.frames();
        self.landed = now;
        (self.deepest, self.capped) = flight.readout();
    }
}

impl View {
    pub fn new(mandelbrot: Mandelbrot) -> Self {
        let mut view = Self {
            mandelbrot,
            epoch: 0,
            version: 0,
            shown: None,
            refinement: Refinement::default(),
            held: false,
            flying: Flying::No,
            benchmark: None,
            started: None,
        };
        view.edit(|_| {});
        view
    }

    pub fn mandelbrot(&self) -> &Mandelbrot {
        &self.mandelbrot
    }

    /// Changes the view. Every change goes through here, so the centre is
    /// always as precise as the depth needs before the next one.
    pub fn edit(&mut self, edit: impl FnOnce(&mut Mandelbrot)) {
        self.change();
        edit(&mut self.mandelbrot);
        self.mandelbrot.update_high_precision_position();
    }

    /// What every change does besides: a plain frame of the view is due, and
    /// the benchmark is over. A view changed by hand is off the flight's
    /// route, and what the flight's render in progress hands back — its view
    /// and its reference — is not taken up.
    fn change(&mut self) {
        self.redraw();
        self.benchmark = None;
        if self.flying() {
            self.flying = Flying::No;
            self.new_epoch();
        }
    }

    /// Gives up the reference: what the render in progress hands back is
    /// not taken up, and the render stops. Its frame, of the view as it was,
    /// would only hold up the next, and its search could hold up the pool
    /// for seconds at depth.
    fn new_epoch(&mut self) {
        self.epoch += 1;
        if let Some(started) = &self.started {
            started.cancel.cancel();
        }
    }

    /// Makes a plain frame of the view due, in place of the frame on show, and
    /// stops the render in progress if it draws a subframe, which averages
    /// into that frame, and would keep the plain one waiting for up to a
    /// frame's render. A plain frame runs on: in a run of changes, it is what
    /// keeps the frames coming.
    fn redraw(&mut self) {
        self.version += 1;
        if let Some(started) = self.started.as_ref().filter(|started| started.subframe) {
            started.cancel.cancel();
        }
    }

    /// Draws the view at a new size, as the page or the panel asks. Not an
    /// edit: a flight flies on, its view drawn at the new size.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.redraw();
        self.mandelbrot.set_resolution(width, height);
        self.mandelbrot.update_high_precision_position();
    }

    /// Makes the next render search for a reference rather than reuse the
    /// last: for a change that leaves it valid but badly placed, as a turn of
    /// the view does.
    pub fn replace_reference(&mut self) {
        self.change();
        self.mandelbrot.replace_reference();
        self.new_epoch();
    }

    /// Replaces the view with `mandelbrot`, a link's or a file's, drawn at the
    /// page's size: the half-width is kept, the half-height follows the page.
    pub fn load(&mut self, mut mandelbrot: Mandelbrot) {
        mandelbrot.set_resolution(self.mandelbrot.width, self.mandelbrot.height);
        self.edit(|m| *m = mandelbrot);
        self.new_epoch();
    }

    /// Back to the default view, keeping the settings.
    pub fn reset(&mut self) {
        self.edit(Mandelbrot::reset_view);
        self.new_epoch();
    }

    /// Sets off on the benchmark flight, from the default view, so that a
    /// run is reproducible: the view follows the flight's own from its first
    /// frame.
    pub fn start_flight(&mut self) {
        self.reset();
        self.flying = Flying::Here(Box::new(Flight::new()));
        self.benchmark = Some(Benchmark::new(now()));
    }

    /// Stops the flight where it is: the view stays on the last frame flown,
    /// and its readout stays until the view changes.
    pub fn stop_flight(&mut self) {
        self.flying = Flying::No;
    }

    pub fn flying(&self) -> bool {
        !matches!(self.flying, Flying::No)
    }

    /// The flight's readout, from when it sets off until the view changes.
    pub fn benchmark(&self) -> Option<Benchmark> {
        self.benchmark
    }

    /// Turns anti-aliasing on or off. Not a change of the view: turned on,
    /// the plain frame on show is its first subframe; turned off, an averaged
    /// one is drawn again plain.
    pub fn set_antialiasing(&mut self, on: bool) {
        self.mandelbrot.antialiasing = on;
        if !on && self.shown.is_some_and(|(_, subframes)| subframes > 1) {
            self.version += 1;
        }
    }

    /// Sets the samples an anti-aliased view averages. Not a change of the
    /// view either: more carries on from the subframes drawn, fewer stops.
    pub fn set_samples(&mut self, samples: usize) {
        self.mandelbrot.samples = samples;
    }

    /// Changes how the view is coloured — the colouring, its mapping and
    /// palette, the shading, the stripes — but not where it is or what it
    /// iterates: a plain frame is due, and a subframe under way of the old
    /// colours stops, while a flight flies on, its readout with it, and the
    /// reference stays, as none of these reach the orbit.
    pub fn restyle(&mut self, restyle: impl FnOnce(&mut Mandelbrot)) {
        self.redraw();
        restyle(&mut self.mandelbrot);
    }

    /// Holds the refinement while a pointer is down, or lets it go on.
    pub fn hold(&mut self, held: bool) {
        self.held = held;
    }

    /// Whether the view wants a render: a plain frame of a view changed
    /// since the frame on show, the flight's next step, or a subframe more.
    pub fn due(&self) -> bool {
        matches!(self.flying, Flying::Here(_)) || !self.current() || self.refines()
    }

    /// Whether the frame on show is of the view as it is.
    fn current(&self) -> bool {
        self.shown.is_some_and(|(version, _)| version == self.version)
    }

    /// Whether the next render is a subframe: the view holds still, its frame
    /// on show is of it, and it has fewer subframes than it asks for.
    fn refines(&self) -> bool {
        let m = &self.mandelbrot;
        self.refinable()
            && !self.held
            && !self.flying()
            && self.current()
            && self.shown.is_some_and(|(_, subframes)| subframes < m.samples)
    }

    /// Whether the view is refined at all, once it holds still.
    fn refinable(&self) -> bool {
        let m = &self.mandelbrot;
        m.antialiasing && m.width * m.height <= MAX_REFINED_AREA
    }

    /// The render [`Self::due`] asks for, into `pixels` — the buffer the last
    /// frame came back in, so a run of renders reuses one allocation, and so
    /// a subframe is averaged with the frame it holds.
    pub fn job(&mut self, pixels: Vec<u8>) -> Job {
        if !self.refinable() {
            // Its buffers are four times the frame's own size, in a heap of a
            // gigabyte, and no subframe is coming to use them.
            self.refinement = Refinement::default();
        }
        let size = self.mandelbrot.width * self.mandelbrot.height * 4;
        let work = match std::mem::replace(&mut self.flying, Flying::No) {
            Flying::Here(flight) => {
                self.flying = Flying::Away;
                Work::Flight { flight, alive: true }
            }
            flying => {
                self.flying = flying;
                if self.refines() && pixels.len() == size {
                    let mut refinement = std::mem::take(&mut self.refinement);
                    if self.shown.is_some_and(|(_, subframes)| subframes == 1) {
                        refinement.restart();
                    }
                    Work::Subframe(refinement)
                } else {
                    Work::Plain
                }
            }
        };
        let cancel = Cancel::new();
        self.started = Some(Started {
            cancel: cancel.clone(),
            subframe: matches!(work, Work::Subframe(_)),
        });
        Job {
            mandelbrot: self.mandelbrot.clone(),
            epoch: self.epoch,
            version: self.version,
            pixels,
            work,
            cancel,
        }
    }

    /// Takes up what a finished render brought back: the reference it
    /// settled on and what its search found out, unless the view has dropped
    /// its reference since that render started; the flight, which flies on
    /// from the view it flew to; the sums of a subframe. True when the view
    /// moved or its flight's readout did, which the panel shows. A frame
    /// given up is not on show: the one before it stays.
    pub fn adopt(&mut self, frame: &mut Frame) -> bool {
        let taken = frame.epoch == self.epoch;
        if taken && let Some(reference) = frame.reference.take() {
            self.mandelbrot.adopt_reference(reference);
        }
        let mut shown = Some((frame.version, 1));
        let mut moved = false;
        match std::mem::replace(&mut frame.work, Work::Plain) {
            Work::Plain => {}
            Work::Subframe(refinement) => {
                // Anti-aliasing turned off while it was drawn: the plain
                // frame is due again.
                shown = self
                    .mandelbrot
                    .antialiasing
                    .then_some((frame.version, refinement.samples()));
                self.refinement = refinement;
            }
            Work::Flight { flight, alive } => {
                // Unless the view changed meanwhile, it is now the view the
                // frame shows. A change other than a new size ended the
                // flight; with a new size, the next step catches up.
                if taken && frame.version == self.version {
                    self.mandelbrot.follow(flight.steering());
                    self.mandelbrot.update_high_precision_position();
                }
                if taken && let Some(benchmark) = &mut self.benchmark {
                    benchmark.landed(&flight, now());
                }
                if let Flying::Away = self.flying {
                    self.flying = if alive { Flying::Here(flight) } else { Flying::No };
                }
                moved = taken;
            }
        }
        if !frame.aborted {
            self.shown = shown;
        }
        moved
    }
}

/// A render waiting to run on the pool.
pub struct Job {
    mandelbrot: Mandelbrot,
    epoch: u64,
    version: u64,
    pixels: Vec<u8>,
    work: Work,
    /// Set by the view once the render is no longer wanted.
    cancel: Cancel,
}

/// What a render draws besides a plain frame, carried there and back.
enum Work {
    Plain,
    /// A step of the flight first. `alive` is whether it flies on past the
    /// step.
    Flight {
        flight: Box<Flight>,
        alive: bool,
    },
    /// The next subframe of the frame `pixels` holds.
    Subframe(Refinement),
}

/// What a render made: the image, and what the page needs to know about it.
pub struct Frame {
    /// RGBA, `geometry.width × geometry.height`.
    pub pixels: Vec<u8>,
    pub geometry: Geometry,
    pub stats: Stats,
    /// Given up part way, for a change the view made meanwhile: `pixels` is
    /// only a buffer to draw the next into, and nothing else is to be shown.
    pub aborted: bool,
    reference: Option<ReferenceUpdate>,
    epoch: u64,
    version: u64,
    work: Work,
}

/// The status line's account of a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub millis: f64,
    /// The reference's escape iteration and its table's depth, when the frame
    /// was drawn by perturbation.
    pub perturbation: Option<(usize, usize)>,
    /// Subframes averaged into the frame: one for a plain frame.
    pub samples: usize,
}

/// The frame on the canvas.
#[derive(Clone)]
pub struct Shown {
    pub geometry: Geometry,
    pub stats: Stats,
}

impl Shown {
    /// The status line's account of it.
    pub fn describe(&self) -> String {
        let path = match self.stats.perturbation {
            Some((orbit, levels)) => format!("perturbation: orbit of {orbit}, {levels} BLA levels"),
            None => "direct".to_string(),
        };
        format!(
            "{} × {} in {:.0} ms, {path}",
            self.geometry.width, self.geometry.height, self.stats.millis
        )
    }
}

impl Job {
    /// Takes the flight's step, if it has one, then brings the perturbation
    /// state up to date and renders. Runs on a pool thread: all three fan out
    /// across the pool. The flight's step, the search and the render stop
    /// part way once the view cancels them, and the frame comes back
    /// [`Frame::aborted`].
    pub fn run(self) -> Frame {
        let started = now();
        let Self {
            mut mandelbrot,
            epoch,
            version,
            mut pixels,
            mut work,
            cancel,
        } = self;
        let stepped = match &mut work {
            Work::Flight { flight, alive } => flight
                .advance_cancellable(&mut mandelbrot, Some(&cancel))
                .map(|flies_on| *alive = flies_on),
            _ => Ok(()),
        };
        let drawn = stepped
            .and_then(|()| mandelbrot.update_perturbation_state_cancellable(Some(&cancel)))
            .and_then(|()| {
                // Every pixel is written, so a reused buffer of the same size
                // is not cleared first.
                pixels.resize(mandelbrot.width * mandelbrot.height * 4, 0);
                match &mut work {
                    Work::Subframe(refinement) => refinement.refine(&mandelbrot, &mut pixels, Some(&cancel)),
                    _ => mandelbrot.render_cancellable(&mut pixels, PIXEL_CENTRE, Some(&cancel)),
                }
            });
        let samples = match &work {
            Work::Subframe(refinement) => refinement.samples(),
            _ => 1,
        };
        let reference = drawn.ok().and_then(|()| mandelbrot.reference_update());
        Frame {
            pixels,
            geometry: Geometry::of(&mandelbrot),
            stats: Stats {
                millis: now() - started,
                perturbation: reference
                    .as_ref()
                    .map(|update| (update.orbit().escape_iteration(), update.orbit().bla.levels())),
                samples,
            },
            aborted: drawn.is_err(),
            reference,
            epoch,
            version,
            work,
        }
    }
}

/// Milliseconds since some fixed point. `Instant` panics on wasm32, where the
/// clock is the browser's.
#[cfg(target_arch = "wasm32")]
fn now() -> f64 {
    js_sys::Date::now()
}

#[cfg(not(target_arch = "wasm32"))]
fn now() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1e3)
}

/// One render in flight at a time.
///
/// Renders started side by side split the pool between them and finish in any
/// order, so an older frame can land over a newer one; and every input event
/// changes the view, far faster than a render completes. So a change made
/// while a render runs waits for it, and the render that follows draws the
/// view as it is by then ([`View::due`]): whatever happened in between costs
/// one render.
#[derive(Default)]
pub struct Queue {
    ready: bool,
    running: bool,
}

impl Queue {
    /// The pool has started: until then nothing starts, as a job spawned
    /// before would be dropped and its frame would never come.
    pub fn ready(&mut self) {
        self.ready = true;
    }

    /// Whether a render the view has `due` starts now: not before the pool
    /// is up, nor beside another.
    pub fn start(&mut self, due: bool) -> bool {
        let start = self.ready && due && !self.running;
        self.running |= start;
        start
    }

    /// The running render finished.
    pub fn finish(&mut self) {
        self.running = false;
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rsfractal_mandelbrot::mandelbrot::MIN_ZOOM;
    use rsfractal_mandelbrot::perturbation::ReferenceOrbit;
    use rsfractal_mandelbrot::vector::Vector;

    use super::*;

    /// The reference a frame was drawn with, before [`View::adopt`] takes it.
    fn orbit(frame: &Frame) -> Arc<ReferenceOrbit> {
        frame.reference.as_ref().expect("drawn by perturbation").orbit().clone()
    }

    /// The view's next render, run and taken up as the page does, into the
    /// buffer the last one came back in.
    fn land(view: &mut View, pixels: Vec<u8>) -> Frame {
        let mut frame = view.job(pixels).run();
        view.adopt(&mut frame);
        frame
    }

    #[test]
    fn the_queue_runs_one_render_at_a_time() {
        let mut queue = Queue::default();
        assert!(!queue.start(true), "nothing starts before the pool is up");
        queue.ready();
        assert!(!queue.start(false), "nor with nothing due");
        assert!(queue.start(true));
        assert!(!queue.start(true), "nor beside another");
        queue.finish();
        assert!(queue.start(true));
    }

    /// Changes made while a render runs are drawn by one render after it,
    /// of the view as it is by then; and with nothing more to draw, nothing
    /// more is due.
    #[test]
    fn changes_during_a_render_cost_one_more() {
        let mut view = View::new(seahorse(300));
        view.set_antialiasing(false);
        assert!(view.due(), "the first frame");
        let running = view.job(Vec::new());
        for _ in 0..3 {
            view.edit(|m| m.pan(2.0, 1.0));
        }
        let mut first = running.run();
        view.adopt(&mut first);
        assert!(view.due());
        let second = land(&mut view, first.pixels);
        assert_eq!(second.geometry.width, 64);
        assert!(!view.due(), "the frame on show is of the view");
    }

    /// A small view of Seahorse Valley, at the default zoom.
    fn seahorse(max_iterations: usize) -> Mandelbrot {
        let mut m = Mandelbrot::default();
        m.max_iterations = max_iterations;
        m.set_resolution(64, 36);
        (m.position.x, m.position.y) = (-0.743_643_9, 0.131_825_9);
        m
    }

    /// Twelve clicks on the middle of [`seahorse`]: 1e-7, which only
    /// perturbation can draw.
    fn deep_view() -> View {
        let mut view = View::new(seahorse(2000));
        for _ in 0..12 {
            view.edit(|m| m.zoom(32.0, 18.0, 0.25));
        }
        view
    }

    /// The page's version of the native viewer's frame loop, with the moves on
    /// one thread and the reference on another. The centre must still come out
    /// exactly where the native loop puts it, which brings the whole
    /// perturbation state up to date between every two moves.
    #[test]
    fn moves_land_where_the_native_loop_lands_them() {
        let mut view = View::new(seahorse(300));
        let mut native = view.mandelbrot().clone();
        let mut unprepared = native.clone();
        // Off-centre, as a click mostly is, so every one moves the centre.
        let click = |m: &mut Mandelbrot| m.zoom(20.0, 12.0, 0.25);
        for _ in 0..24 {
            view.edit(click);
            click(&mut native);
            native.update_perturbation_state();
            click(&mut unprepared);
        }
        let exact = view.mandelbrot().high_precision_position.clone();
        assert!(exact.is_some());
        assert_eq!(exact, native.high_precision_position);
        // And the UI thread never searched for a reference to get there.
        assert!(view.mandelbrot().active_orbit().is_none());

        // The page used to move the view without ever making the centre
        // exact, leaving every click past 1e-7 to land on f32's grid.
        let exact = Geometry::of(view.mandelbrot());
        let rounded = Geometry::of(&unprepared);
        let shift = crate::geometry::pixel_map(&rounded, &exact).apply((32.0, 18.0));
        assert!((shift.0 - 32.0).abs() > 1e6, "{shift:?}");
    }

    #[test]
    fn a_deep_view_renders_by_perturbation_and_reuses_its_reference() {
        let mut view = deep_view();
        let mut first = view.job(Vec::new()).run();
        assert_eq!(first.pixels.len(), 64 * 36 * 4);
        assert!(first.stats.perturbation.is_some(), "a view at 1e-7 needs perturbation");
        let used = orbit(&first);
        view.adopt(&mut first);

        // A pan of a few pixels keeps the reference: no new search, and the
        // pixel buffer goes round again.
        view.edit(|m| m.pan(3.0, -2.0));
        let buffer = first.pixels.as_ptr();
        let second = view.job(first.pixels).run();
        assert_eq!(second.pixels.as_ptr(), buffer);
        assert!(Arc::ptr_eq(&used.values, &orbit(&second).values));
    }

    /// A budget raised over a view that has not moved carries the reference's
    /// orbit on rather than searching again, which at depth is the difference
    /// between seconds and a blink: the job hands back what its search found
    /// out with the orbit, and the view keeps both.
    #[test]
    fn a_raised_budget_over_a_still_view_carries_the_orbit_on() {
        // Seahorse Valley at 1e-8, where nothing in the frame lives to 4000,
        // so the search settles on the longest-lived candidate.
        let valley = || {
            let mut m = seahorse(4000);
            m.set_zoom(1e-8);
            let (re, im) = (-0.743_643_887_037_151, 0.131_825_904_205_330);
            m.high_precision_position = Some(rsfractal_mandelbrot::perturbation::complex_from_f64(re, im, 128));
            View::new(m)
        };
        let mut view = valley();
        let mut first = view.job(Vec::new()).run();
        let searched = orbit(&first);
        // Escaped, so carried on it is the orbit it was, values and all.
        assert!(searched.escape_iteration() < 4000, "{}", searched.escape_iteration());
        view.adopt(&mut first);
        view.edit(|m| m.max_iterations = 16000);
        let raised = view.job(first.pixels).run();
        assert!(Arc::ptr_eq(&searched.values, &orbit(&raised).values));

        // Handed the orbit alone, as the page once did, it searched again.
        let mut forgetful = valley();
        forgetful.mandelbrot.offer_reference(&searched);
        forgetful.edit(|m| m.max_iterations = 16000);
        let again = forgetful.job(Vec::new()).run();
        assert!(!Arc::ptr_eq(&searched.values, &orbit(&again).values));
    }

    /// A reference dropped on purpose — here by a turn of the view — is not
    /// brought back by a render that started before it was dropped: one
    /// still running gives up, and one that had finished is not taken up.
    #[test]
    fn a_dropped_reference_stays_dropped() {
        let mut view = deep_view();
        let mut finished = view.job(Vec::new()).run();
        let running = view.job(Vec::new());
        view.edit(|m| m.rotation = 1.0);
        view.replace_reference();
        let mut stale = running.run();
        assert!(stale.aborted && stale.reference.is_none());
        view.adopt(&mut stale);
        let dropped = orbit(&finished);
        view.adopt(&mut finished);
        let mut fresh = view.job(Vec::new()).run();
        let replaced = orbit(&fresh);
        assert!(!Arc::ptr_eq(&dropped, &replaced));

        // Without the drop, it would have been taken up.
        view.adopt(&mut fresh);
        let again = view.job(Vec::new()).run();
        assert!(Arc::ptr_eq(&replaced, &orbit(&again)));
    }

    /// A new bailout is drawn from a reference computed to it, though a render
    /// to the old one was under way and hands its reference back.
    #[test]
    fn a_new_bailout_takes_a_new_reference() {
        let mut view = deep_view();
        let running = view.job(Vec::new());
        view.edit(|m| m.bailout = 1e6);
        let mut landed = running.run();
        assert!(!landed.aborted);
        let old = orbit(&landed);
        view.adopt(&mut landed);
        let fresh = orbit(&view.job(Vec::new()).run());
        assert!(!Arc::ptr_eq(&old.values, &fresh.values));
    }

    /// A loaded view is drawn at the page's size, from a reference of its own:
    /// a render that started on the old view cannot hand its reference over.
    #[test]
    fn a_loaded_view_takes_the_page_size_and_its_own_reference() {
        let mut view = deep_view();
        let mut stale = view.job(Vec::new()).run();
        let mut loaded = seahorse(500);
        loaded.set_resolution(640, 360);
        loaded.zoom.x = 1e-9;
        loaded.high_precision_position = Some(rsfractal_mandelbrot::perturbation::complex_from_f64(-0.75, 0.1, 128));
        loaded.sanitize();
        view.load(loaded);
        let m = view.mandelbrot();
        assert_eq!((m.width, m.height, m.zoom.x), (64, 36, 1e-9));
        assert!((m.zoom.y - 1e-9 * 36.0 / 64.0).abs() < 1e-24);
        let old = orbit(&stale);
        view.adopt(&mut stale);
        let fresh = view.job(Vec::new()).run();
        assert!(!Arc::ptr_eq(&old, &orbit(&fresh)));
        assert_eq!(fresh.pixels.len(), 64 * 36 * 4);
    }

    #[test]
    fn the_status_line_says_how_the_frame_was_drawn() {
        let mut view = View::new(seahorse(300));
        let frame = view.job(Vec::new()).run();
        assert_eq!(frame.stats.samples, 1);
        let mut shown = Shown {
            geometry: frame.geometry,
            stats: Stats {
                millis: 12.4,
                perturbation: None,
                samples: 1,
            },
        };
        assert_eq!(shown.describe(), "64 × 36 in 12 ms, direct");
        shown.stats.perturbation = Some((1234, 9));
        assert_eq!(
            shown.describe(),
            "64 × 36 in 12 ms, perturbation: orbit of 1234, 9 BLA levels"
        );
    }

    #[test]
    fn reset_returns_to_the_default_view_and_keeps_the_settings() {
        let mut view = deep_view();
        view.edit(|m| m.max_iterations = 5000);
        let mut deep = view.job(Vec::new()).run();
        view.reset();
        view.adopt(&mut deep);
        let m = view.mandelbrot();
        assert_eq!((m.zoom.x, m.max_iterations, m.width), (2.0, 5000, 64));
        assert!(m.high_precision_position.is_none());
        let home = view.job(Vec::new()).run();
        assert!(home.stats.perturbation.is_none());
        assert!(home.stats.millis >= 0.0);
    }

    /// A still view is refined a subframe a render up to its sample count,
    /// into the image the library's own anti-aliased render draws, to the
    /// bit — directly and by perturbation.
    #[test]
    fn a_still_view_is_refined_into_its_antialiased_image() {
        for mut view in [View::new(seahorse(300)), deep_view()] {
            view.set_samples(4);
            let mut pixels = Vec::new();
            let mut counts = Vec::new();
            while view.due() {
                let frame = land(&mut view, pixels);
                counts.push(frame.stats.samples);
                pixels = frame.pixels;
            }
            assert_eq!(counts, [1, 2, 3, 4]);
            let mut m = view.mandelbrot().clone();
            m.update_perturbation_state();
            let mut expected = vec![0; pixels.len()];
            m.render_antialiased(&mut expected, 4);
            assert!(pixels == expected);

            // More samples carry on from those drawn; fewer stop.
            view.set_samples(6);
            assert_eq!(land(&mut view, pixels).stats.samples, 5);
            view.set_samples(2);
            assert!(!view.due());
        }
    }

    /// The first frame after a change is the plain one, drawn as soon as
    /// ever: a subframe that was running when it came, or a new size, gives
    /// up, and the frame on show stays until the plain one lands. A plain
    /// frame running when a change comes is drawn, and shown.
    #[test]
    fn a_change_starts_again_from_the_plain_frame() {
        let mut view = View::new(seahorse(300));
        let first = land(&mut view, Vec::new());
        let second = land(&mut view, first.pixels);
        assert_eq!(second.stats.samples, 2);
        view.edit(|m| m.pan(1.0, 0.0));
        let third = land(&mut view, second.pixels);
        assert_eq!(third.stats.samples, 1);

        let on_show = third.pixels.clone();
        let running = view.job(third.pixels);
        assert!(matches!(running.work, Work::Subframe(_)));
        view.edit(|m| m.pan(1.0, 0.0));
        let mut stale = running.run();
        assert!(stale.aborted && stale.pixels == on_show);
        let shown = view.shown;
        view.adopt(&mut stale);
        assert_eq!(view.shown, shown);
        let running = view.job(stale.pixels);
        assert!(matches!(running.work, Work::Plain));
        view.edit(|m| m.pan(1.0, 0.0));
        let mut plain = running.run();
        assert!(!plain.aborted);
        view.adopt(&mut plain);
        assert_eq!(view.shown, Some((view.version - 1, 1)));

        let fourth = land(&mut view, plain.pixels);
        let running = view.job(fourth.pixels);
        assert!(matches!(running.work, Work::Subframe(_)));
        view.resize(48, 27);
        assert!(running.run().aborted);
    }

    /// A reset while a search runs for seconds — beside the cusp, where every
    /// candidate crawls for millions of steps — stops it within moments,
    /// rather than leave the reset view's frame waiting behind it.
    #[test]
    fn a_reset_stops_a_long_search() {
        use std::time::{Duration, Instant};

        let mut slow = seahorse(rsfractal_mandelbrot::mandelbrot::MAX_ITERATIONS);
        slow.set_zoom(1e-12);
        slow.high_precision_position = Some(rsfractal_mandelbrot::perturbation::complex_from_f64(
            0.25 + 1e-12,
            0.0,
            128,
        ));
        slow.sanitize();
        let mut view = View::new(slow);
        let job = view.job(Vec::new());
        let running = std::thread::spawn(move || job.run());
        std::thread::sleep(Duration::from_millis(20));
        view.reset();
        let reset = Instant::now();
        let mut frame = running.join().unwrap();
        assert!(frame.aborted, "the search was over in 20 ms");
        assert!(
            reset.elapsed() < Duration::from_secs(1),
            "{:?} after the reset",
            reset.elapsed()
        );
        view.adopt(&mut frame);
        assert!(view.due());
    }

    /// A pointer held down holds the refinement, since its change would wait
    /// behind a subframe; let go, it goes on. Turned off, an averaged frame
    /// is drawn again plain; turned on, the frame on show is the first
    /// subframe, and is not drawn again.
    #[test]
    fn the_refinement_waits_for_a_pointer_and_follows_the_toggle() {
        let mut view = View::new(seahorse(300));
        view.hold(true);
        let first = land(&mut view, Vec::new());
        assert!(!view.due());
        view.hold(false);
        assert!(view.due());
        let second = land(&mut view, first.pixels);
        assert_eq!(second.stats.samples, 2);

        view.set_antialiasing(false);
        assert!(view.due());
        let plain = land(&mut view, second.pixels);
        assert_eq!(plain.stats.samples, 1);
        assert_eq!(view.refinement.samples(), 0, "the sums are given back");
        assert!(!view.due());
        view.set_antialiasing(true);
        assert_eq!(land(&mut view, plain.pixels).stats.samples, 2);

        // Off with only the plain frame drawn: nothing to draw again, unless
        // a subframe was under way.
        let mut plain_only = View::new(seahorse(300));
        let plain = land(&mut plain_only, Vec::new());
        plain_only.set_antialiasing(false);
        assert!(!plain_only.due());
        plain_only.set_antialiasing(true);
        let running = plain_only.job(plain.pixels);
        plain_only.set_antialiasing(false);
        let mut averaged = running.run();
        assert_eq!(averaged.stats.samples, 2);
        plain_only.adopt(&mut averaged);
        assert!(plain_only.due());
        assert_eq!(land(&mut plain_only, averaged.pixels).stats.samples, 1);

        // A buffer that is not the frame on show is not averaged with.
        view.set_samples(8);
        assert!(matches!(view.job(Vec::new()).work, Work::Plain));
    }

    /// Past the largest frame refined, a still view stays plain, and the sums
    /// of the frames before it are given back.
    #[test]
    fn a_huge_frame_is_not_refined() {
        let mut view = View::new(seahorse(300));
        let first = land(&mut view, Vec::new());
        land(&mut view, first.pixels);
        assert_eq!(view.refinement.samples(), 2);
        for (width, height, refined) in [(4096, 2048, true), (4096, 2049, false)] {
            view.resize(width, height);
            view.shown = Some((view.version, 1));
            assert_eq!(view.due(), refined, "{width} × {height}");
        }
        view.job(Vec::new());
        assert_eq!(view.refinement.samples(), 0);
    }

    /// The flight steps on the pool with each render, and the view follows
    /// it: frame for frame where the library's flight takes a window of the
    /// same size, and reckoned by the readout.
    #[test]
    fn the_view_follows_the_flight_frame_for_frame() {
        let mut view = View::new(seahorse(300));
        view.edit(|m| m.zoom(10.0, 10.0, 0.25));
        view.start_flight();
        assert!(view.flying() && view.due());
        assert_eq!(view.benchmark().map(|b| b.frames), Some(0));
        let mut flight = Flight::new();
        let mut window = Mandelbrot::default();
        window.set_resolution(64, 36);
        let mut pixels = Vec::new();
        for frames in 1..=40 {
            let mut frame = view.job(pixels).run();
            assert!(flight.advance(&mut window));
            window.update_perturbation_state();
            assert!(view.adopt(&mut frame));
            let m = view.mandelbrot();
            assert_eq!(
                (m.position.x, m.position.y, m.zoom.x, m.max_iterations),
                (
                    window.position.x,
                    window.position.y,
                    window.zoom.x,
                    window.max_iterations
                )
            );
            assert_eq!(m.high_precision_position, window.high_precision_position);
            assert_eq!(frame.stats.samples, 1, "a flight's frames are plain");
            let benchmark = view.benchmark().unwrap();
            assert_eq!(benchmark.frames, frames);
            assert!(benchmark.rate() > 0.0);
            assert!(view.flying() && view.due());
            pixels = frame.pixels;
        }
    }

    /// Taking the wheel ends the flight, and the step its render was taking
    /// is not taken up: the view stays where the change put it.
    #[test]
    fn a_change_ends_the_flight_and_drops_its_step() {
        let mut view = View::new(seahorse(300));
        view.start_flight();
        let first = land(&mut view, Vec::new());
        let running = view.job(first.pixels);
        view.edit(|m| m.pan(3.0, 0.0));
        assert!(!view.flying() && view.benchmark().is_none());
        let panned = view.mandelbrot().position;
        let mut landed = running.run();
        assert!(landed.aborted);
        assert!(!view.adopt(&mut landed));
        assert_eq!(
            (view.mandelbrot().position.x, view.mandelbrot().position.y),
            (panned.x, panned.y)
        );
        assert!(!view.flying());
        assert!(matches!(view.job(landed.pixels).work, Work::Plain));
    }

    /// Stopped, the view stays on the last frame flown, its readout stays to
    /// be read, and the still view is refined.
    #[test]
    fn a_stopped_flight_leaves_the_view_where_it_flew() {
        let mut view = View::new(seahorse(300));
        view.start_flight();
        let first = land(&mut view, Vec::new());
        let running = view.job(first.pixels);
        view.stop_flight();
        assert!(!view.flying());
        let mut landed = running.run();
        assert!(view.adopt(&mut landed));
        let (mut flight, mut window) = (Flight::new(), view.mandelbrot().clone());
        for _ in 0..2 {
            flight.advance(&mut window);
        }
        assert_eq!(view.mandelbrot().zoom.x, window.zoom.x);
        assert_eq!(view.benchmark().map(|b| b.frames), Some(2));
        assert!(!view.flying() && view.due());
        assert!(matches!(view.job(landed.pixels).work, Work::Subframe(_)));
    }

    /// A flight at the deepest zoom there is ends with the frame it is on.
    #[test]
    fn a_flight_ends_at_the_deepest_zoom() {
        let mut view = View::new(seahorse(300));
        let mut floor = Mandelbrot::default();
        floor.position = Vector::new(0.5, 0.5);
        floor.set_zoom(MIN_ZOOM);
        view.flying = Flying::Here(Box::new(Flight::from_view(floor)));
        land(&mut view, Vec::new());
        assert!(!view.flying());
        assert_eq!(view.mandelbrot().zoom.x, MIN_ZOOM);
    }

    /// A new colouring is no reason to stop either: the flight flies on, frame
    /// for frame where it flies unrestyled, in the new colours from the next
    /// frame, and keeps its readout. The step in progress, of the old ones,
    /// is drawn but not taken up, as with a new size; the next catches up.
    #[test]
    fn a_flight_flies_on_in_new_colours() {
        let flown = |restyled: bool| {
            let mut view = View::new(seahorse(300));
            view.start_flight();
            let running = view.job(Vec::new());
            if restyled {
                view.restyle(|m| {
                    m.mapping = rsfractal_mandelbrot::mandelbrot::Mapping::Linear;
                    m.shading.relief = true;
                });
                assert!(view.flying() && view.benchmark().is_some());
            }
            let mut landed = running.run();
            assert!(!landed.aborted, "the flight's step is drawn");
            assert!(view.adopt(&mut landed));
            let behind = view.mandelbrot().zoom.x;
            let mut pixels = landed.pixels;
            for _ in 0..3 {
                pixels = land(&mut view, pixels).pixels;
            }
            assert!(view.flying() && view.due());
            let m = view.mandelbrot();
            let place = (m.position.x, m.position.y, m.zoom.x, m.max_iterations);
            (behind, place, view.benchmark().unwrap().frames, pixels)
        };
        let (plain, restyled) = (flown(false), flown(true));
        assert_eq!(restyled.0, 2.0, "the step in progress is not taken up");
        assert!(plain.0 < 2.0);
        assert_eq!((plain.1, plain.2), (restyled.1, restyled.2));
        assert_eq!(restyled.2, 4);
        assert!(plain.3 != restyled.3, "the frames are drawn in the new colours");

        // Still, a restyle is a frame of its own: a subframe under way of the
        // old colours gives up, and the refinement starts again from the
        // plain frame.
        let mut view = View::new(seahorse(300));
        let first = land(&mut view, Vec::new());
        let second = land(&mut view, first.pixels);
        assert_eq!(second.stats.samples, 2);
        let running = view.job(second.pixels);
        assert!(matches!(running.work, Work::Subframe(_)));
        view.restyle(|m| m.reverse = true);
        let mut stale = running.run();
        assert!(stale.aborted);
        view.adopt(&mut stale);
        assert!(view.due());
        assert_eq!(land(&mut view, stale.pixels).stats.samples, 1);
    }

    /// A new size is no reason to stop: the step in progress lands at the old
    /// size, and the next is drawn at the new one.
    #[test]
    fn a_flight_flies_on_at_a_new_size() {
        let mut view = View::new(seahorse(300));
        view.start_flight();
        let running = view.job(Vec::new());
        view.resize(48, 27);
        let mut landed = running.run();
        view.adopt(&mut landed);
        assert!(view.flying() && view.due());
        assert_eq!(view.mandelbrot().zoom.x, 2.0, "the step is drawn, not taken up");
        let next = land(&mut view, landed.pixels);
        assert_eq!((next.geometry.width, next.geometry.height), (48, 27));
        assert_eq!(view.benchmark().map(|b| b.frames), Some(2));
        assert!(view.mandelbrot().zoom.x < 2.0);
    }

    #[test]
    fn the_benchmark_scores_frames_per_second() {
        let mut benchmark = Benchmark::new(1000.0);
        assert_eq!((benchmark.seconds(), benchmark.rate()), (0.0, 0.0));
        let mut flight = Flight::new();
        flight.advance(&mut Mandelbrot::default());
        benchmark.landed(&flight, 3000.0);
        assert_eq!((benchmark.frames, benchmark.seconds(), benchmark.rate()), (1, 2.0, 0.5));
        assert!(benchmark.deepest > 0 && benchmark.capped < 1.0);
        // A frame with nothing escaping in the probe is all at the cap.
        let mut component = Mandelbrot::default();
        component.position = Vector::new(-0.1, 0.1);
        component.set_zoom(1e-4);
        let mut inside = Flight::from_view(component);
        inside.advance(&mut Mandelbrot::default());
        benchmark.landed(&inside, 3000.0);
        assert_eq!((benchmark.deepest, benchmark.capped), (0, 1.0));
    }
}
