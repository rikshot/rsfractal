//! The benchmark: an endless zoom that steers itself, flown on a view of its
//! own that a window follows.
//!
//! One implementation for everything that flies it — the GUI's benchmark and
//! its headless `--flight`, and the tools that replay the route — so a change
//! to the steering reaches all of them, and the route a tool reports is the
//! route the GUI flies.

use std::sync::{Arc, Weak};

use num_complex::Complex64;

use crate::cancel::{Cancel, Cancelled};
use crate::mandelbrot::{MIN_ZOOM, Mandelbrot, ViewProbe};
use crate::perturbation::OrbitValue;

/// Zoom applied per frame, rather than per second: the flight is a benchmark,
/// so every machine walks the identical sequence of views and the score is how
/// long that takes rather than how far it got.
const ZOOM_PER_FRAME: f64 = 0.96;

/// Samples per axis the steering looks at. Coarse on purpose — it runs on the
/// CPU every frame, and its job is only to say which way is downhill.
pub const PROBE_GRID: usize = 24;

/// Stiffness of the camera's follow, in radians per frame.
///
/// The aim tracks the probe's target through a critically damped second-order
/// filter rather than the exponential average this used to use. Both converge,
/// and neither is a gain — an aim pulled a fixed fraction of the way towards the
/// centre instead never reaches the boundary at all, and the view sinks into the
/// interior of whatever component it started in and stops there. The difference
/// is what they do at a step: an exponential average is fastest at the instant
/// the target moves, which is exactly the jolt the eye reads as shake, while a
/// critically damped filter starts and stops at zero speed.
///
/// It cannot be slow. Zooming towards the aim pushes everything else outwards by
/// `1/0.96`, so a target the aim has not caught recedes by 4% of its offset every
/// frame; the closed loop has to beat that or the camera never arrives and sinks
/// into the interior it started over. 0.35 leaves the loop converging at 16% a
/// frame — a six-frame settle, against the 24 frames a zoom decade takes.
const AIM_RESPONSE: f64 = 0.35;

/// Ceiling on how fast the aim may travel, in units of `zoom.x` per frame.
///
/// A backstop for the one thing the filter cannot smooth: a budget change
/// re-shuffles the whole score field at once, and the target can jump the width
/// of the patch. Comfortably above what the flight normally asks for — the aim
/// has to outrun a target receding at 4% of its offset per frame, at most 0.017
/// — so it binds only on those jumps.
const AIM_SPEED: f64 = 0.03;

/// Pixels across the square view the flight steers by, which the window only
/// follows.
///
/// Every decision the route depends on is made on this view rather than the
/// window's: the iteration budget, sized from its pixel spacing; the depth at
/// which perturbation switches on, which is a pixel spacing too; and the
/// reference the search picks and the BLA tables built around it, which depend
/// on the frame's extents. Made on the window's, any of them sends a wider or
/// taller window down a different route — perturbation alone switched on at
/// frame 258 in a 1040-pixel panel and frame 238 in a 2320-pixel one, and the
/// two flights parted there. Square, because the probe's patch is, and because
/// its half-diagonal bounds that of any landscape window, so the window can
/// usually draw with the steering's tables as they are.
pub const STEERING_SIZE: usize = 1920;

/// An endless steered zoom, and the renderer's stress test.
///
/// Rather than aiming at a fixed coordinate, each frame steers towards whatever
/// the view's own escape counts say is most finely structured. That keeps the
/// view on the boundary of the set, which has Hausdorff dimension two — so there
/// is structure at every scale and the flight never runs out of it, the way a
/// self-similar Misiurewicz point or a minibrot nucleus both do. It also needs
/// no magic constant: no hard-coded coordinate can outlast its own digits.
///
/// Everything it drives climbs on its own: iteration counts, precision bits, BLA
/// rebuilds, and — because the centre keeps moving — the reference search, which
/// a fixed target never exercises at all.
///
/// The path is a function of the frame number and nothing else. It starts from
/// the default view and flies a view of its own, [`STEERING_SIZE`] square, which
/// the window then follows at its own size — so the window it is displayed in
/// cannot alter it: the same build flies the same route on every machine, and a
/// run is the same run twice.
///
/// Holds no clock, so it runs wherever the library does, the web app's
/// threads included; a client that times the flight keeps its own.
#[derive(Clone)]
pub struct Flight {
    /// The view the flight steers by. Its own state, so its perturbation
    /// decisions are made for its frame and never for the window's.
    steering: Mandelbrot,
    /// The steering's reference last offered to the window, by its values, so
    /// each new one is offered once — a table rebuilt around the same orbit is
    /// not a new reference — and the window's own choice stands in between.
    /// Weak, so it keeps no orbit alive; and it holds on to the allocation, so
    /// a later orbit cannot land at the same address and pass for this one.
    offered: Weak<Vec<OrbitValue>>,
    /// Where the camera is aiming, as an offset from the view centre in units of
    /// `zoom.x`. Zooming towards it leaves it in place on screen and shrinks the
    /// offset and `zoom.x` by the same factor, so the number is unchanged from
    /// one frame to the next without needing to be re-derived.
    aim: Complex64,
    /// The aim's velocity, in the same units per frame. Carried because the
    /// follow is second-order: a filter with no memory of its own motion cannot
    /// arrive anywhere smoothly.
    velocity: Complex64,
    /// Frames steered.
    frames: u64,
    /// What the last frame's probe saw, for the readouts.
    last_probe: Option<ViewProbe>,
}

impl Default for Flight {
    fn default() -> Self {
        Self::new()
    }
}

impl Flight {
    /// The benchmark, from the default view.
    pub fn new() -> Self {
        Self::from_view(Mandelbrot::default())
    }

    /// A flight steered the same way from `view`, at [`STEERING_SIZE`]
    /// square. Not the benchmark's route, which starts from the default view.
    pub fn from_view(mut view: Mandelbrot) -> Self {
        view.set_resolution(STEERING_SIZE, STEERING_SIZE);
        Self {
            steering: view,
            offered: Weak::new(),
            aim: Complex64::ZERO,
            velocity: Complex64::ZERO,
            frames: 0,
            last_probe: None,
        }
    }

    /// The view the flight steers by: the route.
    pub fn steering(&self) -> &Mandelbrot {
        &self.steering
    }

    /// Where the camera is aiming, as an offset from the steering view's
    /// centre in units of its `zoom.x`.
    pub fn aim(&self) -> Complex64 {
        self.aim
    }

    /// Frames steered so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// What the last frame saw of the steering view: `None` before the first
    /// frame, and after one with nothing escaping in its patch — all of it at
    /// the cap.
    pub fn last_probe(&self) -> Option<&ViewProbe> {
        self.last_probe.as_ref()
    }

    /// The last frame's probe as a readout shows it: how deep its samples
    /// escape, and the share still at the cap. With no probe, nothing escaped.
    pub fn readout(&self) -> (usize, f64) {
        self.last_probe().map_or((0, 1.0), |probe| (probe.deep, probe.capped))
    }

    /// One frame: steer the flight's own view, then have `window` follow it.
    /// Returns false once the view has gone as deep as f64 reaches.
    ///
    /// Reads nothing about the window — not its size, not its aspect — so the
    /// same frame number is the same view on every machine, which is the whole
    /// point of a benchmark.
    ///
    /// The frame is [`Self::probe`], [`Self::steer`],
    /// [`Self::update_perturbation_state`] and [`Self::lead`], in that order;
    /// they are public so a profiler can time them one by one.
    pub fn advance(&mut self, window: &mut Mandelbrot) -> bool {
        self.advance_cancellable(window, None).expect("nothing cancels it")
    }

    /// [`Self::advance`], with the steering view's reference work given up
    /// once `cancel` is set, as
    /// [`Mandelbrot::update_perturbation_state_cancellable`] gives it up: at
    /// depth a step's search runs for as long as a frame, and a flight the
    /// web app has been told to stop need not wait for it. Cancelled, the
    /// step is left part way, the window not led, and the flight is not to
    /// be flown on: from a step left part way it would leave the route.
    pub fn advance_cancellable(&mut self, window: &mut Mandelbrot, cancel: Option<&Cancel>) -> Result<bool, Cancelled> {
        // At the floor whatever it shows: backing out of a view with nothing to
        // steer by would only come back down to it.
        let alive = self.steering.zoom.x > MIN_ZOOM && {
            let probe = self.probe();
            self.steer(probe)
        };
        // `Self::update_perturbation_state`, given up once `cancel` is set.
        self.steering.update_perturbation_state_cancellable(cancel)?;
        self.lead(window);
        Ok(alive)
    }

    /// The steering view's structure, sampled on a [`PROBE_GRID`] lattice
    /// about the aim: what [`Self::steer`] steers by.
    pub fn probe(&self) -> Option<ViewProbe> {
        self.steering.probe(PROBE_GRID, (self.aim.re, self.aim.im))
    }

    /// Aim at the structure `probe` found, zoom, and size the iteration budget
    /// to what the new view will need. `probe` is [`Self::probe`] of the view
    /// as it stands. False once the view has reached [`MIN_ZOOM`].
    pub fn steer(&mut self, probe: Option<ViewProbe>) -> bool {
        self.frames += 1;
        self.last_probe = probe;
        let mandelbrot = &mut self.steering;

        let Some(probe) = probe else {
            // Nothing escaping anywhere in the frame: the camera has sunk inside a
            // component, where there is no signal to steer by and no iteration
            // count that would produce one. Back out until structure reappears —
            // recovering beats both stopping and zooming blindly into black.
            self.aim = Complex64::ZERO;
            self.velocity = Complex64::ZERO;
            mandelbrot.zoom_toward_offset((0.0, 0.0), 1.0 / ZOOM_PER_FRAME);
            return true;
        };

        // Critically damped: `v += ω²·(target - x) - 2ω·v`, the discrete form of
        // a spring with its damping set exactly at the value that reaches the
        // target in the least time without crossing it. No overshoot means no
        // ringing, and ringing at a steering rate is the shake.
        let focus = Complex64::new(probe.focus.0, probe.focus.1);
        self.velocity += (focus - self.aim) * (AIM_RESPONSE * AIM_RESPONSE) - self.velocity * (2.0 * AIM_RESPONSE);
        let speed = self.velocity.norm();
        if speed > AIM_SPEED {
            self.velocity *= AIM_SPEED / speed;
        }
        self.aim += self.velocity;

        let zoom = mandelbrot.zoom.x;
        if probe.flat {
            // Drifted out into smooth exterior, the boundary somewhere past the
            // patch and receding faster than the aim can travel. Back out —
            // about the opposite point, so the centre still closes on the aim,
            // which now points up the slope of the counts — until it is back in
            // view.
            mandelbrot.zoom_toward_offset((-self.aim.re * zoom, -self.aim.im * zoom), 1.0 / ZOOM_PER_FRAME);
        } else {
            mandelbrot.zoom_toward_offset((self.aim.re * zoom, self.aim.im * zoom), ZOOM_PER_FRAME);
        }
        mandelbrot.max_iterations = mandelbrot.suggested_max_iterations(STEERING_SIZE as f64, Some(&probe));

        mandelbrot.zoom.x > MIN_ZOOM
    }

    /// The steering view's reference brought up to date for where
    /// [`Self::steer`] left it, before the window is offered it and before
    /// the next frame's probe and budget read it.
    pub fn update_perturbation_state(&mut self) {
        self.steering.update_perturbation_state();
    }

    /// Has `window` show the steering view at its own size
    /// ([`Mandelbrot::follow`]), and offers it each new reference the steering
    /// view picks, once ([`Mandelbrot::offer_reference`]).
    pub fn lead(&mut self, window: &mut Mandelbrot) {
        window.follow(&self.steering);
        if let Some(orbit) = self.steering.active_orbit()
            && Weak::as_ptr(&self.offered) != Arc::as_ptr(&orbit.values)
        {
            window.offer_reference(orbit);
            self.offered = Arc::downgrade(&orbit.values);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::Vector;

    /// A window of `width × height` following a fresh flight for `frames`
    /// frames, as the GUI's does, and the route the flight took.
    fn fly(width: usize, height: usize, frames: usize) -> (Flight, Mandelbrot, Vec<(u32, u32, u64)>) {
        let mut flight = Flight::default();
        let mut window = Mandelbrot::default();
        window.set_resolution(width, height);
        let mut route = Vec::with_capacity(frames);
        for _ in 0..frames {
            assert!(flight.advance(&mut window));
            window.update_perturbation_state();
            let steering = flight.steering();
            route.push((
                steering.position.x.to_bits(),
                steering.position.y.to_bits(),
                steering.zoom.x.to_bits(),
            ));
        }
        (flight, window, route)
    }

    /// A flight from `centre`, at a half-width of `zoom`.
    fn flight_at(centre: (f32, f32), zoom: f64) -> Flight {
        let mut view = Mandelbrot {
            position: Vector::new(centre.0, centre.1),
            ..Default::default()
        };
        view.zoom_toward_offset((0.0, 0.0), zoom / view.zoom.x);
        Flight::from_view(view)
    }

    /// The benchmark's promise: the window it is shown in cannot change where
    /// it flies — past the frame where perturbation switches on, which used to
    /// depend on the window's width.
    #[test]
    fn the_route_is_the_same_whatever_the_window() {
        let (flight, _, landscape) = fly(1040, 720, 260);
        assert!(
            flight.steering().perturbation_active,
            "the route should reach perturbation"
        );
        assert_eq!(landscape, fly(2320, 1440, 260).2);
        assert_eq!(landscape, fly(1280, 2000, 260).2);
    }

    #[test]
    fn the_window_follows_the_flight() {
        let (flight, window, _) = fly(800, 600, 200);
        let steering = flight.steering();
        assert_eq!(
            (window.position.x, window.position.y),
            (steering.position.x, steering.position.y)
        );
        assert_eq!(window.zoom.x, steering.zoom.x);
        assert_eq!(window.zoom.y, window.zoom.x * (600.0 / 800.0));
        assert_eq!(window.max_iterations, steering.max_iterations);
        assert_eq!(flight.frames(), 200);
        assert!(steering.zoom.x < 2.0 * ZOOM_PER_FRAME.powi(199));
        assert!(flight.last_probe().is_some_and(|probe| probe.deep > 0));
    }

    /// A window the steering's own size can always draw with the steering's
    /// reference, and is handed each one once.
    #[test]
    fn the_window_is_offered_each_new_reference() {
        let (flight, window, _) = fly(STEERING_SIZE, STEERING_SIZE, 260);
        let steering = flight.steering().active_orbit().expect("deep by now");
        let shown = window.active_orbit().expect("deep by now");
        assert!(Arc::ptr_eq(&steering.values, &shown.values));
        assert_eq!(Weak::as_ptr(&flight.offered), Arc::as_ptr(&steering.values));
    }

    /// Advancing is its four phases in order, so a profiler timing them one by
    /// one flies the same route.
    #[test]
    fn the_phases_fly_the_same_route() {
        let (whole, window, _) = fly(640, 360, 120);
        let mut phased = Flight::new();
        let mut follower = Mandelbrot::default();
        follower.set_resolution(640, 360);
        for _ in 0..120 {
            let probe = phased.probe();
            assert!(phased.steer(probe));
            phased.update_perturbation_state();
            phased.lead(&mut follower);
            follower.update_perturbation_state();
        }
        let (a, b) = (whole.steering(), phased.steering());
        assert_eq!(
            (a.position.x, a.position.y, a.zoom.x),
            (b.position.x, b.position.y, b.zoom.x)
        );
        assert_eq!(a.max_iterations, b.max_iterations);
        assert_eq!(whole.aim(), phased.aim());
        assert_eq!(
            (window.position.x, window.zoom.x),
            (follower.position.x, follower.zoom.x)
        );
    }

    /// A step that nothing cancels flies the route [`Flight::advance`] flies,
    /// searches and all; one given up says so, and leaves the window where it
    /// was.
    #[test]
    fn a_cancelled_step_gives_up_and_leads_nowhere() {
        let (_, _, route) = fly(640, 360, 260);
        let cancel = Cancel::new();
        let mut flight = Flight::new();
        let mut window = Mandelbrot::default();
        window.set_resolution(640, 360);
        for step in &route {
            assert_eq!(flight.advance_cancellable(&mut window, Some(&cancel)), Ok(true));
            window.update_perturbation_state();
            let steering = flight.steering();
            let at = (
                steering.position.x.to_bits(),
                steering.position.y.to_bits(),
                steering.zoom.x.to_bits(),
            );
            assert_eq!(at, *step);
        }
        assert!(flight.steering().perturbation_active);
        cancel.cancel();
        let zoom = window.zoom.x;
        assert_eq!(flight.advance_cancellable(&mut window, Some(&cancel)), Err(Cancelled));
        assert_eq!(window.zoom.x, zoom, "the window was led");
        assert!(flight.steering().zoom.x < zoom, "the step was steered");
    }

    /// Sunk inside a component, with nothing escaping to steer by, the flight
    /// backs out rather than stopping or zooming on into black.
    #[test]
    fn a_flight_inside_the_set_backs_out() {
        let mut flight = flight_at((-0.1, 0.1), 1e-4);
        let zoom = flight.steering().zoom.x;
        flight.aim = Complex64::new(0.1, 0.1);
        flight.velocity = Complex64::new(0.01, 0.0);
        let mut window = Mandelbrot::default();
        assert!(flight.advance(&mut window));
        assert!(flight.steering().zoom.x > zoom);
        assert!(flight.last_probe().is_none());
        assert_eq!(flight.frames(), 1);
        assert_eq!((flight.aim(), flight.velocity), (Complex64::ZERO, Complex64::ZERO));
    }

    /// Drifted out into smooth exterior, where every sample escapes alike, the
    /// flight backs out, and the centre moves up the slope of the counts
    /// towards the set — here, back towards the cusp at 0.25.
    #[test]
    fn a_flight_in_smooth_exterior_backs_out_towards_the_set() {
        let mut flight = flight_at((0.2501, 0.0), 1e-6);
        flight.steering.max_iterations = 1000;
        flight.update_perturbation_state();
        // The steps are below f32's resolution of the centre; its high
        // precision twin has them.
        let re = |flight: &Flight| {
            let hp = flight.steering().high_precision_position.as_ref().unwrap();
            hp.re().to_f64().value()
        };
        let (zoom, start) = (flight.steering().zoom.x, re(&flight));
        let mut window = Mandelbrot::default();
        for _ in 0..4 {
            assert!(flight.advance(&mut window));
            assert!(flight.last_probe().is_some_and(|probe| probe.flat));
        }
        assert!(flight.steering().zoom.x > zoom);
        assert!(re(&flight) < start, "{} vs {start}", re(&flight));
    }

    /// A flight one step from its end — outside the set, where everything
    /// escapes, and at the deepest zoom there is — ends there, without
    /// steering another frame, and leaves the window on its last view.
    #[test]
    fn the_flight_ends_at_the_deepest_zoom() {
        let mut flight = flight_at((0.5, 0.5), MIN_ZOOM);
        let mut window = Mandelbrot::default();
        assert!(!flight.advance(&mut window));
        assert_eq!(flight.steering().zoom.x, MIN_ZOOM);
        assert_eq!(flight.frames(), 0);
        assert_eq!(window.zoom.x, MIN_ZOOM);
    }

    /// A page cannot steer on its UI thread, which may not block on the pool
    /// the probe and the reference search fan out across: it hands the flight
    /// to a pool thread with each frame's render.
    #[test]
    fn a_flight_can_move_to_another_thread() {
        fn sendable<T: Send>() {}
        sendable::<Flight>();
    }
}
