//! The benchmark: an endless zoom that steers itself, flown on a view of its
//! own that the window follows.

use std::sync::{Arc, Weak};
use std::time::Instant;

use num_complex::Complex64;
use rsfractal_mandelbrot::mandelbrot::{MIN_ZOOM, Mandelbrot};
use rsfractal_mandelbrot::perturbation::OrbitValue;

/// Zoom applied per frame, rather than per second: the flight is a benchmark,
/// so every machine walks the identical sequence of views and the score is how
/// long that takes rather than how far it got.
const FLIGHT_ZOOM_PER_FRAME: f64 = 0.96;

/// Samples per axis the steering looks at. Coarse on purpose — it runs on the
/// CPU every frame, and its job is only to say which way is downhill.
const FLIGHT_PROBE_GRID: usize = 24;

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
const FLIGHT_AIM_RESPONSE: f64 = 0.35;

/// Ceiling on how fast the aim may travel, in units of `zoom.x` per frame.
///
/// A backstop for the one thing the filter cannot smooth: a budget change
/// re-shuffles the whole score field at once, and the target can jump the width
/// of the patch. Comfortably above what the flight normally asks for — the aim
/// has to outrun a target receding at 4% of its offset per frame, at most 0.017
/// — so it binds only on those jumps.
const FLIGHT_AIM_SPEED: f64 = 0.03;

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
const FLIGHT_STEERING_SIZE: usize = 1920;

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
/// the default view and flies a view of its own, [`FLIGHT_STEERING_SIZE`]
/// square, which the window then follows at its own size — so the window it is
/// displayed in cannot alter it: the same build flies the same route on every
/// machine, and a run is the same run twice.
pub(crate) struct Flight {
    pub(crate) started: Instant,
    pub(crate) frames: u64,
    /// The view the flight steers by. Its own state, so its perturbation
    /// decisions are made for its frame and never for the window's.
    steering: Mandelbrot,
    /// The steering's reference last offered to the window, by its values, so
    /// each new one is offered once — a table rebuilt around the same orbit is
    /// not a new reference — and the window's own choice stands in between.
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
    /// Last probe, for the panel readout.
    pub(crate) deepest: usize,
    pub(crate) capped: f64,
}

impl Flight {
    pub(crate) fn new() -> Self {
        let mut steering = Mandelbrot::default();
        steering.set_resolution(FLIGHT_STEERING_SIZE, FLIGHT_STEERING_SIZE);
        Self {
            started: Instant::now(),
            frames: 0,
            steering,
            offered: Weak::new(),
            aim: Complex64::ZERO,
            velocity: Complex64::ZERO,
            deepest: 0,
            capped: 0.0,
        }
    }

    /// One step: steer the flight's own view, then have `window` follow it.
    /// Returns false once the view has gone as deep as f64 reaches.
    ///
    /// Reads nothing about the window — not its size, not its aspect — so the
    /// same frame number is the same view on every machine, which is the whole
    /// point of a benchmark.
    pub(crate) fn advance(&mut self, window: &mut Mandelbrot) -> bool {
        let alive = self.steer();
        self.steering.update_perturbation_state();

        window.follow(&self.steering);
        if let Some(orbit) = self.steering.active_orbit()
            && Weak::as_ptr(&self.offered) != Arc::as_ptr(&orbit.values)
        {
            window.offer_reference(orbit);
            self.offered = Arc::downgrade(&orbit.values);
        }
        alive
    }

    /// A flight one step from its end: outside the set, where everything
    /// escapes, and just above the deepest zoom there is.
    #[cfg(test)]
    pub(crate) fn ending() -> Self {
        let mut flight = Self::new();
        flight.steering.position = rsfractal_mandelbrot::vector::Vector::new(0.5, 0.5);
        let to_floor = MIN_ZOOM * 1.01 / flight.steering.zoom.x;
        flight.steering.zoom_toward_offset((0.0, 0.0), to_floor);
        flight
    }

    /// Look at the steering view, aim at the structure in it, zoom, and size the
    /// iteration budget to what the new view will need.
    fn steer(&mut self) -> bool {
        let mandelbrot = &mut self.steering;
        let probe = mandelbrot.probe(FLIGHT_PROBE_GRID, (self.aim.re, self.aim.im));
        self.frames += 1;

        let Some(probe) = probe else {
            // Nothing escaping anywhere in the frame: the camera has sunk inside a
            // component, where there is no signal to steer by and no iteration
            // count that would produce one. Back out until structure reappears —
            // recovering beats both stopping and zooming blindly into black.
            self.deepest = 0;
            self.capped = 1.0;
            self.aim = Complex64::ZERO;
            self.velocity = Complex64::ZERO;
            mandelbrot.zoom_toward_offset((0.0, 0.0), 1.0 / FLIGHT_ZOOM_PER_FRAME);
            return true;
        };

        self.deepest = probe.deep;
        self.capped = probe.capped;

        // Critically damped: `v += ω²·(target - x) - 2ω·v`, the discrete form of
        // a spring with its damping set exactly at the value that reaches the
        // target in the least time without crossing it. No overshoot means no
        // ringing, and ringing at a steering rate is the shake.
        let focus = Complex64::new(probe.focus.0, probe.focus.1);
        self.velocity += (focus - self.aim) * (FLIGHT_AIM_RESPONSE * FLIGHT_AIM_RESPONSE)
            - self.velocity * (2.0 * FLIGHT_AIM_RESPONSE);
        let speed = self.velocity.norm();
        if speed > FLIGHT_AIM_SPEED {
            self.velocity *= FLIGHT_AIM_SPEED / speed;
        }
        self.aim += self.velocity;

        let zoom = mandelbrot.zoom.x;
        mandelbrot.zoom_toward_offset((self.aim.re * zoom, self.aim.im * zoom), FLIGHT_ZOOM_PER_FRAME);
        mandelbrot.max_iterations = mandelbrot.suggested_max_iterations(FLIGHT_STEERING_SIZE as f64);

        mandelbrot.zoom.x > MIN_ZOOM
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsfractal_mandelbrot::vector::Vector;

    /// A window of `width × height` following a fresh flight for `frames`
    /// frames, as the GUI's does, and the route the flight took.
    fn fly(width: usize, height: usize, frames: usize) -> (Flight, Mandelbrot, Vec<(u32, u32, u64)>) {
        let mut flight = Flight::new();
        let mut window = Mandelbrot::default();
        window.set_resolution(width, height);
        let mut route = Vec::with_capacity(frames);
        for _ in 0..frames {
            assert!(flight.advance(&mut window));
            window.update_perturbation_state();
            let steering = &flight.steering;
            route.push((
                steering.position.x.to_bits(),
                steering.position.y.to_bits(),
                steering.zoom.x.to_bits(),
            ));
        }
        (flight, window, route)
    }

    /// The benchmark's promise: the window it is shown in cannot change where
    /// it flies — past the frame where perturbation switches on, which used to
    /// depend on the window's width.
    #[test]
    fn the_route_is_the_same_whatever_the_window() {
        let (flight, _, landscape) = fly(1040, 720, 260);
        assert!(
            flight.steering.perturbation_active,
            "the route should reach perturbation"
        );
        assert_eq!(landscape, fly(2320, 1440, 260).2);
        assert_eq!(landscape, fly(1280, 2000, 260).2);
    }

    #[test]
    fn the_window_follows_the_flight() {
        let (flight, window, _) = fly(800, 600, 200);
        let steering = &flight.steering;
        assert_eq!(
            (window.position.x, window.position.y),
            (steering.position.x, steering.position.y)
        );
        assert_eq!(window.zoom.x, steering.zoom.x);
        assert_eq!(window.zoom.y, window.zoom.x * (600.0 / 800.0));
        assert_eq!(window.max_iterations, steering.max_iterations);
        assert_eq!(flight.frames, 200);
        assert!(steering.zoom.x < 2.0 * FLIGHT_ZOOM_PER_FRAME.powi(199));
    }

    /// A window the steering's own size can always draw with the steering's
    /// reference, and is handed each one once.
    #[test]
    fn the_window_is_offered_each_new_reference() {
        let (flight, window, _) = fly(FLIGHT_STEERING_SIZE, FLIGHT_STEERING_SIZE, 260);
        let steering = flight.steering.active_orbit().expect("deep by now");
        let shown = window.active_orbit().expect("deep by now");
        assert!(Arc::ptr_eq(&steering.values, &shown.values));
        assert_eq!(Weak::as_ptr(&flight.offered), Arc::as_ptr(&steering.values));
    }

    /// Sunk inside a component, with nothing escaping to steer by, the flight
    /// backs out rather than stopping or zooming on into black.
    #[test]
    fn a_flight_inside_the_set_backs_out() {
        let mut flight = Flight::new();
        flight.steering.position = Vector::new(-0.1, 0.1);
        flight.steering.zoom_toward_offset((0.0, 0.0), 1e-4);
        let zoom = flight.steering.zoom.x;
        flight.aim = Complex64::new(0.1, 0.1);
        let mut window = Mandelbrot::default();
        assert!(flight.advance(&mut window));
        assert!(flight.steering.zoom.x > zoom);
        assert_eq!((flight.deepest, flight.capped), (0, 1.0));
        assert_eq!((flight.aim, flight.velocity), (Complex64::ZERO, Complex64::ZERO));
    }

    #[test]
    fn the_flight_ends_at_the_deepest_zoom() {
        let mut flight = Flight::ending();
        let mut window = Mandelbrot::default();
        assert!(!flight.advance(&mut window));
        assert_eq!(flight.steering.zoom.x, MIN_ZOOM);
    }
}
