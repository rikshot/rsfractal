//! The benchmark flight: an endless zoom that steers itself towards detail.
//! The GUI and the tools share it, so they all fly the same route.

use std::sync::{Arc, Weak};

use num_complex::Complex64;

use crate::cancel::{Cancel, Cancelled};
use crate::mandelbrot::{MIN_ZOOM, Mandelbrot, ViewProbe};
use crate::perturbation::OrbitValue;

/// Per frame, not per second, so that the frame rate can't change the route.
const ZOOM_PER_FRAME: f64 = 0.96;

pub const PROBE_GRID: usize = 24;

/// Stiffness of the camera's follow, in radians per frame. Each zoom step pushes
/// the target 4% further out, so the aim must converge faster than that.
const AIM_RESPONSE: f64 = 0.35;

/// Fastest the aim may move, in units of `zoom.x` per frame. Only limits jumps of
/// the target, such as after a change of iteration budget.
const AIM_SPEED: f64 = 0.03;

/// Pixels across the square view that steers. The iteration budget, the switch to
/// perturbation and the reference all depend on the view's size, so steering by
/// the window's size would change the route.
const STEERING_SIZE: usize = 1920;

/// Steers each frame towards the most detailed part of the view, which keeps it on
/// the set's boundary. The route depends only on the frame number, not the window.
#[derive(Clone)]
pub struct Flight {
    steering: Mandelbrot,
    /// The last reference offered to the window, so that each is offered once.
    /// `Weak` keeps the allocation, so a new orbit can't reuse its address.
    offered: Weak<Vec<OrbitValue>>,
    /// Offset from the view centre in units of `zoom.x`, which zooming towards it
    /// leaves unchanged.
    aim: Complex64,
    /// Per frame, in the units of `aim`.
    velocity: Complex64,
    frames: u64,
    last_probe: Option<ViewProbe>,
}

impl Default for Flight {
    fn default() -> Self {
        Self::new()
    }
}

impl Flight {
    pub fn new() -> Self {
        Self::from_view(Mandelbrot::default())
    }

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

    pub fn steering(&self) -> &Mandelbrot {
        &self.steering
    }

    /// Offset from the centre, in units of `zoom.x`.
    pub fn aim(&self) -> Complex64 {
        self.aim
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// `None` before the first frame, or if nothing in the last probe escaped.
    pub fn last_probe(&self) -> Option<&ViewProbe> {
        self.last_probe.as_ref()
    }

    /// The last probe's `deep` and `capped`.
    pub fn readout(&self) -> (usize, f64) {
        self.last_probe().map_or((0, 1.0), |probe| (probe.deep, probe.capped))
    }

    /// Flies one frame and makes `window` show it. Returns false once the zoom
    /// reaches [`MIN_ZOOM`].
    pub fn advance(&mut self, window: &mut Mandelbrot) -> bool {
        self.advance_cancellable(window, None).expect("nothing cancels it")
    }

    /// [`Self::advance`], but gives up once `cancel` is set. That leaves the frame
    /// half done, so a cancelled flight must not be flown further.
    pub fn advance_cancellable(&mut self, window: &mut Mandelbrot, cancel: Option<&Cancel>) -> Result<bool, Cancelled> {
        let alive = self.steering.zoom.x > MIN_ZOOM && {
            let probe = self.probe();
            self.steer(probe)
        };
        self.steering.update_perturbation_state_cancellable(cancel)?;
        self.lead(window);
        window.update_perturbation_state_cancellable(cancel)?;
        Ok(alive)
    }

    pub fn probe(&self) -> Option<ViewProbe> {
        self.steering.probe(PROBE_GRID, (self.aim.re, self.aim.im))
    }

    /// Aims, zooms and sets the iteration budget. `probe` must be [`Self::probe`] of
    /// the current view. Returns false at [`MIN_ZOOM`].
    pub fn steer(&mut self, probe: Option<ViewProbe>) -> bool {
        self.frames += 1;
        self.last_probe = probe;
        let mandelbrot = &mut self.steering;

        let Some(probe) = probe else {
            // Inside a component, with nothing to steer by: back out until something escapes.
            self.aim = Complex64::ZERO;
            self.velocity = Complex64::ZERO;
            mandelbrot.zoom_toward_offset((0.0, 0.0), 1.0 / ZOOM_PER_FRAME);
            return true;
        };

        // A critically damped spring, which never overshoots: `v += ω²·(target - x) - 2ω·v`.
        let focus = Complex64::new(probe.focus.0, probe.focus.1);
        self.velocity += (focus - self.aim) * (AIM_RESPONSE * AIM_RESPONSE) - self.velocity * (2.0 * AIM_RESPONSE);
        let speed = self.velocity.norm();
        if speed > AIM_SPEED {
            self.velocity *= AIM_SPEED / speed;
        }
        self.aim += self.velocity;

        let zoom = mandelbrot.zoom.x;
        if probe.flat {
            // In smooth exterior: back out about the opposite point, so that the centre
            // still moves towards the aim.
            mandelbrot.zoom_toward_offset((-self.aim.re * zoom, -self.aim.im * zoom), 1.0 / ZOOM_PER_FRAME);
        } else {
            mandelbrot.zoom_toward_offset((self.aim.re * zoom, self.aim.im * zoom), ZOOM_PER_FRAME);
        }
        mandelbrot.max_iterations = mandelbrot.suggested_max_iterations(Some(&probe));

        mandelbrot.zoom.x > MIN_ZOOM
    }

    pub fn update_perturbation_state(&mut self) {
        self.steering.update_perturbation_state();
    }

    /// Makes `window` show the steering view at its own size, and offers it each new
    /// reference once.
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

    fn place(flight: &Flight) -> (u32, u32, u64) {
        let Mandelbrot { position, zoom, .. } = flight.steering();
        (position.x.to_bits(), position.y.to_bits(), zoom.x.to_bits())
    }

    fn fly(width: usize, height: usize, frames: usize) -> (Flight, Mandelbrot, Vec<(u32, u32, u64)>) {
        let mut flight = Flight::default();
        let mut window = Mandelbrot::default();
        window.set_resolution(width, height);
        let mut route = Vec::with_capacity(frames);
        for _ in 0..frames {
            assert!(flight.advance(&mut window));
            window.update_perturbation_state();
            route.push(place(&flight));
        }
        (flight, window, route)
    }

    fn flight_at(centre: (f32, f32), zoom: f64) -> Flight {
        let mut view = Mandelbrot::default();
        view.position = Vector::new(centre.0, centre.1);
        view.zoom_toward_offset((0.0, 0.0), zoom / view.zoom.x);
        Flight::from_view(view)
    }

    #[test]
    fn the_route_is_the_same_whatever_the_window() {
        let (flight, _, landscape) = fly(1040, 720, 260);
        assert!(
            flight.steering().perturbation_active(),
            "the route should reach perturbation"
        );
        assert_eq!(landscape, fly(2320, 1440, 260).2);
        assert_eq!(landscape, fly(1280, 2000, 260).2);
    }

    #[test]
    fn the_route_is_the_same_whatever_the_threads() {
        let route = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| fly(96, 64, 400).2)
        };
        assert!(route(1) == route(5));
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

    #[test]
    fn the_window_is_offered_each_new_reference() {
        let (flight, window, _) = fly(STEERING_SIZE, STEERING_SIZE, 260);
        let steering = flight.steering().active_orbit().expect("deep by now");
        let shown = window.active_orbit().expect("deep by now");
        assert!(Arc::ptr_eq(&steering.values, &shown.values));
        assert_eq!(Weak::as_ptr(&flight.offered), Arc::as_ptr(&steering.values));
    }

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
        assert_eq!(place(&whole), place(&phased));
        assert_eq!(whole.steering().max_iterations, phased.steering().max_iterations);
        assert_eq!(whole.aim(), phased.aim());
        assert_eq!(
            (window.position.x, window.zoom.x),
            (follower.position.x, follower.zoom.x)
        );
    }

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
            assert_eq!(place(&flight), *step);
        }
        assert!(flight.steering().perturbation_active());
        cancel.cancel();
        let zoom = window.zoom.x;
        assert_eq!(flight.advance_cancellable(&mut window, Some(&cancel)), Err(Cancelled));
        assert_eq!(window.zoom.x, zoom, "the window was led");
        assert!(flight.steering().zoom.x < zoom, "the step was steered");
    }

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

    /// Starts just right of the cusp at 0.25, so the set is at smaller `re`.
    #[test]
    fn a_flight_in_smooth_exterior_backs_out_towards_the_set() {
        let mut flight = flight_at((0.2501, 0.0), 1e-6);
        flight.steering.max_iterations = 1000;
        flight.update_perturbation_state();
        // The steps are too small for the f32 centre.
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

    #[test]
    fn the_flight_ends_at_the_deepest_zoom() {
        let mut flight = flight_at((0.5, 0.5), MIN_ZOOM);
        let mut window = Mandelbrot::default();
        assert!(!flight.advance(&mut window));
        assert_eq!(flight.steering().zoom.x, MIN_ZOOM);
        assert_eq!(flight.frames(), 0);
        assert_eq!(window.zoom.x, MIN_ZOOM);
    }

    /// The web app sends the flight to a pool thread with each frame.
    #[test]
    fn a_flight_can_move_to_another_thread() {
        fn sendable<T: Send>() {}
        sendable::<Flight>();
    }
}
