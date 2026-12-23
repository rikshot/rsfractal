//! The benchmark zoom, as the window flies it: the library's flight
//! ([`rsfractal_mandelbrot::flight`]), and the clock the panel's frame rate is
//! read from.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, sync_channel};

use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::flight;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use web_time::Instant;

use crate::work::Spawn;

/// The most steps a window's flight is flown ahead of the one on show: a second
/// and a half of them at 60 frames a second. A new reference takes the flight
/// up to some 200 ms at 1e-150, every fifty frames or so, and a step between
/// two milliseconds or less, so a thread of its own stays ahead.
const AHEAD: usize = 90;

/// The library's [`flight::Flight`] and when it set off. The library holds no
/// clock, so it runs where `Instant` cannot — the web app's threads.
pub struct Flight {
    pub started: Instant,
    /// As it was flown to the step on show.
    pub(crate) route: flight::Flight,
    /// The steps after it, where a window flies them ahead.
    ahead: Option<Ahead>,
}

/// A step of the flight, and the view it led to, its reference found.
pub(crate) struct Step {
    pub(crate) route: flight::Flight,
    view: Mandelbrot,
    /// Whether it flies on.
    pub(crate) alive: bool,
}

impl Step {
    /// Flies `route` a step on, with `view` the window's that follows it.
    /// Given up once `stop` is set, and then not to be taken up.
    pub(crate) fn fly(mut route: flight::Flight, mut view: Mandelbrot, stop: &Cancel) -> Self {
        let alive = route.advance_cancellable(&mut view, Some(stop)).unwrap_or(false);
        let _ = view.update_perturbation_state_cancellable(Some(stop));
        // Kept with the orbit, so that no frame has to work them out.
        view.stripe_table();
        if view.active_orbit().is_some() {
            view.perturbation_basis(view.width as f64, view.height as f64);
        }
        Self { route, view, alive }
    }

    /// Has `window` show the view it led to, around the reference found for it.
    pub(crate) fn lead(&self, window: &mut Mandelbrot) {
        window.follow(&self.view);
        window.update_high_precision_position();
        if let Some(reference) = self.view.reference_update() {
            window.adopt_reference(reference);
        }
    }
}

/// The flight flown ahead of the window on a thread of its own. The route is a
/// function of the frame number alone, so the steps are the ones the window
/// would have flown, and each frame is drawn with its own view's reference, as
/// ever: it only no longer waits while that is found.
struct Ahead {
    steps: Receiver<Step>,
    /// The window's width and height, which its references are for.
    size: Arc<[AtomicUsize; 2]>,
    stop: Cancel,
}

impl Ahead {
    fn start(spawn: Spawn, mut route: flight::Flight, mut view: Mandelbrot) -> Self {
        let (sender, steps) = sync_channel(AHEAD);
        let size = Arc::new([view.width, view.height].map(AtomicUsize::new));
        let stop = Cancel::new();
        let (window, stopped) = (size.clone(), stop.clone());
        spawn(Box::new(move || {
            loop {
                let [width, height] = [&window[0], &window[1]].map(|side| side.load(Ordering::Relaxed));
                if (view.width, view.height) != (width, height) {
                    view.set_resolution(width, height);
                }
                let step = Step::fly(route, view, &stopped);
                (route, view) = (step.route.clone(), step.view.clone());
                let alive = step.alive;
                // Nobody takes them once the flight is over.
                if sender.send(step).is_err() || !alive || stopped.is_cancelled() {
                    return;
                }
            }
        }));
        Self { steps, size, stop }
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

impl Default for Flight {
    fn default() -> Self {
        Self::new()
    }
}

impl Flight {
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            route: flight::Flight::new(),
            ahead: None,
        }
    }

    /// Has `window` show the next step, flown ahead of it by a thread that
    /// `spawn` starts; waits for it where there is none yet. False once there is
    /// no flight left to fly.
    pub(crate) fn advance(&mut self, spawn: Spawn, window: &mut Mandelbrot) -> bool {
        let ahead = self
            .ahead
            .get_or_insert_with(|| Ahead::start(spawn, self.route.clone(), window.clone()));
        for (side, now) in ahead.size.iter().zip([window.width, window.height]) {
            side.store(now, Ordering::Relaxed);
        }
        // None comes from a thread that was lost, and the flight with it.
        let Ok(step) = ahead.steps.recv() else {
            return false;
        };
        step.lead(window);
        self.route = step.route;
        step.alive
    }

    /// A flight one step from its end: outside the set, where everything
    /// escapes, and at the deepest zoom there is.
    #[cfg(test)]
    pub fn ending() -> Self {
        use rsfractal_mandelbrot::mandelbrot::MIN_ZOOM;
        use rsfractal_mandelbrot::vector::Vector;

        let mut view = Mandelbrot::default();
        view.position = Vector::new(0.5, 0.5);
        view.set_zoom(MIN_ZOOM);
        Self {
            started: Instant::now(),
            route: flight::Flight::from_view(view),
            ahead: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::work;

    /// Flown ahead, the window shows the very steps it would have flown itself,
    /// past where perturbation takes over and through a change of its size, each
    /// with a reference that serves it.
    #[test]
    fn the_steps_flown_ahead_are_the_routes_own() {
        let (mut flight, mut route) = (Flight::new(), flight::Flight::new());
        let (mut shown, mut led) = (Mandelbrot::default(), Mandelbrot::default());
        shown.set_resolution(96, 64);
        led.set_resolution(96, 64);
        let mut perturbed = 0;
        for frame in 1..=430 {
            if frame == 390 {
                shown.set_resolution(64, 96);
                led.set_resolution(64, 96);
            }
            assert!(flight.advance(work::thread, &mut shown) && route.advance(&mut led));
            shown.update_perturbation_state();
            led.update_perturbation_state();
            assert_eq!(flight.route.frames(), frame);
            let view = |m: &Mandelbrot| {
                let place = [m.position.x.to_bits(), m.position.y.to_bits()];
                (
                    place,
                    m.high_precision_position.clone(),
                    m.zoom.x.to_bits(),
                    m.max_iterations,
                )
            };
            assert_eq!(view(&shown), view(&led), "frame {frame}");
            assert_eq!(shown.perturbation_active(), led.perturbation_active(), "frame {frame}");
            perturbed += shown.perturbation_active() as usize;
        }
        assert!(perturbed > 60, "{perturbed}");
        // Given up part way, it stops its thread.
        let stop = flight.ahead.as_ref().unwrap().stop.clone();
        drop(flight);
        assert!(stop.is_cancelled());
    }
}
