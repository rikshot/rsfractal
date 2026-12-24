//! The benchmark zoom as a window flies it, on top of
//! [`rsfractal_mandelbrot::flight`].

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, sync_channel};

use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::flight;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use web_time::Instant;

use crate::work::Spawn;

/// 1.5 s at 60 fps, enough to hide the search for a new reference.
const AHEAD: usize = 90;

/// Keeps the start time, as the library has no clock.
pub(crate) struct Flight {
    pub(crate) started: Instant,
    /// As of the step on show, not the ones flown ahead.
    pub(crate) route: flight::Flight,
    ahead: Option<Ahead>,
}

pub(crate) struct Step {
    pub(crate) route: flight::Flight,
    view: Mandelbrot,
    pub(crate) alive: bool,
}

impl Step {
    /// Discard the result if `stop` was set meanwhile.
    pub(crate) fn fly(mut route: flight::Flight, mut view: Mandelbrot, stop: &Cancel) -> Self {
        let alive = route.advance_cancellable(&mut view, Some(stop)).unwrap_or(false);
        view.work_out_ahead();
        Self { route, view, alive }
    }

    pub(crate) fn lead(&self, window: &mut Mandelbrot) {
        window.follow(&self.view);
        if let Some(reference) = self.view.reference_update() {
            window.adopt_reference(reference);
        }
    }
}

/// The route depends only on the frame number, so these are the steps the window
/// would have flown itself.
struct Ahead {
    steps: Receiver<Step>,
    /// The window's current size, which references depend on.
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

impl Flight {
    pub(crate) fn new() -> Self {
        Self {
            started: Instant::now(),
            route: flight::Flight::new(),
            ahead: None,
        }
    }

    /// Waits for the next step if necessary. False once the flight has ended.
    pub(crate) fn advance(&mut self, spawn: Spawn, window: &mut Mandelbrot) -> bool {
        let ahead = self
            .ahead
            .get_or_insert_with(|| Ahead::start(spawn, self.route.clone(), window.clone()));
        for (side, now) in ahead.size.iter().zip([window.width, window.height]) {
            side.store(now, Ordering::Relaxed);
        }
        // The flight's thread panicked.
        let Ok(step) = ahead.steps.recv() else {
            return false;
        };
        step.lead(window);
        self.route = step.route;
        step.alive
    }

    /// One step from the end: at the deepest zoom, outside the set.
    #[cfg(test)]
    pub(crate) fn ending() -> Self {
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
        let stop = flight.ahead.as_ref().unwrap().stop.clone();
        drop(flight);
        assert!(stop.is_cancelled());
    }
}
