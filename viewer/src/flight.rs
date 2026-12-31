//! The benchmark zoom as a window flies it, on top of
//! [`rsfractal_mandelbrot::flight`].

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::flight;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::series::KeptStarts;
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

struct Step {
    route: flight::Flight,
    view: Mandelbrot,
    starts: Option<KeptStarts>,
    alive: bool,
}

impl Step {
    /// Discard the result if `stop` was set meanwhile.
    fn fly(mut route: flight::Flight, mut view: Mandelbrot, stop: &Cancel) -> Self {
        let alive = route.advance_cancellable(&mut view, Some(stop)).unwrap_or(false);
        let starts = view.work_out_ahead();
        Self {
            route,
            view,
            starts,
            alive,
        }
    }

    fn lead(&self, window: &mut Mandelbrot) {
        window.follow(&self.view);
        if let Some(reference) = self.view.reference_update() {
            window.adopt_reference(reference);
        }
        if let Some(starts) = &self.starts {
            self.view.take_back(starts);
        }
    }
}

/// The route depends only on the frame number, so these are the steps the window
/// would have flown itself.
struct Ahead {
    ready: VecDeque<Step>,
    /// More of them, from the thread that flies them.
    steps: Receiver<Step>,
    /// How many that thread still has to fly.
    coming: usize,
    /// The window's current size, which references depend on.
    size: Arc<[AtomicUsize; 2]>,
    stop: Cancel,
}

impl Ahead {
    fn new(window: &Mandelbrot) -> Self {
        Self {
            ready: VecDeque::new(),
            steps: channel().1,
            coming: 0,
            size: Arc::new([window.width, window.height].map(AtomicUsize::new)),
            stop: Cancel::new(),
        }
    }

    fn take(&mut self, step: Step) {
        self.coming = if step.alive { self.coming - 1 } else { 0 };
        self.ready.push_back(step);
    }

    /// Takes the steps that are done. False if their thread panicked.
    fn collect(&mut self) -> bool {
        while self.coming > 0 {
            match self.steps.try_recv() {
                Ok(step) => self.take(step),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return false,
            }
        }
        true
    }

    /// Has more steps flown once half of them are used up. The thread never waits for the window, as a page has few.
    fn fly_more(&mut self, spawn: Spawn, route: &flight::Flight, window: &Mandelbrot) {
        let last = self.ready.back();
        if self.coming > 0 || self.ready.len() > AHEAD / 2 || last.is_some_and(|last| !last.alive) {
            return;
        }
        let (route, view) = last.map_or((route, window), |last| (&last.route, &last.view));
        let (mut route, mut view) = (route.clone(), view.clone());
        let (sender, steps) = channel();
        (self.steps, self.coming) = (steps, AHEAD - self.ready.len());
        let (count, window, stop) = (self.coming, self.size.clone(), self.stop.clone());
        spawn(Box::new(move || {
            for _ in 0..count {
                let [width, height] = [&window[0], &window[1]].map(|side| side.load(Ordering::Relaxed));
                if (view.width, view.height) != (width, height) {
                    view.set_resolution(width, height);
                }
                let step = Step::fly(route, view, &stop);
                (route, view) = (step.route.clone(), step.view.clone());
                let alive = step.alive;
                if sender.send(step).is_err() || !alive || stop.is_cancelled() {
                    return;
                }
            }
        }));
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

    /// Shows the next step, once it is flown. False once the flight has ended.
    pub(crate) fn advance(&mut self, spawn: Spawn, window: &mut Mandelbrot) -> bool {
        self.next(spawn, window, true).unwrap_or(false)
    }

    /// As [`Self::advance`], but returns `None` instead of waiting.
    pub(crate) fn try_advance(&mut self, spawn: Spawn, window: &mut Mandelbrot) -> Option<bool> {
        self.next(spawn, window, false)
    }

    fn next(&mut self, spawn: Spawn, window: &mut Mandelbrot, wait: bool) -> Option<bool> {
        let ahead = self.ahead.get_or_insert_with(|| Ahead::new(window));
        for (side, now) in ahead.size.iter().zip([window.width, window.height]) {
            side.store(now, Ordering::Relaxed);
        }
        let mut lost = !ahead.collect();
        ahead.fly_more(spawn, &self.route, window);
        if wait && !lost && ahead.ready.is_empty() {
            match ahead.steps.recv() {
                Ok(step) => ahead.take(step),
                Err(_) => lost = true,
            }
        }
        let Some(step) = ahead.ready.pop_front() else {
            return lost.then_some(false);
        };
        step.lead(window);
        self.route = step.route;
        Some(step.alive)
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
    fn a_page_does_not_wait_for_a_step() {
        let mut window = Mandelbrot::default();
        window.set_resolution(96, 64);
        let mut flight = Flight::new();
        assert_eq!(flight.try_advance(std::mem::forget, &mut window), None);
        let mut lost = Flight::new();
        lost.try_advance(drop, &mut window);
        assert_eq!(lost.try_advance(drop, &mut window), Some(false), "a panicked thread's");

        let (mut flight, mut frames) = (Flight::new(), 0);
        while frames < 2 * AHEAD as u64 {
            match flight.try_advance(work::thread, &mut window) {
                Some(alive) => {
                    frames += 1;
                    assert!(alive && flight.route.frames() == frames);
                    assert!(flight.ahead.as_ref().unwrap().ready.len() <= AHEAD);
                }
                None => std::thread::yield_now(),
            }
        }
    }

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
