//! The benchmark zoom, as the window flies it: the library's flight
//! ([`rsfractal_mandelbrot::flight`]), and the clock the panel's frame rate is
//! read from.

use rsfractal_mandelbrot::flight;
use web_time::Instant;

/// The library's [`flight::Flight`] and when it set off. The library holds no
/// clock, so it runs where `Instant` cannot — the web app's threads.
pub struct Flight {
    pub started: Instant,
    pub(crate) route: flight::Flight,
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
        }
    }

    /// A flight one step from its end: outside the set, where everything
    /// escapes, and at the deepest zoom there is.
    #[cfg(test)]
    pub fn ending() -> Self {
        use rsfractal_mandelbrot::mandelbrot::{MIN_ZOOM, Mandelbrot};
        use rsfractal_mandelbrot::vector::Vector;

        let mut view = Mandelbrot::default();
        view.position = Vector::new(0.5, 0.5);
        view.set_zoom(MIN_ZOOM);
        Self {
            started: Instant::now(),
            route: flight::Flight::from_view(view),
        }
    }
}
