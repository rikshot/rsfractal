use rsfractal_mandelbrot::flight::Flight;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

/// Flies the benchmark as the GUI does, with a window following it, and calls `each` after every frame.
pub fn fly(frames: usize, (width, height): (usize, usize), mut each: impl FnMut(usize, &Flight, &Mandelbrot)) {
    let mut flight = Flight::new();
    let mut window = Mandelbrot::default();
    window.set_resolution(width, height);
    for frame in 0..frames {
        let alive = flight.advance(&mut window);
        each(frame, &flight, &window);
        if !alive {
            break;
        }
    }
}
