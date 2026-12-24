use std::time::Instant;

use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

/// Time in ms, and `f`'s result.
pub fn time<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let started = Instant::now();
    let value = f();
    (started.elapsed().as_secs_f64() * 1000.0, value)
}

pub fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

/// `sorted` must be ascending. Zero if it is empty.
pub fn quantile<T: Copy + Default>(sorted: &[T], q: f64) -> T {
    let at = (sorted.len().saturating_sub(1) as f64 * q) as usize;
    sorted.get(at).copied().unwrap_or_default()
}

pub fn median(values: Vec<f64>) -> f64 {
    quantile(&sorted(values), 0.5)
}

pub fn median_of(runs: usize, sample: impl FnMut() -> f64) -> f64 {
    median(std::iter::repeat_with(sample).take(runs).collect())
}

pub fn median_time<T>(runs: usize, mut f: impl FnMut() -> T) -> f64 {
    median_of(runs, || time(&mut f).0)
}

/// Median render times. The views take turns, so that changes in the machine's speed affect them alike.
pub fn alternating_renders<const N: usize>(runs: usize, views: [&Mandelbrot; N]) -> [f64; N] {
    let mut pixels = vec![0u8; views[0].width * views[0].height * 4];
    let mut times = [const { Vec::new() }; N];
    for _ in 0..runs {
        for (view, times) in views.iter().zip(&mut times) {
            times.push(time(|| view.render(&mut pixels)).0);
        }
    }
    times.map(median)
}
