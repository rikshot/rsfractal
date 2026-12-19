//! Timing a piece of work, and the middle of a set of numbers.
use std::time::Instant;

/// How long `f` took, in milliseconds, and what it returned.
pub fn time<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let started = Instant::now();
    let value = f();
    (started.elapsed().as_secs_f64() * 1000.0, value)
}

/// The median of `values`; zero of none.
pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// The median of `runs` samples.
pub fn median_of(runs: usize, sample: impl FnMut() -> f64) -> f64 {
    median(std::iter::repeat_with(sample).take(runs).collect())
}

/// The value `q` of the way through `sorted`; zero of none.
pub fn quantile<T: Copy + Default>(sorted: &[T], q: f64) -> T {
    let at = (sorted.len().saturating_sub(1) as f64 * q) as usize;
    sorted.get(at).copied().unwrap_or_default()
}
