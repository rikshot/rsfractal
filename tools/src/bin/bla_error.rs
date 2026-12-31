use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::pixel_centre;
use rsfractal_mandelbrot::perturbation::{Pass, Tally, iterate_tallied, unsplit};
use rsfractal_mandelbrot::wide::ldexp;
use rsfractal_tools::at_least_one;
use rsfractal_tools::state::States;
use rsfractal_tools::truth::step;

/// Measures the relative error that each pass of the perturbation loop adds, by
/// replaying it in f64 from the same starting value.
///
/// Prints a row per kind of pass: exact steps, rescaled steps, and BLA runs by
/// length. Pixels run without the head start. A view that jumps is measured
/// with the BLA table that it would have instead.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Replay every Nth pixel.
    #[arg(long, value_name = "N", default_value_t = 1, value_parser = at_least_one())]
    every: usize,
    #[command(flatten)]
    states: States,
}

/// Buckets are `floor(log2(error))` from `LOWEST` up; the end ones catch everything beyond.
const LOWEST: i32 = -64;
const BUCKETS: usize = 81;

/// Exact steps, rescaled steps, then runs of `2^j` at `1 + j`.
const KINDS: usize = 34;

fn kind_name(kind: usize) -> String {
    match kind {
        0 => "exact".into(),
        1 => "rescaled".into(),
        j => format!("run {}", 1u64 << (j - 1)),
    }
}

/// By kind and bucket.
type Histograms = Vec<[u64; BUCKETS]>;

fn merge(mut a: Histograms, b: Histograms) -> Histograms {
    for (a, b) in a.as_flattened_mut().iter_mut().zip(b.as_flattened()) {
        *a += b;
    }
    a
}

struct Recorder<'a> {
    values: &'a [[f64; 2]],
    histograms: Histograms,
}

impl Tally for Recorder<'_> {
    fn pass(&mut self, pass: &Pass) {
        // In units of the pass's starting scale, 2^k.
        let ([w_re, w_im], k) = pass.before;
        let ([d_re, d_im], k0) = pass.d;
        let s = ldexp(1.0, k);
        let d = [ldexp(d_re as f64, k0 - k), ldexp(d_im as f64, k0 - k)];
        let mut u = [w_re as f64, w_im as f64];
        for z in &self.values[pass.m..pass.m + pass.stride] {
            u = step(*z, u, s, d);
        }
        let ([g_re, g_im], k_after) = pass.after;
        let got = [ldexp(g_re as f64, k_after - k), ldexp(g_im as f64, k_after - k)];
        let size = u[0].hypot(u[1]);
        if size == 0.0 || !size.is_finite() {
            return;
        }
        let error = (got[0] - u[0]).hypot(got[1] - u[1]) / size;
        let bucket = if error == 0.0 {
            0
        } else {
            (error.log2().floor() as i32 - LOWEST).clamp(0, BUCKETS as i32 - 1) as usize
        };
        let kind = if pass.rescaled {
            1
        } else if pass.stride == 1 {
            0
        } else {
            1 + pass.stride.ilog2() as usize
        };
        self.histograms[kind.min(KINDS - 1)][bucket] += 1;
    }
}

/// Returns log2 of the error.
fn percentile(counts: &[u64; BUCKETS], share: f64) -> i32 {
    let total: u64 = counts.iter().sum();
    let mut seen = 0;
    for (bucket, &count) in counts.iter().enumerate() {
        seen += count;
        if seen as f64 >= share * total as f64 {
            return bucket as i32 + LOWEST;
        }
    }
    BUCKETS as i32 + LOWEST
}

fn main() {
    let Args { every, states } = Args::parse();
    for (name, mut m) in states.ready() {
        if m.perturbation_active() {
            m.keep_table();
        }
        let Some(orbit) = m.active_orbit() else {
            println!("{name}: drawn directly, no table");
            continue;
        };
        let values: Vec<[f64; 2]> = orbit.values.iter().map(|&v| unsplit(v)).collect();
        let basis = m.perturbation_basis();
        let empty = || vec![[0; BUCKETS]; KINDS];
        let delta = |index: usize| {
            let (x, y) = pixel_centre(index, m.width);
            basis.at(x, y)
        };
        let histograms = (0..m.width * m.height)
            .into_par_iter()
            .step_by(every)
            .map(delta)
            .fold(
                || Recorder {
                    values: &values,
                    histograms: empty(),
                },
                |mut recorder, d| {
                    iterate_tallied(
                        orbit,
                        d,
                        basis.scale_exponent,
                        m.max_iterations,
                        m.bailout,
                        &mut recorder,
                        None,
                    );
                    recorder
                },
            )
            .map(|recorder| recorder.histograms)
            .reduce(empty, merge);
        let pixels = (m.width * m.height).div_ceil(every);
        println!("{name}: table {} levels", orbit.bla.levels());
        for (kind, counts) in histograms.iter().enumerate() {
            let total: u64 = counts.iter().sum();
            if total == 0 {
                continue;
            }
            let past: u64 = counts[(-16 - LOWEST) as usize..].iter().sum();
            println!(
                "  {:<10} {:9.2} per pixel  median 2^{:<4} p99 2^{:<4} p99.9 2^{:<4} past 2^-16 {:.4}%",
                kind_name(kind),
                total as f64 / pixels as f64,
                percentile(counts, 0.5),
                percentile(counts, 0.99),
                percentile(counts, 0.999),
                100.0 * past as f64 / total as f64,
            );
        }
    }
}
