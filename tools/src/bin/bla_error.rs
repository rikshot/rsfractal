use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::pixel_centre;
use rsfractal_mandelbrot::perturbation::{Pass, Tally, iterate_tallied, unsplit};
use rsfractal_tools::state;
use rsfractal_tools::truth::ldexp;

/// How much error each kind of pass of the CPU perturbation loop — which the
/// GPU's runs operation for operation — adds on its own, measured pass by pass.
///
/// Every pass of every pixel, or of every Nth, is replayed exactly, in f64, from
/// the loop's own correction at the start of the pass and over the same stored
/// reference values, and the loop's result at the pass's end is set against that:
/// the pass's own error, apart from whatever the passes before it got wrong. An
/// exact step loses an f32 rounding; a run of the BLA table loses the `δ²` terms
/// its linearisation drops and the rounding of its coefficients to f32, which can
/// be far more than its result's own rounding where its two terms cancel.
///
/// Prints, per state and per kind of pass (exact steps, rescaled steps, runs by
/// length), how many there were per pixel, and the median, the 99th and the
/// 99.9th percentile of their relative error in powers of two, with the share
/// past 2^-16. Compare two builds' output to see what a change to the table costs
/// in accuracy, pass by pass, before ground_truth's whole-frame counts.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Replay every Nth pixel.
    #[arg(long, value_name = "N", default_value_t = 1)]
    every: usize,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

/// Histogram buckets: `floor(log2(error))` from `LOWEST` up, the first and
/// last catching everything beyond.
const LOWEST: i32 = -64;
const BUCKETS: usize = 81;

/// Exact steps, rescaled steps, then runs of `2^j` at `KINDS_RUNS + j - 1`.
const KINDS: usize = 34;

fn kind_name(kind: usize) -> String {
    match kind {
        0 => "exact".into(),
        1 => "rescaled".into(),
        j => format!("run {}", 1u64 << (j - 1)),
    }
}

struct Histograms {
    counts: Vec<[u64; BUCKETS]>,
    pixels: u64,
}

impl Histograms {
    fn new() -> Self {
        Self {
            counts: vec![[0; BUCKETS]; KINDS],
            pixels: 0,
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (mine, theirs) in self.counts.iter_mut().zip(&other.counts) {
            for (a, b) in mine.iter_mut().zip(theirs) {
                *a += b;
            }
        }
        self.pixels += other.pixels;
        self
    }
}

/// Replays each pass in f64 and files its error.
struct Recorder<'a> {
    values: &'a [[f64; 2]],
    histograms: Histograms,
}

impl Tally for Recorder<'_> {
    fn pass(&mut self, pass: &Pass) {
        // Everything in units of the scale the pass started at, 2^k.
        let ([w_re, w_im], k) = pass.before;
        let ([d_re, d_im], k0) = pass.d;
        let s = ldexp(1.0, k);
        let d = [ldexp(d_re as f64, k0 - k), ldexp(d_im as f64, k0 - k)];
        let mut u = [w_re as f64, w_im as f64];
        for z in &self.values[pass.m..pass.m + pass.stride] {
            let sq = [u[0] * u[0] - u[1] * u[1], 2.0 * u[0] * u[1]];
            u = [
                2.0 * (z[0] * u[0] - z[1] * u[1]) + s * sq[0] + d[0],
                2.0 * (z[0] * u[1] + z[1] * u[0]) + s * sq[1] + d[1],
            ];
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
        self.histograms.counts[kind.min(KINDS - 1)][bucket] += 1;
    }
}

/// The bucket below which `share` of `counts` lies, as a power of two.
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
    for state in states {
        let m = state::ready(&state, None);
        let name = state::name(&state);
        let Some(orbit) = m.active_orbit() else {
            println!("{name}: drawn directly, no table");
            continue;
        };
        let values: Vec<[f64; 2]> = orbit.values.iter().map(|&v| unsplit(v)).collect();
        let basis = m.perturbation_basis(m.width as f64, m.height as f64);
        let histograms = (0..m.width * m.height)
            .into_par_iter()
            .step_by(every)
            .fold(
                || Recorder {
                    values: &values,
                    histograms: Histograms::new(),
                },
                |mut recorder, index| {
                    let (x, y) = pixel_centre(index, m.width);
                    let d = basis.at(x, y);
                    iterate_tallied(
                        orbit,
                        d,
                        basis.scale_exponent,
                        m.max_iterations,
                        m.bailout,
                        &mut recorder,
                        None,
                    );
                    recorder.histograms.pixels += 1;
                    recorder
                },
            )
            .map(|recorder| recorder.histograms)
            .reduce(Histograms::new, Histograms::merge);
        println!("{name}: table {} levels", orbit.bla.levels());
        for (kind, counts) in histograms.counts.iter().enumerate() {
            let total: u64 = counts.iter().sum();
            if total == 0 {
                continue;
            }
            let past: u64 = counts[(-16 - LOWEST) as usize..].iter().sum();
            println!(
                "  {:<10} {:9.2} per pixel  median 2^{:<4} p99 2^{:<4} p99.9 2^{:<4} past 2^-16 {:.4}%",
                kind_name(kind),
                total as f64 / histograms.pixels as f64,
                percentile(counts, 0.5),
                percentile(counts, 0.99),
                percentile(counts, 0.999),
                100.0 * past as f64 / total as f64,
            );
        }
    }
}
