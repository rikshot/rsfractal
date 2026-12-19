//! `distance <state>... [--size WxH] [--verify N]`
//!
//! Measures the exterior distance estimate both renderers shade with —
//! `Mandelbrot::distance_data`, `2·|z|·ln|z| / |∂z/∂c|` in pixels, from the f32
//! loops with their BLA runs, rebases and changes of scale — against the same
//! estimate worked out far more precisely.
//!
//! The truth is `rsfractal_tools::truth`'s, taken at the pixel's `δc` as the
//! renderer sees it (its f32 basis), so what is measured is the loops'
//! arithmetic and not where the pixel is. `∂z/∂c` rides along as f64 with an
//! exponent of its own, multiplied by `z` taken as `(Z/S + w)·S`, so neither
//! the derivative past 1e308 nor a `z` that passes below f64's range near a
//! deep minibrot is lost. `--verify N` checks that truth on N pixels spread
//! over the frame, iterating each one's own `c` from scratch in high precision
//! with the derivative beside it.
//!
//! Reported over the pixels that escape at the same count in both: the error
//! of the estimate, as `|log2(ours / truth)|`, in percent — its median, 99th
//! percentile and worst — and the share of pixels whose distance shading
//! (`shading::distance_shade`) moves by more than a code value's worth, 1/255.
use rayon::prelude::*;
use rsfractal_mandelbrot::shading::distance_shade;
use rsfractal_mandelbrot::wide::Cx;
use rsfractal_tools::state;
use rsfractal_tools::timing::{quantile, time};
use rsfractal_tools::truth::{Escape, Landed, Truth, rendered};

struct Options {
    states: Vec<String>,
    size: Option<(usize, usize)>,
    verify: usize,
}

fn options() -> Options {
    let mut options = Options {
        states: Vec::new(),
        size: None,
        verify: 0,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => options.size = Some(state::parse_size(args.next())),
            "--verify" => options.verify = args.next().expect("--verify N").parse().unwrap(),
            _ => options.states.push(arg),
        }
    }
    options
}

/// `∂z/∂c` carried beside an iteration.
struct Derivative {
    u: Cx,
    /// The value it belongs to, for the next step.
    z: Cx,
}

impl Derivative {
    fn new() -> Self {
        Self {
            u: Cx::ZERO,
            z: Cx::ZERO,
        }
    }

    fn step(&mut self, landed: &Landed) {
        self.u = (self.z * self.u).scale(1) + Cx::ONE;
        self.z = Cx::new(landed.scaled[0], landed.scaled[1]).scale(landed.k);
    }

    /// `log2` of `|z|·log2|z| / |u|` at the escape, and its count.
    fn distance(self, (norm, n): Escape, max_iterations: usize) -> Option<(f64, usize)> {
        let log2_z = 0.5 * norm.log2();
        (n < max_iterations).then(|| (log2_z + log2_z.log2() - self.u.log2_abs(), n))
    }
}

fn main() {
    let options = options();
    for state in &options.states {
        let m = state::ready(state, options.size);
        let (width, height, max_iterations) = (m.width, m.height, m.max_iterations);
        let spacing = 2.0 * m.zoom.x / width as f64;
        // log2(2·ln 2 / spacing): from |z|·log2|z| / |u| to pixels.
        let bias = 1.0 + std::f64::consts::LN_2.log2() - spacing.log2();

        let (ms, (truth, exact)) = time(|| {
            let truth = Truth::new(&m);
            let exact: Vec<Option<(f64, usize)>> = (0..width * height)
                .into_par_iter()
                .map(|index| {
                    let mut dz = Derivative::new();
                    let escape = truth.perturbed(truth.as_rendered(index), |landed| dz.step(landed));
                    dz.distance(escape, max_iterations)
                })
                .collect();
            (truth, exact)
        });

        let ours = m.distance_data();
        let escapes = rendered(&m);
        let (mut errors, mut shade_moved, mut miscounted) = (Vec::new(), 0usize, 0usize);
        for ((&distance, &(_, count)), exact) in ours.iter().zip(&escapes).zip(&exact) {
            match exact {
                Some((log2_truth, n)) if *n == count => {
                    let log2_truth = log2_truth + bias;
                    errors.push(((distance as f64).log2() - log2_truth).abs());
                    let (a, b) = (distance_shade(distance.log2()), distance_shade(log2_truth as f32));
                    shade_moved += ((a - b).abs() > 1.0 / 255.0) as usize;
                }
                None if count >= max_iterations => {}
                _ => miscounted += 1,
            }
        }
        errors.sort_by(f64::total_cmp);
        let pct = |log2_error: f64| 100.0 * (log2_error.exp2() - 1.0);
        println!(
            "{}: {width}x{height}, zoom {:.3e}, {} compared, {miscounted} escape elsewhere, truth in {:.1}s",
            state::name(state),
            m.zoom.x,
            errors.len(),
            ms / 1000.0
        );
        if !errors.is_empty() {
            println!(
                "  distance error: median {:.4}%  p99 {:.4}%  worst {:.4}%  shading moved >1/255 on {:.3}% of compared",
                pct(quantile(&errors, 0.5)),
                pct(quantile(&errors, 0.99)),
                pct(errors[errors.len() - 1]),
                100.0 * shade_moved as f64 / errors.len() as f64,
            );
        }

        if options.verify > 0 {
            let samples = truth.scatter(options.verify);
            let checks: Vec<(usize, Option<(f64, usize)>)> = samples
                .par_iter()
                .map(|&index| {
                    let mut dz = Derivative::new();
                    let escape = truth.direct_hp(truth.as_rendered(index), |landed| dz.step(landed));
                    (index, dz.distance(escape, max_iterations))
                })
                .collect();
            let mut worst: f64 = 0.0;
            let mut disagree = 0;
            for (index, hp) in checks {
                match (hp, exact[index]) {
                    (Some((a, n)), Some((b, p))) if n == p => worst = worst.max((a - b).abs()),
                    (None, None) => {}
                    _ => disagree += 1,
                }
            }
            println!(
                "  verified {} pixels in high precision: truth within {:.2e}%, {disagree} escape elsewhere",
                samples.len(),
                pct(worst)
            );
        }
    }
}
