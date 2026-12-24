use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::NOT_ESCAPED;
use rsfractal_mandelbrot::shading::distance_shade;
use rsfractal_mandelbrot::wide::Cx;
use rsfractal_tools::state::SizedStates;
use rsfractal_tools::timing::{quantile, sorted, time};
use rsfractal_tools::truth::{Escape, Landed, Truth};

/// Measures the error of the renderers' distance estimate, `2·|z|·ln|z| / |∂z/∂c|`
/// in pixels, against a far more precise one.
///
/// Prints the median, p99 and worst error, and the share of pixels whose shading
/// moves by more than 1/255. Pixels that escape at another count are left out.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Check the truth on N pixels by plain high-precision iteration.
    #[arg(long, value_name = "N", default_value_t = 0)]
    verify: usize,
    #[command(flatten)]
    views: SizedStates,
}

/// `∂z/∂c`, in `Cx` because it can overflow f64.
struct Derivative {
    u: Cx,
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

    /// `log2(|z|·log2|z| / |u|)` at the escape, and the iteration count.
    fn distance(self, (norm, n): Escape, max_iterations: usize) -> Option<(f64, usize)> {
        let log2_z = 0.5 * norm.log2();
        (n < max_iterations).then(|| (log2_z + log2_z.log2() - self.u.log2_abs(), n))
    }
}

fn main() {
    let options = Args::parse();
    for (name, mut m) in options.views.load() {
        m.shading.distance = true;
        m.update_perturbation_state();
        let (width, height, max_iterations) = (m.width, m.height, m.max_iterations);
        // log2(2·ln 2 / spacing): converts to pixels.
        let bias = 1.0 + std::f64::consts::LN_2.log2() - m.pixel_spacing().log2();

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

        let frame = m.escape_frame();
        let ours = frame.extra.expect("the frame shades");
        let (mut errors, mut shade_moved, mut miscounted) = (Vec::new(), 0usize, 0usize);
        for ((extra, &[count, _]), exact) in ours.iter().zip(&frame.escape).zip(&exact) {
            match exact {
                Some((log2_truth, n)) if *n == count as usize => {
                    let distance = f32::from_bits(extra[1]);
                    let log2_truth = log2_truth + bias;
                    errors.push((distance as f64 - log2_truth).abs());
                    let (a, b) = (distance_shade(distance), distance_shade(log2_truth as f32));
                    shade_moved += ((a - b).abs() > 1.0 / 255.0) as usize;
                }
                None if count == NOT_ESCAPED => {}
                _ => miscounted += 1,
            }
        }
        let errors = sorted(errors);
        let pct = |log2_error: f64| 100.0 * (log2_error.exp2() - 1.0);
        println!(
            "{name}: {width}x{height}, zoom {:.3e}, {} compared, {miscounted} escape elsewhere, truth in {:.1}s",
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
