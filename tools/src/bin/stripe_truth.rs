use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{COLORING_LUT_SIZE, Coloring, Mapping};
use rsfractal_tools::state;
use rsfractal_tools::timing::{quantile, time};
use rsfractal_tools::truth::Truth;

/// Measures how far the renderers' stripe average strays from the true one.
///
/// Every pixel is iterated in f64 with no approximation
/// (`rsfractal_tools::truth`), so every iteration's term is taken from that
/// iteration's own `z`: `½ + ½·sin(s·arg z)` through f64's `atan2` and `sin`.
/// The terms are averaged with the renderers' weights and interpolated by the
/// escape's smooth fraction, all in f64, at the pixel positions the renderer
/// itself sees, its f32 `δc`. That is set against the CPU's palette positions
/// (`Mandelbrot::colour_data`), which the GPU's are to the bit.
///
/// Prints, over the pixels both call escaped with the same count, the median
/// and 99th percentile of the difference and the share past one palette entry
/// (1/4096) and past a twentieth of the palette. A state is measured with its
/// stripes, or the default ones if it has none on, at a blend of one, along a
/// ramp that does not wrap.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Draw at this size instead of the state's, keeping the zoom's width.
    #[arg(long, value_name = "WxH", value_parser = state::parse_size)]
    size: Option<(usize, usize)>,
    /// Write both averages as grey levels, `DIR/<state>_truth.png` and
    /// `DIR/<state>_cpu.png`, to see whether a noisy stripe is the truth's own.
    #[arg(long, value_name = "DIR")]
    out: Option<String>,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

/// The stripe colouring's constants, in f64.
struct Stripes {
    density: f64,
    alpha: f64,
    beta: f64,
    bailout: f64,
}

/// The stripe average of the point `δc` from the centre, and its escape count.
fn stripe_average(truth: &Truth, dc: [f64; 2], max_iterations: usize, stripes: &Stripes) -> (f64, usize) {
    // The weighted sum of the terms and the weights' own, before the last
    // iteration and after it.
    let (mut before, mut now) = ((0.0, 0.0), (0.0, 0.0));
    let (norm, n) = truth.perturbed(dc, |landed| {
        // The argument from whichever form still has its digits.
        let z = if landed.z[0].abs().max(landed.z[1].abs()) > 1e-200 {
            landed.z
        } else {
            landed.scaled
        };
        let t = 0.5 + 0.5 * (stripes.density * z[1].atan2(z[0])).sin();
        before = now;
        now = (
            stripes.beta * now.0 + stripes.alpha * t,
            stripes.beta * now.1 + stripes.alpha,
        );
    });
    if n >= max_iterations {
        return (0.0, n);
    }
    let fraction = (1.0 - (norm.ln() / stripes.bailout.ln()).log2()).clamp(0.0, 1.0);
    let after = now.0 / now.1;
    let before = if before.1 > 0.0 { before.0 / before.1 } else { after };
    (before + fraction * (after - before), n)
}

fn main() {
    let Args { size, out, states } = Args::parse();
    for state in &states {
        let mut m = state::load(state, size);
        m.stripes.enabled = true;
        // All stripes, along a ramp that does not wrap: the position is then
        // the stripe average itself.
        m.stripes.blend = 1.0;
        (m.coloring, m.mapping) = (Coloring::LCH, Mapping::Budget);
        m.update_perturbation_state();
        let (width, height, max_iterations) = (m.width, m.height, m.max_iterations);
        let setup = m.stripes.setup(m.bailout).unwrap();
        let stripes = Stripes {
            density: setup.density as f64,
            alpha: setup.alpha as f64,
            beta: setup.beta as f64,
            bailout: m.bailout as f64,
        };

        let (ms, truth) = time(|| {
            let truth = Truth::new(&m);
            (0..width * height)
                .into_par_iter()
                .map(|index| stripe_average(&truth, truth.as_rendered(index), max_iterations, &stripes))
                .collect::<Vec<_>>()
        });
        let cpu = m.colour_data();
        if let Some(dir) = &out {
            let name = state::name(state);
            std::fs::create_dir_all(dir).unwrap();
            let grey = |values: Vec<f64>, suffix: &str| {
                let bytes = values
                    .iter()
                    .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
                    .collect();
                image::GrayImage::from_raw(width as u32, height as u32, bytes)
                    .unwrap()
                    .save(format!("{dir}/{name}_{suffix}.png"))
                    .unwrap();
            };
            let escaped = |(v, n): (f64, usize)| if n < max_iterations { v } else { 0.0 };
            grey(truth.iter().map(|&p| escaped(p)).collect(), "truth");
            grey(cpu.iter().map(|&(v, n)| escaped((v as f64, n))).collect(), "cpu");
        }

        let mut errors: Vec<f64> = truth
            .iter()
            .zip(&cpu)
            .filter(|((_, n), (_, k))| n == k && *n < max_iterations)
            .map(|((t, _), (c, _))| (t - *c as f64).abs())
            .collect();
        errors.sort_by(f64::total_cmp);
        let count = errors.len().max(1);
        let past = |limit: f64| 100.0 * errors.iter().filter(|&&e| e > limit).count() as f64 / count as f64;
        println!(
            "{state}: {width}x{height}, zoom {:.3e}, stripes {} / memory {}, {} of {} pixels escape alike, {:.1}s",
            m.zoom.x,
            setup.density,
            m.stripes.memory,
            errors.len(),
            width * height,
            ms / 1000.0,
        );
        println!(
            "  |cpu - truth|: median {:.2e}, 99% {:.2e}, max {:.2e}; past one entry {:.3}%, past 1/20 {:.3}%",
            quantile(&errors, 0.5),
            quantile(&errors, 0.99),
            quantile(&errors, 1.0),
            past(1.0 / COLORING_LUT_SIZE as f64),
            past(0.05),
        );
    }
}
