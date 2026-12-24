use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{COLORING_LUT_SIZE, NOT_ESCAPED};
use rsfractal_tools::png;
use rsfractal_tools::state::SizedStates;
use rsfractal_tools::timing::{quantile, sorted, time};
use rsfractal_tools::truth::Truth;

/// Measures the error of the renderers' stripe average against an exact f64 one.
///
/// Prints the median, p99 and largest difference, and the share of pixels off by
/// more than one palette entry (1/4096) and by 1/20 of the palette.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Write both averages as grey images.
    #[arg(long, value_name = "DIR")]
    out: Option<String>,
    #[command(flatten)]
    views: SizedStates,
}

struct Stripes {
    density: f64,
    alpha: f64,
    beta: f64,
    bailout: f64,
}

fn stripe_average(truth: &Truth, dc: [f64; 2], max_iterations: usize, stripes: &Stripes) -> (f64, usize) {
    // (weighted terms, weights), before and after the last iteration.
    let (mut before, mut now) = ((0.0, 0.0), (0.0, 0.0));
    let (norm, n) = truth.perturbed(dc, |landed| {
        // Near f64's lower limit `z` loses digits; `scaled` doesn't.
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
    let Args { out, views } = Args::parse();
    for (name, mut m) in views.load() {
        m.stripes.enabled = true;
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
        let frame = m.escape_frame();
        let averages = frame.extra.expect("the frame stripes");
        let cpu: Vec<(f32, usize)> = (frame.escape.iter().zip(&averages))
            .map(|(&[n, _], extra)| match n {
                NOT_ESCAPED => (0.0, max_iterations),
                n => (f32::from_bits(extra[0]), n as usize),
            })
            .collect();
        if let Some(dir) = &out {
            let grey = |values: Vec<f64>, suffix: &str| {
                let level = |v: &f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                let pixels: Vec<u8> = values.iter().map(level).flat_map(|v| [v, v, v, 0xFF]).collect();
                png::save(format!("{dir}/{name}_{suffix}.png"), width, height, &pixels);
            };
            let escaped = |(v, n): (f64, usize)| if n < max_iterations { v } else { 0.0 };
            grey(truth.iter().map(|&p| escaped(p)).collect(), "truth");
            grey(cpu.iter().map(|&(v, n)| escaped((v as f64, n))).collect(), "cpu");
        }

        let alike = (truth.iter().zip(&cpu)).filter(|((_, n), (_, k))| n == k && *n < max_iterations);
        let errors = sorted(alike.map(|((t, _), (c, _))| (t - *c as f64).abs()).collect());
        let count = errors.len().max(1);
        let past = |limit: f64| 100.0 * errors.iter().filter(|&&e| e > limit).count() as f64 / count as f64;
        println!(
            "{name}: {width}x{height}, zoom {:.3e}, stripes {} / memory {}, {} of {} pixels escape alike, {:.1}s",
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
