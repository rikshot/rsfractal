use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{INSIDE, Mandelbrot, Mapping, Rendering};
use rsfractal_mandelbrot::shading::Shading;
use rsfractal_tools::png::{self, Difference};
use rsfractal_tools::state::SizedStates;
use rsfractal_tools::timing::{percent, quantile, sorted};
use rsfractal_tools::truth::{Escape, Truth, escapes_of, smooth};

/// Measures a Smooth CPU render against the truth, pixel by pixel: escape counts,
/// smoothed counts and colours (in the budget mapping, without stripes or shading).
///
/// Views drawn directly are also compared with the truth at `c` rounded to f32.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Check the truth on N pixels by plain high-precision iteration.
    #[arg(long, value_name = "N", default_value_t = 0)]
    verify: usize,
    /// Trust f64 where the render disagrees, instead of redoing those pixels in
    /// high precision.
    #[arg(long)]
    no_refine: bool,
    /// Write the truth, and a map with wrong iteration counts in white.
    #[arg(long, value_name = "DIR")]
    maps: Option<String>,
    #[command(flatten)]
    views: SizedStates,
}

/// Iterates the pixels where `render` disagrees in high precision, as f64 can be wrong there. Returns how many there
/// were, and how many counts changed.
fn settle<'a>(
    truth: &Truth<'a>,
    at: fn(&Truth<'a>, usize) -> [f64; 2],
    escapes: &mut [Escape],
    render: &[Escape],
) -> (usize, usize) {
    let disputed: Vec<usize> = (0..render.len()).filter(|&i| render[i].1 != escapes[i].1).collect();
    let settled: Vec<Escape> = disputed
        .par_iter()
        .map(|&i| truth.direct_hp(at(truth, i), |_| ()))
        .collect();
    let mut changed = 0;
    for (&i, escape) in disputed.iter().zip(settled) {
        changed += (escape.1 != escapes[i].1) as usize;
        escapes[i] = escape;
    }
    (disputed.len(), changed)
}

fn miscounted(a: &[Escape], b: &[Escape]) -> usize {
    a.iter().zip(b).filter(|(p, q)| p.1 != q.1).count()
}

fn pct(n: usize, of: usize) -> String {
    format!("{:7.3}%", percent(n, of))
}

fn main() {
    let options = Args::parse();
    for (name, mut m) in options.views.load() {
        m.rendering = Rendering::Smooth;
        m.mapping = Mapping::Budget;
        m.stripes.enabled = false;
        m.shading = Shading::default();
        m.update_perturbation_state();
        report(&name, &m, &options);
    }
}

fn report(name: &str, m: &Mandelbrot, options: &Args) {
    let max = m.max_iterations;
    let pixels = m.width * m.height;
    let frame = m.escape_frame();
    let mut colours = vec![0u8; pixels * 4];
    m.colour_escapes(&frame, &mut colours);
    let cpu = escapes_of(&frame, max);

    let truth = Truth::new(m);
    let mut exact = truth.escapes(Truth::exact);
    let mut at_f32_c = (!m.perturbation_active()).then(|| truth.escapes(Truth::as_rendered));
    println!(
        "== {name}: {}x{}, {max} iterations, {} path, reference {} long",
        m.width,
        m.height,
        if m.perturbation_active() {
            "perturbation"
        } else {
            "direct"
        },
        truth.orbit.len()
    );

    if !options.no_refine {
        let (disputed, changed) = settle(&truth, Truth::exact, &mut exact, &cpu);
        let changed_at_c = at_f32_c
            .as_mut()
            .map_or(0, |at_c| settle(&truth, Truth::as_rendered, at_c, &cpu).1);
        println!(
            "  disputed pixels re-derived in high precision: {disputed}; f64 had the iteration count wrong at {changed} (and at {changed_at_c} of the f32-c truths)"
        );
    }
    if options.verify > 0 {
        let errors = truth.check(&exact, options.verify);
        println!(
            "  truth against high precision, {} pixels: {errors}  worst {:.1e}",
            options.verify, errors.worst
        );
    }

    let lut = m.build_smooth_lut();
    let coloured = |&e: &Escape| {
        if e.1 >= max {
            return (INSIDE, INSIDE);
        }
        let t = (smooth(e) / max as f64).powf(m.exponent as f64 / 3.0) as f32;
        (Mandelbrot::sample_lut(&lut, t), m.palette_color(t).to_rgba8())
    };
    let (table, palette): (Vec<[u8; 4]>, Vec<[u8; 4]>) = exact.iter().map(coloured).unzip();
    let from_table = Difference::of(&colours, table.as_flattened());
    let from_palette = Difference::of(&colours, palette.as_flattened());
    let pairs = || cpu.iter().zip(&exact);
    let share = |f: &dyn Fn(usize, usize) -> bool| pct(pairs().filter(|(p, q)| f(p.1, q.1)).count(), pixels);
    let escaped = pairs().filter(|(p, q)| p.1 < max && q.1 < max);
    let errors = sorted(escaped.map(|(&p, &q)| (smooth(p) - smooth(q)).abs()).collect());
    println!("  against the truth at each pixel's exact centre:");
    for (row, value) in [
        ("interior/exterior wrong", share(&|p, q| (p >= max) != (q >= max))),
        ("iterations wrong", share(&|p, q| p != q)),
        ("iterations off by >1", share(&|p, q| p.abs_diff(q) > 1)),
        ("|Δsmooth| p50", format!("{:8.2e}", quantile(&errors, 0.5))),
        ("|Δsmooth| p99", format!("{:8.2e}", quantile(&errors, 0.99))),
        ("|Δsmooth| p99.9", format!("{:8.2e}", quantile(&errors, 0.999))),
        ("colour differs", pct(from_table.past(0), pixels)),
        ("colour >16/255", pct(from_table.past(16), pixels)),
        ("colour vs exact palette >1/255", pct(from_palette.past(1), pixels)),
        ("colour vs exact palette >16/255", pct(from_palette.past(16), pixels)),
    ] {
        println!("    {row:<32} {value}");
    }

    if let Some(at_c) = &at_f32_c {
        println!(
            "  f32 c alone moves {} of escape counts; against the truth at the f32 c, iterations wrong: {}",
            pct(miscounted(at_c, &exact), pixels),
            pct(miscounted(&cpu, at_c), pixels),
        );
    }

    if let Some(dir) = &options.maps {
        let errors: Vec<u8> = pairs()
            .flat_map(|(p, q)| if p.1 == q.1 { [40, 40, 40, 255] } else { [255; 4] })
            .collect();
        png::save(format!("{dir}/{name}_errors.png"), m.width, m.height, &errors);
        png::save(
            format!("{dir}/{name}_truth.png"),
            m.width,
            m.height,
            table.as_flattened(),
        );
    }
}
