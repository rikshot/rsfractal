//! `accuracy [--width W] [--verify N] [--no-refine] [--perturb] [--maps DIR] <state>...`
//!
//! Measures a Smooth CPU render against the truth, pixel by pixel: its escape
//! counts, its smoothed counts, and the colours they come to. It stands for the
//! GPU's too, which the GUI's renderer tests hold to the CPU's, bit for bit.
//!
//! The truth is `ground_truth`'s (`rsfractal_tools::truth`), but settled: f64
//! gets a chaotic pixel wrong now and then, so each one whose count the render
//! disputes is iterated again from scratch in high precision (`--no-refine`
//! skips that). `--verify N` re-checks N pixels spread over the frame the same
//! way. A view on the direct path is also set against the truth at the f32 `c`
//! the renderer iterates, the floor f32 sets, which separates rounding in the
//! pixel → `c` map from rounding in the loop.
//!
//! The colours are the budget mapping's, plain, whatever the state's own: the
//! truth's are worked out from its position on the palette in f64, through the
//! palette table and from the palette itself.
//!
//! `--perturb` draws a view the direct path would draw by perturbation instead,
//! around its centre, to compare the two paths' accuracy.
//!
//! `--width W` renders at that width instead of the state's, keeping its aspect
//! and its zoom. `--maps DIR` writes `<state>_errors.png` there, white where the
//! render misses the truth's iteration count, and the truth as
//! `<state>_truth.png`.
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Mapping, Rendering, pixel_centre};
use rsfractal_mandelbrot::shading::Shading;
use rsfractal_tools::timing::quantile;
use rsfractal_tools::truth::{Escape, Truth, rendered, smooth};
use rsfractal_tools::{png, state};

/// The direct path as it was before the shaders were pinned to explicit fmas:
/// every operation rounded on its own, the map summed left to right. Kept as
/// the reference the fused loop is measured against.
fn plain_direct(m: &Mandelbrot, index: usize) -> Escape {
    let basis = m.view_basis(m.width as f64, m.height as f64);
    let (x, y) = pixel_centre(index, m.width);
    let c = [
        x * basis.step_x[0] + y * basis.step_y[0] + basis.origin[0],
        x * basis.step_x[1] + y * basis.step_y[1] + basis.origin[1],
    ];
    let (mut re, mut im) = (0.0f32, 0.0f32);
    for n in 0..m.max_iterations {
        let norm_sq = re * re + im * im;
        if norm_sq > m.bailout {
            return (norm_sq as f64, n);
        }
        (re, im) = (re * re - im * im + c[0], 2.0 * re * im + c[1]);
    }
    (0.0, m.max_iterations)
}

/// Where `render` disputes the f64 truth the pixel is chaotic, which is also
/// where f64 itself can be wrong, so those are settled by plain iteration in
/// high precision. Returns how many were, and how many counts that changed.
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

/// How many pixels two sets of escapes count differently.
fn miscounted(a: &[Escape], b: &[Escape]) -> usize {
    a.iter().zip(b).filter(|(p, q)| p.1 != q.1).count()
}

fn pct(n: usize, of: usize) -> String {
    format!("{:7.3}%", 100.0 * n as f64 / of.max(1) as f64)
}

struct Options {
    width: Option<usize>,
    verify: usize,
    refine: bool,
    perturb: bool,
    maps: Option<String>,
    states: Vec<String>,
}

fn options() -> Options {
    let mut options = Options {
        width: None,
        verify: 0,
        refine: true,
        perturb: false,
        maps: None,
        states: Vec::new(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--width" => options.width = Some(args.next().expect("--width W").parse().unwrap()),
            "--verify" => options.verify = args.next().expect("--verify N").parse().unwrap(),
            "--maps" => options.maps = Some(args.next().expect("--maps DIR")),
            "--no-refine" => options.refine = false,
            "--perturb" => options.perturb = true,
            _ => options.states.push(arg),
        }
    }
    options
}

fn main() {
    let options = options();
    for state in &options.states {
        let mut m = state::load(state, None);
        m.rendering = Rendering::Smooth;
        m.mapping = Mapping::Budget;
        m.stripes.enabled = false;
        m.shading = Shading::default();
        if let Some(width) = options.width {
            m.set_resolution(width, (m.height * width / m.width).max(1));
        }
        m.update_perturbation_state();
        if options.perturb && !m.perturbation_active() {
            // A view the direct path would draw, drawn instead around its own
            // centre as a reference, to compare the two paths' accuracy.
            m.perturb_about_centre();
        }
        report(&state::name(state), &m, &options);
    }
}

fn report(name: &str, m: &Mandelbrot, options: &Options) {
    let max = m.max_iterations;
    let pixels = m.width * m.height;
    let cpu = rendered(m);
    let mut colours = vec![0u8; pixels * 4];
    m.render(&mut colours);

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

    if options.refine {
        let (disputed, changed) = settle(&truth, Truth::exact, &mut exact, &cpu);
        let changed_at_c = at_f32_c
            .as_mut()
            .map_or(0, |at_c| settle(&truth, Truth::as_rendered, at_c, &cpu).1);
        println!(
            "  disputed pixels re-derived in high precision: {disputed}; f64 had the iteration count wrong at {changed} (and at {changed_at_c} of the f32-c truths)"
        );
    }
    if options.verify > 0 {
        let picked = truth.scatter(options.verify);
        let (checks, truths): (Vec<Escape>, Vec<Escape>) = picked
            .par_iter()
            .map(|&i| (truth.direct_hp(truth.exact(i), |_| ()), exact[i]))
            .unzip();
        let worst = checks
            .iter()
            .zip(&truths)
            .filter(|(hp, t)| hp.1 < max && t.1 < max)
            .map(|(&hp, &t)| (smooth(hp) - smooth(t)).abs())
            .fold(0.0, f64::max);
        println!(
            "  truth vs plain high-precision iteration, {} pixels: {} iteration counts differ, worst |Δsmooth| {worst:.2e}",
            picked.len(),
            miscounted(&checks, &truths)
        );
    }

    let lut = m.build_smooth_lut();
    // The truth's colour through the palette table, and from the palette itself.
    let coloured = |&e: &Escape| {
        if e.1 >= max {
            return ([0, 0, 0, 0xFF], [0, 0, 0, 0xFF]);
        }
        let t = (smooth(e) / max as f64).powf(m.exponent as f64 / 3.0) as f32;
        (Mandelbrot::sample_lut(&lut, t), m.palette_color(t).to_rgba8())
    };
    let (table, palette): (Vec<[u8; 4]>, Vec<[u8; 4]>) = exact.iter().map(coloured).unzip();
    // The pixels off by more than `limit` from `truth` in some channel.
    let off = |truth: &[[u8; 4]], limit: u8| {
        let colours = colours.as_chunks::<4>().0.iter();
        pct(
            colours
                .zip(truth)
                .filter(|(p, q)| png::worst_channel(p, q) > limit)
                .count(),
            pixels,
        )
    };
    let pairs = || cpu.iter().zip(&exact);
    let share = |f: &dyn Fn(usize, usize) -> bool| pct(pairs().filter(|(p, q)| f(p.1, q.1)).count(), pixels);
    let mut errors: Vec<f64> = pairs()
        .filter(|(p, q)| p.1 < max && q.1 < max)
        .map(|(&p, &q)| (smooth(p) - smooth(q)).abs())
        .collect();
    errors.sort_by(f64::total_cmp);
    println!("  against the truth at each pixel's exact centre:");
    for (row, value) in [
        ("interior/exterior wrong", share(&|p, q| (p >= max) != (q >= max))),
        ("iterations wrong", share(&|p, q| p != q)),
        ("iterations off by >1", share(&|p, q| p.abs_diff(q) > 1)),
        ("|Δsmooth| p50", format!("{:8.2e}", quantile(&errors, 0.5))),
        ("|Δsmooth| p99", format!("{:8.2e}", quantile(&errors, 0.99))),
        ("|Δsmooth| p99.9", format!("{:8.2e}", quantile(&errors, 0.999))),
        ("colour differs", off(&table, 0)),
        ("colour >16/255", off(&table, 16)),
        ("colour vs exact palette >1/255", off(&palette, 1)),
        ("colour vs exact palette >16/255", off(&palette, 16)),
    ] {
        println!("    {row:<32} {value}");
    }

    if let Some(at_c) = &at_f32_c {
        println!(
            "  f32 c alone moves {} of escape counts; against the truth at the f32 c, iterations wrong: {}",
            pct(miscounted(at_c, &exact), pixels),
            pct(miscounted(&cpu, at_c), pixels),
        );
        // Interior pixels never reach the loop, so only the escapes are
        // compared.
        let escaped: Vec<usize> = (0..pixels).filter(|&i| exact[i].1 < max).collect();
        let plain = escaped
            .par_iter()
            .filter(|&&i| plain_direct(m, i).1 != exact[i].1)
            .count();
        let fused = escaped.iter().filter(|&&i| cpu[i].1 != exact[i].1).count();
        println!(
            "  escapes with the wrong count, fused loop {} vs plain f32 arithmetic {}",
            pct(fused, escaped.len()),
            pct(plain, escaped.len()),
        );
    }

    if let Some(dir) = &options.maps {
        std::fs::create_dir_all(dir).unwrap();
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
