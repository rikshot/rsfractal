//! `ground_truth <state>... [--size WxH] [--verify N] [--out DIR]`
//!
//! Renders a saved state far more precisely than either renderer can, and
//! measures how far the CPU render strays from it.
//!
//! Every pixel is iterated in f64 around a reference 96 bits more precise than
//! the zoom asks for, with no approximation (`rsfractal_tools::truth`).
//! `--verify N` checks that on N pixels spread over the frame, iterating each
//! one's own `c` from scratch in high precision, and reports any whose escape
//! count differs.
//!
//! The comparison is between the escape data, not the colours: per pixel the
//! iteration count, and the smoothed count the colour is read from. It is set
//! against a floor — the same ground truth taken at the pixel positions as the
//! renderer actually sees them, its f32 `δc` rather than the exact one. A pixel
//! that changes between those two is beyond f32 to settle, so a renderer that
//! gets no more pixels wrong than the floor does is as right as f32 can be.
//!
//! Writes `gt_render.png` (the ground truth in the state's colours) and
//! `gt_diff.png` (white where the CPU's smoothed count is off by more than a
//! tenth, red where it calls the inside out or the outside in) into the
//! state's directory, or `--out`/<state>. `--size` re-renders at another resolution,
//! keeping the zoom's width. Compare a GPU render with `compare gt_render.png
//! gpu_render.png` at the state's own size.
use std::path::Path;

use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_tools::timing::time;
use rsfractal_tools::truth::{Errors, Escape, Truth, rendered, smooth};
use rsfractal_tools::{png, state};

struct Options {
    states: Vec<String>,
    size: Option<(usize, usize)>,
    verify: usize,
    out: Option<String>,
}

fn options() -> Options {
    let mut options = Options {
        states: Vec::new(),
        size: None,
        verify: 0,
        out: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => options.size = Some(state::parse_size(args.next())),
            "--verify" => options.verify = args.next().expect("--verify N").parse().unwrap(),
            "--out" => options.out = Some(args.next().expect("--out DIR")),
            _ => options.states.push(arg),
        }
    }
    options
}

fn main() {
    let options = options();
    for state in &options.states {
        let name = state::name(state);
        let dir = match &options.out {
            Some(out) => Path::new(out).join(&name),
            None => state::path(state).parent().unwrap().to_path_buf(),
        };
        let m = state::ready(state, options.size);
        let (width, height, max_iterations) = (m.width, m.height, m.max_iterations);

        let (ms, (truth, exact, floor)) = time(|| {
            let truth = Truth::new(&m);
            let (exact, floor) = (truth.escapes(Truth::exact), truth.escapes(Truth::as_rendered));
            (truth, exact, floor)
        });
        let cpu = rendered(&m);

        let inside = exact.iter().filter(|p| p.1 >= max_iterations).count();
        println!(
            "{name}: {width}x{height}, zoom {:.3e}, {max_iterations} iterations, reference {} long, {:.1}% inside, {:.1}s",
            m.zoom.x,
            truth.orbit.len(),
            100.0 * inside as f64 / exact.len() as f64,
            ms / 1000.0,
        );
        for (name, a, b) in [
            ("f32 positions (floor)", &floor, &exact),
            ("cpu", &cpu, &exact),
            ("cpu vs floor", &cpu, &floor),
        ] {
            let errors = Errors::of(a, b, max_iterations);
            println!("  {name:<22} {errors}  worst {:.3}", errors.worst);
        }

        if options.verify > 0 {
            let samples = truth.scatter(options.verify);
            let wrong: Vec<String> = samples
                .par_iter()
                .filter_map(|&index| {
                    let hp = truth.direct_hp(truth.exact(index), |_| ());
                    let gt = exact[index];
                    (hp.1 != gt.1 || (hp.1 < max_iterations && (smooth(hp) - smooth(gt)).abs() > 1e-6))
                        .then(|| format!("pixel {index}: high precision {hp:?}, ground truth {gt:?}"))
                })
                .collect();
            println!(
                "  verified {} pixels in high precision: {} differ",
                samples.len(),
                wrong.len()
            );
            for line in wrong {
                println!("    {line}");
            }
        }

        let lut = m.build_smooth_lut();
        let shade = |&(norm, n): &Escape| {
            if n < max_iterations {
                Mandelbrot::sample_lut(&lut, m.palette_position(norm as f32, n))
            } else {
                [0, 0, 0, 0xFF]
            }
        };
        let shaded: Vec<u8> = exact.iter().flat_map(shade).collect();
        std::fs::create_dir_all(&dir).unwrap();
        png::save(dir.join("gt_render.png"), width, height, &shaded);
        let diff: Vec<u8> = cpu
            .iter()
            .zip(&exact)
            .flat_map(|(&p, &q)| {
                let (inside_p, inside_q) = (p.1 >= max_iterations, q.1 >= max_iterations);
                if inside_p != inside_q {
                    [255, 0, 0, 255]
                } else if !inside_p && (smooth(p) - smooth(q)).abs() > 0.1 {
                    [255, 255, 255, 255]
                } else {
                    [0, 0, 0, 255]
                }
            })
            .collect();
        png::save(dir.join("gt_diff.png"), width, height, &diff);
    }
}
