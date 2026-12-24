use std::path::Path;

use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::{EscapeFrame, NOT_ESCAPED};
use rsfractal_mandelbrot::shading::Shading;
use rsfractal_tools::state::SizedStates;
use rsfractal_tools::timing::time;
use rsfractal_tools::truth::{Errors, Escape, Truth, rendered, smooth};
use rsfractal_tools::{png, state};

/// Measures how far the CPU render's escape data is from a far more precise one.
///
/// The `floor` row is the truth at the renderer's f32 pixel positions: a render
/// with no more errors than that is as good as f32 allows. `band` and `>1e-3` are
/// the pixels whose smoothed count is off by more than 0.1 and 1e-3.
///
/// Writes `gt_render.png` (the truth, coloured) and `gt_diff.png` (white: `band`
/// errors; red: inside/outside wrong) next to the state.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Check the truth on N pixels by plain high-precision iteration.
    #[arg(long, value_name = "N", default_value_t = 0)]
    verify: usize,
    /// Write the images to `DIR/<state>` instead.
    #[arg(long, value_name = "DIR")]
    out: Option<String>,
    #[command(flatten)]
    views: SizedStates,
}

fn main() {
    let options = Args::parse();
    for (state, (name, m)) in options.views.states.iter().zip(options.views.ready()) {
        let dir = match &options.out {
            Some(out) => Path::new(out).join(&name),
            None => state::path(state).parent().unwrap().to_path_buf(),
        };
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
            let checked = truth.verify(options.verify);
            let differs = |&&(index, hp): &&(usize, Escape)| {
                let gt = exact[index];
                hp.1 != gt.1 || (hp.1 < max_iterations && (smooth(hp) - smooth(gt)).abs() > 1e-6)
            };
            let wrong: Vec<_> = checked.iter().filter(differs).collect();
            println!(
                "  verified {} pixels in high precision: {} differ",
                checked.len(),
                wrong.len()
            );
            for (index, hp) in wrong {
                println!(
                    "    pixel {index}: high precision {hp:?}, ground truth {:?}",
                    exact[*index]
                );
            }
        }

        // The truth has no stripes or slope.
        let mut plain = m.clone();
        (plain.stripes.enabled, plain.shading) = (false, Shading::default());
        let escape = |&(norm, n): &Escape| {
            if n < max_iterations {
                [n as u32, (norm as f32).to_bits()]
            } else {
                [NOT_ESCAPED, 0]
            }
        };
        let frame = EscapeFrame {
            width,
            height,
            escape: exact.iter().map(escape).collect(),
            extra: None,
        };
        let mut coloured = vec![0; exact.len() * 4];
        plain.colour_escapes(&frame, &mut coloured);
        png::save(dir.join("gt_render.png"), width, height, &coloured);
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
