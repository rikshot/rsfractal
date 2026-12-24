use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::{INSIDE, Mandelbrot, Mapping, Rendering};
use rsfractal_mandelbrot::stripes::Stripes;
use rsfractal_tools::rng::Rng;

/// Renders random views in Fast and Smooth on the CPU and counts the pixels that
/// differ. Fast may only differ where it filled a pixel black.
///
/// Exits with 1 if a view differs in more than 0.5% of its pixels, or any pixel
/// differs in another way.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[arg(default_value_t = 40)]
    views: usize,
    #[arg(default_value_t = 1)]
    seed: u64,
    /// Colour the views with stripes as well.
    #[arg(long, env = "STRIPES", value_parser = clap::builder::FalseyValueParser::new())]
    stripes: bool,
}

fn main() {
    let Args {
        views,
        seed,
        stripes: striped,
    } = Args::parse();
    let mut rng = Rng(seed);

    let (mut total, mut differing, mut worst, mut unfilled) = (0usize, 0usize, 0.0f64, 0usize);
    let mut view = 0;
    while view < views {
        let (width, height) = rng.pick(&[(160, 90), (97, 61), (200, 200), (321, 179), (64, 400), (1, 50), (50, 1)]);
        let mut m = Mandelbrot::default();
        m.set_resolution(width, height);
        m.rotation = (rng.unit() - 0.5) * std::f64::consts::TAU;
        let depth = 10f64.powf(-30.0 * rng.unit() * rng.unit());
        let mut aim = (0.0, 0.0);
        let settle = |m: &mut Mandelbrot| {
            // The suggested budget moves a step at a time.
            for _ in 0..6 {
                m.update_perturbation_state();
                m.max_iterations = m.suggested_max_iterations(None);
            }
            m.update_perturbation_state();
        };
        while m.zoom.x > depth {
            settle(&mut m);
            if let Some(probe) = m.probe(24, aim) {
                aim = probe.focus;
            }
            m.zoom_toward_offset((aim.0 * m.zoom.x, aim.1 * m.zoom.x), 0.2 + 0.4 * rng.unit());
        }
        // Without this every frame would be centred on the busiest part of the boundary.
        m.zoom_toward_offset(((rng.unit() - 0.5) * m.zoom.x, (rng.unit() - 0.5) * m.zoom.x), 1.0);
        settle(&mut m);

        // Don't use `rng` here: a seed must give the same views in any colouring.
        m.mapping = [Mapping::Budget, Mapping::Cyclic, Mapping::Linear][view % 3];
        m.shading.distance = view % 2 == 1;
        m.shading.relief = view % 2 == 1;
        if striped {
            m.stripes = Stripes {
                enabled: true,
                density: 1 + view as u32 % 12,
                blend: [1.0, 0.5][view % 2],
                memory: [4.0, 16.0, 128.0][view % 3],
            };
        }
        let render = |rendering| {
            let mut m = m.clone();
            m.rendering = rendering;
            m.image(1)
        };
        let (fast, smooth) = (render(Rendering::Fast), render(Rendering::Smooth));
        let (fast, smooth) = (fast.as_chunks::<4>().0, smooth.as_chunks::<4>().0);
        let black = smooth.iter().filter(|p| **p == INSIDE).count();
        // The fill is only tested where there are both inside and escaped pixels.
        if black * 100 < width * height || black * 100 > 99 * width * height {
            continue;
        }
        let differ = || fast.iter().zip(smooth).filter(|(a, b)| a != b);
        let off = differ().count();
        let miscoloured = differ().filter(|(a, _)| **a != INSIDE).count();
        let share = off as f64 / (width * height) as f64;
        println!(
            "view {view:3}: {width}x{height} zoom {:.1e} {}{} iterations {} perturbed {} black {:5.1}% differing {off} ({:.3}%){}",
            m.zoom.x,
            m.mapping,
            if m.shading.active() { " shaded" } else { "" },
            m.max_iterations,
            m.perturbation_active(),
            100.0 * black as f64 / (width * height) as f64,
            100.0 * share,
            if miscoloured > 0 {
                format!(", {miscoloured} not by filling")
            } else {
                String::new()
            },
        );
        total += width * height;
        differing += off;
        worst = worst.max(share);
        unfilled += miscoloured;
        view += 1;
    }
    println!(
        "{differing} of {total} pixels differ ({:.4}%), worst view {:.3}%",
        100.0 * differing as f64 / total.max(1) as f64,
        100.0 * worst
    );
    if worst > 0.005 || unfilled > 0 {
        std::process::exit(1);
    }
}
