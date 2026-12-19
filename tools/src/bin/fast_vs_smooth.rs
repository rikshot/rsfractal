use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Mapping, Rendering};
use rsfractal_mandelbrot::stripes::Stripes;

/// Renders random views at both qualities on the CPU and counts the pixels where
/// Fast differs from Smooth.
///
/// Fast is meant to draw Smooth's image, differing only where its fill skips a
/// capped region's pixels and an escaping channel finer than a pixel ran
/// through them. Each view is found by a steered descent from the default view
/// to a random depth, shallow or perturbed, with a random rotation, frame size
/// and final offset; only frames with both capped and escaped pixels count.
/// The views are coloured by each mapping in turn: the budget, the cyclic and
/// the linear; and every other one is shaded, by distance and relief, which
/// Fast does as it traces.
/// Prints one line per view and a summary; exits non-zero if any view differs
/// in more than 0.5% of its pixels, or if any pixel differs other than by
/// having been filled black.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[arg(default_value_t = 40)]
    views: usize,
    #[arg(default_value_t = 1)]
    seed: u64,
    /// Colour every view by stripe average too, at a density and memory that
    /// change from view to view, shaded or not.
    #[arg(long, env = "STRIPES", value_parser = clap::builder::FalseyValueParser::new())]
    stripes: bool,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[(self.next() * items.len() as f64) as usize % items.len()]
    }
}

fn main() {
    let Args {
        views,
        seed,
        stripes: striped,
    } = Args::parse();
    let mut rng = Rng(seed.max(1).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);

    let (mut total, mut differing, mut worst, mut unfilled) = (0usize, 0usize, 0.0f64, 0usize);
    let mut view = 0;
    while view < views {
        let (width, height) = rng.pick(&[(160, 90), (97, 61), (200, 200), (321, 179), (64, 400), (1, 50), (50, 1)]);
        let mut m = Mandelbrot::default();
        m.set_resolution(width, height);
        m.rotation = (rng.next() - 0.5) * std::f64::consts::TAU;
        let depth = 10f64.powf(-30.0 * rng.next() * rng.next());
        let mut aim = (0.0, 0.0);
        let settle = |m: &mut Mandelbrot| {
            // The budget follows the view a step at a time; let it catch up.
            for _ in 0..6 {
                m.update_perturbation_state();
                m.max_iterations = m.suggested_max_iterations(width as f64, None);
            }
            m.update_perturbation_state();
        };
        while m.zoom.x > depth {
            settle(&mut m);
            if let Some(probe) = m.probe(24, aim) {
                aim = probe.focus;
            }
            m.zoom_toward_offset((aim.0 * m.zoom.x, aim.1 * m.zoom.x), 0.2 + 0.4 * rng.next());
        }
        // Off the steering's choice, so the frames sit on the boundary at
        // different angles rather than always centred on its busiest part.
        m.zoom_toward_offset(((rng.next() - 0.5) * m.zoom.x, (rng.next() - 0.5) * m.zoom.x), 1.0);
        settle(&mut m);

        // Each mapping in turn, without a draw of the generator, so a seed
        // still picks the views it always picked.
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
            let mut pixels = vec![0u8; width * height * 4];
            m.render(&mut pixels);
            pixels
        };
        let (fast, smooth) = (render(Rendering::Fast), render(Rendering::Smooth));
        let black = smooth.chunks(4).filter(|p| *p == [0, 0, 0, 0xFF]).count();
        // Only a frame with both sides of the boundary in it tests the fill.
        if black * 100 < width * height || black * 100 > 99 * width * height {
            continue;
        }
        let off = fast.chunks(4).zip(smooth.chunks(4)).filter(|(a, b)| a != b).count();
        // A pixel Fast iterated comes out as Smooth's: only a filled one, black,
        // may differ.
        let miscoloured = fast
            .chunks(4)
            .zip(smooth.chunks(4))
            .filter(|(a, b)| a != b && *a != [0, 0, 0, 0xFF])
            .count();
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
