use clap::Parser;
use rsfractal_mandelbrot::antialias::{Accumulator, subframe_offset};
use rsfractal_tools::at_least_one;
use rsfractal_tools::png::{self, Difference};
use rsfractal_tools::state::SizedStates;
use rsfractal_tools::timing::{percent, time};

/// Measures how close anti-aliased CPU renders come to a K×K grid of samples per
/// pixel: mean and RMS error in sRGB code values, the share of pixels off by more
/// than 16/255 and 64/255, and the time per subframe.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Sample counts to render; 1 is the plain frame.
    #[arg(long, value_name = "N,...", value_delimiter = ',', default_value = "1,4,16,32",
        value_parser = at_least_one())]
    samples: Vec<usize>,
    /// Side of the truth's sample grid in each pixel.
    #[arg(long, value_name = "K", default_value_t = 16, value_parser = at_least_one())]
    truth: usize,
    /// Write `DIR/<state>/truth.png` and `samples_N.png`.
    #[arg(long, value_name = "DIR")]
    out: Option<String>,
    #[command(flatten)]
    views: SizedStates,
}

fn main() {
    let options = Args::parse();
    for (name, m) in options.views.ready() {
        let k = options.truth;
        let mut subframe = vec![0u8; m.width * m.height * 4];
        let (ms, truth) = time(|| {
            let mut accumulator = Accumulator::default();
            for j in 0..k {
                for i in 0..k {
                    let cell = |i: usize| (i as f64 + 0.5) / k as f64 - 0.5;
                    m.render_jittered(&mut subframe, (cell(i), cell(j)));
                    accumulator.add(&subframe);
                }
            }
            let mut truth = vec![0u8; subframe.len()];
            accumulator.resolve(&mut truth);
            truth
        });
        println!(
            "{name}: {}x{}, zoom {:.3e}, {} iterations, {:?}, truth {k}x{k} in {:.1}s",
            m.width,
            m.height,
            m.zoom.x,
            m.max_iterations,
            m.rendering,
            ms / 1000.0
        );
        let save = |file: &str, pixels: &[u8]| {
            if let Some(out) = &options.out {
                png::save(format!("{out}/{name}/{file}.png"), m.width, m.height, pixels);
            }
        };
        save("truth", &truth);

        // All counts share one jitter sequence, so carry on from the last sum unless this count is smaller.
        let (mut accumulator, mut spent) = (Accumulator::default(), 0.0);
        for &samples in &options.samples {
            if accumulator.samples() > samples {
                accumulator.clear();
                spent = 0.0;
            }
            while accumulator.samples() < samples {
                let (ms, ()) = time(|| {
                    m.render_jittered(&mut subframe, subframe_offset(accumulator.samples()));
                    accumulator.add(&subframe);
                });
                spent += ms;
            }
            let mut pixels = vec![0u8; truth.len()];
            accumulator.resolve(&mut pixels);
            let difference = Difference::of(&pixels, &truth);
            let count = m.width * m.height;
            let share = |limit| percent(difference.past(limit), count);
            // Red, green and blue only: all pixels are opaque.
            let mean = |sum: u64| sum as f64 / (3 * count) as f64;
            println!(
                "  {samples:>4} samples  mean {:6.2}  rms {:6.2}  >16 {:6.2}%  >64 {:6.2}%  {:7.1} ms/subframe",
                mean(difference.sum),
                mean(difference.squares).sqrt(),
                share(16),
                share(64),
                spent / samples as f64,
            );
            save(&format!("samples_{samples}"), &pixels);
        }
    }
}
