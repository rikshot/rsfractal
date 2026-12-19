use clap::Parser;
use rsfractal_mandelbrot::antialias::Accumulator;
use rsfractal_tools::timing::time;
use rsfractal_tools::{png, state};

/// How close anti-aliasing brings a frame to the image it approximates: each
/// pixel's mean colour over its whole area, a box filter. The truth is a K×K
/// grid of samples a pixel (default 16: 256 samples), one at the centre of each
/// cell, averaged in linear light as the renderers average their subframes; a
/// grid, so it shares no sample with the jitter sequence it judges. Against it,
/// `Mandelbrot::render_antialiased` at each count — one sample is the plain
/// frame — by the mean and RMS error in sRGB code values, the share of pixels
/// off by more than 16/255 in some channel (the speckle) and by more than
/// 64/255, and the CPU time a subframe took. The truth is drawn by the
/// renderers' own arithmetic: what is measured is the sampling, not the
/// arithmetic, whose own error `ground_truth` measures and which is a small
/// fraction of this.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// The counts to render at.
    #[arg(long, value_name = "N,...", value_delimiter = ',', default_value = "1,4,16,32")]
    samples: Vec<usize>,
    /// The side of the truth's grid of samples in each pixel.
    #[arg(long, value_name = "K", default_value_t = 16)]
    truth: usize,
    /// Draw at this size instead of the state's, keeping the zoom's width.
    #[arg(long, value_name = "WxH", value_parser = state::parse_size)]
    size: Option<(usize, usize)>,
    /// Write `DIR/<state>/truth.png` and `samples_N.png`.
    #[arg(long, value_name = "DIR")]
    out: Option<String>,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

/// `a` against `b`: mean and RMS error per channel in code values, and the
/// shares of pixels off by more than 16 and 64 in some channel.
fn error(a: &[u8], b: &[u8]) -> (f64, f64, f64, f64) {
    let (mut sum, mut squares, mut speckled, mut wrong) = (0.0, 0.0, 0usize, 0usize);
    for (p, q) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for (&x, &y) in p[..3].iter().zip(&q[..3]) {
            let d = x.abs_diff(y) as f64;
            sum += d;
            squares += d * d;
        }
        let worst = png::worst_channel(p, q);
        speckled += (worst > 16) as usize;
        wrong += (worst > 64) as usize;
    }
    let pixels = (a.len() / 4) as f64;
    (
        sum / (3.0 * pixels),
        (squares / (3.0 * pixels)).sqrt(),
        100.0 * speckled as f64 / pixels,
        100.0 * wrong as f64 / pixels,
    )
}

fn main() {
    let options = Args::parse();
    for state in &options.states {
        let name = state::name(state);
        let m = state::ready(state, options.size);
        let out = options.out.as_ref().map(|out| {
            let dir = format!("{out}/{name}");
            std::fs::create_dir_all(&dir).unwrap();
            dir
        });

        let started = std::time::Instant::now();
        let k = options.truth.max(1);
        let mut accumulator = Accumulator::default();
        let mut subframe = vec![0u8; m.width * m.height * 4];
        for j in 0..k {
            for i in 0..k {
                let cell = |i: usize| (i as f64 + 0.5) / k as f64 - 0.5;
                m.render_jittered(&mut subframe, (cell(i), cell(j)));
                accumulator.add(&subframe);
            }
        }
        let mut truth = vec![0u8; subframe.len()];
        accumulator.resolve(&mut truth);
        println!(
            "{name}: {}x{}, zoom {:.3e}, {} iterations, {:?}, truth {k}x{k} in {:.1}s",
            m.width,
            m.height,
            m.zoom.x,
            m.max_iterations,
            m.rendering,
            started.elapsed().as_secs_f64()
        );
        if let Some(dir) = &out {
            png::save(format!("{dir}/truth.png"), m.width, m.height, &truth);
        }

        for &samples in &options.samples {
            let mut pixels = vec![0u8; truth.len()];
            let (ms, ()) = time(|| m.render_antialiased(&mut pixels, samples));
            let per_subframe = ms / samples.max(1) as f64;
            let (mean, rms, speckled, wrong) = error(&pixels, &truth);
            println!(
                "  {samples:>4} samples  mean {mean:6.2}  rms {rms:6.2}  >16 {speckled:6.2}%  >64 {wrong:6.2}%  {per_subframe:7.1} ms/subframe"
            );
            if let Some(dir) = &out {
                png::save(format!("{dir}/samples_{samples}.png"), m.width, m.height, &pixels);
            }
        }
    }
}
