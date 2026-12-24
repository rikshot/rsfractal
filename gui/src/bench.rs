//! The `--bench` mode, which times the GPU.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::builder::RangedU64ValueParser;
use rsfractal_gpu::device::request_device;
use rsfractal_gpu::{ColourParams, FRACTAL_FORMAT, GpuTimer, MandelbrotRenderer, Uniforms, read_back, texture, wgpu};
use rsfractal_mandelbrot::mandelbrot::PIXEL_CENTRE;

use crate::headless::{fits, load_dump, save_png};

/// Median, minimum and 90th percentile in milliseconds; zeroes if empty.
pub(crate) fn summary(times: &[Duration]) -> (f64, f64, f64) {
    let mut sorted = times.to_vec();
    sorted.sort();
    let at = |q: f64| {
        sorted
            .get(((sorted.len().max(1) - 1) as f64 * q).round() as usize)
            .map_or(0.0, |d| d.as_secs_f64() * 1000.0)
    };
    (at(0.5), at(0.0), at(0.9))
}

const WARM_UP: usize = 3;

/// `draw` gets the number of draws before it.
fn measure(frames: usize, draw: impl FnMut(usize) -> Duration) -> String {
    let times: Vec<Duration> = (0..frames + WARM_UP).map(draw).skip(WARM_UP).collect();
    let (median, min, p90) = summary(&times);
    format!("median {median:.3} ms, min {min:.3}, p90 {p90:.3}")
}

/// Times the GPU drawing each saved view.
///
/// Draws each view N times, one at a time after three warm-up draws, and prints
/// the median, minimum and 90th percentile of the GPU time per frame.
///
/// Times come from timestamp queries if the adapter has them, otherwise from the
/// wait for the queue to go idle, which includes the submission overhead.
/// To compare two builds, use `tools/ab_rotate.py`, which alternates them: a
/// single run on a busy machine says little.
#[derive(clap::Args)]
#[command(verbatim_doc_comment)]
pub(crate) struct Bench {
    /// Draws of each view.
    #[arg(long, value_name = "N", default_value_t = 31,
        value_parser = RangedU64ValueParser::<usize>::new().range(1..))]
    frames: usize,
    /// Draw at this size instead of the state's, keeping the view's horizontal extent.
    #[arg(long, value_name = "WxH", value_parser = size)]
    size: Option<(usize, usize)>,
    /// Save each view's last frame as `DIR/<name>.png`, named after the state's
    /// directory, to check that two builds draw the same.
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// Also time the pass that adds an anti-aliased subframe to the average.
    #[arg(long)]
    accumulate: bool,
    /// Also time the colour pass alone, which is all that a change of colours costs.
    #[arg(long)]
    recolour: bool,
    /// Saved views: a `state.json`, or a directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

pub(crate) fn size(value: &str) -> Result<(usize, usize), String> {
    value
        .split_once('x')
        .and_then(|(width, height)| Some((width.parse().ok()?, height.parse().ok()?)))
        .filter(|&(width, height)| width > 0 && height > 0)
        .ok_or_else(|| "a size is WIDTHxHEIGHT, as 640x360".into())
}

/// Returns the GPU time, or the wall time if `timer` has none.
fn timed(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    timer: Option<&GpuTimer>,
    encode: impl FnOnce(&mut wgpu::CommandEncoder),
) -> Duration {
    let mut encoder = device.create_command_encoder(&Default::default());
    encode(&mut encoder);
    let start = Instant::now();
    queue.submit(std::iter::once(encoder.finish()));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the GPU finishes its work");
    let wall = start.elapsed();
    timer.and_then(|t| t.read(device, queue)).unwrap_or(wall)
}

impl Bench {
    pub(crate) fn run(self) -> Result<()> {
        let frames = self.frames;
        let (adapter, device, queue) = request_device(&wgpu::Instance::default(), None);
        let gpu = (&device, &queue);
        let timer = GpuTimer::new(&device, &queue);
        let timer = timer.as_ref();
        let info = adapter.get_info();
        let timing = GpuTimer::describe(timer);
        eprintln!("{} ({:?}), timed by {timing}", info.name, info.backend);

        for arg in &self.states {
            let (dir, mut mandelbrot) = load_dump(arg)?;
            if let Some((width, height)) = self.size {
                mandelbrot.set_resolution(width, height);
            }
            fits(&device.limits(), (mandelbrot.width, mandelbrot.height))
                .with_context(|| format!("{}: no target to draw into", dir.display()))?;
            mandelbrot.update_perturbation_state();

            let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
            if !renderer.sync(&device, &queue, &mandelbrot) {
                bail!("{}: the reference orbit is past what this GPU can bind", dir.display());
            }
            let size = (mandelbrot.width as u32, mandelbrot.height as u32);
            let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
            let target = texture(&device, "bench target", size, FRACTAL_FORMAT, usage);
            let view = target.create_view(&Default::default());
            let uniforms = Uniforms::of(&mandelbrot, PIXEL_CENTRE);
            let colour = ColourParams::of(&mandelbrot);
            let planes = renderer.planes(&device, size, uniforms.extra());

            let drawn = measure(frames, |_| {
                timed(gpu, timer, |encoder| {
                    renderer.draw(&device, &queue, encoder, &planes, &view, &uniforms, &colour, timer);
                })
            });
            println!(
                "{} {}x{} {}: {drawn} over {frames} frames",
                dir.display(),
                mandelbrot.width,
                mandelbrot.height,
                if mandelbrot.perturbation_active() {
                    "perturbation"
                } else {
                    "direct"
                },
            );
            if self.recolour {
                let recoloured = measure(frames, |_| {
                    timed(gpu, timer, |encoder| {
                        let writes = timer.map(GpuTimer::writes);
                        renderer.colour(&queue, encoder, &planes, &view, &colour, writes);
                    })
                });
                println!("  recolour: {recoloured}");
            }
            if self.accumulate {
                let accumulation = renderer
                    .accumulation(&device, size.0, size.1)
                    .with_context(|| format!("{}: the sums are past what this GPU can bind", dir.display()))?;
                let accumulated = measure(frames, |added| {
                    timed(gpu, timer, |encoder| {
                        let writes = timer.map(GpuTimer::writes);
                        renderer.add_subframe(&queue, encoder, &accumulation, &view, added + 1, writes);
                    })
                });
                println!("  accumulate: {accumulated}");
            }
            if let Some(out) = &self.out {
                std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
                // Canonical, because `.` and `..` have no file name.
                let whole = dir
                    .canonicalize()
                    .with_context(|| format!("finding {}", dir.display()))?;
                let name = whole.file_name().map_or("state".into(), |name| name.to_string_lossy());
                let path = out.join(format!("{name}.png"));
                save_png(&path, &mandelbrot, read_back(&device, &queue, &target))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::tests::scratch_dir;
    use crate::tests::run;
    use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

    #[test]
    fn summaries_read_the_median_the_minimum_and_the_slow_tail() {
        let ms = |n: u64| Duration::from_millis(n);
        let times: Vec<Duration> = (1..=11).rev().map(ms).collect();
        assert_eq!(summary(&times), (6.0, 1.0, 10.0));
        assert_eq!(summary(&[]), (0.0, 0.0, 0.0));
    }

    #[test]
    fn the_bench_draws_and_saves_each_state() {
        let dir = scratch_dir("bench");
        let mut m = Mandelbrot::default();
        m.set_resolution(48, 32);
        std::fs::write(dir.join("state.json"), m.save_state()).unwrap();
        let state = dir.to_str().unwrap();
        let out = dir.join("frames");
        run(&[
            "--bench",
            "--frames",
            "2",
            state,
            "--size",
            "40x24",
            "--out",
            out.to_str().unwrap(),
            "--accumulate",
            "--recolour",
        ])
        .unwrap();
        let name = dir.file_name().unwrap().to_str().unwrap();
        assert_eq!(image::open(out.join(format!("{name}.png"))).unwrap().width(), 40);
        let roundabout = dir.join("frames/..");
        let again = dir.join("again");
        run(&[
            "--bench",
            "--frames",
            "1",
            roundabout.to_str().unwrap(),
            "--out",
            again.to_str().unwrap(),
        ])
        .unwrap();
        assert!(again.join(format!("{name}.png")).exists());
        assert!(run(&["--bench", dir.join("missing").to_str().unwrap()]).is_err());
        let error = run(&["--bench", "--frames", "1", "--size", "1000000x8", state]).unwrap_err();
        assert!(format!("{error:#}").contains("1000000x8"), "{error:#}");
    }
}
