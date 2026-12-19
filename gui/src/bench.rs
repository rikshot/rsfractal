//! Timing the GPU: a timer for one render pass, which `--flight` reports the
//! fractal's pass with, and the `--bench` mode.
//!
//! `rsfractal-gui --bench [--frames N] [--size WxH] [--out DIR] [--accumulate] [--recolour] <state_dir|state.json>...`
//! draws each state `N` times (default 31, after three warm-up draws) at its own
//! resolution, or at `WxH`, and prints the median, minimum and slowest tenth of
//! the GPU time per frame. One draw per submission, each waited for, so the
//! frames do not overlap. With `--out`, each state's last frame is saved as
//! `DIR/<state_dir's name>.png`, to check that a faster build draws the same.
//! With `--accumulate`, the pass that averages an anti-aliased subframe in is
//! timed too, as many times: a subframe costs a frame and that. With
//! `--recolour`, so is the colour pass alone, which is what a change of
//! colours costs: the frame's planes are kept and coloured again.
//!
//! Times come from timestamp queries around the fractal's render pass where the
//! adapter has them, and otherwise from the wall time between submitting a
//! frame and the queue going idle, which includes the submission's overhead.
//! `tools/ab_gpu.py` runs two builds alternately and compares their medians:
//! one run on a shared machine says little.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use egui_wgpu::wgpu;
use rsfractal_mandelbrot::mandelbrot::PIXEL_CENTRE;

use crate::headless::{fits, load_dump, request_device, save_png};
use crate::renderer::{ColourParams, FRACTAL_FORMAT, MandelbrotRenderer, Uniforms, buffer, read_back, texture};

/// Brackets one render pass with a pair of GPU timestamps and reads the time
/// between them once the pass has run.
pub(crate) struct GpuTimer {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Nanoseconds per timestamp tick.
    period: f64,
    /// A pass was given the writes since the last [`Self::read`].
    pending: AtomicBool,
}

impl GpuTimer {
    /// `None` when the device was not given timestamp queries.
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let buffer = |usage| buffer(device, "timestamps", 2 * wgpu::QUERY_SIZE as u64, usage);
        Some(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            }),
            resolved: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            readback: buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            period: queue.get_timestamp_period() as f64,
            pending: AtomicBool::new(false),
        })
    }

    /// How a mode with this timer, or without one, says it times the GPU.
    pub(crate) fn describe(timer: Option<&Self>) -> &'static str {
        match timer {
            Some(_) => "timestamp queries",
            None => "waiting for the queue",
        }
    }

    /// The writes that bracket the pass being timed.
    pub(crate) fn writes(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        self.pending.store(true, Ordering::Relaxed);
        wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        }
    }

    /// The first of two passes timed together: the writes that open it.
    pub(crate) fn begins(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            end_of_pass_write_index: None,
            ..self.writes()
        }
    }

    /// The second: the writes that close it.
    pub(crate) fn ends(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            beginning_of_pass_write_index: None,
            ..self.writes()
        }
    }

    /// The timed pass's duration, once the GPU has finished it; `None` when no
    /// pass was timed since the last read.
    ///
    /// Resolved in a submission of its own, after the pass's has completed:
    /// Metal writes a render pass's closing timestamp late, and a resolve
    /// recorded behind the pass in the same command buffer reads the previous
    /// frame's.
    pub(crate) fn read(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Duration> {
        if !self.pending.swap(false, Ordering::Relaxed) {
            return None;
        }
        let wait = || {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("the GPU finishes its work")
        };
        wait();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&self.queries, 0..2, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, self.resolved.size());
        queue.submit(std::iter::once(encoder.finish()));
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| ());
        wait();
        let ticks: [u64; 2] = bytemuck::pod_read_unaligned(&slice.get_mapped_range().unwrap());
        self.readback.unmap();
        Some(Duration::from_nanos(
            (ticks[1].saturating_sub(ticks[0]) as f64 * self.period) as u64,
        ))
    }
}

/// Median, minimum and 90th percentile of `times`, in milliseconds, zeroes
/// for none.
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

/// What `--bench` was asked for.
#[derive(Debug, Default, PartialEq)]
struct Options {
    frames: Option<usize>,
    size: Option<(u32, u32)>,
    out: Option<String>,
    accumulate: bool,
    recolour: bool,
    states: Vec<String>,
}

fn parse_options(args: &[String]) -> Result<Options> {
    let mut options = Options::default();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--frames" => options.frames = Some(value()?.parse().context("--frames")?),
            "--size" => {
                let size = value()?;
                let (w, h) = size.split_once('x').context("--size is WxH")?;
                let (w, h): (u32, u32) = (w.parse()?, h.parse()?);
                if w == 0 || h == 0 {
                    bail!("--size {size} is empty");
                }
                options.size = Some((w, h));
            }
            "--out" => options.out = Some(value()?.clone()),
            "--accumulate" => options.accumulate = true,
            "--recolour" => options.recolour = true,
            _ if arg.starts_with("--") => bail!("unknown option {arg}"),
            _ => options.states.push(arg.clone()),
        }
    }
    Ok(options)
}

/// What `encode` records, submitted and waited for: its GPU time, by the
/// timer when there is one, whose writes it takes.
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

/// `--bench`: the GPU time per frame of each state given.
pub(crate) fn bench_states(args: &[String]) -> Result<()> {
    let options = parse_options(args)?;
    if options.states.is_empty() {
        bail!("--bench needs at least one state directory or state.json");
    }
    let frames = options.frames.unwrap_or(31).max(1);
    let (adapter, device, queue) = request_device(&wgpu::Instance::default(), None);
    let gpu = (&device, &queue);
    let timer = GpuTimer::new(&device, &queue);
    let timer = timer.as_ref();
    let info = adapter.get_info();
    let timing = GpuTimer::describe(timer);
    eprintln!("{} ({:?}), timed by {timing}", info.name, info.backend);

    for arg in &options.states {
        let (dir, mut mandelbrot) = load_dump(arg)?;
        if let Some((width, height)) = options.size {
            mandelbrot.set_resolution(width as usize, height as usize);
        }
        fits(&device.limits(), &mandelbrot).with_context(|| format!("{dir}: no target to draw into"))?;
        mandelbrot.update_perturbation_state();

        let mut renderer = MandelbrotRenderer::new(&device, &queue, &mandelbrot, FRACTAL_FORMAT);
        if !renderer.sync(&device, &queue, &mandelbrot) {
            bail!("{dir}: the reference orbit is past what this GPU can bind");
        }
        let size = (mandelbrot.width as u32, mandelbrot.height as u32);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let target = texture(&device, "bench target", size, FRACTAL_FORMAT, usage);
        let view = target.create_view(&Default::default());
        let uniforms = Uniforms::of(&mandelbrot, size, PIXEL_CENTRE);
        let colour = ColourParams::of(&mandelbrot, size.0);
        let planes = renderer.planes(&device, size, uniforms.extra());

        let mut draw = || {
            timed(gpu, timer, |encoder| {
                renderer.draw(&device, &queue, encoder, &planes, &view, &uniforms, &colour, timer);
            })
        };
        for _ in 0..3 {
            draw();
        }
        let times: Vec<Duration> = (0..frames).map(|_| draw()).collect();
        let (median, min, p90) = summary(&times);
        println!(
            "{dir} {}x{} {}: median {median:.3} ms, min {min:.3}, p90 {p90:.3} over {frames} frames",
            mandelbrot.width,
            mandelbrot.height,
            if mandelbrot.perturbation_active() {
                "perturbation"
            } else {
                "direct"
            },
        );
        if options.recolour {
            let recolour = |_| {
                timed(gpu, timer, |encoder| {
                    let writes = timer.map(GpuTimer::writes);
                    renderer.colour(&queue, encoder, &planes, &view, &colour, writes);
                })
            };
            let times: Vec<Duration> = (0..frames + 3).map(recolour).skip(3).collect();
            let (median, min, p90) = summary(&times);
            println!("  recolour: median {median:.3} ms, min {min:.3}, p90 {p90:.3}");
        }
        if options.accumulate {
            let accumulation = renderer
                .accumulation(&device, size.0, size.1)
                .with_context(|| format!("{dir}: the sums are past what this GPU can bind"))?;
            let add = |samples| {
                timed(gpu, timer, |encoder| {
                    let writes = timer.map(GpuTimer::writes);
                    renderer.add_subframe(&queue, encoder, &accumulation, &view, samples, writes);
                })
            };
            let times: Vec<Duration> = (0..frames + 3).map(|i| add(i + 1)).skip(3).collect();
            let (median, min, p90) = summary(&times);
            println!("  accumulate: median {median:.3} ms, min {min:.3}, p90 {p90:.3}");
        }
        if let Some(out) = &options.out {
            std::fs::create_dir_all(out).with_context(|| format!("creating {out}"))?;
            // Named for the state's directory, so a set of states can share one.
            let name = std::path::Path::new(&dir)
                .file_name()
                .map_or("state".into(), |n| n.to_string_lossy().into_owned());
            save_png(
                &format!("{out}/{name}.png"),
                &mandelbrot,
                read_back(&device, &queue, &target),
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::tests::{gpu, scratch_dir};
    use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn options_parse_and_reject_what_they_cannot_read() {
        let options = parse_options(&strings(&[
            "--frames",
            "5",
            "a",
            "--size",
            "64x32",
            "b",
            "--out",
            "d",
            "--accumulate",
            "--recolour",
        ]))
        .unwrap();
        assert_eq!(
            options,
            Options {
                frames: Some(5),
                size: Some((64, 32)),
                out: Some("d".into()),
                accumulate: true,
                recolour: true,
                states: strings(&["a", "b"]),
            }
        );
        for bad in [
            &["--frames"][..],
            &["--frames", "x"],
            &["--size", "64"],
            &["--size", "0x4"],
            &["--size", "ax4"],
            &["--out"],
            &["--fast"],
        ] {
            assert!(parse_options(&strings(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn summaries_read_the_median_the_minimum_and_the_slow_tail() {
        let ms = |n: u64| Duration::from_millis(n);
        let times: Vec<Duration> = (1..=11).rev().map(ms).collect();
        assert_eq!(summary(&times), (6.0, 1.0, 10.0));
        assert_eq!(summary(&[]), (0.0, 0.0, 0.0));
    }

    /// The bench draws each state and saves its frame where asked, making the
    /// directory if it has to; no state, or a missing one, is an error.
    #[test]
    fn the_bench_draws_and_saves_each_state() {
        let dir = scratch_dir("bench");
        let mut m = Mandelbrot::default();
        m.set_resolution(48, 32);
        std::fs::write(dir.join("state.json"), serde_json::to_string(&m).unwrap()).unwrap();
        let state = dir.to_str().unwrap();
        // Into a directory that does not exist yet: the bench makes it.
        let out = dir.join("frames");
        let _ = std::fs::remove_dir_all(&out);
        bench_states(&strings(&[
            "--frames",
            "2",
            state,
            "--size",
            "40x24",
            "--out",
            out.to_str().unwrap(),
            "--accumulate",
            "--recolour",
        ]))
        .unwrap();
        let name = dir.file_name().unwrap().to_str().unwrap();
        assert_eq!(image::open(out.join(format!("{name}.png"))).unwrap().width(), 40);
        assert!(bench_states(&[]).is_err());
        assert!(bench_states(&strings(&[dir.join("missing").to_str().unwrap()])).is_err());
        // A size past the GPU's largest texture is an error, as it is for a
        // dump's re-render and the flight, not a panic in wgpu's validation.
        let error = bench_states(&strings(&["--frames", "1", "--size", "1000000x8", state])).unwrap_err();
        assert!(format!("{error:#}").contains("1000000x8"), "{error:#}");
    }

    /// A timed pass reads back a duration once, and a timer with nothing
    /// timed reads nothing.
    #[test]
    fn the_timer_reads_each_timed_pass_once() {
        let (device, queue) = gpu();
        let Some(timer) = GpuTimer::new(&device, &queue) else {
            return;
        };
        assert_eq!(timer.read(&device, &queue), None);
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let target = texture(&device, "target", (8, 8), FRACTAL_FORMAT, usage);
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        drop(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: Some(timer.writes()),
            ..Default::default()
        }));
        queue.submit(std::iter::once(encoder.finish()));
        assert!(timer.read(&device, &queue).is_some());
        assert_eq!(timer.read(&device, &queue), None);
    }
}
