//! Re-rendering a saved view and flying the benchmark without a window.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::builder::RangedU64ValueParser;
use rsfractal_gpu::device::request_device;
use rsfractal_gpu::{FRACTAL_FORMAT, GpuTimer, MandelbrotRenderer, read_back, texture, wgpu};
use rsfractal_mandelbrot::antialias::MAX_SAMPLES;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_viewer::paint::{self, egui_renderer};

use crate::bench::summary;
use crate::shell::{PendingFrame, Shell};

/// Makes the directory too.
pub(crate) fn save_png(path: &Path, mandelbrot: &Mandelbrot, pixels: Vec<u8>) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    image::RgbaImage::from_raw(mandelbrot.width as u32, mandelbrot.height as u32, pixels)
        .context("a render fills its buffer")?
        .save(path)
        .with_context(|| format!("writing {}", path.display()))
}

/// `arg` is a dump's directory or its `state.json`.
fn dump_paths(arg: &str) -> (PathBuf, PathBuf) {
    let path = Path::new(arg);
    if arg.ends_with(".json") {
        // A bare file name has an empty parent.
        let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
        (parent.unwrap_or(Path::new(".")).into(), path.into())
    } else {
        (path.into(), path.join("state.json"))
    }
}

pub(crate) fn load_dump(arg: &str) -> Result<(PathBuf, Mandelbrot)> {
    let (dir, state) = dump_paths(arg);
    let json = std::fs::read_to_string(&state).with_context(|| format!("reading {}", state.display()))?;
    let mandelbrot = Mandelbrot::load_state(&json).with_context(|| format!("parsing {}", state.display()))?;
    Ok((dir, mandelbrot))
}

pub(crate) fn dump_name(dir: &Path) -> Result<String> {
    // Canonical, because `.` and `..` have no file name.
    let whole = dir
        .canonicalize()
        .with_context(|| format!("finding {}", dir.display()))?;
    Ok(whole
        .file_name()
        .map_or("state".into(), |name| name.to_string_lossy().into_owned()))
}

/// An error where wgpu's validation would panic.
pub(crate) fn fits(limits: &wgpu::Limits, (width, height): (usize, usize)) -> Result<()> {
    let side = limits.max_texture_dimension_2d as usize;
    if !(1..=side).contains(&width) || !(1..=side).contains(&height) {
        anyhow::bail!("{width}x{height} is not a size this GPU can draw at: each side has to be 1 to {side} pixels");
    }
    Ok(())
}

#[derive(clap::Args)]
pub(crate) struct Rerender {
    /// Re-render this view into `cpu_render.png` and `gpu_render.png` next to it.
    /// Takes a `state.json` or the directory holding one.
    #[arg(value_name = "STATE")]
    pub(crate) state: Option<String>,
    /// Average N jittered samples per pixel. The state's own anti-aliasing setting
    /// is ignored.
    #[arg(long, value_name = "N", requires = "state", default_value_t = 1,
        value_parser = RangedU64ValueParser::<usize>::new().range(1..=MAX_SAMPLES as u64))]
    pub(crate) samples: usize,
    /// Compile the GPU's pipelines in the background and wait MS milliseconds before
    /// drawing, to time a window's first frame.
    #[arg(long, value_name = "MS", requires = "state")]
    pub(crate) idle: Option<u64>,
}

pub(crate) fn rerender(state: &str, samples: usize, idle: Option<u64>) -> Result<()> {
    let (dir, mut mandelbrot) = load_dump(state)?;

    eprintln!(
        "Re-rendering {}/ at {}x{}, max_iter={}, {samples} sample{}",
        dir.display(),
        mandelbrot.width,
        mandelbrot.height,
        mandelbrot.max_iterations,
        if samples == 1 { "" } else { "s" }
    );

    let t = Instant::now();
    mandelbrot.update_perturbation_state();
    let cpu = mandelbrot.image(samples);
    eprintln!("  CPU: {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    save_png(&dir.join("cpu_render.png"), &mandelbrot, cpu)?;

    let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
    fits(&device.limits(), (mandelbrot.width, mandelbrot.height)).context("only the CPU render was written")?;
    // The format is unused: there is no surface to blit to.
    let mut renderer = MandelbrotRenderer::new(&device, &queue, wgpu::TextureFormat::Rgba8Unorm);
    if let Some(ms) = idle {
        renderer.precompile();
        std::thread::sleep(Duration::from_millis(ms));
    }

    let t = Instant::now();
    match renderer.render_to_image_antialiased(&device, &queue, &mandelbrot, samples) {
        Some(gpu) => {
            eprintln!(
                "  GPU: {:.1}ms (perturbation={})",
                t.elapsed().as_secs_f64() * 1000.0,
                mandelbrot.perturbation_active()
            );
            save_png(&dir.join("gpu_render.png"), &mandelbrot, gpu)?;
        }
        None => eprintln!("  GPU: skipped, the reference orbit is past what this GPU can bind"),
    }

    eprintln!("Done. Images written to {}/", dir.display());
    Ok(())
}

/// Stands in for a window and its surface.
pub(crate) struct Offscreen {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) renderer: egui_wgpu::Renderer,
    pub(crate) target: wgpu::TextureView,
    size: (u32, u32),
    ctx: egui::Context,
    /// The user's input to the next frame.
    pub(crate) events: Vec<egui::Event>,
}

impl Offscreen {
    pub(crate) fn new((device, queue): (wgpu::Device, wgpu::Queue), size: (u32, u32)) -> Self {
        Self {
            renderer: egui_renderer(&device, &queue, FRACTAL_FORMAT),
            target: Self::target(&device, size),
            size,
            ctx: egui::Context::default(),
            events: Vec::new(),
            device,
            queue,
        }
    }

    fn target(device: &wgpu::Device, size: (u32, u32)) -> wgpu::TextureView {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        texture(device, "window", size, FRACTAL_FORMAT, usage).create_view(&Default::default())
    }

    /// At least a pixel a side, like a window's surface.
    #[cfg(test)]
    pub(crate) fn resize(&mut self, size @ (width, height): (u32, u32)) {
        self.target = Self::target(&self.device, (width.max(1), height.max(1)));
        self.size = size;
    }

    pub(crate) fn begin(&mut self, shell: &mut Shell) -> PendingFrame {
        let (width, height) = self.size;
        let window = egui::vec2(width as f32, height as f32);
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, window)),
            events: std::mem::take(&mut self.events),
            ..Default::default()
        };
        let target = self.target.texture();
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [target.width(), target.height()],
            pixels_per_point: 1.0,
        };
        shell.begin_frame(&self.ctx, input, &self.device, &self.queue, &mut self.renderer, screen)
    }

    pub(crate) fn frame(&mut self, shell: &mut Shell) -> Duration {
        let frame = self.begin(shell);
        let delay = frame.repaint_delay;
        frame.finish(&self.queue, &mut self.renderer, Some(&self.target));
        delay
    }

    /// The CPU time of a frame, and the wait for the GPU after it.
    pub(crate) fn timed_frame(&mut self, shell: &mut Shell) -> Result<(Duration, Duration)> {
        let begun = Instant::now();
        self.frame(shell);
        let submitted = Instant::now();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("waiting for the GPU")?;
        Ok((submitted - begun, submitted.elapsed()))
    }

    /// The fractal alone, without the panel.
    pub(crate) fn shown(&mut self) -> Result<Vec<u8>> {
        let resources = paint::resources(&mut self.renderer);
        let texture = resources.shown().context("no frame was drawn")?;
        Ok(read_back(&self.device, &self.queue, texture))
    }
}

/// Flies the benchmark without a window and times it.
///
/// Each frame does all of a window's work, draws into an offscreen target and
/// waits for the GPU. Every hundred frames it prints the frame rate and the
/// median CPU and GPU time per frame.
///
/// CPU time is the work up to submission. GPU time is the fractal's pass alone,
/// from timestamp queries if the adapter has them, otherwise the wait for the
/// queue to go idle. A window overlaps the two, so its frames take about as long
/// as the larger.
#[derive(clap::Args)]
#[command(verbatim_doc_comment)]
pub(crate) struct Flight {
    #[arg(default_value_t = 1000)]
    frames: u32,
    #[arg(default_value_t = 1280)]
    width: u32,
    #[arg(default_value_t = 720)]
    height: u32,
    /// Fly the first F frames without drawing them, to reach a deep stretch sooner.
    /// The remaining frames are the same as in a full flight.
    #[arg(long, value_name = "F", default_value_t = 0)]
    skip: u32,
    /// Draw only the first 120 of every N frames, to sample a long flight quickly.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(120..))]
    sample: Option<u32>,
    /// Draw 60 frames a second, like a screen. Without it, background work gets less time than it would have.
    #[arg(long)]
    paced: bool,
    /// Save the last frame of each stretch as `DIR/<frame>.png`.
    #[arg(long, value_name = "DIR", requires = "sample")]
    out: Option<PathBuf>,
    /// Write each frame's times and view parameters to this CSV file.
    #[arg(long, value_name = "FILE")]
    log: Option<PathBuf>,
}

/// Frames drawn in a row under `--sample`.
const SAMPLED: u32 = 120;

/// A frame's time under `--paced`.
const FRAME: Duration = Duration::from_nanos(1_000_000_000 / 60);

impl Flight {
    pub(crate) fn run(self) -> Result<()> {
        let Self {
            frames,
            width,
            height,
            skip,
            sample,
            paced,
            out,
            log,
        } = self;
        let mut log = match log {
            Some(path) => {
                let file = std::fs::File::create(&path).with_context(|| format!("creating {}", path.display()))?;
                let mut file = std::io::BufWriter::new(file);
                writeln!(file, "frame,seconds,cpu_ms,gpu_ms,zoom,budget,orbit,skipped,table")?;
                Some(file)
            }
            None => None,
        };

        let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
        fits(&device.limits(), (width as usize, height as usize))?;
        let mut shell = Shell::default();
        let mut window = Offscreen::new((device, queue), (width, height));
        let resources = paint::resources(&mut window.renderer);
        resources.timer = GpuTimer::new(&window.device, &window.queue);
        eprintln!("GPU time from {}", GpuTimer::describe(resources.timer.as_ref()));
        if skip > 0 {
            // Draw one frame first, so that the panel sizes the viewport.
            window.frame(&mut shell);
        }
        shell.viewer.start_flight();
        for _ in 0..skip {
            if !shell.viewer.advance_flight(true) {
                break;
            }
        }

        let start_of_flight = Instant::now();
        let mut last = start_of_flight;
        let (mut cpu, mut gpu) = (Vec::new(), Vec::new());
        for frame in 1..=frames {
            if sample.is_some_and(|every| (frame - 1) % every >= SAMPLED) {
                if !shell.viewer.advance_flight(true) {
                    break;
                }
                last = Instant::now();
                continue;
            }
            let begun = Instant::now();
            let (cpu_time, waited) = window.timed_frame(&mut shell)?;
            // `None` if the CPU drew the frame.
            let gpu_time = match &paint::resources(&mut window.renderer).timer {
                Some(timer) => timer.read(&window.device, &window.queue),
                None => Some(waited),
            };
            cpu.push(cpu_time);
            gpu.extend(gpu_time);
            if let Some(log) = &mut log {
                let view = &shell.viewer.mandelbrot;
                let ms = |time: Duration| time.as_secs_f64() * 1e3;
                let orbit = view.active_orbit();
                let starts = orbit.and_then(|_| view.perturbation_basis().starts);
                writeln!(
                    log,
                    "{},{:.3},{:.3},{:.3},{:e},{},{},{},{}",
                    frame + skip,
                    start_of_flight.elapsed().as_secs_f64(),
                    ms(cpu_time),
                    gpu_time.map_or(0.0, ms),
                    view.zoom.x,
                    view.max_iterations,
                    orbit.map_or(0, |orbit| orbit.values.len()),
                    starts.map_or(0, |starts| starts.mean_skip() as usize),
                    orbit.map_or(0, |orbit| orbit.bla.levels()),
                )?;
            }
            if paced {
                std::thread::sleep(FRAME.saturating_sub(begun.elapsed()));
            }
            let sampled = sample.is_some_and(|every| (frame - 1) % every == SAMPLED - 1);
            if let (true, Some(out)) = (sampled, &out) {
                let path = out.join(format!("{}.png", frame + skip));
                save_png(&path, &shell.viewer.mandelbrot, window.shown()?)?;
            }
            if frame % 100 == 0 || sampled || frame == frames || !shell.viewer.flying() {
                let now = Instant::now();
                eprintln!(
                    "frame {:6} {:8.1}s  {:6.1} frames/s  zoom {:9.2e}  iterations {:8}  cpu {:7.2} ms  gpu {:7.2} ms",
                    frame + skip,
                    now.duration_since(start_of_flight).as_secs_f64(),
                    cpu.len() as f64 / now.duration_since(last).as_secs_f64(),
                    shell.viewer.mandelbrot.zoom.x,
                    shell.viewer.mandelbrot.max_iterations,
                    summary(&cpu).0,
                    summary(&gpu).0,
                );
                last = now;
                cpu.clear();
                gpu.clear();
            }
            if !shell.viewer.flying() {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tests::run;

    #[test]
    fn the_headless_flight_flies_and_logs_its_frames() {
        run(&["--flight", "3", "64", "48"]).unwrap();
        let log = scratch_dir("flight").join("log.csv");
        let path = log.to_str().unwrap();
        run(&["--flight", "2", "64", "48", "--skip", "3", "--log", path]).unwrap();
        let log = std::fs::read_to_string(&log).unwrap();
        let numbered: Vec<&str> = log.lines().filter_map(|line| line.split(',').next()).collect();
        assert_eq!(numbered, ["frame", "4", "5"]);
        assert!(run(&["--flight", "3", "0", "48"]).is_err());
        assert!(run(&["--flight", "3", "64", "4000000"]).is_err());
    }

    pub(crate) fn scratch_dir(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("rsfractal-{name}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn dump_paths_reads_a_directory_or_its_state_file() {
        assert_eq!(dump_paths("dumps/a"), ("dumps/a".into(), "dumps/a/state.json".into()));
        assert_eq!(dump_paths("dumps/a/").1, Path::new("dumps/a/state.json"));
        assert_eq!(
            dump_paths("dumps/a/state.json"),
            ("dumps/a".into(), "dumps/a/state.json".into())
        );
        assert_eq!(dump_paths("state.json"), (".".into(), "state.json".into()));
    }

    #[test]
    fn save_png_writes_and_reports_failure() {
        let mut m = Mandelbrot::default();
        m.set_resolution(8, 4);
        let dir = scratch_dir("png");
        let path = dir.join("out.png");
        save_png(&path, &m, m.image(1)).unwrap();
        assert_eq!(image::open(&path).unwrap().width(), 8);

        assert!(save_png(&path.join("in_a_file.png"), &m, m.image(1)).is_err());
        assert!(save_png(&path, &m, vec![0; 3]).is_err());
    }

    #[test]
    fn a_rerender_draws_both_images() {
        let dir = scratch_dir("rerender");
        let mut m = Mandelbrot::default();
        m.set_resolution(96, 54);
        std::fs::write(dir.join("state.json"), m.save_state()).unwrap();
        rerender(dir.join("state.json").to_str().unwrap(), 1, None).unwrap();
        let cpu = image::open(dir.join("cpu_render.png")).unwrap().to_rgba8();
        let gpu = image::open(dir.join("gpu_render.png")).unwrap().to_rgba8();
        assert_eq!(cpu.dimensions(), (96, 54));
        assert_eq!(gpu.dimensions(), (96, 54));

        assert!(rerender(dir.join("missing").to_str().unwrap(), 1, None).is_err());
        std::fs::write(dir.join("bad.json"), "{").unwrap();
        assert!(rerender(dir.join("bad.json").to_str().unwrap(), 1, None).is_err());
    }

    #[test]
    fn a_rerender_antialiases_only_when_asked() {
        let dir = scratch_dir("rerender_samples");
        let mut m = Mandelbrot::default();
        m.set_resolution(96, 54);
        assert!(m.antialiasing);
        std::fs::write(dir.join("state.json"), m.save_state()).unwrap();
        let path = dir.to_string_lossy().into_owned();
        let images = || {
            ["cpu_render.png", "gpu_render.png"].map(|png| image::open(dir.join(png)).unwrap().to_rgba8().into_raw())
        };

        run(&[&path]).unwrap();
        let [cpu, gpu] = images();
        assert!(cpu == m.image(1) && gpu == cpu);

        run(&[&path, "--samples", "6"]).unwrap();
        let [cpu, gpu] = images();
        assert!(cpu == m.image(6) && gpu == cpu);
        assert!(cpu != m.image(1));

        run(&[&path, "--idle", "1"]).unwrap();
        let [cpu, gpu] = images();
        assert!(cpu == m.image(1) && gpu == cpu);
    }

    #[test]
    fn a_target_the_gpu_cannot_make_is_an_error() {
        let small = wgpu::Limits::downlevel_webgl2_defaults();
        assert!(fits(&small, (4000, 10)).unwrap_err().to_string().contains("4000x10"));
        assert!(fits(&small, (10, 4000)).is_err());
        assert!(fits(&small, (0, 10)).is_err() && fits(&small, (10, 0)).is_err());
        assert!(fits(&wgpu::Limits::default(), (10, 4000)).is_ok());

        let dir = scratch_dir("empty");
        std::fs::write(dir.join("state.json"), r#"{"width": 0, "height": 0}"#).unwrap();
        rerender(dir.to_str().unwrap(), 1, None).unwrap();
        assert_eq!(image::open(dir.join("gpu_render.png")).unwrap().width(), 1);
    }
}
