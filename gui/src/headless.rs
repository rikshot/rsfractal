//! Everything that runs without a window: the GPU device, CPU renders, PNGs,
//! and re-rendering a debug dump — the mode the binary runs in when it is
//! given a dump to render.

use anyhow::{Context, Result};
use egui_wgpu::wgpu;
use rsfractal_mandelbrot::antialias::MAX_SAMPLES;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

use crate::bench::{GpuTimer, summary};
use crate::renderer::{FractalResources, MandelbrotRenderer, egui_renderer, texture};
use crate::viewer::Viewer;

/// Polls a future to completion on this thread. wgpu's native backends resolve
/// their futures without an executor, so spinning is all this needs.
pub(crate) fn wgpu_block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// The adapter both entry points render with, and a device on it. `surface`,
/// when there is a window, is one the adapter has to be able to present to.
pub(crate) fn request_device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface>,
) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let adapter = wgpu_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: surface,
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("No GPU adapter found");
    let (device, queue) = device_with_limits(&adapter, device_limits(&adapter.limits()));
    (adapter, device, queue)
}

/// The defaults, but for texture and buffer sizes, which are the adapter's
/// own: a window or a dump can be larger than the defaults' textures, and a
/// reference orbit and its table are storage buffers as long as the iteration
/// budget — the defaults' 128 MiB binding holds an orbit of only 8 million
/// iterations, where an Apple GPU binds gigabytes. What does not fit even so
/// is drawn on the CPU: see [`MandelbrotRenderer::sync`].
fn device_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    wgpu::Limits {
        max_buffer_size: adapter.max_buffer_size,
        max_storage_buffer_binding_size: adapter.max_storage_buffer_binding_size,
        ..wgpu::Limits::default().using_resolution(adapter.clone())
    }
}

/// A device on `adapter` with exactly `limits`, and timestamp queries where
/// the adapter has them, for the headless modes to time the GPU with.
pub(crate) fn device_with_limits(adapter: &wgpu::Adapter, limits: wgpu::Limits) -> (wgpu::Device, wgpu::Queue) {
    wgpu_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
        ..Default::default()
    }))
    .expect("Failed to create device")
}

/// A CPU render of `mandelbrot` at its own resolution, as RGBA bytes.
pub(crate) fn render_cpu(mandelbrot: &Mandelbrot) -> Vec<u8> {
    let mut pixels = vec![0u8; mandelbrot.width * mandelbrot.height * 4];
    mandelbrot.render(&mut pixels);
    pixels
}

/// Saves `pixels`, a render of `mandelbrot` at its own resolution, as a PNG.
pub(crate) fn save_png(path: &str, mandelbrot: &Mandelbrot, pixels: Vec<u8>) -> Result<()> {
    image::RgbaImage::from_raw(mandelbrot.width as u32, mandelbrot.height as u32, pixels)
        .context("a render fills its buffer")?
        .save(path)
        .with_context(|| format!("writing {path}"))
}

/// Where a re-render reads its state and writes its images, from the argument
/// it was given: a dump's directory, or the path of its `state.json`.
fn dump_paths(arg: &str) -> (String, String) {
    if arg.ends_with(".json") {
        // A bare file name has an empty parent, which is the current directory.
        let parent = std::path::Path::new(arg)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        (parent.to_string_lossy().into_owned(), arg.to_string())
    } else {
        (arg.to_string(), format!("{arg}/state.json"))
    }
}

/// The directory of the dump `arg` names, as [`dump_paths`] reads it, and its
/// state as it was saved.
pub(crate) fn load_dump(arg: &str) -> Result<(String, Mandelbrot)> {
    let (dir, state_path) = dump_paths(arg);
    let json = std::fs::read_to_string(&state_path).with_context(|| format!("reading {state_path}"))?;
    let mandelbrot = Mandelbrot::load_state(&json).with_context(|| format!("parsing {state_path}"))?;
    Ok((dir, mandelbrot))
}

/// Whether a device with `limits` can make a target for `mandelbrot`: an error
/// to report if not, where wgpu's validation would panic.
pub(crate) fn fits(limits: &wgpu::Limits, mandelbrot: &Mandelbrot) -> Result<()> {
    let side = limits.max_texture_dimension_2d as usize;
    if mandelbrot.width > side || mandelbrot.height > side {
        anyhow::bail!(
            "{}x{} is larger than the GPU's largest texture, {side}x{side}",
            mandelbrot.width,
            mandelbrot.height
        );
    }
    Ok(())
}

/// `rsfractal-gui <dir|state.json> [--samples N] [--idle MS]`: [`rerender_dump`],
/// at one sample a pixel unless `--samples` asks for an anti-aliased render of
/// N. The state's own anti-aliasing setting is the GUI's, for a still view: a
/// re-render is for checking the arithmetic, pixel by pixel, so it is asked for
/// here. `--idle` has the GPU's renderer precompile its pipelines, as the
/// window's does, and waits MS milliseconds before drawing: the GPU time is
/// then a window's first frame of a view that shades or stripes, a moment
/// after it opened.
pub(crate) fn rerender(args: &[String]) -> Result<()> {
    let (mut path, mut samples, mut idle) = (None, 1, None);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--idle" => {
                let ms = args.next().context("--idle needs a number of milliseconds")?;
                idle = Some(ms.parse().with_context(|| format!("reading {ms:?} as a number"))?);
            }
            "--samples" => {
                let n = args.next().context("--samples needs a number")?;
                samples = n.parse().with_context(|| format!("reading {n:?} as a number"))?;
                if !(1..=MAX_SAMPLES).contains(&samples) {
                    anyhow::bail!("--samples {samples}: from 1 to {MAX_SAMPLES}");
                }
            }
            _ if arg.starts_with("--") => anyhow::bail!("unknown option {arg}"),
            _ => path = Some(arg),
        }
    }
    rerender_dump(
        path.context("no dump to re-render")?,
        samples,
        idle.map(std::time::Duration::from_millis),
    )
}

/// Re-renders a debug dump on the CPU and the GPU, next to its `state.json`,
/// averaging `samples` jittered subframes a pixel, the GPU's drawn `idle`
/// after its renderer was made and set precompiling, where given. Needs no
/// window, so it runs where no event loop could be created at all.
pub(crate) fn rerender_dump(arg: &str, samples: usize, idle: Option<std::time::Duration>) -> Result<()> {
    let (dir, mut mandelbrot) = load_dump(arg)?;

    eprintln!(
        "Re-rendering {dir}/ at {}x{}, max_iter={}, {samples} sample{}",
        mandelbrot.width,
        mandelbrot.height,
        mandelbrot.max_iterations,
        if samples == 1 { "" } else { "s" }
    );

    let t = std::time::Instant::now();
    mandelbrot.update_perturbation_state();
    let mut cpu = vec![0u8; mandelbrot.width * mandelbrot.height * 4];
    mandelbrot.render_antialiased(&mut cpu, samples);
    eprintln!("  CPU: {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    save_png(&format!("{dir}/cpu_render.png"), &mandelbrot, cpu)?;

    let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
    fits(&device.limits(), &mandelbrot).context("only the CPU render was written")?;
    // No window, so no surface: the blit is never drawn here.
    let mut renderer = MandelbrotRenderer::new(&device, &queue, &mandelbrot, wgpu::TextureFormat::Rgba8Unorm);
    if let Some(idle) = idle {
        renderer.precompile();
        std::thread::sleep(idle);
    }

    let t = std::time::Instant::now();
    match renderer.render_to_image_antialiased(&device, &queue, &mandelbrot, samples) {
        Some(gpu) => {
            eprintln!(
                "  GPU: {:.1}ms (perturbation={})",
                t.elapsed().as_secs_f64() * 1000.0,
                mandelbrot.perturbation_active()
            );
            save_png(&format!("{dir}/gpu_render.png"), &mandelbrot, gpu)?;
        }
        None => eprintln!("  GPU: skipped, the reference orbit is past what this GPU can bind"),
    }

    eprintln!("Done. Images written to {dir}/");
    Ok(())
}

/// egui's input for a window of `width × height` pixels, at one a point.
pub(crate) fn input(width: u32, height: u32) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(width as f32, height as f32),
        )),
        ..Default::default()
    }
}

/// The same window, as egui's renderer takes it.
pub(crate) fn screen(width: u32, height: u32) -> egui_wgpu::ScreenDescriptor {
    egui_wgpu::ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: 1.0,
    }
}

/// `rsfractal-gui --flight [frames] [width] [height] [--skip F]`: flies the
/// benchmark with no window, each frame the GUI's own — panel, flight,
/// perturbation update, GPU upload and draw — into an offscreen target of a
/// window's size, and waits for the GPU before the next. Every hundred frames
/// it prints the frame rate, and the median CPU and GPU time per frame since
/// the last line, so a long run can be followed, and its memory watched from
/// outside (`footprint`, or `/usr/bin/time -l` for the peak). Defaults: 1000
/// frames at 1280 x 720.
///
/// CPU time is a frame's work up to its submission; GPU time is the fractal's
/// pass alone, from timestamp queries where the adapter has them and otherwise
/// the wait for the queue to go idle. In the window the two overlap, so a frame
/// there costs about the larger. The first `F` frames (default 0) are flown
/// without being drawn, to time a deep stretch sooner: the route depends on the
/// frame number alone, so the frames drawn are the ones a whole flight draws.
pub(crate) fn fly(args: &[String]) -> Result<()> {
    let mut numbers = Vec::new();
    let mut skip = 0;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let number = |s: &String| -> Result<u32> { s.parse().with_context(|| format!("reading {s:?} as a number")) };
        match arg.as_str() {
            "--skip" => skip = number(args.next().context("--skip needs a number")?)?,
            _ => numbers.push(number(arg)?),
        }
    }
    let number = |i: usize, default: u32| numbers.get(i).copied().unwrap_or(default);
    let (frames, width, height) = (number(0, 1000), number(1, 1280), number(2, 720));

    let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
    // A target wgpu cannot make is an error here, not a panic in its validation.
    let side = device.limits().max_texture_dimension_2d;
    if !(1..=side).contains(&width) || !(1..=side).contains(&height) {
        anyhow::bail!("a {width}x{height} window: each side has to be 1 to {side} pixels");
    }
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
    let view = texture(&device, "window", (width, height), format, usage).create_view(&Default::default());

    let ctx = egui::Context::default();
    let mut viewer = Viewer::default();
    let mut renderer = egui_renderer(&device, &queue, &viewer.mandelbrot, format);
    let resources = FractalResources::of(&mut renderer);
    resources.timer = GpuTimer::new(&device, &queue);
    eprintln!("GPU time from {}", GpuTimer::describe(resources.timer.as_ref()));
    let (input, screen) = (|| input(width, height), || screen(width, height));
    if skip > 0 {
        // One frame first, so the panel sizes the fractal's viewport.
        viewer
            .begin_frame(&ctx, input(), &device, &queue, &mut renderer, screen())
            .finish(&queue, &mut renderer, Some(&view));
    }
    viewer.start_flight();
    for _ in 0..skip {
        if !viewer.fly_undrawn() {
            break;
        }
    }

    let start = std::time::Instant::now();
    let (mut last, mut last_frame) = (start, 0);
    let (mut cpu, mut gpu) = (Vec::new(), Vec::new());
    for frame in 1..=frames {
        let begun = std::time::Instant::now();
        let pending = viewer.begin_frame(&ctx, input(), &device, &queue, &mut renderer, screen());
        pending.finish(&queue, &mut renderer, Some(&view));
        let submitted = std::time::Instant::now();
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .context("waiting for the GPU")?;
        cpu.push(submitted - begun);
        match &FractalResources::of(&mut renderer).timer {
            Some(timer) => gpu.extend(timer.read(&device, &queue)),
            None => gpu.push(submitted.elapsed()),
        }
        if frame % 100 == 0 || frame == frames || viewer.flight.is_none() {
            let now = std::time::Instant::now();
            eprintln!(
                "frame {:6} {:8.1}s  {:6.1} frames/s  zoom {:9.2e}  iterations {:8}  cpu {:7.2} ms  gpu {:7.2} ms",
                frame + skip,
                now.duration_since(start).as_secs_f64(),
                (frame - last_frame) as f64 / now.duration_since(last).as_secs_f64(),
                viewer.mandelbrot.zoom.x,
                viewer.mandelbrot.max_iterations,
                summary(&cpu).0,
                summary(&gpu).0,
            );
            (last, last_frame) = (now, frame);
            (cpu, gpu) = (Vec::new(), Vec::new());
        }
        if viewer.flight.is_none() {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A device for tests that render. These tests need a GPU: without one the
    /// renderer cannot be exercised at all, so they fail rather than pass by
    /// skipping.
    pub(crate) fn gpu() -> (wgpu::Device, wgpu::Queue) {
        let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
        (device, queue)
    }

    /// A device that binds storage buffers of at most `bytes`, for what does
    /// not fit in one.
    pub(crate) fn gpu_binding_at_most(bytes: u64) -> (wgpu::Device, wgpu::Queue) {
        let (adapter, _, _) = request_device(&wgpu::Instance::default(), None);
        device_with_limits(
            &adapter,
            wgpu::Limits {
                max_storage_buffer_binding_size: bytes,
                ..Default::default()
            },
        )
    }

    /// The headless flight flies, and ends where the flight does; arguments
    /// that are not numbers are an error.
    #[test]
    fn the_headless_flight_flies_and_reads_its_arguments() {
        fly(&["3".into(), "64".into(), "48".into()]).unwrap();
        fly(&["2".into(), "64".into(), "48".into(), "--skip".into(), "3".into()]).unwrap();
        assert!(fly(&["many".into()]).is_err());
        assert!(fly(&["2".into(), "--skip".into()]).is_err());
        // A window no GPU can make a target for is an error, not a panic.
        assert!(fly(&["3".into(), "0".into(), "48".into()]).is_err());
        assert!(fly(&["3".into(), "64".into(), "4000000".into()]).is_err());
    }

    /// The device asks for the adapter's texture and buffer sizes, which are
    /// no smaller than the defaults it asks for otherwise.
    #[test]
    fn the_device_binds_what_the_adapter_can() {
        let (adapter, device, _) = request_device(&wgpu::Instance::default(), None);
        let (limits, defaults) = (device.limits(), wgpu::Limits::default());
        assert_eq!(limits.max_buffer_size, adapter.limits().max_buffer_size);
        assert_eq!(
            limits.max_storage_buffer_binding_size,
            adapter.limits().max_storage_buffer_binding_size
        );
        assert!(limits.max_storage_buffer_binding_size >= defaults.max_storage_buffer_binding_size);
        assert_eq!(
            limits.max_texture_dimension_2d,
            adapter.limits().max_texture_dimension_2d
        );
        assert_eq!(limits.max_bind_groups, defaults.max_bind_groups);
    }

    /// A fresh directory of its own under the system's temporary one.
    pub(crate) fn scratch_dir(name: &str) -> std::path::PathBuf {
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
        assert_eq!(
            dump_paths("dumps/a/state.json"),
            ("dumps/a".into(), "dumps/a/state.json".into())
        );
        // A bare file name is in the current directory, not the root.
        assert_eq!(dump_paths("state.json"), (".".into(), "state.json".into()));
    }

    #[test]
    fn render_cpu_fills_the_frame() {
        let mut m = Mandelbrot::default();
        m.set_resolution(32, 18);
        let pixels = render_cpu(&m);
        assert_eq!(pixels.len(), 32 * 18 * 4);
        assert!(pixels.chunks(4).all(|p| p[3] == 0xFF));
    }

    #[test]
    fn save_png_writes_and_reports_failure() {
        let mut m = Mandelbrot::default();
        m.set_resolution(8, 4);
        let dir = scratch_dir("png");
        let path = dir.join("out.png");
        save_png(path.to_str().unwrap(), &m, render_cpu(&m)).unwrap();
        assert_eq!(image::open(&path).unwrap().width(), 8);

        let missing = dir.join("no/such/dir/out.png");
        assert!(save_png(missing.to_str().unwrap(), &m, render_cpu(&m)).is_err());
        // A buffer of the wrong size is an error, not a panic.
        assert!(save_png(path.to_str().unwrap(), &m, vec![0; 3]).is_err());
    }

    /// A dump re-renders into the two images the GUI writes, next to its
    /// state; a missing or broken state file is an error, not a panic.
    #[test]
    fn rerender_dump_renders_both_images() {
        let dir = scratch_dir("rerender");
        let mut m = Mandelbrot::default();
        m.set_resolution(96, 54);
        std::fs::write(dir.join("state.json"), serde_json::to_string(&m).unwrap()).unwrap();
        rerender_dump(dir.join("state.json").to_str().unwrap(), 1, None).unwrap();
        let cpu = image::open(dir.join("cpu_render.png")).unwrap().to_rgba8();
        let gpu = image::open(dir.join("gpu_render.png")).unwrap().to_rgba8();
        assert_eq!(cpu.dimensions(), (96, 54));
        assert_eq!(gpu.dimensions(), (96, 54));

        assert!(rerender_dump(dir.join("missing").to_str().unwrap(), 1, None).is_err());
        std::fs::write(dir.join("bad.json"), "{").unwrap();
        assert!(rerender_dump(dir.join("bad.json").to_str().unwrap(), 1, None).is_err());
    }

    /// `--samples` re-renders anti-aliased, the CPU's image and the GPU's alike
    /// to the bit; without it, one sample a pixel whatever the state says.
    #[test]
    fn a_rerender_antialiases_only_when_asked() {
        let dir = scratch_dir("rerender_samples");
        let mut m = Mandelbrot::default();
        m.set_resolution(96, 54);
        assert!(m.antialiasing);
        std::fs::write(dir.join("state.json"), serde_json::to_string(&m).unwrap()).unwrap();
        let path = dir.to_string_lossy().into_owned();
        let images = || {
            ["cpu_render.png", "gpu_render.png"].map(|png| image::open(dir.join(png)).unwrap().to_rgba8().into_raw())
        };

        rerender(std::slice::from_ref(&path)).unwrap();
        let [cpu, gpu] = images();
        assert!(cpu == render_cpu(&m) && gpu == cpu);

        rerender(&[path.clone(), "--samples".into(), "6".into()]).unwrap();
        let [cpu, gpu] = images();
        let mut antialiased = vec![0; cpu.len()];
        m.render_antialiased(&mut antialiased, 6);
        assert!(cpu == antialiased && gpu == cpu);
        assert!(cpu != render_cpu(&m));

        // A frame a moment after the renderer started precompiling, the same.
        rerender(&[path.clone(), "--idle".into(), "1".into()]).unwrap();
        let [cpu, gpu] = images();
        assert!(cpu == render_cpu(&m) && gpu == cpu);

        for bad in [
            &["--samples"][..],
            &["--samples", "x"],
            &["--samples", "0"],
            &["--idle"],
            &["--idle", "x"],
            &[],
            &["--fast"],
        ] {
            let args: Vec<String> = bad.iter().map(|s| s.to_string()).collect();
            assert!(rerender(&args).is_err(), "{bad:?}");
        }
    }

    /// A dump larger than the GPU's largest texture is reported, not a panic;
    /// one of no size at all loads as a single pixel.
    #[test]
    fn a_target_the_gpu_cannot_make_is_an_error() {
        let mut m = Mandelbrot::default();
        m.set_resolution(4000, 10);
        let small = wgpu::Limits::downlevel_webgl2_defaults();
        assert!(fits(&small, &m).unwrap_err().to_string().contains("4000x10"));
        m.set_resolution(10, 4000);
        assert!(fits(&small, &m).is_err());
        assert!(fits(&wgpu::Limits::default(), &m).is_ok());

        let dir = scratch_dir("empty");
        std::fs::write(dir.join("state.json"), r#"{"width": 0, "height": 0}"#).unwrap();
        rerender_dump(dir.to_str().unwrap(), 1, None).unwrap();
        assert_eq!(image::open(dir.join("gpu_render.png")).unwrap().width(), 1);
    }
}
