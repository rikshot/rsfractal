//! Everything that runs without a window: the GPU device, CPU renders, PNGs,
//! and re-rendering a debug dump — the mode the binary runs in when it is
//! given a dump to render.

use anyhow::{Context, Result};
use egui_wgpu::wgpu;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

use crate::renderer::MandelbrotRenderer;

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
    let (device, queue) =
        wgpu_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("Failed to create device");
    (adapter, device, queue)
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

/// Re-renders a debug dump on the CPU and the GPU, next to its `state.json`.
/// Needs no window, so it runs where no event loop could be created at all.
pub(crate) fn rerender_dump(arg: &str) -> Result<()> {
    let (dir, state_path) = dump_paths(arg);
    let json = std::fs::read_to_string(&state_path).with_context(|| format!("reading {state_path}"))?;
    let mut mandelbrot = Mandelbrot::load_state(&json).with_context(|| format!("parsing {state_path}"))?;

    eprintln!(
        "Re-rendering {dir}/ at {}x{}, max_iter={}",
        mandelbrot.width, mandelbrot.height, mandelbrot.max_iterations
    );

    let t = std::time::Instant::now();
    mandelbrot.update_perturbation_state();
    let cpu = render_cpu(&mandelbrot);
    eprintln!("  CPU: {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    save_png(&format!("{dir}/cpu_render.png"), &mandelbrot, cpu)?;

    let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
    // No window, so no surface: the blit is never drawn here.
    let mut renderer = MandelbrotRenderer::new(&device, &queue, &mandelbrot, wgpu::TextureFormat::Rgba8Unorm);

    let t = std::time::Instant::now();
    let gpu = renderer.render_to_image(&device, &queue, &mandelbrot);
    eprintln!(
        "  GPU: {:.1}ms (perturbation={})",
        t.elapsed().as_secs_f64() * 1000.0,
        mandelbrot.perturbation_active
    );
    save_png(&format!("{dir}/gpu_render.png"), &mandelbrot, gpu)?;

    eprintln!("Done. Images written to {dir}/");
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
        rerender_dump(dir.join("state.json").to_str().unwrap()).unwrap();
        let cpu = image::open(dir.join("cpu_render.png")).unwrap().to_rgba8();
        let gpu = image::open(dir.join("gpu_render.png")).unwrap().to_rgba8();
        assert_eq!(cpu.dimensions(), (96, 54));
        assert_eq!(gpu.dimensions(), (96, 54));

        assert!(rerender_dump(dir.join("missing").to_str().unwrap()).is_err());
        std::fs::write(dir.join("bad.json"), "{").unwrap();
        assert!(rerender_dump(dir.join("bad.json").to_str().unwrap()).is_err());
    }
}
