//! A frame of the window, short of acquiring a surface and presenting it, which
//! is all `main.rs` adds: so it runs, and is tested, headless.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rsfractal_gpu::{MandelbrotRenderer, wgpu};
use rsfractal_viewer::{Viewer, paint};

use crate::headless::save_png;

/// The viewer in a window.
pub(crate) struct Shell {
    pub(crate) viewer: Viewer,
    /// The panel's dump button was clicked: the frame, which has the GPU, writes
    /// it.
    dump_requested: bool,
    /// Where dumps are written: the working directory, unless a test says not.
    dump_dir: PathBuf,
}

impl Default for Shell {
    fn default() -> Self {
        Self {
            viewer: Viewer::default(),
            dump_requested: false,
            dump_dir: PathBuf::from("."),
        }
    }
}

/// A frame whose CPU-side work is done — the panel run, the fractal prepared,
/// egui's buffers written — waiting for a target to draw into. The window
/// acquires its surface only now, so the frame's work is not held up waiting
/// for one.
pub(crate) struct PendingFrame {
    encoder: wgpu::CommandEncoder,
    commands: Vec<wgpu::CommandBuffer>,
    paint_jobs: Vec<egui::ClippedPrimitive>,
    free: Vec<egui::TextureId>,
    screen: egui_wgpu::ScreenDescriptor,
    /// For the window to act on: the cursor, the clipboard, links opened.
    pub(crate) platform_output: egui::PlatformOutput,
    /// How long egui is content to wait for the next frame.
    pub(crate) repaint_delay: Duration,
}

impl Shell {
    fn ui(&mut self, ui: &mut egui::Ui) {
        let buttons = |ui: &mut egui::Ui| self.dump_requested |= ui.button("Debug Dump").clicked();
        self.viewer.ui(ui, buttons, |_| {});
    }

    /// Writes the state and a CPU and a GPU render of it, the latter unless its
    /// reference is past what the GPU can bind, into a new directory, which it
    /// returns. Fails rather than panics: a dump is for keeping a view, and
    /// losing the session to a read-only directory would lose the view too.
    fn debug_dump(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut MandelbrotRenderer,
    ) -> Result<PathBuf> {
        // The renders are of the state as it will be drawn: mid-flight, the view
        // has moved since the perturbation state was last brought up to date.
        self.viewer.mandelbrot.update_perturbation_state();

        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .context("reading the clock")?
            .as_millis();
        let dir = self.dump_dir.join(format!("debug_dump_{timestamp}"));
        // Not `create_dir_all`: an existing directory is an earlier dump.
        std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let path = |name: &str| dir.join(name).to_string_lossy().into_owned();

        let json = serde_json::to_string_pretty(&self.viewer.mandelbrot)?;
        std::fs::write(path("state.json"), &json).with_context(|| format!("writing {}", path("state.json")))?;

        // At the fractal viewport's size, which the panel keeps the state at.
        save_png(
            &path("cpu_render.png"),
            &self.viewer.mandelbrot,
            self.viewer.mandelbrot.image(1),
        )?;
        if let Some(pixels) = renderer.render_to_image(device, queue, &self.viewer.mandelbrot) {
            save_png(&path("gpu_render.png"), &self.viewer.mandelbrot, pixels)?;
        }

        eprintln!("Debug dump saved to {}/", dir.display());
        Ok(dir)
    }

    /// The CPU-side work of a frame: the frame rate and the flight, the panel
    /// over `raw_input`, a dump if one was asked for, the fractal brought up to
    /// date, and egui's shapes tessellated and written. What is left — drawing
    /// into a target and submitting — is [`PendingFrame::finish`].
    pub(crate) fn begin_frame(
        &mut self,
        ctx: &egui::Context,
        raw_input: egui::RawInput,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        egui_renderer: &mut egui_wgpu::Renderer,
        screen: egui_wgpu::ScreenDescriptor,
    ) -> PendingFrame {
        self.viewer.tick(Instant::now());
        self.viewer.advance_flight();
        let full_output = ctx.run_ui(raw_input, |ui| self.ui(ui));
        let mut repaint_delay = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|v| v.repaint_delay)
            .unwrap_or(Duration::MAX);

        let resources = paint::resources(egui_renderer);
        if std::mem::take(&mut self.dump_requested)
            && let Err(e) = self.debug_dump(device, queue, &mut resources.renderer)
        {
            eprintln!("Debug dump failed: {e:#}");
        }
        // After egui has applied this frame's zoom, pan and settings. A still
        // view being anti-aliased comes straight back for its next subframe.
        if self.viewer.prepare_fractal(device, queue, resources) {
            repaint_delay = Duration::ZERO;
        }
        if let Some(poll) = self.viewer.reference_poll() {
            repaint_delay = repaint_delay.min(poll);
        }

        let paint_jobs = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        // `TexturesDelta` asserts on drop that every delta was applied, so drain it.
        let mut textures_delta = full_output.textures_delta;
        for (id, deltas) in textures_delta.set.drain() {
            for delta in deltas {
                egui_renderer.update_texture(device, queue, id, &delta);
            }
        }

        let mut encoder = device.create_command_encoder(&Default::default());
        // Calls FractalCallback::prepare(), rendering the fractal offscreen.
        // egui's contract: the command buffers it collects from callback
        // `prepare()`s run before the pass that consumes them.
        let commands = egui_renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen);
        // A Live histogram frame just drawn by the last frame's table comes
        // back to be recoloured by its own, so a still view ends on it.
        if paint::resources(egui_renderer).renderer.lags() {
            repaint_delay = Duration::ZERO;
        }

        PendingFrame {
            encoder,
            commands,
            paint_jobs,
            free: textures_delta.free.drain().collect(),
            screen,
            platform_output: full_output.platform_output,
            repaint_delay,
        }
    }
}

impl PendingFrame {
    /// Draws the frame into `target` — the fractal blitted under egui's widgets
    /// — and submits it. With no target, because the surface had no frame to
    /// give, the work is still submitted, so queued writes (egui's staging
    /// belt) are flushed instead of growing unbounded.
    pub(crate) fn finish(
        mut self,
        queue: &wgpu::Queue,
        egui_renderer: &mut egui_wgpu::Renderer,
        target: Option<&wgpu::TextureView>,
    ) {
        if let Some(view) = target {
            let mut rpass = self
                .encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                })
                .forget_lifetime();
            // Calls FractalCallback::paint(), blitting the fractal under the widgets.
            egui_renderer.render(&mut rpass, &self.paint_jobs, &self.screen);
        }
        self.commands.push(self.encoder.finish());
        queue.submit(self.commands);

        // Freed after painting: this frame's paint jobs may still reference them.
        for id in self.free {
            egui_renderer.free_texture(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::tests::scratch_dir;
    use crate::headless::{input, screen};
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;
    use rsfractal_gpu::testing::{gpu, gpu_binding_at_most, in_the_bulb, seahorse};
    use rsfractal_gpu::{FRACTAL_FORMAT, read_back, texture};
    use rsfractal_mandelbrot::histogram::HistogramMode;
    use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Mapping};
    use rsfractal_viewer::paint::egui_renderer;

    /// A shell looking into Seahorse Valley at `zoom`, its perturbation state
    /// brought up to date.
    fn deep(zoom: f64) -> Shell {
        let mut shell = Shell::default();
        shell.viewer.mandelbrot = seahorse(zoom, 64, 48, 1000);
        shell
    }

    /// While reference work is in flight the window keeps drawing, to look
    /// for it landing: nothing else would wake it.
    #[test]
    fn a_frame_with_work_in_flight_asks_to_be_drawn_again() {
        let (device, queue) = gpu();
        let format = FRACTAL_FORMAT;
        let ctx = egui::Context::default();
        let mut shell = deep(1e-7);
        shell.viewer.mandelbrot.max_iterations *= 8;
        let mut renderer = egui_renderer(&device, &queue, &shell.viewer.mandelbrot, format);
        let (input, screen) = (input(480, 320), screen(480, 320));
        let frame = shell.begin_frame(&ctx, input, &device, &queue, &mut renderer, screen);
        assert!(frame.repaint_delay <= shell.viewer.reference_poll().expect("a search in flight"));
        frame.finish(&queue, &mut renderer, None);
    }

    #[test]
    fn the_panel_asks_for_a_dump() {
        let mut h = Harness::builder()
            .with_size(egui::vec2(1000.0, 700.0))
            .build_ui_state(|ui, shell: &mut Shell| shell.ui(ui), Shell::default());
        h.run();
        assert!(!h.state().dump_requested);
        h.get_by_label("Debug Dump").click();
        h.run();
        assert!(h.state().dump_requested, "left for the frame, which has the GPU");
    }

    #[test]
    fn a_dump_writes_the_state_and_both_renders() {
        let (device, queue) = gpu();
        let mut shell = deep(1e-7);
        shell.dump_dir = scratch_dir("dump");
        let renderer = &mut MandelbrotRenderer::new(&device, &queue, &shell.viewer.mandelbrot, FRACTAL_FORMAT);
        let dir = shell.debug_dump(&device, &queue, renderer).unwrap();
        let state = std::fs::read_to_string(dir.join("state.json")).unwrap();
        let loaded = Mandelbrot::load_state(&state).unwrap();
        assert_eq!(
            loaded.high_precision_position,
            shell.viewer.mandelbrot.high_precision_position
        );
        for png in ["cpu_render.png", "gpu_render.png"] {
            assert_eq!(image::open(dir.join(png)).unwrap().width(), 64);
        }

        // A directory that cannot be written is an error, not a panic.
        shell.dump_dir = shell.dump_dir.join("missing").join("deeper");
        assert!(shell.debug_dump(&device, &queue, renderer).is_err());
    }

    /// A view whose reference is past what the GPU can bind has no GPU render to
    /// write: a budget of ten thousand iterations, all run in the period-3 bulb,
    /// on a GPU that binds 128 KiB.
    #[test]
    fn a_dump_the_gpu_cannot_draw_has_the_cpus_render_alone() {
        let (device, queue) = gpu_binding_at_most(128 << 10);
        let mut shell = deep(1e-9);
        shell.dump_dir = scratch_dir("unbound");
        let view = &mut shell.viewer.mandelbrot;
        view.max_iterations = 10_000;
        *view = in_the_bulb(view.clone());
        let renderer = &mut MandelbrotRenderer::new(&device, &queue, view, FRACTAL_FORMAT);
        let dir = shell.debug_dump(&device, &queue, renderer).unwrap();
        assert!(dir.join("cpu_render.png").exists() && !dir.join("gpu_render.png").exists());
    }

    /// A whole frame, panel and fractal, drawn into an offscreen target as it
    /// would be into the window's surface.
    #[test]
    fn a_frame_draws_the_fractal_under_the_panel() {
        let (device, queue) = gpu();
        let (width, height) = (480u32, 320u32);
        let format = FRACTAL_FORMAT;
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let target = texture(&device, "target", (width, height), format, usage);
        let view = target.create_view(&Default::default());

        let ctx = egui::Context::default();
        let mut shell = Shell {
            dump_dir: scratch_dir("frame"),
            ..Default::default()
        };
        let mut renderer = egui_renderer(&device, &queue, &shell.viewer.mandelbrot, format);
        let (input, screen) = (|| input(width, height), || screen(width, height));
        // egui lays out over two passes, and a dump requested in one is taken
        // by the frame.
        for _ in 0..2 {
            shell.dump_requested = true;
            let frame = shell.begin_frame(&ctx, input(), &device, &queue, &mut renderer, screen());
            // A still view being anti-aliased asks to be drawn again at once.
            assert!(frame.repaint_delay.is_zero());
            frame.finish(&queue, &mut renderer, Some(&view));
        }
        assert!(!shell.dump_requested);
        assert_eq!(std::fs::read_dir(&shell.dump_dir).unwrap().count(), 2);

        let pixels = read_back(&device, &queue, &target);
        let at = |x: u32, y: u32| -> [u8; 4] { pixels[((y * width + x) * 4) as usize..][..4].try_into().unwrap() };
        let (fractal_width, fractal_height) = (
            shell.viewer.mandelbrot.width as u32,
            shell.viewer.mandelbrot.height as u32,
        );
        assert!(fractal_width < width, "the panel takes the right");
        // The view centre, at -0.5, is inside the set; the corner far outside.
        assert_eq!(at(fractal_width / 2, fractal_height / 2), [0, 0, 0, 255]);
        assert_ne!(at(1, 1), [0, 0, 0, 255]);
        // The panel is drawn over the rest.
        assert_ne!(at(width - 20, height / 2), [0, 0, 0, 255]);

        // A Live histogram frame drawn by the last frame's table comes
        // straight back to be recoloured by its own, and then rests.
        let shown = &mut shell.viewer.mandelbrot;
        (shown.mapping, shown.histogram, shown.antialiasing) = (Mapping::Histogram, HistogramMode::Live, false);
        let comes_back = |shell: &mut Shell, renderer: &mut egui_wgpu::Renderer| {
            let frame = shell.begin_frame(&ctx, input(), &device, &queue, renderer, screen());
            let delay = frame.repaint_delay;
            frame.finish(&queue, renderer, Some(&view));
            delay.is_zero()
        };
        // Once egui has laid its panel out anew and faded its scroll bar in.
        assert!((0..30).any(|_| !comes_back(&mut shell, &mut renderer)));
        shell.viewer.mandelbrot.pan(4.0, 0.0);
        assert!(comes_back(&mut shell, &mut renderer), "lagging");
        assert!(!comes_back(&mut shell, &mut renderer), "recoloured");

        // With no target the frame's work is still submitted; a dump that
        // cannot be written is reported, and the frame goes on.
        shell.dump_dir = shell.dump_dir.join("missing").join("deeper");
        shell.dump_requested = true;
        let frame = shell.begin_frame(&ctx, input(), &device, &queue, &mut renderer, screen());
        frame.finish(&queue, &mut renderer, None);
        assert!(!shell.dump_requested);
    }

    /// A window shrunk to almost nothing — a single pixel, narrower than the
    /// panel, a sliver, or minimised to no size at all — still lays out,
    /// renders on either path, and draws a frame.
    #[test]
    fn a_window_of_almost_nothing_still_draws() {
        let (device, queue) = gpu();
        let format = FRACTAL_FORMAT;
        let ctx = egui::Context::default();
        let mut shell = Shell::default();
        let mut renderer = egui_renderer(&device, &queue, &shell.viewer.mandelbrot, format);
        for (width, height) in [(0u32, 0u32), (1, 1), (100, 1), (1, 300), (60, 40)] {
            // The surface is never configured smaller than a pixel.
            let (side, up) = (width.max(1), height.max(1));
            let usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
            let view = texture(&device, "target", (side, up), format, usage).create_view(&Default::default());
            for gpu_rendering in [true, false] {
                shell.viewer.gpu_rendering = gpu_rendering;
                let (input, screen) = (input(width, height), screen(side, up));
                let frame = shell.begin_frame(&ctx, input, &device, &queue, &mut renderer, screen);
                frame.finish(&queue, &mut renderer, Some(&view));
                let m = &shell.viewer.mandelbrot;
                assert!(
                    m.width >= 1 && m.height >= 1,
                    "{width}x{height}: {}x{}",
                    m.width,
                    m.height
                );
                assert!(m.zoom.y.is_finite() && m.zoom.y > 0.0);
            }
        }
    }
}
