//! A window's frame without its surface, so that it can run headless.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rsfractal_gpu::{MandelbrotRenderer, cleared, wgpu};
use rsfractal_viewer::{Viewer, paint};

use crate::headless::save_png;

pub(crate) struct Shell {
    pub(crate) viewer: Viewer,
    /// Handled by [`Self::begin_frame`], which has the GPU.
    dump_requested: bool,
    /// The working directory, except in tests.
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

/// A frame whose CPU work is done, waiting for a target.
pub(crate) struct PendingFrame {
    encoder: wgpu::CommandEncoder,
    commands: Vec<wgpu::CommandBuffer>,
    paint_jobs: Vec<egui::ClippedPrimitive>,
    free: Vec<egui::TextureId>,
    screen: egui_wgpu::ScreenDescriptor,
    pub(crate) platform_output: egui::PlatformOutput,
    pub(crate) repaint_delay: Duration,
}

impl Shell {
    fn ui(&mut self, ui: &mut egui::Ui) {
        let buttons = |ui: &mut egui::Ui| self.dump_requested |= ui.button("Debug Dump").clicked();
        self.viewer.ui(ui, buttons, |_| {});
    }

    /// Must not panic, or a read-only directory would lose the session.
    fn debug_dump(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut MandelbrotRenderer,
    ) -> Result<PathBuf> {
        // Mid-flight, the view has moved since the last update.
        self.viewer.mandelbrot.update_perturbation_state();

        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .context("reading the clock")?
            .as_millis();
        let dir = self.dump_dir.join(format!("debug_dump_{timestamp}"));
        // Not `create_dir_all`, which would accept an earlier dump's directory.
        std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;

        let mandelbrot = &self.viewer.mandelbrot;
        let state = dir.join("state.json");
        std::fs::write(&state, mandelbrot.save_state()).with_context(|| format!("writing {}", state.display()))?;

        save_png(&dir.join("cpu_render.png"), mandelbrot, mandelbrot.image(1))?;
        if let Some(pixels) = renderer.render_to_image(device, queue, mandelbrot) {
            save_png(&dir.join("gpu_render.png"), mandelbrot, pixels)?;
        }

        eprintln!("Debug dump saved to {}/", dir.display());
        Ok(dir)
    }

    /// All of a frame's CPU work. [`PendingFrame::finish`] draws and submits it.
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
        if let Some(due) = self.viewer.prepare_fractal(device, queue, resources) {
            repaint_delay = repaint_delay.min(due);
        }

        let paint_jobs = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
        // `TexturesDelta` asserts on drop that it is empty, so drain it.
        let mut textures_delta = full_output.textures_delta;
        for (id, deltas) in textures_delta.set.drain() {
            for delta in deltas {
                egui_renderer.update_texture(device, queue, id, &delta);
            }
        }

        let mut encoder = device.create_command_encoder(&Default::default());
        // Calls `FractalCallback::prepare`. These commands must run before egui's
        // pass.
        let commands = egui_renderer.update_buffers(device, queue, &mut encoder, &paint_jobs, &screen);
        // A Live histogram lags a frame: come back to recolour with its own counts.
        if paint::resources(egui_renderer).lags() {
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
    /// Submits even without a target, or queued writes would pile up in egui's
    /// staging belt.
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
                    color_attachments: &[cleared(view, wgpu::Color::BLACK)],
                    ..Default::default()
                })
                .forget_lifetime();
            egui_renderer.render(&mut rpass, &self.paint_jobs, &self.screen);
        }
        self.commands.push(self.encoder.finish());
        queue.submit(self.commands);

        // Freed after painting, as the paint jobs may still use them.
        for id in self.free {
            egui_renderer.free_texture(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::Offscreen;
    use crate::headless::tests::scratch_dir;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;
    use rsfractal_gpu::testing::{gpu, seahorse, small_gpu, unbindable};
    use rsfractal_gpu::{FRACTAL_FORMAT, read_back};
    use rsfractal_mandelbrot::histogram::HistogramMode;
    use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Mapping};

    fn deep(zoom: f64) -> Shell {
        let mut shell = Shell::default();
        shell.viewer.mandelbrot = seahorse(zoom, 64, 48, 1000);
        shell
    }

    #[test]
    fn a_frame_with_work_in_flight_asks_to_be_drawn_again() {
        let mut shell = deep(1e-7);
        let mut window = Offscreen::new(gpu(), (480, 320));
        shell.viewer.mandelbrot.antialiasing = false;
        // Wait for egui to finish laying out its panel.
        assert!((0..100).any(|_| window.frame(&mut shell) == Duration::MAX));
        shell.viewer.mandelbrot.max_iterations *= 8;
        let delay = window.frame(&mut shell);
        assert!(
            delay > Duration::ZERO && delay < Duration::from_millis(100),
            "{delay:?}"
        );
        shell.viewer.start_flight();
        assert!(window.frame(&mut shell).is_zero());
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
        let renderer = &mut MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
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

        shell.dump_dir = shell.dump_dir.join("missing").join("deeper");
        assert!(shell.debug_dump(&device, &queue, renderer).is_err());
    }

    #[test]
    fn a_dump_the_gpu_cannot_draw_has_the_cpus_render_alone() {
        let (device, queue) = small_gpu();
        let mut shell = Shell::default();
        shell.viewer.mandelbrot = unbindable(1e-9, 64, 48);
        shell.dump_dir = scratch_dir("unbound");
        let renderer = &mut MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let dir = shell.debug_dump(&device, &queue, renderer).unwrap();
        assert!(dir.join("cpu_render.png").exists() && !dir.join("gpu_render.png").exists());
    }

    #[test]
    fn a_frame_draws_the_fractal_under_the_panel() {
        let (width, height) = (480u32, 320u32);
        let mut shell = Shell {
            dump_dir: scratch_dir("frame"),
            ..Default::default()
        };
        let mut window = Offscreen::new(gpu(), (width, height));
        // egui takes two passes to lay out.
        for _ in 0..2 {
            shell.dump_requested = true;
            // Anti-aliasing asks for the next frame at once.
            assert!(window.frame(&mut shell).is_zero());
        }
        assert!(!shell.dump_requested);
        assert_eq!(std::fs::read_dir(&shell.dump_dir).unwrap().count(), 2);

        let pixels = read_back(&window.device, &window.queue, window.target.texture());
        let at = |x: u32, y: u32| -> [u8; 4] { pixels[((y * width + x) * 4) as usize..][..4].try_into().unwrap() };
        let (fractal_width, fractal_height) = (
            shell.viewer.mandelbrot.width as u32,
            shell.viewer.mandelbrot.height as u32,
        );
        assert!(fractal_width < width, "the panel takes the right");
        // The centre is inside the set, the corner far outside.
        assert_eq!(at(fractal_width / 2, fractal_height / 2), [0, 0, 0, 255]);
        assert_ne!(at(1, 1), [0, 0, 0, 255]);
        assert_ne!(at(width - 20, height / 2), [0, 0, 0, 255]);

        let shown = &mut shell.viewer.mandelbrot;
        (shown.mapping, shown.histogram, shown.antialiasing) = (Mapping::Histogram, HistogramMode::Live, false);
        // Wait for the new layout, and for the scroll bar to fade in.
        assert!((0..30).any(|_| !window.frame(&mut shell).is_zero()));
        shell.viewer.mandelbrot.pan(4.0, 0.0);
        assert!(window.frame(&mut shell).is_zero(), "lagging");
        assert!(!window.frame(&mut shell).is_zero(), "recoloured");

        shell.dump_dir = shell.dump_dir.join("missing").join("deeper");
        shell.dump_requested = true;
        let frame = window.begin(&mut shell);
        frame.finish(&window.queue, &mut window.renderer, None);
        assert!(!shell.dump_requested);
    }

    #[test]
    fn a_window_of_almost_nothing_still_draws() {
        let mut shell = Shell::default();
        let mut window = Offscreen::new(gpu(), (480, 320));
        for (width, height) in [(0, 0), (1, 1), (100, 1), (1, 300), (60, 40)] {
            window.resize((width, height));
            for gpu_rendering in [true, false] {
                shell.viewer.gpu_rendering = gpu_rendering;
                window.frame(&mut shell);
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
