//! The viewer: the fractal's state, the control panel, and everything a frame
//! does short of acquiring a surface and presenting it — which is all the
//! window adds, in `main.rs`. Kept apart so it runs, and is tested, headless.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use egui_wgpu::wgpu;
use rsfractal_mandelbrot::mandelbrot::{Coloring, Mandelbrot, Rendering};
use rsfractal_mandelbrot::perturbation::ReferenceOrbit;
use winit::keyboard::KeyCode;

use crate::flight::Flight;
use crate::headless::{render_cpu, save_png};
use crate::renderer::{FractalCallback, FractalResources, Frame, FrameContent, MandelbrotRenderer, Uniforms};

/// Everything a frame of the fractal is drawn from. Equal keys draw the same
/// image, so a frame is re-rendered exactly when this changes. It is built from
/// what is actually handed to the renderer, not listed field by field, so an
/// input added to the uniforms is covered without anyone remembering to.
#[derive(PartialEq)]
struct FrameKey {
    /// The view, iteration cap, exponent, bailout, reference offset and table
    /// depth: what a GPU frame is drawn from, and a CPU frame's inputs too.
    uniforms: Uniforms,
    /// The orbit the uniforms index into. A rebuilt table changes the image
    /// with no change to the uniforms.
    orbit: Option<*const ReferenceOrbit>,
    /// What the palette texture was baked from.
    coloring: (Coloring, usize),
    /// `None` on the GPU; on the CPU, the quality it renders at.
    cpu: Option<Rendering>,
    size: (u32, u32),
}

pub(crate) struct Viewer {
    pub(crate) mandelbrot: Mandelbrot,
    cpu_pixels: Vec<u8>,
    last_frame_key: Option<FrameKey>,
    pub(crate) gpu_rendering: bool,
    last_frame: Option<Instant>,
    fps: f64,
    pub(crate) show_ui: bool,
    pub(crate) flight: Option<Flight>,
    /// The rotation slider has moved since the reference was last re-placed.
    rotation_unsettled: bool,
    /// The panel asked for a dump this frame. Taken by [`Self::begin_frame`],
    /// which has the GPU the dump renders on.
    dump_requested: bool,
    /// Where dumps are written: the working directory, unless a test says not.
    dump_dir: PathBuf,
}

impl Default for Viewer {
    fn default() -> Self {
        Self {
            mandelbrot: Mandelbrot::default(),
            cpu_pixels: Vec::new(),
            last_frame_key: None,
            gpu_rendering: true,
            last_frame: None,
            fps: 0.0,
            show_ui: true,
            flight: None,
            rotation_unsettled: false,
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

impl Viewer {
    /// Starts the flight from the default view, so a run is reproducible. The
    /// window drops what it held for its old view; it follows the flight's from
    /// the first frame.
    fn start_flight(&mut self) {
        self.mandelbrot.reset_view();
        self.flight = Some(Flight::new());
    }

    /// A key the panel did not take. True when it asks the app to quit.
    pub(crate) fn on_key(&mut self, key: KeyCode) -> bool {
        match key {
            KeyCode::Escape => true,
            KeyCode::KeyH => {
                self.show_ui = !self.show_ui;
                false
            }
            _ => false,
        }
    }

    /// The start of a frame, before any input: the frame rate, and the flight's
    /// step. Before the panel, so its readouts describe the frame it is about
    /// to trigger, and before the perturbation update, so that update sees the
    /// view and reference the flight handed over.
    fn tick(&mut self, now: Instant) {
        if let Some(last) = self.last_frame {
            let dt = now.duration_since(last).as_secs_f64();
            if dt > 0.0 {
                self.fps = 1.0 / dt;
            }
        }
        self.last_frame = Some(now);

        if let Some(flight) = &mut self.flight
            && !flight.advance(&mut self.mandelbrot)
        {
            self.flight = None;
        }
    }

    /// The control panel and the fractal's viewport. The panel's buttons act at
    /// the end of the pass, except a dump, which needs the GPU and is left for
    /// [`Self::begin_frame`].
    pub(crate) fn ui(&mut self, root_ui: &mut egui::Ui) {
        let mut do_reset = false;
        let mut toggle_flight = false;

        if self.show_ui {
            egui::Panel::right("controls").default_size(240.0).show(root_ui, |ui| {
                ui.heading("rsfractal");
                ui.separator();

                ui.label(format!("{:.1} fps", self.fps));
                ui.separator();

                ui.horizontal(|ui| {
                    ui.label("Renderer:");
                    ui.selectable_value(&mut self.gpu_rendering, true, "GPU");
                    ui.selectable_value(&mut self.gpu_rendering, false, "CPU");
                });

                if !self.gpu_rendering {
                    ui.horizontal(|ui| {
                        ui.label("Quality:");
                        ui.selectable_value(&mut self.mandelbrot.rendering, Rendering::Fast, "Fast");
                        ui.selectable_value(&mut self.mandelbrot.rendering, Rendering::Smooth, "Smooth");
                    });
                }

                ui.separator();

                ui.horizontal(|ui| {
                    ui.label("Coloring:");
                    ui.selectable_value(&mut self.mandelbrot.coloring, Coloring::LCH, "LCH");
                    ui.selectable_value(&mut self.mandelbrot.coloring, Coloring::Palette, "Palette");
                });

                if matches!(self.mandelbrot.coloring, Coloring::Palette) {
                    let palette_names: Vec<&str> = self.mandelbrot.palettes().iter().map(|(n, _)| n.as_str()).collect();
                    let current_name = palette_names[self.mandelbrot.selected_palette];
                    let mut selected = self.mandelbrot.selected_palette;
                    egui::ComboBox::from_label("Palette")
                        .selected_text(current_name)
                        .show_ui(ui, |ui| {
                            for (i, name) in palette_names.iter().enumerate() {
                                ui.selectable_value(&mut selected, i, *name);
                            }
                        });
                    self.mandelbrot.selected_palette = selected;
                }

                ui.add(egui::Slider::new(&mut self.mandelbrot.exponent, 0.1..=5.0).text("Exponent"));

                ui.separator();

                let mut log_iter = (self.mandelbrot.max_iterations as f64).log2().round() as i32;
                if ui
                    .add(
                        // Up to 2^22: the steered zoom asks for millions once it
                        // is deep enough, and the slider has to be able to show it.
                        egui::Slider::new(&mut log_iter, 4..=22)
                            .step_by(1.0)
                            .text("Max Iterations"),
                    )
                    .changed()
                {
                    self.mandelbrot.max_iterations = 1 << log_iter;
                }
                ui.label(format!("  = {}", self.mandelbrot.max_iterations));

                ui.separator();

                ui.label(format!(
                    "Position: ({:.6}, {:.6})",
                    self.mandelbrot.position.x, self.mandelbrot.position.y
                ));
                ui.label(format!("Zoom: {:.2e}", self.mandelbrot.zoom.x));
                // Edited in degrees, stored in radians.
                let mut degrees = self.mandelbrot.rotation.to_degrees();
                let rotation = ui.add(
                    egui::Slider::new(&mut degrees, -180.0..=180.0)
                        .suffix("°")
                        .text("Rotation"),
                );
                if rotation.changed() {
                    // Like a drag or a scroll: a turned view is off the route.
                    self.flight = None;
                    self.mandelbrot.rotation = degrees.to_radians();
                    self.rotation_unsettled = true;
                }
                // Re-place the reference for the new frame once the slider is
                // let go, not on every tick of the drag: each search can cost a
                // high-precision orbit at depth. Until then the old reference
                // keeps rendering correctly, because its offset is in the
                // complex plane and the BLA bound uses the half-diagonal, and
                // neither depends on the angle.
                //
                // Held rather than `dragged()`: the slider moves on the press,
                // before egui has decided it is a drag, and testing for a drag
                // would search once there and again on release. An arrow key
                // never holds the button, so it re-places at once.
                if self.rotation_unsettled && !rotation.is_pointer_button_down_on() {
                    self.rotation_unsettled = false;
                    self.mandelbrot.replace_reference();
                }

                if let Some(orbit) = self.mandelbrot.active_orbit() {
                    ui.colored_label(egui::Color32::LIGHT_GREEN, "Perturbation: active");
                    ui.label(format!("  Orbit: {} iters", orbit.escape_iteration));
                    ui.label(format!("  BLA: {} levels", orbit.bla.levels()));
                }

                ui.separator();

                ui.horizontal(|ui| {
                    if ui.button("Debug Dump").clicked() {
                        self.dump_requested = true;
                    }
                    if ui.button("Reset View").clicked() {
                        do_reset = true;
                    }
                });

                let flying = self.flight.is_some();
                if ui
                    .button(if flying { "Stop Benchmark" } else { "Benchmark Zoom" })
                    .on_hover_text(
                        "Endless steered zoom: every frame aims at the most finely banded \
                         structure in view, which keeps the camera on the boundary of the set \
                         and so never runs out of detail. Iterations and precision are sized \
                         to the view, so the cost per frame climbs on its own.",
                    )
                    .clicked()
                {
                    toggle_flight = true;
                }
                if let Some(flight) = &self.flight {
                    let elapsed = flight.started.elapsed().as_secs_f64();
                    ui.label(format!("  frame {} in {:.1}s", flight.frames, elapsed));
                    ui.label(format!(
                        "  {:.1} frames/s avg",
                        flight.frames as f64 / elapsed.max(1e-3)
                    ));
                    ui.label(format!("  deepest escape: {}", flight.deepest));
                    ui.label(format!("  at the cap: {:.1}%", flight.capped * 100.0));
                }

                ui.separator();
                ui.small("H: toggle UI");
                ui.small("Drag: pan | Scroll: zoom");
            });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(root_ui, |ui| {
                let available = ui.available_size();

                let (rect, response) = ui.allocate_exact_size(available, egui::Sense::drag());

                // The fractal renders at the viewport's size, and every
                // coordinate mapping reads it from here.
                let vp_w = (available.x as usize).max(1);
                let vp_h = (available.y as usize).max(1);
                if self.mandelbrot.width != vp_w || self.mandelbrot.height != vp_h {
                    self.mandelbrot.set_resolution(vp_w, vp_h);
                }

                if response.dragged() {
                    let delta = response.drag_delta();
                    // Taking the wheel ends the flight: its steering would fight
                    // the drag, and a view moved by hand is off the benchmark's
                    // route anyway.
                    self.flight = None;
                    self.mandelbrot.pan(delta.x as f64, delta.y as f64);
                }

                // Handle zoom via raw scroll events (bypass egui's smoothing
                // which spreads scroll across frames, causing perturbation jitter).
                // In points, as egui scrolls: a trackpad reports points, but a
                // wheel notch arrives as one line and a page key as one page.
                let line = ui.ctx().options(|o| o.input_options.line_scroll_speed) as f64;
                let raw_scroll: f64 = if response.hovered() {
                    ui.input(|i| {
                        i.events
                            .iter()
                            .map(|e| match e {
                                egui::Event::MouseWheel { unit, delta, .. } => {
                                    delta.y as f64
                                        * match unit {
                                            egui::MouseWheelUnit::Point => 1.0,
                                            egui::MouseWheelUnit::Line => line,
                                            egui::MouseWheelUnit::Page => rect.height() as f64,
                                        }
                                }
                                _ => 0.0,
                            })
                            .sum()
                    })
                } else {
                    0.0
                };
                if raw_scroll != 0.0 {
                    self.flight = None;
                    if let Some(pos) = response.hover_pos() {
                        let size = rect.size();
                        self.mandelbrot.zoom_toward(
                            (pos.x - rect.left()) as f64 / size.x as f64,
                            (pos.y - rect.top()) as f64 / size.y as f64,
                            f64::powf(0.997, raw_scroll),
                        );
                    }
                }

                ui.painter()
                    .add(egui_wgpu::Callback::new_paint_callback(rect, FractalCallback));
            });

        if toggle_flight {
            if self.flight.is_some() {
                self.flight = None;
            } else {
                self.start_flight();
            }
        }
        if do_reset {
            self.flight = None;
            self.mandelbrot.reset_view();
        }
    }

    /// Writes the state and a CPU and, given a GPU, a GPU render of it into a
    /// new directory, which it returns. Fails rather than panics: a dump is for
    /// keeping a view, and losing the session to a read-only directory would
    /// lose the view too.
    fn debug_dump(&mut self, gpu: Option<(&wgpu::Device, &wgpu::Queue, &mut MandelbrotRenderer)>) -> Result<PathBuf> {
        // The renders are of the state as it will be drawn: mid-flight, the view
        // has moved since the perturbation state was last brought up to date.
        self.mandelbrot.update_perturbation_state();

        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .context("reading the clock")?
            .as_millis();
        let dir = self.dump_dir.join(format!("debug_dump_{timestamp}"));
        // Not `create_dir_all`: an existing directory is an earlier dump.
        std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let path = |name: &str| dir.join(name).to_string_lossy().into_owned();

        let json = serde_json::to_string_pretty(&self.mandelbrot)?;
        std::fs::write(path("state.json"), &json).with_context(|| format!("writing {}", path("state.json")))?;

        // At the fractal viewport's size, which the panel keeps the state at.
        save_png(&path("cpu_render.png"), &self.mandelbrot, render_cpu(&self.mandelbrot))?;
        if let Some((device, queue, renderer)) = gpu {
            let pixels = renderer.render_to_image(device, queue, &self.mandelbrot);
            save_png(&path("gpu_render.png"), &self.mandelbrot, pixels)?;
        }

        eprintln!("Debug dump saved to {}/", dir.display());
        Ok(dir)
    }

    /// Prepares this frame of the fractal for [`FractalCallback::prepare`] to
    /// draw, after egui has applied this frame's input. Re-renders only when
    /// the [`FrameKey`] changed: on the CPU path a render is the whole cost.
    fn prepare_fractal(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, resources: &mut FractalResources) {
        self.mandelbrot.update_perturbation_state();
        resources.renderer.sync(device, queue, &self.mandelbrot);

        let (width, height) = (self.mandelbrot.width as u32, self.mandelbrot.height as u32);
        let key = FrameKey {
            uniforms: resources.renderer.uniforms(&self.mandelbrot, width, height),
            orbit: self.mandelbrot.active_orbit().map(Arc::as_ptr),
            coloring: (self.mandelbrot.coloring, self.mandelbrot.selected_palette),
            cpu: (!self.gpu_rendering).then_some(self.mandelbrot.rendering),
            size: (width, height),
        };
        if resources.frame.is_some() && self.last_frame_key.as_ref() == Some(&key) {
            return;
        }

        // Reclaim last frame's buffer, so a re-render reuses its allocation
        // rather than making a new one each frame.
        if let Some(Frame {
            content: FrameContent::Cpu(previous),
            ..
        }) = resources.frame.take()
        {
            self.cpu_pixels = previous;
        }
        let content = if self.gpu_rendering {
            FrameContent::Gpu(key.uniforms)
        } else {
            let mut buffer = std::mem::take(&mut self.cpu_pixels);
            buffer.resize(width as usize * height as usize * 4, 0);
            self.mandelbrot.render(&mut buffer);
            FrameContent::Cpu(buffer)
        };
        resources.frame = Some(Frame { width, height, content });
        resources.needs_render = true;
        self.last_frame_key = Some(key);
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
        self.tick(Instant::now());
        let full_output = ctx.run_ui(raw_input, |ui| self.ui(ui));
        let repaint_delay = full_output
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map(|v| v.repaint_delay)
            .unwrap_or(Duration::MAX);

        let resources = egui_renderer
            .callback_resources
            .get_mut::<FractalResources>()
            .expect("the renderer was given the fractal's resources");
        if std::mem::take(&mut self.dump_requested)
            && let Err(e) = self.debug_dump(Some((device, queue, &mut resources.renderer)))
        {
            eprintln!("Debug dump failed: {e:#}");
        }
        // After egui has applied this frame's zoom, pan and settings.
        self.prepare_fractal(device, queue, resources);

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
    use crate::headless::tests::{gpu, scratch_dir};
    use crate::renderer::{egui_renderer, read_back};
    use egui::accesskit::Role;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;
    use rsfractal_mandelbrot::vector::Vector;

    const SIZE: egui::Vec2 = egui::vec2(1000.0, 700.0);

    fn harness(viewer: Viewer) -> Harness<'static, Viewer> {
        let mut harness = Harness::builder()
            .with_size(SIZE)
            .build_ui_state(|ui, viewer: &mut Viewer| viewer.ui(ui), viewer);
        harness.run();
        harness
    }

    /// A viewer looking into Seahorse Valley at `zoom`, its perturbation state
    /// brought up to date.
    fn deep_viewer(zoom: f64) -> Viewer {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.set_resolution(64, 48);
        viewer.mandelbrot.position = Vector::new(-0.743_643_9, 0.131_825_9);
        viewer
            .mandelbrot
            .zoom_toward_offset((0.0, 0.0), zoom / viewer.mandelbrot.zoom.x);
        viewer.mandelbrot.update_perturbation_state();
        viewer
    }

    /// The middle of the fractal's viewport, left of the panel.
    fn viewport_centre(harness: &Harness<'_, Viewer>) -> egui::Pos2 {
        let viewer = harness.state();
        egui::pos2(
            viewer.mandelbrot.width as f32 / 2.0,
            viewer.mandelbrot.height as f32 / 2.0,
        )
    }

    #[test]
    fn the_panel_switches_renderer_quality_and_colouring() {
        let mut h = harness(Viewer::default());
        assert!(h.query_by_label("Quality:").is_none(), "quality is a CPU setting");
        h.get_by_label("CPU").click();
        h.run();
        assert!(!h.state().gpu_rendering);
        h.get_by_label("Smooth").click();
        h.run();
        assert_eq!(h.state().mandelbrot.rendering, Rendering::Smooth);

        h.get_by_label("Palette").click();
        h.run();
        assert_eq!(h.state().mandelbrot.coloring, Coloring::Palette);
        // The palette list opens from its combo box.
        h.get_by_role_and_label(Role::ComboBox, "Palette").click();
        h.run();
        h.get_by_label("Sunset").click();
        h.run();
        assert_eq!(h.state().mandelbrot.selected_palette, 2);
    }

    #[test]
    fn the_sliders_set_exponent_iterations_and_rotation() {
        let mut h = harness(Viewer::default());
        h.get_by_role_and_label(Role::Slider, "Exponent")
            .set_value_accesskit(2.5);
        h.run();
        assert_eq!(h.state().mandelbrot.exponent, 2.5);

        // The slider is in powers of two; the default 1000 already reads 2^10.
        h.get_by_role_and_label(Role::Slider, "Max Iterations")
            .set_value_accesskit(12.0);
        h.run();
        assert_eq!(h.state().mandelbrot.max_iterations, 4096);
        assert!(h.query_by_label("  = 4096").is_some());

        h.state_mut().flight = Some(Flight::new());
        h.get_by_role_and_label(Role::Slider, "Rotation")
            .set_value_accesskit(90.0);
        h.run();
        let viewer = h.state();
        assert!((viewer.mandelbrot.rotation - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!(viewer.flight.is_none(), "turning the view leaves the benchmark's route");
    }

    /// Letting go of the rotation slider re-places the reference for the turned
    /// frame; an accessibility edit never holds the button, so it does so at once.
    #[test]
    fn rotating_re_places_the_reference() {
        let mut h = harness(deep_viewer(1e-7));
        assert!(h.state().mandelbrot.active_orbit().is_some());
        assert!(h.query_by_label("Perturbation: active").is_some());
        h.get_by_role_and_label(Role::Slider, "Rotation")
            .set_value_accesskit(45.0);
        h.run();
        assert!(h.state().mandelbrot.active_orbit().is_none());
    }

    #[test]
    fn the_buttons_reset_start_and_stop_and_dump() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.position = Vector::new(0.3, 0.3);
        viewer.mandelbrot.rotation = 1.0;
        let mut h = harness(viewer);

        h.get_by_label("Reset View").click();
        h.run();
        let reset = &h.state().mandelbrot;
        assert_eq!((reset.position.x, reset.position.y, reset.rotation), (-0.5, 0.0, 0.0));

        h.get_by_label("Benchmark Zoom").click();
        h.run();
        assert!(h.state().flight.is_some());
        assert!(h.query_by_label_contains("frames/s avg").is_some());
        h.get_by_label("Stop Benchmark").click();
        h.run();
        assert!(h.state().flight.is_none());

        assert!(!h.state().dump_requested);
        h.get_by_label("Debug Dump").click();
        h.run();
        assert!(h.state().dump_requested, "left for the frame, which has the GPU");
    }

    /// The fractal's viewport sizes the render, beside the panel or, hidden,
    /// across the whole window.
    #[test]
    fn the_viewport_sizes_the_fractal() {
        let mut h = harness(Viewer::default());
        let (beside, height) = (h.state().mandelbrot.width, h.state().mandelbrot.height);
        assert!(beside > SIZE.x as usize / 2 && beside < SIZE.x as usize - 100);
        assert!(height > SIZE.y as usize - 50);

        assert!(!h.state_mut().on_key(KeyCode::KeyH));
        h.run();
        assert!(h.query_by_label("rsfractal").is_none());
        // The panel's width goes to the fractal; the height stays.
        assert!(h.state().mandelbrot.width > beside + 100);
        assert_eq!(h.state().mandelbrot.height, height);
    }

    #[test]
    fn dragging_pans_and_ends_the_flight() {
        let mut h = harness(Viewer::default());
        h.state_mut().flight = Some(Flight::new());
        let start = viewport_centre(&h);
        let before = h.state().mandelbrot.position;
        h.event(egui::Event::PointerMoved(start));
        h.event(egui::Event::PointerButton {
            pos: start,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: Default::default(),
        });
        h.run();
        h.event(egui::Event::PointerMoved(start + egui::vec2(60.0, 0.0)));
        h.run();
        h.event(egui::Event::PointerButton {
            pos: start + egui::vec2(60.0, 0.0),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: Default::default(),
        });
        h.run();
        let viewer = h.state();
        assert!(viewer.flight.is_none());
        // Dragged right, the view moves left by the drag's length.
        let spacing = 2.0 * viewer.mandelbrot.zoom.x / viewer.mandelbrot.width as f64;
        let moved = (before.x - viewer.mandelbrot.position.x) as f64;
        assert!(
            moved > 0.0 && (moved - 60.0 * spacing).abs() < 10.0 * spacing,
            "moved {moved}"
        );
        assert_eq!(viewer.mandelbrot.position.y, before.y);
    }

    /// A wheel notch is a line, which egui counts as forty points; a trackpad
    /// reports points; a page is the viewport's height.
    #[test]
    fn scrolling_zooms_by_the_wheels_unit() {
        let line = egui::Options::default().input_options.line_scroll_speed as f64;
        for unit in [
            egui::MouseWheelUnit::Line,
            egui::MouseWheelUnit::Point,
            egui::MouseWheelUnit::Page,
        ] {
            let mut h = harness(Viewer::default());
            let expected = match unit {
                egui::MouseWheelUnit::Line => line,
                egui::MouseWheelUnit::Point => 1.0,
                egui::MouseWheelUnit::Page => h.state().mandelbrot.height as f64,
            };
            h.state_mut().flight = Some(Flight::new());
            h.event(egui::Event::PointerMoved(viewport_centre(&h)));
            h.event(egui::Event::MouseWheel {
                unit,
                delta: egui::vec2(0.0, 1.0),
                phase: egui::TouchPhase::Move,
                modifiers: Default::default(),
                source: egui::MouseWheelSource::Wheel,
            });
            h.run();
            let viewer = h.state();
            assert!(viewer.flight.is_none());
            let zoomed = viewer.mandelbrot.zoom.x / 2.0;
            assert!((zoomed - 0.997f64.powf(expected)).abs() < 1e-9, "{unit:?}: {zoomed}");
        }
    }

    #[test]
    fn escape_quits_and_h_toggles_the_panel() {
        let mut viewer = Viewer::default();
        assert!(viewer.on_key(KeyCode::Escape));
        assert!(!viewer.on_key(KeyCode::KeyH));
        assert!(!viewer.show_ui);
        assert!(!viewer.on_key(KeyCode::KeyH));
        assert!(viewer.show_ui);
        assert!(!viewer.on_key(KeyCode::KeyQ));
    }

    #[test]
    fn tick_measures_the_frame_rate_and_ends_a_finished_flight() {
        let mut viewer = Viewer::default();
        let start = Instant::now();
        viewer.tick(start);
        viewer.tick(start + Duration::from_millis(20));
        assert!((viewer.fps - 50.0).abs() < 1e-6);
        // A repeated instant leaves the rate alone rather than dividing by zero.
        viewer.tick(start + Duration::from_millis(20));
        assert!((viewer.fps - 50.0).abs() < 1e-6);

        viewer.flight = Some(Flight::new());
        viewer.tick(start + Duration::from_millis(40));
        assert!(viewer.flight.is_some(), "a flight in progress carries on");
        viewer.flight = Some(Flight::ending());
        viewer.tick(start + Duration::from_millis(60));
        assert!(viewer.flight.is_none(), "one at the deepest zoom ends");
    }

    /// Frames are re-rendered exactly when what they are drawn from changes.
    #[test]
    fn prepare_fractal_renders_only_when_the_frame_changes() {
        let (device, queue) = gpu();
        let mut viewer = Viewer::default();
        viewer.mandelbrot.set_resolution(64, 48);
        let mut renderer = egui_renderer(&device, &queue, &viewer.mandelbrot, wgpu::TextureFormat::Rgba8Unorm);
        let resources = renderer.callback_resources.get_mut::<FractalResources>().unwrap();
        let prepare = |viewer: &mut Viewer, resources: &mut FractalResources| {
            resources.needs_render = false;
            viewer.prepare_fractal(&device, &queue, resources);
            resources.needs_render
        };

        assert!(prepare(&mut viewer, resources));
        assert!(matches!(
            resources.frame.as_ref().unwrap().content,
            FrameContent::Gpu(Uniforms::Direct(_))
        ));
        assert!(!prepare(&mut viewer, resources), "nothing changed");
        viewer.mandelbrot.exponent = 2.0;
        assert!(prepare(&mut viewer, resources), "an input to the uniforms");
        viewer.mandelbrot.coloring = Coloring::Palette;
        assert!(prepare(&mut viewer, resources), "the palette texture");

        let cpu_buffer = |resources: &FractalResources| match &resources.frame.as_ref().unwrap().content {
            FrameContent::Cpu(pixels) => (pixels.as_ptr(), pixels.len()),
            FrameContent::Gpu(_) => panic!("a CPU frame was expected"),
        };
        viewer.gpu_rendering = false;
        assert!(prepare(&mut viewer, resources));
        let (first, len) = cpu_buffer(resources);
        assert_eq!(len, 64 * 48 * 4);
        viewer.mandelbrot.rendering = Rendering::Smooth;
        assert!(prepare(&mut viewer, resources), "CPU quality");
        // The re-render went into the previous frame's allocation.
        assert_eq!(cpu_buffer(resources), (first, len));

        let mut deep = deep_viewer(1e-7);
        assert!(prepare(&mut deep, resources));
        assert!(matches!(
            resources.frame.as_ref().unwrap().content,
            FrameContent::Gpu(Uniforms::Perturbation(_))
        ));
    }

    #[test]
    fn a_dump_writes_the_state_and_both_renders() {
        let (device, queue) = gpu();
        let mut viewer = deep_viewer(1e-7);
        viewer.dump_dir = scratch_dir("dump");
        let mut renderer =
            MandelbrotRenderer::new(&device, &queue, &viewer.mandelbrot, wgpu::TextureFormat::Rgba8Unorm);
        let dir = viewer.debug_dump(Some((&device, &queue, &mut renderer))).unwrap();
        let state = std::fs::read_to_string(dir.join("state.json")).unwrap();
        let loaded = Mandelbrot::load_state(&state).unwrap();
        assert_eq!(
            loaded.high_precision_position,
            viewer.mandelbrot.high_precision_position
        );
        for png in ["cpu_render.png", "gpu_render.png"] {
            assert_eq!(image::open(dir.join(png)).unwrap().width(), 64);
        }

        // Without a GPU there is no GPU render; a directory that cannot be
        // written is an error, not a panic.
        std::thread::sleep(Duration::from_millis(2));
        let dir = viewer.debug_dump(None).unwrap();
        assert!(!dir.join("gpu_render.png").exists());
        viewer.dump_dir = viewer.dump_dir.join("missing").join("deeper");
        assert!(viewer.debug_dump(None).is_err());
    }

    /// A whole frame, panel and fractal, drawn into an offscreen target as it
    /// would be into the window's surface.
    #[test]
    fn a_frame_draws_the_fractal_under_the_panel() {
        let (device, queue) = gpu();
        let (width, height) = (480u32, 320u32);
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());

        let ctx = egui::Context::default();
        let mut viewer = Viewer {
            dump_dir: scratch_dir("frame"),
            ..Default::default()
        };
        let mut renderer = egui_renderer(&device, &queue, &viewer.mandelbrot, format);
        let screen = || egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point: 1.0,
        };
        let input = || egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(width as f32, height as f32),
            )),
            ..Default::default()
        };
        // egui lays out over two passes, and a dump requested in one is taken
        // by the frame.
        for _ in 0..2 {
            viewer.dump_requested = true;
            let frame = viewer.begin_frame(&ctx, input(), &device, &queue, &mut renderer, screen());
            frame.finish(&queue, &mut renderer, Some(&view));
        }
        assert!(!viewer.dump_requested);
        assert_eq!(std::fs::read_dir(&viewer.dump_dir).unwrap().count(), 2);

        let pixels = read_back(&device, &queue, &target);
        let at = |x: u32, y: u32| -> [u8; 4] { pixels[((y * width + x) * 4) as usize..][..4].try_into().unwrap() };
        let (fractal_width, fractal_height) = (viewer.mandelbrot.width as u32, viewer.mandelbrot.height as u32);
        assert!(fractal_width < width, "the panel takes the right");
        // The view centre, at -0.5, is inside the set; the corner far outside.
        assert_eq!(at(fractal_width / 2, fractal_height / 2), [0, 0, 0, 255]);
        assert_ne!(at(1, 1), [0, 0, 0, 255]);
        // The panel is drawn over the rest.
        assert_ne!(at(width - 20, height / 2), [0, 0, 0, 255]);

        // With no target the frame's work is still submitted; a dump that
        // cannot be written is reported, and the frame goes on.
        viewer.dump_dir = viewer.dump_dir.join("missing").join("deeper");
        viewer.dump_requested = true;
        let frame = viewer.begin_frame(&ctx, input(), &device, &queue, &mut renderer, screen());
        frame.finish(&queue, &mut renderer, None);
        assert!(!viewer.dump_requested);
    }
}
