//! The viewer's state, control panel and frame preparation.

use std::time::Duration;

use rsfractal_gpu::{ColourParams, FractalResources, Frame, PaletteKey, Uniforms, wgpu};
use rsfractal_mandelbrot::antialias::{MAX_SAMPLES, Refinement};
use rsfractal_mandelbrot::cancel::{Cancel, Cancelled};
use rsfractal_mandelbrot::histogram::HistogramMode;
use rsfractal_mandelbrot::mandelbrot::{
    Coloring, DENSITY_RANGE, EXPONENT_RANGE, MAX_ITERATIONS, Mandelbrot, Mapping, PERIOD_RANGE, PIXEL_CENTRE,
    ReferenceUpdate, Rendering, WHEEL_ZOOM,
};
use rsfractal_mandelbrot::palette;
use rsfractal_mandelbrot::shading::{LIGHT_HEIGHT_RANGE, SPECULAR_RANGE};
use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, STRIPE_MEMORY_RANGE};
use web_time::Instant;

use crate::flight::Flight;
use crate::paint::FractalCallback;
use crate::work::{self, Spawn, Work};

/// Everything the escape counts depend on.
#[derive(PartialEq)]
pub(crate) struct FrameKey {
    uniforms: Uniforms,
    /// `None` on the GPU.
    cpu: Option<Rendering>,
    pub(crate) size: (u32, u32),
    /// Drawn with points of earlier frames, so only close to exact.
    moving: bool,
}

/// If only this changes, the GPU recolours without iterating again.
#[derive(PartialEq)]
pub(crate) struct ColourKey {
    palette: PaletteKey,
    colour: ColourParams,
}

#[derive(Default)]
pub(crate) struct CpuFrame {
    /// RGBA.
    pub(crate) pixels: Vec<u8>,
    refinement: Refinement,
}

impl CpuFrame {
    /// If `samples` > 1, draws the subframe that makes the frame the mean of that many.
    pub(crate) fn draw(&mut self, view: &Mandelbrot, samples: usize, stop: Option<&Cancel>) -> Result<(), Cancelled> {
        if samples > 1 {
            return self.refinement.refine(view, samples - 1, &mut self.pixels, stop);
        }
        self.pixels.resize(view.width * view.height * 4, 0);
        view.render_cancellable(&mut self.pixels, PIXEL_CENTRE, stop)
    }
}

pub struct Viewer {
    pub mandelbrot: Mandelbrot,
    pub(crate) last_keys: Option<(FrameKey, ColourKey)>,
    pub gpu_rendering: bool,
    last_frame: Option<Instant>,
    fps: f64,
    pub show_ui: bool,
    pub(crate) flight: Option<Flight>,
    rotation_unsettled: bool,
    /// The fractal's size in egui points, and the screen's pixels per point.
    pub(crate) canvas: Option<(egui::Vec2, f32)>,
    pub(crate) screen: Screen,
    /// The view was replaced, so [`crate::Page`] should cancel its work in progress.
    pub(crate) left: bool,
    pub(crate) spawn: Spawn,
    pub(crate) reference_work: Option<Work<Option<ReferenceUpdate>>>,
    /// Palette cycles per second.
    cycling: Option<f32>,
    /// Samples per pixel in the frame on show: 1 for a plain frame.
    pub(crate) subframes: usize,
    pub(crate) cpu_frame: CpuFrame,
    /// When the user last zoomed or dragged.
    pub(crate) moved: Option<Instant>,
}

pub(crate) enum Screen {
    Gpu,
    /// `None` until the first CPU frame.
    Texture(Option<egui::TextureHandle>),
}

/// While the user moves a view whose exact frame takes longer than this, points are reused from frame to
/// frame. At 60 Hz a frame is 16.7 ms.
const HEAVY_MS: f64 = 11.0;

/// How long a view must hold still before its exact frame is drawn.
const SETTLED: Duration = Duration::from_millis(120);

/// Nothing wakes the window when reference work finishes, so it polls.
const REFERENCE_POLL: Duration = Duration::from_millis(15);

impl Default for Viewer {
    fn default() -> Self {
        Self {
            mandelbrot: Mandelbrot::default(),
            last_keys: None,
            gpu_rendering: true,
            last_frame: None,
            fps: 0.0,
            show_ui: true,
            flight: None,
            rotation_unsettled: false,
            canvas: None,
            screen: Screen::Gpu,
            left: false,
            spawn: work::thread,
            reference_work: None,
            cycling: None,
            subframes: 0,
            cpu_frame: CpuFrame::default(),
            moved: None,
        }
    }
}

impl Viewer {
    /// Starts from the default view, so that runs are reproducible.
    pub fn start_flight(&mut self) {
        self.reset_view();
        self.flight = Some(Flight::new());
        self.choose_resolution(self.gpu_rendering);
    }

    pub fn flying(&self) -> bool {
        self.flight.is_some()
    }

    /// The view, for user input to move. Ends the flight, whose steering would fight it.
    pub(crate) fn by_hand(&mut self) -> &mut Mandelbrot {
        self.flight = None;
        &mut self.mandelbrot
    }

    fn reset_view(&mut self) {
        self.mandelbrot.reset_view();
        self.abandon_reference_work();
    }

    pub fn show(&mut self, mut mandelbrot: Mandelbrot) {
        mandelbrot.set_resolution(self.mandelbrot.width, self.mandelbrot.height);
        self.mandelbrot = mandelbrot;
        self.flight = None;
        self.abandon_reference_work();
    }

    /// Left running, a search would slow the next frames, which share its thread pool.
    fn abandon_reference_work(&mut self) {
        work::stop(&self.reference_work);
        self.left = true;
    }

    pub fn tick(&mut self, now: Instant) {
        if let Some(last) = self.last_frame {
            let dt = now.duration_since(last).as_secs_f64();
            if dt > 0.0 {
                self.fps = 1.0 / dt;
            }
        }
        self.last_frame = Some(now);
    }

    /// Takes the flight's next step. A page must not `wait` for it. Returns whether there still is a flight.
    ///
    /// A window calls this before the panel, which shows the step. A page flies in [`crate::Page::prepare`] instead.
    pub fn advance_flight(&mut self, wait: bool) -> bool {
        if let Some(flight) = &mut self.flight
            && !flight.advance(self.spawn, &mut self.mandelbrot, wait)
        {
            self.flight = None;
        }
        self.flying()
    }

    /// `buttons` go next to Reset View, `foot` at the bottom of the panel.
    pub fn ui(
        &mut self,
        root_ui: &mut egui::Ui,
        buttons: impl FnOnce(&mut egui::Ui),
        foot: impl FnOnce(&mut egui::Ui),
    ) {
        if !root_ui.ctx().egui_wants_keyboard_input() && root_ui.input(|i| i.key_pressed(egui::Key::H)) {
            self.show_ui = !self.show_ui;
        }
        if let Some(speed) = self.cycling
            && self.mandelbrot.mapping != Mapping::Budget
        {
            let dt = root_ui.input(|i| i.stable_dt).min(0.25);
            self.mandelbrot.advance_phase(speed * dt);
            root_ui.ctx().request_repaint();
        }

        if self.show_ui {
            let panel = egui::Panel::right("controls").default_size(240.0);
            panel.show(root_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.panel(ui, buttons, foot));
            });
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(root_ui, |ui| self.viewport(ui));
    }

    fn panel(&mut self, ui: &mut egui::Ui, buttons: impl FnOnce(&mut egui::Ui), foot: impl FnOnce(&mut egui::Ui)) {
        ui.heading("rsfractal");
        ui.separator();
        ui.label(format!("{:.1} fps", self.fps));
        ui.separator();
        self.renderer_controls(ui);
        ui.separator();
        self.colour_controls(ui);
        self.shading_controls(ui);
        self.stripe_controls(ui);
        ui.separator();
        self.view_controls(ui);
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Reset View").clicked() {
                self.flight = None;
                self.reset_view();
            }
            buttons(ui);
        });
        self.flight_controls(ui);
        ui.separator();
        if ui.small_button("Hide panel (H)").clicked() {
            self.show_ui = false;
        }
        ui.small("Drag: pan | Scroll or pinch: zoom");
        ui.small("Double-click: zoom in | with Shift: out");
        foot(ui);
    }

    fn renderer_controls(&mut self, ui: &mut egui::Ui) {
        if matches!(self.screen, Screen::Gpu) {
            ui.horizontal(|ui| {
                ui.label("Renderer:");
                ui.selectable_value(&mut self.gpu_rendering, true, "GPU");
                ui.selectable_value(&mut self.gpu_rendering, false, "CPU");
            });
        }

        if !self.gpu_rendering {
            ui.horizontal(|ui| {
                ui.label("Quality:");
                ui.selectable_value(&mut self.mandelbrot.rendering, Rendering::Fast, "Fast")
                    .on_hover_text(
                        "Fills the black regions instead of iterating every pixel in them: \
                         the same image as Smooth, sooner.",
                    );
                ui.selectable_value(&mut self.mandelbrot.rendering, Rendering::Smooth, "Smooth");
            });
        }

        ui.checkbox(&mut self.mandelbrot.antialiasing, "Anti-aliasing")
            .on_hover_text(
                "Once the view is still, draws it again with each pixel sampled off its centre, \
                 and averages the samples: detail finer than a pixel stops speckling. \
                 Moving the view shows the plain frame, as fast as ever, and starts again.",
            );
        if self.mandelbrot.antialiasing {
            ui.add(
                egui::Slider::new(&mut self.mandelbrot.samples, 2..=MAX_SAMPLES)
                    .logarithmic(true)
                    .text("Samples"),
            );
            ui.label(format!(
                "  {} of {} drawn",
                self.subframes.min(self.mandelbrot.samples),
                self.mandelbrot.samples
            ));
        }
    }

    fn colour_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label("Coloring:");
            ui.selectable_value(&mut self.mandelbrot.coloring, Coloring::LCH, "LCH");
            ui.selectable_value(&mut self.mandelbrot.coloring, Coloring::Palette, "Palette");
        });

        if matches!(self.mandelbrot.coloring, Coloring::Palette) {
            let palettes = palette::all();
            let mut selected = self.mandelbrot.selected_palette;
            egui::ComboBox::from_label("Palette")
                .selected_text(palettes[selected].name)
                .show_ui(ui, |ui| {
                    for (i, palette) in palettes.iter().enumerate() {
                        ui.horizontal(|ui| {
                            swatch(ui, palette.preview(), egui::vec2(72.0, 14.0));
                            ui.selectable_value(&mut selected, i, palette.name);
                        });
                    }
                });
            self.mandelbrot.selected_palette = selected;
        }
        ui.horizontal(|ui| {
            swatch(ui, &self.mandelbrot.preview(), egui::vec2(150.0, 14.0));
            ui.checkbox(&mut self.mandelbrot.reverse, "Reverse")
                .on_hover_text("Runs the colouring from its end to its start.");
        });

        ui.horizontal(|ui| {
            ui.label("Mapping:");
            ui.selectable_value(&mut self.mandelbrot.mapping, Mapping::Budget, "Budget")
                .on_hover_text("The palette spans the iteration budget once: a new budget recolours the frame.");
            ui.selectable_value(&mut self.mandelbrot.mapping, Mapping::Cyclic, "Cyclic")
                .on_hover_text(
                    "The palette repeats with each doubling of a pixel's escape count, whatever \
                     the budget, so zooming and budget changes leave the colours in place.",
                );
            ui.selectable_value(&mut self.mandelbrot.mapping, Mapping::Linear, "Linear")
                .on_hover_text(
                    "The palette repeats every so many iterations of a pixel's escape count, \
                     in evenly spaced bands, whatever the budget.",
                );
            ui.selectable_value(&mut self.mandelbrot.mapping, Mapping::Histogram, "Histogram")
                .on_hover_text(
                    "Each pixel's colour by its rank among the frame's escapes: the palette spread \
                     evenly over the pixels, however their counts spread.",
                );
        });

        match self.mandelbrot.mapping {
            Mapping::Budget => {
                ui.add(egui::Slider::new(&mut self.mandelbrot.exponent, EXPONENT_RANGE).text("Exponent"));
            }
            Mapping::Cyclic => {
                self.density_slider(ui, "Density", "Palette cycles per doubling of the escape count.");
            }
            Mapping::Linear => {
                ui.add(
                    egui::Slider::new(&mut self.mandelbrot.period, PERIOD_RANGE)
                        .logarithmic(true)
                        .text("Period"),
                )
                .on_hover_text("Iterations of the escape count per palette cycle.");
            }
            Mapping::Histogram => {
                let hover = "Palette cycles from the frame's earliest escape to its latest.";
                self.density_slider(ui, "Cycles", hover);
                ui.horizontal(|ui| {
                    for (mode, text, hover) in [
                        (HistogramMode::Live, "Live", "Each frame ranked by its own escapes."),
                        (
                            HistogramMode::Smoothed,
                            "Smoothed",
                            "Each frame's ranks blended into the last's: a zoom's colours drift \
                             rather than flicker.",
                        ),
                        (
                            HistogramMode::Frozen,
                            "Frozen",
                            "The ranks kept as they are now, so each colour stays with its count. \
                             The flight freezes them.",
                        ),
                    ] {
                        ui.selectable_value(&mut self.mandelbrot.histogram, mode, text)
                            .on_hover_text(hover);
                    }
                });
            }
        }
        if self.mandelbrot.mapping != Mapping::Budget {
            ui.add(egui::Slider::new(&mut self.mandelbrot.phase, 0.0..=1.0).text("Phase"));
            let mut cycling = self.cycling.is_some();
            ui.horizontal(|ui| {
                ui.checkbox(&mut cycling, "Cycle")
                    .on_hover_text("Turns the phase round and round: the colours flow.");
                let mut speed = self.cycling.unwrap_or(DEFAULT_CYCLING);
                ui.add_enabled(
                    cycling,
                    egui::Slider::new(&mut speed, CYCLING_RANGE)
                        .logarithmic(true)
                        .text("Speed"),
                )
                .on_hover_text("Palette cycles per second.");
                self.cycling = cycling.then_some(speed);
            });
        }
    }

    fn density_slider(&mut self, ui: &mut egui::Ui, text: &str, hover: &str) {
        ui.add(
            egui::Slider::new(&mut self.mandelbrot.density, DENSITY_RANGE)
                .logarithmic(true)
                .text(text),
        )
        .on_hover_text(hover);
    }

    fn shading_controls(&mut self, ui: &mut egui::Ui) {
        let shading = &mut self.mandelbrot.shading;
        ui.horizontal(|ui| {
            ui.label("Shading:");
            ui.checkbox(&mut shading.distance, "Distance").on_hover_text(
                "Darkens toward the set by each pixel's distance from it, so filaments finer \
                 than a pixel show as lines.",
            );
            ui.checkbox(&mut shading.relief, "Relief")
                .on_hover_text("Lights the colours as a landscape sloping down to the set.");
        });
        if shading.relief {
            ui.add(
                egui::Slider::new(&mut shading.light_angle, 0.0..=360.0)
                    .suffix("°")
                    .text("Light angle"),
            );
            ui.add(egui::Slider::new(&mut shading.light_height, LIGHT_HEIGHT_RANGE).text("Light height"))
                .on_hover_text("Low rakes across the slopes; high lights them flat.");
            ui.add(egui::Slider::new(&mut shading.relief_strength, 0.0..=1.0).text("Relief strength"));
            ui.add(egui::Slider::new(&mut shading.specular, SPECULAR_RANGE).text("Highlight"));
        }
    }

    fn stripe_controls(&mut self, ui: &mut egui::Ui) {
        let stripes = &mut self.mandelbrot.stripes;
        ui.checkbox(&mut stripes.enabled, "Stripes").on_hover_text(
            "Stripe average: bands that flow along the filaments, from the direction each iteration \
             points in. The shading, if on, lights them too.",
        );
        if stripes.enabled {
            ui.add(egui::Slider::new(&mut stripes.density, STRIPE_DENSITY_RANGE).text("Stripe density"))
                .on_hover_text("Stripes per turn of each iteration's direction.");
            ui.add(egui::Slider::new(&mut stripes.blend, 0.0..=1.0).text("Stripe blend"))
                .on_hover_text("How much of the colour the stripes choose, against the escape count.");
            ui.add(
                egui::Slider::new(&mut stripes.memory, STRIPE_MEMORY_RANGE)
                    .logarithmic(true)
                    .text("Stripe memory"),
            )
            .on_hover_text(
                "About how many of the last iterations the stripes average: short keeps them \
                 sharp at any depth, long draws the classic stripe average.",
            );
        }
    }

    fn view_controls(&mut self, ui: &mut egui::Ui) {
        let mut log_iter = (self.mandelbrot.max_iterations as f64).log2().round() as i32;
        if ui
            .add(
                egui::Slider::new(&mut log_iter, 4..=MAX_ITERATIONS.ilog2() as i32)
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
        let mut degrees = self.mandelbrot.rotation.to_degrees();
        let rotation = ui.add(
            egui::Slider::new(&mut degrees, -180.0..=180.0)
                .suffix("°")
                .text("Rotation"),
        );
        if rotation.changed() {
            self.by_hand().rotation = degrees.to_radians();
            self.rotation_unsettled = true;
        }
        // A search can be slow at depth, so wait until the slider is released; the old
        // reference is correct at any angle. `dragged()` won't do: the slider already
        // moves on the press, before egui calls it a drag.
        if self.rotation_unsettled && !rotation.is_pointer_button_down_on() {
            self.rotation_unsettled = false;
            self.mandelbrot.replace_reference();
            self.abandon_reference_work();
        }

        if let Some(orbit) = self.mandelbrot.active_orbit() {
            ui.colored_label(egui::Color32::LIGHT_GREEN, "Perturbation: active");
            ui.label(format!("  Orbit: {} iters", orbit.escape_iteration()));
            ui.label(format!("  BLA: {} levels", orbit.bla.levels()));
        }
        if self.reference_work.is_some() {
            ui.label("  Updating the reference…");
        }
    }

    fn flight_controls(&mut self, ui: &mut egui::Ui) {
        let flying = self.flying();
        let clicked = ui
            .button(if flying { "Stop Benchmark" } else { "Benchmark Zoom" })
            .on_hover_text(
                "Endless steered zoom: every frame aims at the most finely banded \
                 structure in view, which keeps the camera on the boundary of the set \
                 and so never runs out of detail. Iterations and precision are sized \
                 to the view, so the cost per frame climbs on its own.",
            )
            .clicked();
        match (clicked, flying) {
            (true, true) => self.flight = None,
            (true, false) => self.start_flight(),
            (false, _) => {}
        }
        if let Some(flight) = &self.flight {
            let elapsed = flight.started.elapsed().as_secs_f64();
            ui.label(format!("  frame {} in {:.1}s", flight.route.frames(), elapsed));
            ui.label(format!(
                "  {:.1} frames/s avg",
                flight.route.frames() as f64 / elapsed.max(1e-3)
            ));
            let (deepest, capped) = flight.route.readout();
            ui.label(format!("  deepest escape: {deepest}"));
            ui.label(format!("  at the cap: {:.1}%", capped * 100.0));
        }
    }

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();

        let (rect, response) = ui.allocate_exact_size(available, egui::Sense::click_and_drag());

        self.canvas = Some((available, ui.ctx().pixels_per_point()));
        // Input is in points.
        self.mandelbrot
            .set_resolution((available.x as usize).max(1), (available.y as usize).max(1));
        let zoom_at = |mandelbrot: &mut Mandelbrot, at: egui::Pos2, factor: f64| {
            let at = (at - rect.min) / rect.size();
            mandelbrot.zoom_toward(at.x as f64, at.y as f64, factor);
        };

        if let Some(touch) = ui.input(|i| i.multi_touch()).filter(|_| response.contains_pointer()) {
            // The first finger is also the pointer, so check for touch before dragging.
            let delta = touch.translation_delta;
            self.by_hand().pan(delta.x as f64, delta.y as f64);
            zoom_at(self.by_hand(), touch.center_pos, 1.0 / touch.zoom_delta as f64);
            if delta != egui::Vec2::ZERO || touch.zoom_delta != 1.0 {
                self.moved = Some(Instant::now());
            }
        } else if response.dragged() {
            let delta = response.drag_delta();
            self.by_hand().pan(delta.x as f64, delta.y as f64);
            // The button may be held without moving.
            if delta != egui::Vec2::ZERO {
                self.moved = Some(Instant::now());
            }
        }
        if response.double_clicked()
            && let Some(at) = response.interact_pointer_pos()
        {
            let out = ui.input(|i| i.modifiers.shift);
            zoom_at(self.by_hand(), at, if out { 4.0 } else { 0.25 });
        }

        // Raw events: egui's smoothing spreads a scroll over frames, which makes
        // perturbation jitter.
        let line = ui.ctx().options(|o| o.input_options.line_scroll_speed) as f64;
        let factor: f64 = if response.hovered() {
            ui.input(|i| {
                i.events
                    .iter()
                    .map(|e| match e {
                        egui::Event::MouseWheel { unit, delta, .. } => {
                            let scrolled = delta.y as f64
                                * match unit {
                                    egui::MouseWheelUnit::Point => 1.0,
                                    egui::MouseWheelUnit::Line => line,
                                    egui::MouseWheelUnit::Page => rect.height() as f64,
                                };
                            f64::powf(WHEEL_ZOOM, scrolled)
                        }
                        egui::Event::Zoom(by) => 1.0 / *by as f64,
                        _ => 1.0,
                    })
                    .product()
            })
        } else {
            1.0
        };
        if factor != 1.0
            && let Some(at) = response.hover_pos()
        {
            zoom_at(self.by_hand(), at, factor);
            self.moved = Some(Instant::now());
        }

        match &self.screen {
            Screen::Gpu => {
                let callback = egui_wgpu::Callback::new_paint_callback(rect, FractalCallback);
                ui.painter().add(callback);
            }
            Screen::Texture(Some(texture)) => {
                let whole = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                ui.painter().image(texture.id(), rect, whole, egui::Color32::WHITE);
            }
            Screen::Texture(None) => {}
        }
        // For devices without an H key.
        if !self.show_ui {
            let corner = egui::Rect::from_min_size(rect.right_top() + egui::vec2(-64.0, 8.0), egui::vec2(56.0, 24.0));
            if ui
                .put(corner, egui::Button::new("Panel"))
                .on_hover_text("Show the panel (H)")
                .clicked()
            {
                self.show_ui = true;
            }
        }
    }

    /// Draws every pixel of the screen once the view is at rest, but one per egui point while it moves, where more would
    /// hardly show, or if the CPU draws.
    pub(crate) fn choose_resolution(&mut self, by_gpu: bool) {
        let Some((points, dense)) = self.canvas else { return };
        let rests = self.flight.is_none() && !self.rotation_unsettled && self.settles_in().is_none();
        // Below one, the page is zoomed out.
        let scale = if by_gpu && rests { dense } else { dense.min(1.0) };
        let [width, height] = [points.x, points.y].map(|side| ((side * scale) as usize).max(1));
        self.mandelbrot.set_resolution(width, height);
    }

    /// Call after egui has applied the frame's input. Returns how long until the
    /// next frame is due, if one is.
    pub fn prepare_fractal(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        resources: &mut FractalResources,
    ) -> Option<Duration> {
        self.choose_resolution(self.gpu_rendering);
        let done = self.update_reference();
        // The CPU also draws views whose reference is too big for the GPU to bind.
        let refining = if self.gpu_rendering && resources.renderer.sync(device, queue, &self.mandelbrot) {
            self.prepare_frame(resources)
        } else {
            self.choose_resolution(false);
            let keys = self.keys(&self.mandelbrot, false);
            if let Some(samples) = self.due(&keys) {
                self.cpu_frame
                    .draw(&self.mandelbrot, samples, None)
                    .expect("nothing cancels it");
                resources.upload(device, queue, keys.0.size, &self.cpu_frame.pixels);
                (self.last_keys, self.subframes) = (Some(keys), samples);
            }
            self.wants_subframe()
        };
        if refining || done {
            return Some(Duration::ZERO);
        }
        self.wakes_in()
    }

    /// When to draw again if nothing else happens: for the flight, the reference, or the exact frame after a movement.
    pub(crate) fn wakes_in(&self) -> Option<Duration> {
        if self.flying() {
            return Some(Duration::ZERO);
        }
        let coming = self.reference_work.is_some().then_some(REFERENCE_POLL);
        [coming, self.settles_in()].into_iter().flatten().min()
    }

    /// `None` if the user isn't moving the view.
    fn settles_in(&self) -> Option<Duration> {
        SETTLED
            .checked_sub(self.moved?.elapsed())
            .filter(|left| !left.is_zero())
    }

    /// The renderer must be in sync with the view. Returns whether another subframe
    /// is wanted.
    pub(crate) fn prepare_frame(&mut self, resources: &mut FractalResources) -> bool {
        let mut keys = self.keys(&self.mandelbrot, true);
        keys.0.moving = self.settles_in().is_some() && {
            // Once points are reused, there is no exact frame to time.
            let reusing = self.last_keys.as_ref().is_some_and(|(last, _)| last.moving);
            reusing || resources.renderer.exact_ms(keys.0.size) > HEAVY_MS
        };
        let drawn = !resources.needs_render;
        let samples = match self.due(&keys) {
            // A Live histogram lags a frame: recolour with its own counts before
            // averaging.
            _ if drawn && resources.lags() => 1,
            Some(1) => 1,
            // Only once the last subframe is drawn, and if the GPU can sum this size.
            Some(samples) if drawn && resources.renderer.refines(keys.0.size) => samples,
            _ => return false,
        };
        let (view, colour) = (&self.mandelbrot, keys.1.colour);
        let frame = match samples {
            1 => Frame::plain(view, keys.0.uniforms.clone(), colour),
            _ => Frame::of(view, colour, samples - 1),
        };
        resources.put(if keys.0.moving { frame.moving(view) } else { frame });
        (self.last_keys, self.subframes) = (Some(keys), samples);
        self.wants_subframe()
    }

    /// The sample count to draw next, or `None` if nothing is due.
    pub(crate) fn due(&self, keys: &(FrameKey, ColourKey)) -> Option<usize> {
        let averaged = self.subframes > 1 && !self.mandelbrot.antialiasing;
        if self.last_keys.as_ref() != Some(keys) || averaged {
            return Some(1);
        }
        self.wants_subframe().then_some(self.subframes + 1)
    }

    pub(crate) fn escapes_shown(&self, key: &FrameKey) -> bool {
        self.last_keys.as_ref().is_some_and(|(last, _)| last == key)
    }

    pub(crate) fn keys(&self, view: &Mandelbrot, on_gpu: bool) -> (FrameKey, ColourKey) {
        let size = (view.width as u32, view.height as u32);
        let key = FrameKey {
            uniforms: Uniforms::of(view, PIXEL_CENTRE),
            cpu: (!on_gpu).then_some(view.rendering),
            size,
            moving: false,
        };
        let colour_key = ColourKey {
            palette: PaletteKey::of(view),
            colour: self.colour_params(view),
        };
        (key, colour_key)
    }

    /// Freezes the histogram in flight, or zooming would keep recolouring the frame.
    fn colour_params(&self, view: &Mandelbrot) -> ColourParams {
        let colour = ColourParams::of(view);
        match self.flight {
            Some(_) => colour.with_histogram(HistogramMode::Frozen),
            None => colour,
        }
    }

    /// Not while a new reference is coming: subframes must not be averaged across a
    /// change. Nor before the view is at rest, which changes the resolution.
    pub(crate) fn wants_subframe(&self) -> bool {
        self.mandelbrot.antialiasing
            && self.flight.is_none()
            && self.settles_in().is_none()
            && self.reference_work.is_none()
            && !self.last_keys.as_ref().is_some_and(|(last, _)| last.moving)
            && self.subframes < self.mandelbrot.samples
    }

    /// A search can take seconds, so frames use the old reference meanwhile. The
    /// flight waits, so that every benchmark frame is drawn with its own. Returns what [`Self::take_reference`] does.
    fn update_reference(&mut self) -> bool {
        let done = self.take_reference();
        if self.flight.is_some() {
            self.mandelbrot.update_perturbation_state();
        } else {
            self.update_reference_deferred();
        }
        done
    }

    pub(crate) fn update_reference_deferred(&mut self) {
        let due = self.mandelbrot.update_perturbation_state_deferred();
        if due && self.flight.is_none() && self.reference_work.is_none() {
            let job = self.mandelbrot.reference_job();
            self.reference_work = Some(Work::start(self.spawn, move |stop| job.run(Some(stop))));
        }
    }

    /// Returns whether work has ended. The panel, drawn before this, still says that it goes on.
    pub(crate) fn take_reference(&mut self) -> bool {
        let worked = self.reference_work.is_some();
        if let Some((cancel, Some(update))) = work::finished(&mut self.reference_work)
            && !cancel.is_cancelled()
        {
            self.mandelbrot.adopt_reference(update);
        }
        worked && self.reference_work.is_none()
    }
}

/// Palette cycles per second.
const CYCLING_RANGE: std::ops::RangeInclusive<f32> = 0.01..=4.0;
const DEFAULT_CYCLING: f32 = 0.1;

fn swatch(ui: &mut egui::Ui, colours: &[[u8; 4]], size: egui::Vec2) {
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let mut mesh = egui::Mesh::default();
    let last = colours.len().saturating_sub(1).max(1) as f32;
    for (i, &[r, g, b, _]) in colours.iter().enumerate() {
        let x = egui::lerp(rect.x_range(), i as f32 / last);
        let colour = egui::Color32::from_rgb(r, g, b);
        mesh.colored_vertex(egui::pos2(x, rect.top()), colour);
        mesh.colored_vertex(egui::pos2(x, rect.bottom()), colour);
        if i > 0 {
            let k = 2 * i as u32;
            mesh.add_triangle(k - 2, k - 1, k);
            mesh.add_triangle(k - 1, k, k + 1);
        }
    }
    ui.painter().add(egui::Shape::mesh(mesh));
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::accesskit::Role;
    use egui_kittest::kittest::Queryable;
    use egui_kittest::{Harness, HarnessBuilder};
    use rsfractal_gpu::testing::{gpu, resources, seahorse, small_gpu, unbindable};
    use rsfractal_mandelbrot::testing::ready;
    use rsfractal_mandelbrot::vector::Vector;
    use std::sync::Arc;

    const SIZE: egui::Vec2 = egui::vec2(1000.0, 700.0);

    const AT_ONCE: Option<Duration> = Some(Duration::ZERO);

    fn harness(viewer: Viewer) -> Harness<'static, Viewer> {
        build(Harness::builder().with_size(SIZE), viewer)
    }

    fn build(builder: HarnessBuilder<Viewer>, viewer: Viewer) -> Harness<'static, Viewer> {
        let mut harness = builder.build_ui_state(|ui, viewer: &mut Viewer| viewer.ui(ui, |_| {}, |_| {}), viewer);
        harness.run();
        harness
    }

    fn scroll(h: &Harness<'_, Viewer>, unit: egui::MouseWheelUnit, by: f32) {
        h.event(egui::Event::MouseWheel {
            unit,
            delta: egui::vec2(0.0, by),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: egui::Modifiers::NONE,
        });
    }

    fn click(h: &mut Harness<'_, Viewer>, label: &str) {
        h.get_by_label(label).click();
        h.run();
    }

    fn slide(h: &Harness<'_, Viewer>, label: &str, value: f64) {
        h.get_by_role_and_label(Role::Slider, label).set_value_accesskit(value);
    }

    fn slider(h: &Harness<'_, Viewer>, label: &str) -> bool {
        h.query_by_role_and_label(Role::Slider, label).is_some()
    }

    fn budget_viewer() -> Viewer {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.mapping = Mapping::Budget;
        viewer
    }

    fn deep_viewer(zoom: f64) -> Viewer {
        Viewer {
            mandelbrot: seahorse(zoom, 64, 48, 1000),
            ..Viewer::default()
        }
    }

    /// A view whose reference [`small_gpu`] cannot bind.
    fn unbound_viewer(zoom: f64) -> Viewer {
        Viewer {
            mandelbrot: unbindable(zoom, 64, 48),
            ..Viewer::default()
        }
    }

    struct Window {
        device: wgpu::Device,
        queue: wgpu::Queue,
        resources: FractalResources,
    }

    impl Window {
        fn new((device, queue): (wgpu::Device, wgpu::Queue)) -> Self {
            Self {
                resources: resources(&device, &queue),
                device,
                queue,
            }
        }

        fn prepare(&mut self, viewer: &mut Viewer) -> Option<Duration> {
            viewer.prepare_fractal(&self.device, &self.queue, &mut self.resources)
        }

        /// Returns whether anything was redrawn.
        fn redraws(&mut self, viewer: &mut Viewer) -> bool {
            let last = std::mem::take(&mut viewer.cpu_frame.pixels);
            self.prepare(viewer);
            let by_cpu = !viewer.cpu_frame.pixels.is_empty();
            if !by_cpu {
                viewer.cpu_frame.pixels = last;
            }
            let new = by_cpu || self.resources.needs_render;
            self.resources.drawn(&self.device, &self.queue);
            new
        }

        fn settle(&mut self, viewer: &mut Viewer) -> Option<Duration> {
            let mut next = None;
            while viewer.reference_work.is_some() {
                std::thread::sleep(Duration::from_millis(1));
                next = self.prepare(viewer);
            }
            next
        }

        /// The pixels on show, and when the next frame is due.
        fn frame(&mut self, viewer: &mut Viewer) -> (Vec<u8>, Option<Duration>) {
            let next = self.prepare(viewer);
            (self.resources.drawn(&self.device, &self.queue), next)
        }
    }

    fn iterated_from(viewer: &Viewer) -> &FrameKey {
        &viewer.last_keys.as_ref().expect("a frame was prepared").0
    }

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
        click(&mut h, "CPU");
        assert!(!h.state().gpu_rendering);
        click(&mut h, "Smooth");
        assert_eq!(h.state().mandelbrot.rendering, Rendering::Smooth);

        click(&mut h, "LCH");
        assert_eq!(h.state().mandelbrot.coloring, Coloring::LCH);
        assert!(h.query_by_role_and_label(Role::ComboBox, "Palette").is_none());
        click(&mut h, "Palette");
        assert_eq!(h.state().mandelbrot.coloring, Coloring::Palette);
        h.get_by_role_and_label(Role::ComboBox, "Palette").click();
        h.run();
        click(&mut h, "Sunset");
        assert_eq!(h.state().mandelbrot.selected_palette, 2);
    }

    #[test]
    fn the_sliders_set_exponent_iterations_and_rotation() {
        let mut h = harness(budget_viewer());
        slide(&h, "Exponent", 2.5);
        h.run();
        assert_eq!(h.state().mandelbrot.exponent, 2.5);

        slide(&h, "Max Iterations", 12.0);
        h.run();
        assert_eq!(h.state().mandelbrot.max_iterations, 4096);
        assert!(h.query_by_label("  = 4096").is_some());

        h.state_mut().flight = Some(Flight::new());
        slide(&h, "Rotation", 90.0);
        h.run();
        let viewer = h.state();
        assert!((viewer.mandelbrot.rotation - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!(viewer.flight.is_none(), "turning the view leaves the benchmark's route");
    }

    #[test]
    fn the_panel_switches_the_mapping_and_sets_its_parameters() {
        let mut h = harness(budget_viewer());
        assert!(!slider(&h, "Density") && !slider(&h, "Phase"));
        click(&mut h, "Cyclic");
        assert_eq!(h.state().mandelbrot.mapping, Mapping::Cyclic);
        assert!(!slider(&h, "Exponent"));
        slide(&h, "Density", 0.5);
        slide(&h, "Phase", 0.25);
        h.run();
        assert_eq!((h.state().mandelbrot.density, h.state().mandelbrot.phase), (0.5, 0.25));
        for value in [1e9, -1e9] {
            slide(&h, "Density", value);
            slide(&h, "Phase", value);
            h.run();
            let m = &h.state().mandelbrot;
            assert!(DENSITY_RANGE.contains(&m.density) && (0.0..=1.0).contains(&m.phase));
        }
        click(&mut h, "Histogram");
        assert_eq!(h.state().mandelbrot.mapping, Mapping::Histogram);
        assert!(slider(&h, "Cycles") && slider(&h, "Phase") && !slider(&h, "Density"));
        for (label, mode) in [
            ("Smoothed", HistogramMode::Smoothed),
            ("Frozen", HistogramMode::Frozen),
            ("Live", HistogramMode::Live),
        ] {
            click(&mut h, label);
            assert_eq!(h.state().mandelbrot.histogram, mode);
        }
        click(&mut h, "Budget");
        assert_eq!(h.state().mandelbrot.mapping, Mapping::Budget);
        assert!(slider(&h, "Exponent") && !slider(&h, "Density"));
    }

    #[test]
    fn the_flight_freezes_the_histogram() {
        let mut viewer = budget_viewer();
        viewer.mandelbrot.mapping = Mapping::Histogram;
        let live = viewer.colour_params(&viewer.mandelbrot);
        assert_eq!(live, ColourParams::of(&viewer.mandelbrot));
        viewer.flight = Some(Flight::new());
        assert_eq!(
            viewer.colour_params(&viewer.mandelbrot),
            live.with_histogram(HistogramMode::Frozen)
        );
        assert!(viewer.colour_params(&viewer.mandelbrot) != live);
        viewer.mandelbrot.mapping = Mapping::Cyclic;
        assert_eq!(
            viewer.colour_params(&viewer.mandelbrot),
            ColourParams::of(&viewer.mandelbrot)
        );
    }

    #[test]
    fn the_panel_sets_the_period_reverses_and_cycles_the_colours() {
        let mut h = harness(Viewer::default());
        click(&mut h, "Linear");
        assert_eq!(h.state().mandelbrot.mapping, Mapping::Linear);
        assert!(slider(&h, "Period") && slider(&h, "Phase") && !slider(&h, "Density"));
        for (value, period) in [(300.0, 300), (1e12, *PERIOD_RANGE.end()), (-5.0, 1)] {
            slide(&h, "Period", value);
            h.run();
            assert_eq!(h.state().mandelbrot.period, period);
        }

        let reverse = h.state().mandelbrot.reverse;
        click(&mut h, "Reverse");
        assert_eq!(h.state().mandelbrot.reverse, !reverse);

        assert!(h.state().cycling.is_none());
        h.get_by_label("Cycle").click();
        // Cycling always requests another frame, so `run` would never settle.
        h.step();
        assert_eq!(h.state().cycling, Some(DEFAULT_CYCLING));
        for _ in 0..3 {
            let before = h.state().mandelbrot.phase;
            h.step();
            let after = h.state().mandelbrot.phase;
            assert!(after != before && (0.0..1.0).contains(&after), "{before} → {after}");
        }
        slide(&h, "Speed", 2.0);
        h.step();
        assert_eq!(h.state().cycling, Some(2.0));
        h.get_by_label("Budget").click();
        h.step();
        let held = h.state().mandelbrot.phase;
        h.run();
        assert_eq!(h.state().mandelbrot.phase, held);
        h.get_by_label("Cyclic").click();
        h.step();
        click(&mut h, "Cycle");
        assert!(h.state().cycling.is_none());
    }

    #[test]
    fn the_palettes_are_shown_by_their_colours() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.coloring = Coloring::Palette;
        let mut h = harness(viewer);
        let meshes = |h: &Harness<'_, Viewer>| {
            h.output()
                .shapes
                .iter()
                .filter(|clipped| matches!(clipped.shape, egui::Shape::Mesh(_)))
                .count()
        };
        let closed = meshes(&h);
        assert!(closed >= 1, "the colouring's own swatch");
        h.get_by_role_and_label(Role::ComboBox, "Palette").click();
        h.run();
        assert!(meshes(&h) >= closed + palette::all().len());
        click(&mut h, "Ultra");
        assert_eq!(h.state().mandelbrot.selected_palette, 3);
    }

    #[test]
    fn the_panel_switches_the_shading_and_sets_the_light() {
        let mut h = harness(Viewer::default());
        assert!(!h.state().mandelbrot.shading.active());
        assert!(!slider(&h, "Light angle"));
        click(&mut h, "Distance");
        assert!(h.state().mandelbrot.shading.distance && !h.state().mandelbrot.shading.relief);
        click(&mut h, "Relief");
        assert!(h.state().mandelbrot.shading.relief);
        for (label, value) in [
            ("Light angle", 120.0),
            ("Light height", 0.5),
            ("Relief strength", 0.6),
            ("Highlight", 1.5),
        ] {
            slide(&h, label, value);
        }
        h.run();
        let shading = h.state().mandelbrot.shading;
        assert_eq!(
            (
                shading.light_angle,
                shading.light_height,
                shading.relief_strength,
                shading.specular
            ),
            (120.0, 0.5, 0.6, 1.5)
        );
        for label in ["Light height", "Highlight"] {
            slide(&h, label, 1e9);
        }
        h.run();
        let shading = h.state().mandelbrot.shading;
        assert_eq!(
            (shading.light_height, shading.specular),
            (*LIGHT_HEIGHT_RANGE.end(), *SPECULAR_RANGE.end())
        );
        click(&mut h, "Relief");
        assert!(!slider(&h, "Light angle"));
    }

    #[test]
    fn the_panel_switches_the_stripes_and_sets_them() {
        let mut h = harness(Viewer::default());
        assert!(!h.state().mandelbrot.stripes.enabled && !slider(&h, "Stripe density"));
        click(&mut h, "Stripes");
        assert!(h.state().mandelbrot.stripes.enabled);
        slide(&h, "Stripe density", 9.0);
        slide(&h, "Stripe blend", 0.5);
        slide(&h, "Stripe memory", 64.0);
        h.run();
        let stripes = h.state().mandelbrot.stripes;
        assert_eq!((stripes.density, stripes.blend, stripes.memory), (9, 0.5, 64.0));
        for value in [1e9, -1e9] {
            for label in ["Stripe density", "Stripe blend", "Stripe memory"] {
                slide(&h, label, value);
            }
            h.run();
            let stripes = h.state().mandelbrot.stripes;
            assert!(STRIPE_DENSITY_RANGE.contains(&stripes.density));
            assert!((0.0..=1.0).contains(&stripes.blend) && STRIPE_MEMORY_RANGE.contains(&stripes.memory));
        }
        click(&mut h, "Stripes");
        assert!(!h.state().mandelbrot.stripes.enabled && !slider(&h, "Stripe density"));
    }

    #[test]
    fn the_sliders_stop_at_their_ends() {
        let mut h = harness(budget_viewer());
        for (value, exponent, iterations, degrees) in [(1e9, 5.0, 1 << 22, 180.0), (-1e9, 0.1, 1 << 4, -180.0)] {
            slide(&h, "Exponent", value);
            slide(&h, "Max Iterations", value);
            slide(&h, "Rotation", value);
            h.run();
            let m = &h.state().mandelbrot;
            assert_eq!((m.exponent, m.max_iterations), (exponent, iterations));
            assert!(
                (m.rotation.to_degrees() - degrees).abs() < 1e-9,
                "{}",
                m.rotation.to_degrees()
            );
        }
    }

    /// An accessibility edit never holds the button, so the reference is replaced
    /// at once.
    #[test]
    fn rotating_re_places_the_reference() {
        let mut h = harness(deep_viewer(1e-7));
        let orbit = h.state().mandelbrot.active_orbit().cloned().unwrap();
        assert!(h.query_by_label("Perturbation: active").is_some());
        let work = Work::start(work::thread, |_| None);
        let cancel = work.cancel.clone();
        h.state_mut().reference_work = Some(work);
        slide(&h, "Rotation", 45.0);
        h.run();
        assert!(cancel.is_cancelled());
        let viewer = h.state_mut();
        assert!(
            viewer.mandelbrot.update_perturbation_state_deferred(),
            "due for replacing"
        );
        assert!(Arc::ptr_eq(viewer.mandelbrot.active_orbit().unwrap(), &orbit));
    }

    #[test]
    fn the_buttons_reset_start_and_stop() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.position = Vector::new(0.3, 0.3);
        viewer.mandelbrot.rotation = 1.0;
        let mut h = harness(viewer);

        click(&mut h, "Reset View");
        let reset = &h.state().mandelbrot;
        assert_eq!((reset.position.x, reset.position.y, reset.rotation), (-0.5, 0.0, 0.0));

        click(&mut h, "Benchmark Zoom");
        assert!(h.state().flight.is_some());
        assert!(h.query_by_label_contains("frames/s avg").is_some());
        click(&mut h, "Stop Benchmark");
        assert!(h.state().flight.is_none());
    }

    #[test]
    fn the_panel_has_room_for_what_shows_it() {
        let mut h = Harness::builder().with_size(SIZE).build_ui_state(
            |ui, (viewer, asked): &mut (Viewer, bool)| {
                let buttons = |ui: &mut egui::Ui| *asked |= ui.button("Print").clicked();
                viewer.ui(ui, buttons, |ui| drop(ui.label("Out of paper")));
            },
            (Viewer::default(), false),
        );
        h.run();
        let reset = h.get_by_label("Reset View").rect();
        assert_eq!(h.get_by_label("Print").rect().min.y, reset.min.y, "beside it");
        assert!(h.get_by_label("Out of paper").rect().min.y > h.get_by_label("Hide panel (H)").rect().max.y);
        h.get_by_label("Print").click();
        h.run();
        assert!(h.state().1);
    }

    #[test]
    fn the_viewport_sizes_the_fractal() {
        let mut h = harness(Viewer::default());
        let (beside, height) = (h.state().mandelbrot.width, h.state().mandelbrot.height);
        assert!(beside > SIZE.x as usize / 2 && beside < SIZE.x as usize - 100);
        assert!(height > SIZE.y as usize - 50);

        h.key_press(egui::Key::H);
        h.run();
        assert!(h.query_by_label("rsfractal").is_none());
        assert!(h.state().mandelbrot.width > beside + 100);
        assert_eq!(h.state().mandelbrot.height, height);

        click(&mut h, "Panel");
        assert!(h.query_by_label("rsfractal").is_some() && h.state().mandelbrot.width == beside);
        click(&mut h, "Hide panel (H)");
        assert!(!h.state().show_ui);

        h.set_pixels_per_point(2.0);
        h.run();
        // Half as many points now fit into the same window.
        let margin = SIZE.y as usize - height;
        assert_eq!(h.state().mandelbrot.height, SIZE.y as usize / 2 - margin);
    }

    #[test]
    fn dragging_pans_and_ends_the_flight() {
        let mut h = harness(Viewer::default());
        h.state_mut().flight = Some(Flight::new());
        let start = viewport_centre(&h);
        let before = h.state().mandelbrot.position;
        h.hover_at(start);
        h.drag_at(start);
        h.run();
        h.hover_at(start + egui::vec2(60.0, 0.0));
        h.run();
        h.drop_at(start + egui::vec2(60.0, 0.0));
        h.run();
        let viewer = h.state();
        assert!(viewer.flight.is_none());
        let spacing = 2.0 * viewer.mandelbrot.zoom.x / viewer.mandelbrot.width as f64;
        let moved = (before.x - viewer.mandelbrot.position.x) as f64;
        assert!(
            moved > 0.0 && (moved - 60.0 * spacing).abs() < 10.0 * spacing,
            "moved {moved}"
        );
        assert_eq!(viewer.mandelbrot.position.y, before.y);
    }

    #[test]
    fn a_panel_taller_than_the_window_scrolls() {
        let mut h = build(
            Harness::builder().with_size(egui::vec2(900.0, 300.0)),
            Viewer::default(),
        );
        let zoom = h.state().mandelbrot.zoom.x;
        assert!(h.get_by_label("Hide panel (H)").rect().min.y > 300.0);
        h.hover_at(egui::pos2(800.0, 150.0));
        scroll(&h, egui::MouseWheelUnit::Point, -2000.0);
        h.run_steps(20);
        assert!(h.get_by_label("Hide panel (H)").rect().max.y <= 300.0);
        assert_eq!(h.state().mandelbrot.zoom.x, zoom);
    }

    #[test]
    fn clicks_and_pinches_zoom_about_their_point() {
        // Short enough steps for two clicks to make a double click.
        let builder = Harness::builder().with_size(SIZE).with_step_dt(1.0 / 60.0);
        let mut h = build(builder, Viewer::default());
        let at = viewport_centre(&h) + egui::vec2(100.0, -50.0);
        let start = h.state().mandelbrot.zoom.x;
        let click = |h: &mut Harness<'_, Viewer>, modifiers: egui::Modifiers| {
            h.state_mut().flight = Some(Flight::new());
            h.hover_at(at);
            h.step();
            for _ in 0..2 {
                for pressed in [true, false] {
                    h.event_modifiers(
                        egui::Event::PointerButton {
                            pos: at,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers,
                        },
                        modifiers,
                    );
                    h.step();
                }
            }
            assert!(h.state().flight.is_none());
        };
        let held = |h: &Harness<'_, Viewer>| {
            // `at` is 100 points right of the centre.
            let m = &h.state().mandelbrot;
            m.position.x as f64 + 200.0 / m.width as f64 * m.zoom.x
        };
        let point = held(&h);
        // `viewport_centre` ignores the harness window's margin.
        let margin = 12.0 * 2.0 * start / h.state().mandelbrot.width as f64;
        click(&mut h, egui::Modifiers::NONE);
        assert!((h.state().mandelbrot.zoom.x / start - 0.25).abs() < 1e-9);
        assert!((held(&h) - point).abs() < margin, "the point stays under the pointer");
        // Long enough not to count as a triple click.
        h.run_steps(60);
        click(&mut h, egui::Modifiers::SHIFT);
        assert!((h.state().mandelbrot.zoom.x / start - 1.0).abs() < 1e-9);

        h.event(egui::Event::Zoom(2.0));
        h.step();
        assert!((h.state().mandelbrot.zoom.x / start - 0.5).abs() < 1e-6);
        assert!((held(&h) - point).abs() < margin);

        let touch = |h: &mut Harness<'_, Viewer>, phase, spread: f32| {
            for (id, side) in [(1, -1.0), (2, 1.0)] {
                h.event(egui::Event::Touch {
                    device_id: egui::TouchDeviceId(0),
                    id: egui::TouchId(id),
                    phase,
                    pos: at + egui::vec2(side * spread, 0.0),
                    force: None,
                });
            }
            h.step();
        };
        h.state_mut().flight = Some(Flight::new());
        touch(&mut h, egui::TouchPhase::Start, 50.0);
        touch(&mut h, egui::TouchPhase::Move, 100.0);
        assert!((h.state().mandelbrot.zoom.x / start - 0.25).abs() < 1e-3);
        assert!(h.state().flight.is_none());
    }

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
            h.hover_at(viewport_centre(&h));
            scroll(&h, unit, 1.0);
            h.run();
            let viewer = h.state();
            assert!(viewer.flight.is_none());
            let zoomed = viewer.mandelbrot.zoom.x / 2.0;
            assert!((zoomed - 0.997f64.powf(expected)).abs() < 1e-9, "{unit:?}: {zoomed}");
        }
    }

    #[test]
    fn tick_measures_the_frame_rate() {
        let mut viewer = Viewer::default();
        let start = Instant::now();
        viewer.tick(start);
        viewer.tick(start + Duration::from_millis(20));
        assert!((viewer.fps - 50.0).abs() < 1e-6);
        viewer.tick(start + Duration::from_millis(20));
        assert!((viewer.fps - 50.0).abs() < 1e-6);
    }

    #[test]
    fn a_flight_ends_at_the_deepest_zoom() {
        let mut viewer = Viewer {
            flight: Some(Flight::new()),
            ..Viewer::default()
        };
        assert!(viewer.advance_flight(true), "a flight in progress carries on");
        viewer.flight = Some(Flight::ending());
        assert!(!viewer.advance_flight(true), "one at the deepest zoom ends");
    }

    #[test]
    fn prepare_fractal_renders_only_when_the_frame_changes() {
        let mut viewer = budget_viewer();
        viewer.mandelbrot.coloring = Coloring::LCH;
        viewer.mandelbrot.antialiasing = false;
        viewer.mandelbrot.set_resolution(64, 48);
        let mut window = Window::new(gpu());

        // (redrawn, iterated by the GPU)
        let mut draw = |viewer: &mut Viewer| {
            let before = window.resources.renderer.iterations_drawn();
            let new = window.redraws(viewer);
            (new, window.resources.renderer.iterations_drawn() > before)
        };

        assert_eq!(draw(&mut viewer), (true, true));
        assert!(!iterated_from(&viewer).uniforms.perturbed());
        assert_eq!(draw(&mut viewer), (false, false), "nothing changed");
        type Change = fn(&mut Mandelbrot);
        let changes: [(Change, bool, &str); 17] = [
            (|m| m.exponent = 2.0, false, "the exponent"),
            (|m| m.coloring = Coloring::Palette, false, "the palette's table"),
            (|m| m.mapping = Mapping::Cyclic, false, "the palette's map"),
            (|m| m.phase = 0.5, false, "the cyclic mapping's phase"),
            (|m| m.reverse = !m.reverse, false, "a reversed table"),
            (|m| m.shading.distance = true, true, "the shading"),
            (|m| m.shading.relief = true, false, "a shading the loops carry already"),
            (|m| m.shading.light_angle = 10.0, false, "the light"),
            (|m| m.shading.distance = false, false, "the distance, off"),
            (|m| m.shading.relief = false, true, "the shading, off"),
            (|m| m.stripes.enabled = true, true, "the stripes"),
            (|m| m.stripes.density += 1, true, "their density"),
            (|m| m.stripes.blend = 0.25, false, "their blend"),
            (|m| m.stripes.enabled = false, true, "the stripes, off"),
            (|m| m.mapping = Mapping::Linear, false, "the linear mapping"),
            (|m| m.period += 1, false, "its period"),
            (|m| m.max_iterations += 1, true, "the budget"),
        ];
        for (change, iterates, case) in changes {
            change(&mut viewer.mandelbrot);
            assert_eq!(draw(&mut viewer), (true, iterates), "{case}");
        }
        viewer.mandelbrot.stripes.density += 1;
        assert_eq!(draw(&mut viewer), (false, false), "a setting not drawn");

        viewer.gpu_rendering = false;
        assert_eq!(draw(&mut viewer), (true, false), "the CPU's");
        assert_eq!(draw(&mut viewer), (false, false), "nothing changed");
        viewer.mandelbrot.rendering = Rendering::Smooth;
        assert_eq!(draw(&mut viewer), (true, false), "CPU quality");
        viewer.gpu_rendering = true;
        assert_eq!(draw(&mut viewer), (true, false), "the GPU still holds its escapes");

        // New colours must not skip the iteration of a frame not yet drawn.
        viewer.mandelbrot.bailout *= 2.0;
        window.prepare(&mut viewer);
        viewer.mandelbrot.phase = 0.25;
        let before = window.resources.renderer.iterations_drawn();
        assert!(window.frame(&mut viewer).0 == viewer.mandelbrot.image(1));
        assert_eq!(window.resources.renderer.iterations_drawn(), before + 1);

        let mut deep = deep_viewer(1e-7);
        assert!(window.redraws(&mut deep) && iterated_from(&deep).uniforms.perturbed());
    }

    /// The orbit has escaped, so a larger budget doesn't extend it.
    #[test]
    fn reference_work_that_changes_nothing_drawn_redraws_nothing() {
        for gpu_rendering in [true, false] {
            let mut viewer = Viewer {
                mandelbrot: ready("deep45_i", 64, 48),
                gpu_rendering,
                ..Viewer::default()
            };
            viewer.mandelbrot.antialiasing = false;
            let mut window = Window::new(gpu());
            let mut drawn = |viewer: &mut Viewer| {
                let mut frames = window.redraws(viewer) as usize;
                while viewer.reference_work.is_some() {
                    std::thread::sleep(Duration::from_millis(1));
                    frames += window.redraws(viewer) as usize;
                }
                frames
            };
            assert_eq!(drawn(&mut viewer), 1);
            type Change = fn(&mut Mandelbrot);
            let changes: [(&str, Change); 2] = [
                ("a larger budget", |m| m.max_iterations *= 2),
                ("a zoom out", |m| m.zoom_toward(0.5, 0.5, 1.5)),
            ];
            for (what, change) in changes {
                let before = viewer.mandelbrot.active_orbit().cloned().unwrap();
                change(&mut viewer.mandelbrot);
                assert_eq!(drawn(&mut viewer), 1, "{what}, by the GPU: {gpu_rendering}");
                let orbit = viewer.mandelbrot.active_orbit().unwrap();
                assert!(!Arc::ptr_eq(orbit, &before), "{what}: another reference");
                assert!(Arc::ptr_eq(&orbit.values, &before.values) && orbit.bla.levels() == 0);
            }
        }
    }

    #[test]
    fn a_still_view_is_refined_up_to_its_sample_count() {
        for (gpu_rendering, zoom) in [(true, 1e-7), (false, 1e-7), (true, 0.05)] {
            let mut viewer = deep_viewer(zoom);
            viewer.gpu_rendering = gpu_rendering;
            viewer.mandelbrot.samples = 4;
            let mut window = Window::new(gpu());
            let (plain, next) = window.frame(&mut viewer);
            assert!(plain == viewer.mandelbrot.image(1));
            assert!(next == AT_ONCE && viewer.subframes == 1);
            let mut shown = plain.clone();
            for drawn in 2..=4 {
                let next;
                (shown, next) = window.frame(&mut viewer);
                assert_eq!(viewer.subframes, drawn);
                assert_eq!(next, (drawn < 4).then_some(Duration::ZERO));
            }
            assert!(shown != plain && shown == viewer.mandelbrot.image(4), "{zoom:e}");
            assert!(window.frame(&mut viewer) == (shown, None) && viewer.subframes == 4);

            viewer.mandelbrot.samples = 6;
            window.frame(&mut viewer);
            assert!(window.frame(&mut viewer) == (viewer.mandelbrot.image(6), None));

            viewer.mandelbrot.antialiasing = false;
            assert!(window.frame(&mut viewer) == (plain, None) && viewer.subframes == 1);
            assert!(!window.redraws(&mut viewer), "the plain frame is on show");
            viewer.mandelbrot.antialiasing = true;
            assert!(window.frame(&mut viewer) == (viewer.mandelbrot.image(2), AT_ONCE));
            assert_eq!(viewer.subframes, 2);

            viewer.mandelbrot.pan(1.0, 0.0);
            assert!(window.frame(&mut viewer).0 == viewer.mandelbrot.image(1));
            viewer.flight = Some(Flight::new());
            assert_eq!(window.frame(&mut viewer).1, AT_ONCE, "the flight's next");
            assert!(!viewer.wants_subframe() && viewer.subframes == 1);
        }
    }

    /// Moved by hand, a heavy view reuses points until it holds still. A light one never does, nor does the
    /// flight, which is a benchmark.
    #[test]
    fn only_a_heavy_view_moved_by_hand_reuses_points() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.set_resolution(64, 48);
        viewer.mandelbrot.antialiasing = false;
        let mut window = Window::new(gpu());
        let reuses = |window: &Window| window.resources.renderer.moving_points().is_some();
        viewer.start_flight();
        window.resources.renderer.set_exact_ms(100.0, (64, 48));
        window.frame(&mut viewer);
        assert!(!reuses(&window));

        viewer.by_hand().zoom_toward(0.5, 0.5, 0.9);
        viewer.moved = Some(Instant::now());
        window.resources.renderer.set_exact_ms(1.0, (64, 48));
        window.frame(&mut viewer);
        assert!(!reuses(&window));

        window.resources.renderer.set_exact_ms(100.0, (64, 48));
        viewer.by_hand().zoom_toward(0.5, 0.5, 0.9);
        viewer.moved = Some(Instant::now());
        let (_, next) = window.frame(&mut viewer);
        assert!(reuses(&window) && next.is_some_and(|next| next <= SETTLED));
        viewer.moved = Instant::now().checked_sub(SETTLED);
        let (shown, next) = window.frame(&mut viewer);
        assert!(!reuses(&window) && next.is_none());
        assert!(shown == viewer.mandelbrot.image(1));
    }

    #[test]
    fn every_pixel_is_drawn_once_the_view_rests() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.samples = 2;
        viewer.canvas = Some((egui::vec2(32.0, 24.0), 2.0));
        let mut window = Window::new(gpu());
        let mut drawn = |viewer: &mut Viewer| {
            let next = window.prepare(viewer);
            window.resources.drawn(&window.device, &window.queue);
            (viewer.mandelbrot.width, viewer.mandelbrot.height, next)
        };
        let rest = (64, 48, Some(Duration::ZERO));
        assert_eq!(drawn(&mut viewer), rest, "a subframe is next");

        viewer.moved = Some(Instant::now());
        let (width, height, next) = drawn(&mut viewer);
        assert_eq!((width, height), (32, 24));
        assert!(next.is_some_and(|next| !next.is_zero() && next <= SETTLED), "{next:?}");
        viewer.moved = Instant::now().checked_sub(SETTLED);
        assert_eq!(drawn(&mut viewer), rest);

        viewer.rotation_unsettled = true;
        assert_eq!(drawn(&mut viewer).0, 32);
        viewer.rotation_unsettled = false;
        viewer.gpu_rendering = false;
        assert_eq!(drawn(&mut viewer).0, 32, "the CPU would take too long");
        viewer.gpu_rendering = true;
        viewer.start_flight();
        assert_eq!(viewer.mandelbrot.width, 32, "the steps ahead are for this size");
        assert_eq!(drawn(&mut viewer).0, 32);
        viewer.flight = None;
        assert_eq!(drawn(&mut viewer).0, 64);

        viewer.canvas = Some((egui::vec2(32.0, 24.0), 0.5));
        assert_eq!(drawn(&mut viewer).0, 16, "a page zoomed out");
    }

    #[test]
    fn a_view_too_slow_at_rest_can_still_move_exactly() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.antialiasing = false;
        viewer.canvas = Some((egui::vec2(32.0, 24.0), 2.0));
        let mut window = Window::new(gpu());
        window.frame(&mut viewer);
        for (ms, reuses) in [(1.5, false), (6.0, true)] {
            window.resources.renderer.set_exact_ms(ms * HEAVY_MS, (64, 48));
            viewer.by_hand().zoom_toward(0.5, 0.5, 0.9);
            viewer.moved = Some(Instant::now());
            window.frame(&mut viewer);
            assert_eq!(window.resources.renderer.moving_points().is_some(), reuses, "{ms}");
        }
    }

    #[test]
    fn a_view_the_gpu_cannot_bind_is_drawn_in_points() {
        let mut viewer = Viewer {
            mandelbrot: unbindable(1e-9, 32, 24),
            canvas: Some((egui::vec2(32.0, 24.0), 2.0)),
            ..Default::default()
        };
        let mut window = Window::new(small_gpu());
        for _ in 0..3 {
            window.prepare(&mut viewer);
            assert_eq!(viewer.cpu_frame.pixels.len(), 32 * 24 * 4);
        }
    }

    #[test]
    fn a_live_histogram_frame_is_recoloured_by_its_own_counts() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.set_resolution(64, 48);
        (viewer.mandelbrot.mapping, viewer.mandelbrot.histogram) = (Mapping::Histogram, HistogramMode::Live);
        viewer.mandelbrot.samples = 2;
        let still = viewer.mandelbrot.clone();
        let own = still.image(1);
        let mut window = Window::new(gpu());
        // (pixels, coloured by the previous frame's table, when the next is due)
        let frame = |viewer: &mut Viewer, window: &mut Window| {
            let (shown, next) = window.frame(viewer);
            (shown, window.resources.lags(), next)
        };
        // The first frame has no earlier table, so it waits for its own.
        assert!(frame(&mut viewer, &mut window) == (own.clone(), false, AT_ONCE));
        let refined = frame(&mut viewer, &mut window).0;
        assert!(refined != own);
        viewer.mandelbrot.pan(20.0, 0.0);
        assert!(frame(&mut viewer, &mut window).1);
        viewer.mandelbrot = still;
        let (lagged, lags, _) = frame(&mut viewer, &mut window);
        assert!(lags && lagged != own, "drawn by the panned view's table");
        assert!(frame(&mut viewer, &mut window) == (own, false, AT_ONCE));
        assert_eq!(viewer.subframes, 1);
        assert!(frame(&mut viewer, &mut window) == (refined, false, None));

        viewer.mandelbrot.pan(20.0, 0.0);
        assert!(frame(&mut viewer, &mut window).1);
        (viewer.gpu_rendering, viewer.mandelbrot.antialiasing) = (false, false);
        assert!(frame(&mut viewer, &mut window) == (viewer.mandelbrot.image(1), false, None));
    }

    #[test]
    fn a_view_awaiting_its_reference_is_not_refined() {
        let mut viewer = deep_viewer(1e-7);
        let mut window = Window::new(gpu());
        assert_eq!(window.prepare(&mut viewer), AT_ONCE);
        assert!(viewer.reference_work.is_none());

        viewer.mandelbrot.max_iterations *= 8;
        assert_eq!(window.prepare(&mut viewer), Some(REFERENCE_POLL));
        assert!(viewer.reference_work.is_some() && viewer.subframes == 1);
        let old = viewer.mandelbrot.active_orbit().map(Arc::as_ptr);

        assert_eq!(window.settle(&mut viewer), AT_ONCE);
        assert_ne!(viewer.mandelbrot.active_orbit().map(Arc::as_ptr), old);
        window.frame(&mut viewer);
        assert_eq!(viewer.subframes, 1);
        assert!(window.redraws(&mut viewer));
        assert_eq!(viewer.subframes, 2);
    }

    #[test]
    fn a_subframe_waits_for_the_last_frame_to_be_drawn() {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.set_resolution(32, 24);
        let mut window = Window::new(gpu());
        assert_eq!(window.prepare(&mut viewer), AT_ONCE);
        assert_eq!(window.prepare(&mut viewer), None);
        assert_eq!(viewer.subframes, 1);
        window.resources.needs_render = false;
        assert_eq!(window.prepare(&mut viewer), AT_ONCE);
        assert_eq!(viewer.subframes, 2);
    }

    #[test]
    fn a_view_the_gpu_cannot_sum_stays_plain() {
        let mut viewer = Viewer::default();
        // Summing takes 12 bytes per pixel, too much for `small_gpu`.
        viewer.mandelbrot.set_resolution(200, 100);
        let mut window = Window::new(small_gpu());
        let (plain, _) = window.frame(&mut viewer);
        assert!(window.frame(&mut viewer) == (plain, None) && viewer.subframes == 1);
    }

    /// The pan is finer than the f32 centre, and at 1e-50 the f32 pixel step is zero.
    #[test]
    fn a_cpu_frame_for_an_unbound_reference_follows_the_view() {
        let small = small_gpu();
        for (zoom, step) in [(1e-7, Step::Pan), (1e-50, Step::Zoom)] {
            let mut viewer = unbound_viewer(zoom);
            let mut window = Window::new(small.clone());
            window.prepare(&mut viewer);
            window.settle(&mut viewer);
            if let Step::Pan = step {
                // Panning away rebuilds the table; panning back keeps it.
                viewer.mandelbrot.pan(3.0, 2.0);
                window.prepare(&mut viewer);
                window.settle(&mut viewer);
            }
            let orbit = viewer.mandelbrot.active_orbit().map(Arc::as_ptr);
            match step {
                Step::Pan => viewer.mandelbrot.pan(-3.0, -2.0),
                Step::Zoom => viewer.mandelbrot.zoom_toward(0.5, 0.5, 0.8),
            }
            assert!(window.redraws(&mut viewer), "{zoom:e}: the frame was not redrawn");
            assert_eq!(viewer.mandelbrot.active_orbit().map(Arc::as_ptr), orbit);
            assert!(iterated_from(&viewer).cpu.is_some());
            assert!(
                viewer.cpu_frame.pixels == viewer.mandelbrot.image(1),
                "{zoom:e}: a stale frame"
            );
        }
    }

    enum Step {
        Pan,
        Zoom,
    }

    #[test]
    fn reference_work_runs_off_the_frame() {
        let mut viewer = deep_viewer(1e-7);
        let mut window = Window::new(gpu());
        window.prepare(&mut viewer);
        assert!(viewer.reference_work.is_none(), "the reference serves the view");
        let old = viewer.mandelbrot.active_orbit().cloned().unwrap();

        viewer.mandelbrot.max_iterations *= 8;
        let mut in_place = viewer.mandelbrot.clone();
        in_place.update_perturbation_state();
        window.prepare(&mut viewer);
        assert!(viewer.reference_work.is_some());
        assert!(Arc::ptr_eq(viewer.mandelbrot.active_orbit().unwrap(), &old));
        assert!(iterated_from(&viewer).uniforms.perturbed());

        window.settle(&mut viewer);
        let new = viewer.mandelbrot.active_orbit().unwrap();
        let wanted = in_place.active_orbit().unwrap();
        assert!(!Arc::ptr_eq(new, &old));
        assert_eq!(new.values, wanted.values);
        assert_eq!(viewer.mandelbrot.reference_offset(), in_place.reference_offset());
    }

    #[test]
    fn work_for_a_reference_given_up_is_left_behind() {
        let mut viewer = deep_viewer(1e-7);
        let mut window = Window::new(gpu());
        viewer.mandelbrot.max_iterations *= 8;
        window.prepare(&mut viewer);
        let first = viewer.reference_work.as_ref().unwrap().cancel.clone();

        viewer.mandelbrot.rotation = 0.5;
        viewer.mandelbrot.replace_reference();
        viewer.abandon_reference_work();
        assert!(first.is_cancelled());
        while viewer
            .reference_work
            .as_ref()
            .is_some_and(|work| work.cancel.is_cancelled())
        {
            std::thread::sleep(Duration::from_millis(1));
            window.prepare(&mut viewer);
        }
        let again = viewer.reference_work.as_ref().expect("the turned view's own search");
        assert!(!again.cancel.is_cancelled());
        window.settle(&mut viewer);
        assert!(!viewer.mandelbrot.update_perturbation_state_deferred());
    }

    #[test]
    fn the_flight_waits_for_its_reference() {
        let mut viewer = deep_viewer(1e-7);
        let mut window = Window::new(gpu());
        viewer.flight = Some(Flight::new());
        viewer.mandelbrot.max_iterations *= 8;
        window.prepare(&mut viewer);
        assert!(viewer.reference_work.is_none());
        assert!(!viewer.mandelbrot.update_perturbation_state_deferred(), "up to date");
    }
}
