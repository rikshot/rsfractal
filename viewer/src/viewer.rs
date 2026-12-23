//! The viewer: the fractal's state, the control panel, and what a frame of the
//! fractal is drawn from.

use std::sync::Arc;
use std::time::Duration;

use rsfractal_gpu::{ColourParams, FractalResources, Frame, FrameContent, PaletteKey, Uniforms, wgpu};
use rsfractal_mandelbrot::antialias::{MAX_SAMPLES, Refinement, subframe_offset};
use rsfractal_mandelbrot::histogram::HistogramMode;
use rsfractal_mandelbrot::mandelbrot::{
    Coloring, DENSITY_RANGE, EXPONENT_RANGE, MAX_ITERATIONS, Mandelbrot, Mapping, PERIOD_RANGE, PIXEL_CENTRE,
    ReferenceUpdate, Rendering, WHEEL_ZOOM,
};
use rsfractal_mandelbrot::perturbation::ReferenceOrbit;
use rsfractal_mandelbrot::shading::{LIGHT_HEIGHT_RANGE, SPECULAR_RANGE};
use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, STRIPE_MEMORY_RANGE};
use web_time::Instant;

use crate::flight::Flight;
use crate::paint::FractalCallback;
use crate::work::{self, Spawn, Work};

/// Everything a frame of the fractal is iterated from. Equal keys iterate the
/// same escapes, so a frame is iterated again exactly when this changes; while
/// it does not, the frame is only recoloured, when its [`ColourKey`] changed,
/// or refined, see [`Viewer::refine`]. It is built from what is actually
/// handed to the renderer, not listed field by field, so an input added to the
/// uniforms is covered without anyone remembering to.
#[derive(PartialEq)]
pub(crate) struct FrameKey {
    /// The view, iteration cap, bailout, reference offset, table depth and
    /// what the loops carry for the stripes and the shading: what a frame is
    /// iterated from, on either renderer.
    uniforms: Uniforms,
    /// The orbit the uniforms index into. A rebuilt table changes the image
    /// with no change to the uniforms.
    orbit: Option<*const ReferenceOrbit>,
    /// `None` on the GPU; on the CPU, the quality it renders at.
    cpu: Option<Rendering>,
    pub(crate) size: (u32, u32),
}

/// Everything a frame's colours are drawn from, given its escapes: a change
/// here alone recolours the GPU's frame from its planes, in a pass far
/// cheaper than iterating it. A CPU frame is rendered again whole.
#[derive(PartialEq)]
pub(crate) struct ColourKey {
    /// What the palette buffer was written from: its table and its map, the
    /// mapping, density, phase and period among them.
    palette: PaletteKey,
    /// The exponent, the stripes' blend and the light.
    colour: ColourParams,
    /// Turning anti-aliasing off shows the plain frame; turning it on starts
    /// the refinement from one. The sample count is not here: more carries on
    /// from the subframes drawn, fewer stops.
    antialiasing: bool,
}

pub struct Viewer {
    pub mandelbrot: Mandelbrot,
    pub(crate) last_frame_key: Option<FrameKey>,
    pub(crate) last_colour_key: Option<ColourKey>,
    pub gpu_rendering: bool,
    last_frame: Option<Instant>,
    fps: f64,
    pub show_ui: bool,
    pub flight: Option<Flight>,
    /// Whether the fractal is drawn a pixel of the screen to each of its own,
    /// rather than one of egui's points, which are larger on a dense screen.
    pub(crate) dense: bool,
    /// The rotation slider has moved since the reference was last re-placed.
    rotation_unsettled: bool,
    /// What its viewport shows the fractal with.
    pub(crate) screen: Screen,
    /// The view was left, by a reset say: what is being worked out and drawn of
    /// it elsewhere is for nothing. For [`crate::Page`] to act on.
    pub(crate) left: bool,
    /// Where work that would hold up a frame is run.
    pub(crate) spawn: Spawn,
    /// The reference work in flight for the view, if any: see
    /// [`Self::update_reference`].
    pub(crate) reference_work: Option<Work<Option<ReferenceUpdate>>>,
    /// The colours turning round a cyclic mapping, at this many cycles a
    /// second, or `None`.
    cycling: Option<f32>,
    /// Subframes averaged into the frame on show: one for a plain frame, up to
    /// the view's sample count once a still view is anti-aliased.
    pub(crate) subframes: usize,
    /// A CPU frame's subframes.
    pub(crate) refinement: Refinement,
}

/// What the viewport shows the fractal with.
pub(crate) enum Screen {
    /// The GPU that draws the panel too, by [`FractalCallback`].
    Gpu,
    /// No GPU: a texture of egui's the CPU's frames are put in, once there is
    /// one.
    Texture(Option<egui::TextureHandle>),
}

/// A button of the panel's that acts at the end of the pass.
enum Button {
    Reset,
    /// Starts the flight, or stops it.
    Flight,
}

/// How often a frame is drawn while reference work is in flight, to look for
/// its result: nothing else wakes the window when it lands. A poll that finds
/// it still running redraws nothing, since the frame key has not changed.
const REFERENCE_POLL: Duration = Duration::from_millis(15);

impl Default for Viewer {
    fn default() -> Self {
        Self {
            mandelbrot: Mandelbrot::default(),
            last_frame_key: None,
            last_colour_key: None,
            gpu_rendering: true,
            last_frame: None,
            fps: 0.0,
            show_ui: true,
            flight: None,
            dense: false,
            rotation_unsettled: false,
            screen: Screen::Gpu,
            left: false,
            spawn: work::thread,
            reference_work: None,
            cycling: None,
            subframes: 0,
            refinement: Refinement::default(),
        }
    }
}

impl Viewer {
    /// Starts the flight from the default view, so a run is reproducible. The
    /// window drops what it held for its old view; it follows the flight's from
    /// the first frame.
    pub fn start_flight(&mut self) {
        self.reset_view();
        self.flight = Some(Flight::new());
    }

    /// Back to the default view, leaving behind any reference work for the
    /// old one.
    fn reset_view(&mut self) {
        self.mandelbrot.reset_view();
        self.abandon_reference_work();
    }

    /// Shows `mandelbrot` instead, at the size the view has, as a link or a file
    /// asks: its half-width is kept, and the half-height follows the size.
    pub fn show(&mut self, mut mandelbrot: Mandelbrot) {
        mandelbrot.set_resolution(self.mandelbrot.width, self.mandelbrot.height);
        mandelbrot.update_high_precision_position();
        self.mandelbrot = mandelbrot;
        self.flight = None;
        self.abandon_reference_work();
    }

    /// Leaves the reference work in flight behind, for a reference the view
    /// has given up: what it hands back is not taken up, and it stops rather
    /// than run on. A search at depth runs for seconds on the thread pool
    /// the frames render on — minibrot298's, at a budget of 2^21, for three —
    /// and slowed the first frames of a flight started meanwhile.
    fn abandon_reference_work(&mut self) {
        if let Some(work) = &self.reference_work {
            work.cancel.cancel();
        }
        self.left = true;
    }

    /// The start of a frame: the rate they come at.
    pub fn tick(&mut self, now: Instant) {
        if let Some(last) = self.last_frame {
            let dt = now.duration_since(last).as_secs_f64();
            if dt > 0.0 {
                self.fps = 1.0 / dt;
            }
        }
        self.last_frame = Some(now);
    }

    /// The flight's step, if one is flying, ending it once it has gone as deep
    /// as it can. For a window's frame, before any input: before the panel, so
    /// its readouts describe the frame it is about to trigger, and before the
    /// perturbation update, so that update sees the view and reference the
    /// flight handed over. A page flies elsewhere: see [`crate::Page::prepare`].
    pub fn advance_flight(&mut self) {
        if let Some(flight) = &mut self.flight
            && !flight.advance(self.spawn, &mut self.mandelbrot)
        {
            self.flight = None;
        }
    }

    /// One step of the flight with nothing drawn: the view moved and its
    /// perturbation state brought up to date, as a frame would. False once
    /// there is no flight left to fly.
    pub fn fly_undrawn(&mut self) -> bool {
        self.advance_flight();
        self.mandelbrot.update_perturbation_state();
        self.flight.is_some()
    }

    /// The control panel and the fractal's viewport. What shows the viewer adds
    /// to the panel what only it can do: `buttons`, beside the one that resets
    /// the view, and whatever is to stand at its `foot`. The panel's own buttons
    /// act at the end of the pass.
    pub fn ui(
        &mut self,
        root_ui: &mut egui::Ui,
        buttons: impl FnOnce(&mut egui::Ui),
        foot: impl FnOnce(&mut egui::Ui),
    ) {
        // Unless it is a letter typed into a field.
        if !root_ui.ctx().egui_wants_keyboard_input() && root_ui.input(|i| i.key_pressed(egui::Key::H)) {
            self.show_ui = !self.show_ui;
        }
        // Colour cycling turns the phase by the time since the last frame, and
        // asks for the next. Each turn recolours the frame on the GPU, from
        // the escapes it already holds.
        if let Some(speed) = self.cycling
            && self.mandelbrot.mapping != Mapping::Budget
        {
            let dt = root_ui.input(|i| i.stable_dt).min(0.25);
            self.mandelbrot.advance_phase(speed * dt);
            root_ui.ctx().request_repaint();
        }

        let clicked = if self.show_ui {
            let panel = egui::Panel::right("controls").default_size(240.0);
            // Scrolled, as a window can be shorter than the panel is.
            let scrolled = |ui: &mut egui::Ui| {
                let contents = |ui: &mut egui::Ui| self.panel(ui, buttons, foot);
                egui::ScrollArea::vertical().show(ui, contents).inner
            };
            panel.show(root_ui, scrolled).inner
        } else {
            None
        };
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(root_ui, |ui| self.viewport(ui));

        match clicked {
            Some(Button::Flight) if self.flight.is_none() => self.start_flight(),
            Some(Button::Flight) => self.flight = None,
            Some(Button::Reset) => {
                self.flight = None;
                self.reset_view();
            }
            None => {}
        }
    }

    /// The control panel, and the button clicked on it that is left to the end
    /// of the pass.
    fn panel(
        &mut self,
        ui: &mut egui::Ui,
        buttons: impl FnOnce(&mut egui::Ui),
        foot: impl FnOnce(&mut egui::Ui),
    ) -> Option<Button> {
        let mut clicked = None;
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
                clicked = Some(Button::Reset);
            }
            buttons(ui);
        });
        if self.flight_controls(ui) {
            clicked = Some(Button::Flight);
        }
        ui.separator();
        if ui.small_button("Hide panel (H)").clicked() {
            self.show_ui = false;
        }
        ui.small("Drag: pan | Scroll or pinch: zoom");
        ui.small("Double-click: zoom in | with Shift: out");
        foot(ui);
        clicked
    }

    fn renderer_controls(&mut self, ui: &mut egui::Ui) {
        // Without a GPU there is nothing to choose.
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
            let palettes = self.mandelbrot.palettes();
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

    /// The budget, where the view is, its rotation and its reference.
    fn view_controls(&mut self, ui: &mut egui::Ui) {
        let mut log_iter = (self.mandelbrot.max_iterations as f64).log2().round() as i32;
        if ui
            .add(
                // Up to the most there is: the steered zoom asks for millions
                // once it is deep enough, and the slider has to show it.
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
        // Re-place the reference for the new frame once the slider is let go,
        // not on every tick of the drag: each search can cost a high-precision
        // orbit at depth. Until then the old reference keeps rendering
        // correctly, because its offset is in the complex plane and the BLA
        // bound uses the half-diagonal, and neither depends on the angle.
        //
        // Held rather than `dragged()`: the slider moves on the press, before
        // egui has decided it is a drag, and testing for a drag would search
        // once there and again on release. An arrow key never holds the button,
        // so it re-places at once.
        if self.rotation_unsettled && !rotation.is_pointer_button_down_on() {
            self.rotation_unsettled = false;
            self.mandelbrot.replace_reference();
            // A search already running is for the frame before the turn.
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

    /// The benchmark's button and readout. Whether the button was clicked.
    fn flight_controls(&mut self, ui: &mut egui::Ui) -> bool {
        let flying = self.flight.is_some();
        let clicked = ui
            .button(if flying { "Stop Benchmark" } else { "Benchmark Zoom" })
            .on_hover_text(
                "Endless steered zoom: every frame aims at the most finely banded \
                 structure in view, which keeps the camera on the boundary of the set \
                 and so never runs out of detail. Iterations and precision are sized \
                 to the view, so the cost per frame climbs on its own.",
            )
            .clicked();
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
        clicked
    }

    /// The fractal, at the size of what the panel leaves, and the pointer on
    /// it: a drag pans and a scroll zooms.
    fn viewport(&mut self, ui: &mut egui::Ui) {
        let available = ui.available_size();

        let (rect, response) = ui.allocate_exact_size(available, egui::Sense::click_and_drag());

        // The fractal renders at the viewport's size, and every coordinate
        // mapping reads it from here.
        let scale = if self.dense { ui.ctx().pixels_per_point() } else { 1.0 };
        let vp_w = ((available.x * scale) as usize).max(1);
        let vp_h = ((available.y * scale) as usize).max(1);
        if self.mandelbrot.width != vp_w || self.mandelbrot.height != vp_h {
            self.mandelbrot.set_resolution(vp_w, vp_h);
        }
        let zoom_at = |mandelbrot: &mut Mandelbrot, at: egui::Pos2, factor: f64| {
            let at = (at - rect.min) / rect.size();
            mandelbrot.zoom_toward(at.x as f64, at.y as f64, factor);
        };

        // Taking the wheel ends the flight: its steering would fight the drag,
        // and a view moved by hand is off the benchmark's route anyway.
        if let Some(touch) = ui.input(|i| i.multi_touch()).filter(|_| response.contains_pointer()) {
            // Two fingers: the pointer, which is the first of them, drags too.
            self.flight = None;
            let delta = touch.translation_delta * scale;
            self.mandelbrot.pan(delta.x as f64, delta.y as f64);
            zoom_at(&mut self.mandelbrot, touch.center_pos, 1.0 / touch.zoom_delta as f64);
        } else if response.dragged() {
            let delta = response.drag_delta() * scale;
            self.flight = None;
            self.mandelbrot.pan(delta.x as f64, delta.y as f64);
        }
        if response.double_clicked()
            && let Some(at) = response.interact_pointer_pos()
        {
            self.flight = None;
            let out = ui.input(|i| i.modifiers.shift);
            zoom_at(&mut self.mandelbrot, at, if out { 4.0 } else { 0.25 });
        }

        // Handle zoom via raw scroll events (bypass egui's smoothing which
        // spreads scroll across frames, causing perturbation jitter). In points,
        // as egui scrolls: a trackpad reports points, but a wheel notch arrives
        // as one line and a page key as one page.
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
                        // A trackpad's pinch.
                        egui::Event::Zoom(by) => 1.0 / *by as f64,
                        _ => 1.0,
                    })
                    .product()
            })
        } else {
            1.0
        };
        if factor != 1.0 {
            self.flight = None;
            if let Some(at) = response.hover_pos() {
                zoom_at(&mut self.mandelbrot, at, factor);
            }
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
        // For a screen with no H to press.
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

    /// Prepares this frame of the fractal for [`FractalCallback`] to
    /// draw, after egui has applied this frame's input. Re-renders only when
    /// the [`FrameKey`] changed: on the CPU path a render is the whole cost.
    /// Whether the view then wants another subframe, so that the window should
    /// come straight back for it.
    pub fn prepare_fractal(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        resources: &mut FractalResources,
    ) -> bool {
        self.update_reference();
        // Nothing is uploaded for frames the CPU draws. A reference past what
        // the GPU can bind is drawn there too.
        let on_gpu = self.gpu_rendering && resources.renderer.sync(device, queue, &self.mandelbrot);
        self.prepare_frame(resources, on_gpu)
    }

    /// [`Self::prepare_fractal`], the view's reference being up to date and what
    /// the GPU holds of it, if the frame is `on_gpu`.
    pub(crate) fn prepare_frame(&mut self, resources: &mut FractalResources, on_gpu: bool) -> bool {
        let size = (self.mandelbrot.width as u32, self.mandelbrot.height as u32);
        let (key, colour_key) = self.keys(&self.mandelbrot, on_gpu);
        let (uniforms, colour) = (key.uniforms, colour_key.colour);
        let same_escapes = resources.frame.is_some() && self.last_frame_key.as_ref() == Some(&key);
        if same_escapes && self.last_colour_key.as_ref() == Some(&colour_key) {
            // A Live histogram frame drawn by the last frame's table is
            // recoloured by its own, now its counts are back, before anything
            // is averaged into it.
            if on_gpu && !resources.needs_render && resources.renderer.lags() {
                resources.put(size, FrameContent::Recolour(colour));
                return self.wants_subframe();
            }
            return self.refine(resources, on_gpu, size);
        }

        let last = resources.frame.take().map(|frame| frame.content);
        let content = if !on_gpu {
            // Into the last frame's buffer, where the CPU drew that too.
            let mut pixels = match last {
                Some(FrameContent::Cpu(pixels)) => pixels,
                _ => Vec::new(),
            };
            pixels.resize(size.0 as usize * size.1 as usize * 4, 0);
            self.mandelbrot.render(&mut pixels);
            FrameContent::Cpu(pixels)
        } else if same_escapes && !(resources.needs_render && matches!(last, Some(FrameContent::Gpu { .. }))) {
            FrameContent::Recolour(colour)
        } else {
            // New escapes, or a frame of the same ones that is not drawn yet:
            // still to be iterated, now in these colours.
            FrameContent::Gpu { uniforms, colour }
        };
        resources.put(size, content);
        self.last_frame_key = Some(key);
        self.last_colour_key = Some(colour_key);
        self.subframes = 1;
        self.wants_subframe()
    }

    /// What `view`'s frame is iterated from, and coloured, on either renderer.
    pub(crate) fn keys(&self, view: &Mandelbrot, on_gpu: bool) -> (FrameKey, ColourKey) {
        let size = (view.width as u32, view.height as u32);
        let key = FrameKey {
            uniforms: Uniforms::of(view, size, PIXEL_CENTRE),
            orbit: view.active_orbit().map(Arc::as_ptr),
            cpu: (!on_gpu).then_some(view.rendering),
            size,
        };
        let colour_key = ColourKey {
            palette: PaletteKey::of(view),
            colour: self.colour_params(view, size.0),
            antialiasing: view.antialiasing,
        };
        (key, colour_key)
    }

    /// What the frame's colours are drawn with: the view's, the histogram's
    /// table frozen while the flight flies, where each frame's own would
    /// recolour the whole frame as the zoom moves the ranks.
    fn colour_params(&self, view: &Mandelbrot, width: u32) -> ColourParams {
        let colour = ColourParams::of(view, width);
        match self.flight {
            Some(_) => colour.with_histogram(HistogramMode::Frozen),
            None => colour,
        }
    }

    /// Whether the view on show wants another anti-aliased subframe: it is
    /// still, as far as anything the frame is drawn from goes, and short of its
    /// sample count. A flight moves the view every frame anyway. Nor while
    /// reference work is in flight: the frame on show is drawn with the
    /// reference being replaced, and the new one, once adopted, is a new frame
    /// key and starts the image again — no subframe is averaged across it.
    pub(crate) fn wants_subframe(&self) -> bool {
        self.mandelbrot.antialiasing
            && self.flight.is_none()
            && self.reference_work.is_none()
            && self.subframes < self.mandelbrot.samples
    }

    /// The next subframe of the still frame on show, jittered by
    /// [`subframe_offset`] and averaged into it: on the GPU by the paint
    /// callback, see [`MandelbrotRenderer::refine`], and for a CPU frame here,
    /// through the same arithmetic. Subframe 0 is the frame itself. Waits while
    /// the last frame is still to be drawn, so none is skipped. Whether another
    /// is due after this one.
    fn refine(&mut self, resources: &mut FractalResources, on_gpu: bool, size: (u32, u32)) -> bool {
        if !self.wants_subframe() || resources.needs_render {
            return false;
        }
        let index = self.subframes;
        if on_gpu {
            let content = FrameContent::Subframe {
                uniforms: Uniforms::of(&self.mandelbrot, size, subframe_offset(index)),
                colour: self.colour_params(&self.mandelbrot, size.0),
                index,
            };
            resources.put(size, content);
        } else {
            let Some(Frame {
                content: FrameContent::Cpu(pixels),
                ..
            }) = &mut resources.frame
            else {
                return false;
            };
            if index == 1 {
                self.refinement.restart();
            }
            self.refinement
                .refine(&self.mandelbrot, pixels, None)
                .expect("nothing cancels it");
            resources.needs_render = true;
        }
        self.subframes += 1;
        self.wants_subframe()
    }

    /// How long until a frame is to look for the reference work in flight, if
    /// any is.
    pub fn reference_poll(&self) -> Option<Duration> {
        self.reference_work.is_some().then_some(REFERENCE_POLL)
    }

    /// Brings the view's perturbation state up to date for this frame.
    ///
    /// The reference work — a search, an orbit, a table — runs on a thread of
    /// its own, one job at a time, and the frame is drawn meanwhile with the
    /// reference the view already has (see
    /// [`Mandelbrot::update_perturbation_state_deferred`]): at a deep zoom and
    /// a large budget a search takes seconds, and done here it froze the
    /// window for all of them — on a click, a pan out of the reference's
    /// reach, a step of the budget slider or a turn of the view. A finished
    /// job's reference is checked against the view as it is by then, so one
    /// the view has moved away from starts the next.
    ///
    /// The flight's frames are the benchmark, and each is to be drawn with the
    /// reference its view gets, not with whichever one happened to be ready. Its
    /// steps come with theirs, flown ahead on a thread of its own
    /// ([`Flight`]), so there is nothing left to find here but for a window
    /// that has changed size since: that waits.
    fn update_reference(&mut self) {
        self.take_reference();
        if self.flight.is_some() {
            self.mandelbrot.update_perturbation_state();
        } else {
            self.update_reference_deferred();
        }
    }

    /// The part of [`Self::update_reference`] that does not wait: the state
    /// brought up to date but for a new reference, and the work for one started
    /// where it is due and none is in flight. The flight finds its own.
    pub(crate) fn update_reference_deferred(&mut self) {
        let due = self.mandelbrot.update_perturbation_state_deferred();
        if due && self.flight.is_none() && self.reference_work.is_none() {
            let job = self.mandelbrot.reference_job();
            self.reference_work = Some(Work::start(self.spawn, job.cancel_token(), move || job.run()));
        }
    }

    /// Takes up the reference the work in flight settled on, once it has.
    pub(crate) fn take_reference(&mut self) {
        if let Some((cancel, Some(update))) = work::finished(&mut self.reference_work)
            && !cancel.is_cancelled()
        {
            self.mandelbrot.adopt_reference(update);
        }
    }
}

/// Colour cycling's speeds, in palette cycles a second, and its first.
const CYCLING_RANGE: std::ops::RangeInclusive<f32> = 0.01..=4.0;
const DEFAULT_CYCLING: f32 = 0.1;

/// The colours in a strip `size` big, evenly spaced from left to right and
/// blended between.
fn swatch(ui: &mut egui::Ui, colours: &[[u8; 4]], size: egui::Vec2) -> egui::Response {
    let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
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
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::accesskit::Role;
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;
    use rsfractal_gpu::testing::{gpu, gpu_binding_at_most, in_the_bulb, seahorse};
    use rsfractal_mandelbrot::cancel::Cancel;
    use rsfractal_mandelbrot::vector::Vector;

    const SIZE: egui::Vec2 = egui::vec2(1000.0, 700.0);

    /// The viewer, with nothing of what shows it on its panel.
    fn show(ui: &mut egui::Ui, viewer: &mut Viewer) {
        viewer.ui(ui, |_| {}, |_| {});
    }

    fn harness(viewer: Viewer) -> Harness<'static, Viewer> {
        let mut harness = Harness::builder()
            .with_size(SIZE)
            .build_ui_state(|ui, viewer: &mut Viewer| show(ui, viewer), viewer);
        harness.run();
        harness
    }

    fn click(h: &mut Harness<'_, Viewer>, label: &str) {
        h.get_by_label(label).click();
        h.run();
    }

    /// Sets a slider, for the next pass to read.
    fn slide(h: &Harness<'_, Viewer>, label: &str, value: f64) {
        h.get_by_role_and_label(Role::Slider, label).set_value_accesskit(value);
    }

    /// Whether the panel shows the slider.
    fn slider(h: &Harness<'_, Viewer>, label: &str) -> bool {
        h.query_by_role_and_label(Role::Slider, label).is_some()
    }

    /// A new viewer's, coloured across the budget, where the exponent applies.
    fn budget_viewer() -> Viewer {
        let mut viewer = Viewer::default();
        viewer.mandelbrot.mapping = Mapping::Budget;
        viewer
    }

    /// A viewer looking into Seahorse Valley at `zoom`, its perturbation state
    /// brought up to date.
    fn deep_viewer(zoom: f64) -> Viewer {
        Viewer {
            mandelbrot: seahorse(zoom, 64, 48, 1000),
            ..Viewer::default()
        }
    }

    /// [`deep_viewer`] centred in the period-3 bulb, whose reference never
    /// escapes, with a budget it runs the whole of: ten thousand iterations,
    /// more than a GPU that binds 128 KiB can hold.
    fn unbound_viewer(zoom: f64) -> Viewer {
        let mut viewer = deep_viewer(zoom);
        viewer.mandelbrot.max_iterations = 10_000;
        viewer.mandelbrot = in_the_bulb(viewer.mandelbrot);
        viewer
    }

    /// The resources a viewer's frames are put to and drawn with.
    fn resources(device: &wgpu::Device, queue: &wgpu::Queue, viewer: &Viewer) -> FractalResources {
        rsfractal_gpu::testing::resources(device, queue, &viewer.mandelbrot)
    }

    /// Waits out the reference work in flight, then prepares the frame again,
    /// until there is none: the frame as it is once the view has caught up.
    /// Whether the last of them wants a subframe.
    fn settle(
        viewer: &mut Viewer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        resources: &mut FractalResources,
    ) -> bool {
        let mut refining = false;
        while viewer.reference_work.is_some() {
            std::thread::sleep(Duration::from_millis(1));
            refining = viewer.prepare_fractal(device, queue, resources);
        }
        refining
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
        click(&mut h, "CPU");
        assert!(!h.state().gpu_rendering);
        click(&mut h, "Smooth");
        assert_eq!(h.state().mandelbrot.rendering, Rendering::Smooth);

        // LCH has no palette to pick.
        click(&mut h, "LCH");
        assert_eq!(h.state().mandelbrot.coloring, Coloring::LCH);
        assert!(h.query_by_role_and_label(Role::ComboBox, "Palette").is_none());
        click(&mut h, "Palette");
        assert_eq!(h.state().mandelbrot.coloring, Coloring::Palette);
        // The palette list opens from its combo box.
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

        // The slider is in powers of two; the default 1000 already reads 2^10.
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

    /// The mapping switches between the budget's exponent and the cyclic
    /// mapping's density and phase, each shown only where it applies.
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
        // The histogram's cycles and phase, and how its table follows the
        // frames.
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

    /// The flight freezes the histogram's table, so its zoom does not rank
    /// every frame anew; a still view's follows its mode.
    #[test]
    fn the_flight_freezes_the_histogram() {
        let mut viewer = budget_viewer();
        viewer.mandelbrot.mapping = Mapping::Histogram;
        let live = viewer.colour_params(&viewer.mandelbrot, 64);
        assert_eq!(live, ColourParams::of(&viewer.mandelbrot, 64));
        viewer.flight = Some(Flight::new());
        assert_eq!(
            viewer.colour_params(&viewer.mandelbrot, 64),
            live.with_histogram(HistogramMode::Frozen)
        );
        assert!(viewer.colour_params(&viewer.mandelbrot, 64) != live);
        viewer.mandelbrot.mapping = Mapping::Cyclic;
        assert_eq!(
            viewer.colour_params(&viewer.mandelbrot, 64),
            ColourParams::of(&viewer.mandelbrot, 64)
        );
    }

    /// The linear mapping takes a period where the cyclic one takes a
    /// density; either sets the colours cycling, which turns the phase every
    /// frame and asks for the next, at the speed set; and any colouring runs
    /// backwards at a click.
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
        // Cycling asks for frame after frame, so the harness steps rather
        // than runs until the panel settles.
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
        // The budget has no phase to turn.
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

    /// The palette list shows each palette's colours beside its name, and
    /// so does the colouring as drawn, reversed or not.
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
        assert!(meshes(&h) >= closed + h.state().mandelbrot.palettes().len());
        click(&mut h, "Ultra");
        assert_eq!(h.state().mandelbrot.selected_palette, 3);
    }

    /// Distance and relief shading switch on apart, both off to begin with;
    /// the light's sliders show only with the relief, and hold it in range.
    /// Either one changes the frame, so it is drawn again.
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

    /// Stripes switch on from their checkbox, which shows their sliders, and
    /// the sliders keep their settings in range.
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

    /// A slider pushed past either end stops there: the panel never hands the
    /// view an exponent, a budget or an angle outside the ranges it shows.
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

    /// Letting go of the rotation slider re-places the reference for the turned
    /// frame; an accessibility edit never holds the button, so it does so at once.
    /// The old reference draws the turned frame until the new one arrives, and
    /// work begun before the turn is left behind.
    #[test]
    fn rotating_re_places_the_reference() {
        let mut h = harness(deep_viewer(1e-7));
        let orbit = h.state().mandelbrot.active_orbit().cloned().unwrap();
        assert!(h.query_by_label("Perturbation: active").is_some());
        let cancel = Cancel::new();
        h.state_mut().reference_work = Some(Work::start(work::thread, cancel.clone(), || None));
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

    /// What shows the viewer has its own buttons on the panel, and its own say
    /// at the foot of it.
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

    /// The fractal's viewport sizes the render, beside the panel or, hidden,
    /// across the whole window.
    #[test]
    fn the_viewport_sizes_the_fractal() {
        let mut h = harness(Viewer::default());
        let (beside, height) = (h.state().mandelbrot.width, h.state().mandelbrot.height);
        assert!(beside > SIZE.x as usize / 2 && beside < SIZE.x as usize - 100);
        assert!(height > SIZE.y as usize - 50);

        h.key_press(egui::Key::H);
        h.run();
        assert!(h.query_by_label("rsfractal").is_none());
        // The panel's width goes to the fractal; the height stays.
        assert!(h.state().mandelbrot.width > beside + 100);
        assert_eq!(h.state().mandelbrot.height, height);

        // And back, by the button there is for a screen without keys.
        click(&mut h, "Panel");
        assert!(h.query_by_label("rsfractal").is_some() && h.state().mandelbrot.width == beside);
        click(&mut h, "Hide panel (H)");
        assert!(!h.state().show_ui);

        // A pixel of the screen to each of its own, where asked for.
        h.set_pixels_per_point(2.0);
        h.run();
        let points = h.state().mandelbrot.height;
        h.state_mut().dense = true;
        h.run();
        assert_eq!(h.state().mandelbrot.height, 2 * points);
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

    /// In a window shorter than the panel, the wheel over it brings up what is
    /// below, and leaves the fractal alone.
    #[test]
    fn a_panel_taller_than_the_window_scrolls() {
        let mut h = Harness::builder()
            .with_size(egui::vec2(900.0, 300.0))
            .build_ui_state(|ui, viewer: &mut Viewer| show(ui, viewer), Viewer::default());
        h.run();
        let zoom = h.state().mandelbrot.zoom.x;
        assert!(h.get_by_label("Hide panel (H)").rect().min.y > 300.0);
        h.event(egui::Event::PointerMoved(egui::pos2(800.0, 150.0)));
        h.event(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(0.0, -2000.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Wheel,
            modifiers: egui::Modifiers::NONE,
        });
        h.run_steps(20);
        assert!(h.get_by_label("Hide panel (H)").rect().max.y <= 300.0);
        assert_eq!(h.state().mandelbrot.zoom.x, zoom);
    }

    /// A double click zooms in on its point, and with Shift out from it; a
    /// trackpad's pinch zooms about the pointer, and two fingers move and zoom
    /// at once. Each ends the flight.
    #[test]
    fn clicks_and_pinches_zoom_about_their_point() {
        // At a frame rate at which two clicks are near enough to be one double.
        let mut h = Harness::builder()
            .with_size(SIZE)
            .with_step_dt(1.0 / 60.0)
            .build_ui_state(|ui, viewer: &mut Viewer| show(ui, viewer), Viewer::default());
        h.run();
        let at = viewport_centre(&h) + egui::vec2(100.0, -50.0);
        let start = h.state().mandelbrot.zoom.x;
        let click = |h: &mut Harness<'_, Viewer>, modifiers: egui::Modifiers| {
            h.state_mut().flight = Some(Flight::new());
            h.event(egui::Event::PointerMoved(at));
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
            // `at` is a hundred points right of the view's centre.
            let m = &h.state().mandelbrot;
            m.position.x as f64 + 200.0 / m.width as f64 * m.zoom.x
        };
        let point = held(&h);
        // To within the margin the test's window leaves around the viewport,
        // which `viewport_centre` does not count.
        let margin = 12.0 * 2.0 * start / h.state().mandelbrot.width as f64;
        click(&mut h, egui::Modifiers::NONE);
        assert!((h.state().mandelbrot.zoom.x / start - 0.25).abs() < 1e-9);
        assert!((held(&h) - point).abs() < margin, "the point stays under the pointer");
        // Not a third click of the same.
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
    fn tick_measures_the_frame_rate() {
        let mut viewer = Viewer::default();
        let start = Instant::now();
        viewer.tick(start);
        viewer.tick(start + Duration::from_millis(20));
        assert!((viewer.fps - 50.0).abs() < 1e-6);
        // A repeated instant leaves the rate alone rather than dividing by zero.
        viewer.tick(start + Duration::from_millis(20));
        assert!((viewer.fps - 50.0).abs() < 1e-6);
    }

    #[test]
    fn a_flight_ends_at_the_deepest_zoom() {
        let mut viewer = Viewer {
            flight: Some(Flight::new()),
            ..Viewer::default()
        };
        viewer.advance_flight();
        assert!(viewer.flight.is_some(), "a flight in progress carries on");
        viewer.flight = Some(Flight::ending());
        viewer.advance_flight();
        assert!(viewer.flight.is_none(), "one at the deepest zoom ends");
    }

    /// Whether the frame is the GPU's to iterate by perturbation, not
    /// directly.
    fn perturbed(resources: &FractalResources) -> bool {
        match &resources.frame.as_ref().unwrap().content {
            FrameContent::Gpu { uniforms, .. } => uniforms.perturbed(),
            _ => panic!("a frame to iterate on the GPU was expected"),
        }
    }

    /// A frame as the window draws one: prepared, then drawn by the paint
    /// callback. What is on show afterwards, and whether the view wants another
    /// subframe.
    fn frame(
        viewer: &mut Viewer,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        resources: &mut FractalResources,
    ) -> (Vec<u8>, bool) {
        let refining = viewer.prepare_fractal(device, queue, resources);
        (resources.drawn(device, queue), refining)
    }

    /// Frames are re-rendered exactly when what they are drawn from changes.
    #[test]
    fn prepare_fractal_renders_only_when_the_frame_changes() {
        let (device, queue) = gpu();
        let mut viewer = budget_viewer();
        viewer.mandelbrot.coloring = Coloring::LCH;
        // Anti-aliasing would refine the still frame; see below for that.
        viewer.mandelbrot.antialiasing = false;
        viewer.mandelbrot.set_resolution(64, 48);
        let mut resources = resources(&device, &queue, &viewer);
        let prepare = |viewer: &mut Viewer, resources: &mut FractalResources| {
            resources.needs_render = false;
            viewer.prepare_fractal(&device, &queue, resources);
            resources.needs_render
        };

        // What the frame was asked to draw: iterated, or recoloured from the
        // planes it already has.
        let iterated = |resources: &FractalResources| match &resources.frame.as_ref().unwrap().content {
            FrameContent::Gpu { .. } => true,
            FrameContent::Recolour(_) => false,
            _ => panic!("a GPU frame was expected"),
        };

        assert!(prepare(&mut viewer, &mut resources));
        assert!(!perturbed(&resources));
        assert!(!prepare(&mut viewer, &mut resources), "nothing changed");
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
            assert!(prepare(&mut viewer, &mut resources), "{case}");
            assert_eq!(iterated(&resources), iterates, "{case}");
        }
        viewer.mandelbrot.stripes.density += 1;
        assert!(!prepare(&mut viewer, &mut resources), "a setting not drawn");
        // A frame not yet drawn when its colours change is still iterated.
        viewer.mandelbrot.bailout *= 2.0;
        viewer.prepare_fractal(&device, &queue, &mut resources);
        viewer.mandelbrot.phase = 0.25;
        viewer.prepare_fractal(&device, &queue, &mut resources);
        assert!(resources.needs_render && iterated(&resources));

        let cpu_buffer = |resources: &FractalResources| match &resources.frame.as_ref().unwrap().content {
            FrameContent::Cpu(pixels) => (pixels.as_ptr(), pixels.len()),
            _ => panic!("a CPU frame was expected"),
        };
        viewer.gpu_rendering = false;
        assert!(prepare(&mut viewer, &mut resources));
        let (first, len) = cpu_buffer(&resources);
        assert_eq!(len, 64 * 48 * 4);
        viewer.mandelbrot.rendering = Rendering::Smooth;
        assert!(prepare(&mut viewer, &mut resources), "CPU quality");
        // The re-render went into the previous frame's allocation.
        assert_eq!(cpu_buffer(&resources), (first, len));

        let mut deep = deep_viewer(1e-7);
        assert!(prepare(&mut deep, &mut resources));
        assert!(perturbed(&resources));
    }

    /// A still view is refined a subframe a frame up to its sample count, on
    /// either renderer, into the image `render_antialiased` draws, to the bit;
    /// meanwhile the window is asked to come straight back. More samples carry
    /// on from there; turning it off shows the plain frame again; a moved view,
    /// or one a flight is moving, starts again from the plain frame.
    #[test]
    fn a_still_view_is_refined_up_to_its_sample_count() {
        let (device, queue) = gpu();
        for (gpu_rendering, zoom) in [(true, 1e-7), (false, 1e-7), (true, 0.05)] {
            let mut viewer = deep_viewer(zoom);
            viewer.gpu_rendering = gpu_rendering;
            viewer.mandelbrot.samples = 4;
            let mut resources = resources(&device, &queue, &viewer);
            let mut frame = |viewer: &mut Viewer| frame(viewer, (&device, &queue), &mut resources);
            let (plain, refining) = frame(&mut viewer);
            assert!(plain == viewer.mandelbrot.image(1));
            assert!(refining && viewer.subframes == 1);
            let mut shown = plain.clone();
            for drawn in 2..=4 {
                let refining;
                (shown, refining) = frame(&mut viewer);
                assert_eq!(viewer.subframes, drawn);
                assert_eq!(refining, drawn < 4);
            }
            assert!(shown != plain && shown == viewer.mandelbrot.image(4), "{zoom:e}");
            assert!(frame(&mut viewer) == (shown, false) && viewer.subframes == 4);

            viewer.mandelbrot.samples = 6;
            frame(&mut viewer);
            assert!(frame(&mut viewer) == (viewer.mandelbrot.image(6), false));

            viewer.mandelbrot.antialiasing = false;
            assert!(frame(&mut viewer) == (plain.clone(), false));
            viewer.mandelbrot.antialiasing = true;
            assert!(frame(&mut viewer) == (plain, true));
            assert_eq!(viewer.subframes, 1);

            viewer.mandelbrot.pan(1.0, 0.0);
            assert!(frame(&mut viewer).0 == viewer.mandelbrot.image(1));
            viewer.flight = Some(Flight::new());
            assert!(!frame(&mut viewer).1 && viewer.subframes == 1);
        }
    }

    /// A Live histogram frame waits for no counts but the first: it is drawn
    /// at once by the last frame's table, then recoloured by its own, now
    /// back, to the image the CPU draws, before any subframe is averaged
    /// into it. One the renderer is asked to refine first is recoloured by it.
    #[test]
    fn a_live_histogram_frame_is_recoloured_by_its_own_counts() {
        let (device, queue) = gpu();
        let mut viewer = Viewer::default();
        viewer.mandelbrot.set_resolution(64, 48);
        (viewer.mandelbrot.mapping, viewer.mandelbrot.histogram) = (Mapping::Histogram, HistogramMode::Live);
        viewer.mandelbrot.samples = 2;
        let still = viewer.mandelbrot.clone();
        let own = still.image(1);
        let mut resources = resources(&device, &queue, &viewer);
        // What is on show, and whether it waits for its own counts.
        let frame = |viewer: &mut Viewer, resources: &mut FractalResources| {
            let (shown, refining) = frame(viewer, (&device, &queue), resources);
            (shown, resources.renderer.lags(), refining)
        };
        // With no table yet, the first waits; its subframe is ranked by it.
        assert!(frame(&mut viewer, &mut resources) == (own.clone(), false, true));
        let refined = frame(&mut viewer, &mut resources).0;
        assert!(refined != own);
        for refined_at_once in [false, true] {
            viewer.mandelbrot.pan(20.0, 0.0);
            assert!(frame(&mut viewer, &mut resources).1);
            viewer.mandelbrot = still.clone();
            let (lagged, lags, _) = frame(&mut viewer, &mut resources);
            assert!(lags && lagged != own, "drawn by the panned view's table");
            if refined_at_once {
                assert!(!viewer.refine(&mut resources, true, (64, 48)));
            } else {
                assert!(frame(&mut viewer, &mut resources) == (own.clone(), false, true));
                assert_eq!(viewer.subframes, 1);
            }
            assert!(frame(&mut viewer, &mut resources) == (refined.clone(), false, false));
        }
    }

    /// No subframe is drawn while a new reference is being made for the view:
    /// the frame on show is drawn with the old one. The new one, adopted,
    /// starts the image again from its own plain frame.
    #[test]
    fn a_view_awaiting_its_reference_is_not_refined() {
        let (device, queue) = gpu();
        let mut viewer = deep_viewer(1e-7);
        let mut resources = resources(&device, &queue, &viewer);
        assert!(viewer.prepare_fractal(&device, &queue, &mut resources));
        assert!(viewer.reference_work.is_none());

        viewer.mandelbrot.max_iterations *= 8;
        assert!(!viewer.prepare_fractal(&device, &queue, &mut resources));
        assert!(viewer.reference_work.is_some() && viewer.subframes == 1);
        let old = viewer.mandelbrot.active_orbit().map(Arc::as_ptr);

        assert!(settle(&mut viewer, &device, &queue, &mut resources));
        assert_ne!(viewer.mandelbrot.active_orbit().map(Arc::as_ptr), old);
        assert_eq!(viewer.subframes, 1);
        resources.needs_render = false;
        viewer.prepare_fractal(&device, &queue, &mut resources);
        assert_eq!(viewer.subframes, 2);
    }

    /// A subframe waits for the last frame to be drawn: one the window never
    /// painted is not averaged over, and nothing asks for a frame meanwhile.
    #[test]
    fn a_subframe_waits_for_the_last_frame_to_be_drawn() {
        let (device, queue) = gpu();
        let mut viewer = Viewer::default();
        viewer.mandelbrot.set_resolution(32, 24);
        let mut resources = resources(&device, &queue, &viewer);
        assert!(viewer.prepare_fractal(&device, &queue, &mut resources));
        assert!(!viewer.prepare_fractal(&device, &queue, &mut resources));
        assert_eq!(viewer.subframes, 1);
        // Drawn, it goes on.
        resources.needs_render = false;
        assert!(viewer.prepare_fractal(&device, &queue, &mut resources));
        assert_eq!(viewer.subframes, 2);
        // A CPU subframe needs a CPU frame to average into.
        resources.needs_render = false;
        assert!(!viewer.refine(&mut resources, false, (32, 24)));
        assert_eq!(viewer.subframes, 2);
    }

    /// A reference past what the GPU can bind is drawn on the CPU, and left
    /// out of a dump's GPU render, rather than failing validation.
    #[test]
    fn a_reference_the_gpu_cannot_bind_is_drawn_on_the_cpu() {
        // Room for the palette and the encode table, 64 KiB each, which every
        // draw binds, but not for an orbit of ten thousand.
        let (device, queue) = gpu_binding_at_most(128 << 10);
        let mut viewer = unbound_viewer(1e-7);
        let mut resources = resources(&device, &queue, &viewer);
        viewer.prepare_fractal(&device, &queue, &mut resources);
        settle(&mut viewer, &device, &queue, &mut resources);
        assert!(viewer.gpu_rendering);
        assert!(matches!(
            resources.frame.as_ref().unwrap().content,
            FrameContent::Cpu(_)
        ));
    }

    /// The CPU frame that stands in for one the GPU cannot bind follows the
    /// view: a pan of a few pixels, finer than the f32 centre, and a zoom past
    /// where the f32 pixel step is zero, both redraw it as the view now is.
    #[test]
    fn a_cpu_frame_for_an_unbound_reference_follows_the_view() {
        let (device, queue) = gpu_binding_at_most(128 << 10);
        for (zoom, step) in [(1e-7, Step::Pan), (1e-50, Step::Zoom)] {
            let mut viewer = unbound_viewer(zoom);
            let mut resources = resources(&device, &queue, &viewer);
            viewer.prepare_fractal(&device, &queue, &mut resources);
            settle(&mut viewer, &device, &queue, &mut resources);
            if let Step::Pan = step {
                // Away from the reference first: that widens the deltas the
                // table must cover, which rebuilds it. The pan back below
                // keeps it.
                viewer.mandelbrot.pan(3.0, 2.0);
                viewer.prepare_fractal(&device, &queue, &mut resources);
                settle(&mut viewer, &device, &queue, &mut resources);
            }
            let orbit = viewer.mandelbrot.active_orbit().map(Arc::as_ptr);
            match step {
                Step::Pan => viewer.mandelbrot.pan(-3.0, -2.0),
                Step::Zoom => viewer.mandelbrot.zoom_toward(0.5, 0.5, 0.8),
            }
            resources.needs_render = false;
            viewer.prepare_fractal(&device, &queue, &mut resources);
            // The same reference, kept for the moved view.
            assert_eq!(viewer.mandelbrot.active_orbit().map(Arc::as_ptr), orbit);
            let FrameContent::Cpu(pixels) = &resources.frame.as_ref().unwrap().content else {
                panic!("a CPU frame was expected");
            };
            assert!(resources.needs_render, "{zoom:e}: the frame was not redrawn");
            assert!(*pixels == viewer.mandelbrot.image(1), "{zoom:e}: a stale frame");
        }
    }

    enum Step {
        Pan,
        Zoom,
    }

    /// A raised budget replaces the reference on a thread of its own: the
    /// frame that asked is drawn at once with the reference the view had, and
    /// the next frame after the work lands is drawn with exactly the
    /// reference updating in place would have given.
    #[test]
    fn reference_work_runs_off_the_frame() {
        let (device, queue) = gpu();
        let mut viewer = deep_viewer(1e-7);
        let mut resources = resources(&device, &queue, &viewer);
        viewer.prepare_fractal(&device, &queue, &mut resources);
        assert!(viewer.reference_work.is_none(), "the reference serves the view");
        let old = viewer.mandelbrot.active_orbit().cloned().unwrap();

        viewer.mandelbrot.max_iterations *= 8;
        let mut in_place = viewer.mandelbrot.clone();
        in_place.update_perturbation_state();
        viewer.prepare_fractal(&device, &queue, &mut resources);
        assert!(viewer.reference_work.is_some());
        assert!(Arc::ptr_eq(viewer.mandelbrot.active_orbit().unwrap(), &old));
        assert!(perturbed(&resources));

        settle(&mut viewer, &device, &queue, &mut resources);
        let new = viewer.mandelbrot.active_orbit().unwrap();
        let wanted = in_place.active_orbit().unwrap();
        assert!(!Arc::ptr_eq(new, &old));
        assert_eq!(new.values, wanted.values);
        assert_eq!(viewer.mandelbrot.reference_offset(), in_place.reference_offset());
    }

    /// Work begun for a reference the view has since given up — here by
    /// being turned — is not taken up when it lands: the view, still due a
    /// new reference, starts the work again.
    #[test]
    fn work_for_a_reference_given_up_is_left_behind() {
        let (device, queue) = gpu();
        let mut viewer = deep_viewer(1e-7);
        let mut resources = resources(&device, &queue, &viewer);
        viewer.mandelbrot.max_iterations *= 8;
        viewer.prepare_fractal(&device, &queue, &mut resources);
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
            viewer.prepare_fractal(&device, &queue, &mut resources);
        }
        let again = viewer.reference_work.as_ref().expect("the turned view's own search");
        assert!(!again.cancel.is_cancelled());
        settle(&mut viewer, &device, &queue, &mut resources);
        assert!(!viewer.mandelbrot.update_perturbation_state_deferred());
    }

    /// The flight's frames wait for their reference: each is the benchmark's
    /// view drawn as it is, not with whatever reference happens to be ready.
    #[test]
    fn the_flight_waits_for_its_reference() {
        let (device, queue) = gpu();
        let mut viewer = deep_viewer(1e-7);
        let mut resources = resources(&device, &queue, &viewer);
        viewer.flight = Some(Flight::new());
        viewer.mandelbrot.max_iterations *= 8;
        viewer.prepare_fractal(&device, &queue, &mut resources);
        assert!(viewer.reference_work.is_none());
        assert!(!viewer.mandelbrot.update_perturbation_state_deferred(), "up to date");
    }
}
