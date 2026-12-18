use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use num_complex::Complex64;
use renderer::{FractalCallback, FractalResources, Frame, FrameContent, MandelbrotRenderer, Uniforms};
use rsfractal_mandelbrot::mandelbrot::{Coloring, Mandelbrot, Rendering};
use rsfractal_mandelbrot::perturbation::ReferenceOrbit;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, StartCause, WindowEvent};
use winit::event_loop::EventLoop;
use winit::window::Window;

mod renderer;

struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
}

/// Everything that exists once there is a window, created together in
/// `resumed` and so present or absent together.
struct Graphics {
    window: Arc<Window>,
    gpu: GpuContext,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

impl Graphics {
    /// The GPU, and the fractal's resources egui holds for its paint callback.
    fn gpu_and_fractal(&mut self) -> (&GpuContext, &mut FractalResources) {
        let resources = self
            .egui_renderer
            .callback_resources
            .get_mut::<FractalResources>()
            .expect("inserted in resumed");
        (&self.gpu, resources)
    }
}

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

struct App {
    mandelbrot: Mandelbrot,
    graphics: Option<Graphics>,
    egui_ctx: egui::Context,
    cpu_pixels: Vec<u8>,
    last_frame_key: Option<FrameKey>,
    gpu_rendering: bool,
    last_frame: Option<Instant>,
    fps: f64,
    show_ui: bool,
    flight: Option<Flight>,
    /// The rotation slider has moved since the reference was last re-placed.
    rotation_unsettled: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            mandelbrot: Mandelbrot::default(),
            graphics: None,
            egui_ctx: egui::Context::default(),
            cpu_pixels: Vec::new(),
            last_frame_key: None,
            gpu_rendering: true,
            last_frame: None,
            fps: 0.0,
            show_ui: true,
            flight: None,
            rotation_unsettled: false,
        }
    }
}

const MIN_WIDTH: u32 = 1280;
const MIN_HEIGHT: u32 = 720;

/// Zoom applied per frame, rather than per second: the flight is a benchmark,
/// so every machine walks the identical sequence of views and the score is how
/// long that takes rather than how far it got.
const FLIGHT_ZOOM_PER_FRAME: f64 = 0.96;

/// Samples per axis the steering looks at. Coarse on purpose — it runs on the
/// CPU every frame, and its job is only to say which way is downhill.
const FLIGHT_PROBE_GRID: usize = 24;

/// Stiffness of the camera's follow, in radians per frame.
///
/// The aim tracks the probe's target through a critically damped second-order
/// filter rather than the exponential average this used to use. Both converge,
/// and neither is a gain — an aim pulled a fixed fraction of the way towards the
/// centre instead never reaches the boundary at all, and the view sinks into the
/// interior of whatever component it started in and stops there. The difference
/// is what they do at a step: an exponential average is fastest at the instant
/// the target moves, which is exactly the jolt the eye reads as shake, while a
/// critically damped filter starts and stops at zero speed.
///
/// It cannot be slow. Zooming towards the aim pushes everything else outwards by
/// `1/0.96`, so a target the aim has not caught recedes by 4% of its offset every
/// frame; the closed loop has to beat that or the camera never arrives and sinks
/// into the interior it started over. 0.35 leaves the loop converging at 16% a
/// frame — a six-frame settle, against the 24 frames a zoom decade takes.
const FLIGHT_AIM_RESPONSE: f64 = 0.35;

/// Ceiling on how fast the aim may travel, in units of `zoom.x` per frame.
///
/// A backstop for the one thing the filter cannot smooth: a budget change
/// re-shuffles the whole score field at once, and the target can jump the width
/// of the patch. Comfortably above what the flight normally asks for — the aim
/// has to outrun a target receding at 4% of its offset per frame, at most 0.017
/// — so it binds only on those jumps.
const FLIGHT_AIM_SPEED: f64 = 0.03;

/// The pixel width the iteration budget is sized for, rather than the window's.
///
/// The budget is set from the pixel spacing, so reading it off the window would
/// make a wider one ask for more iterations and take a different path. Fixing it
/// is what lets two machines fly the same flight; it costs a little accuracy on
/// a window that is not 1920 wide, which the detail margin already covers.
const FLIGHT_REFERENCE_WIDTH: f64 = 1920.0;

/// Where f64 gives out: `zoom` and the δc basis derived from it are f64, and the
/// smallest normal is ~2.2e-308.
const FLIGHT_FLOOR: f64 = 1e-300;

/// An endless steered zoom, and the renderer's stress test.
///
/// Rather than aiming at a fixed coordinate, each frame steers towards whatever
/// the view's own escape counts say is most finely structured. That keeps the
/// view on the boundary of the set, which has Hausdorff dimension two — so there
/// is structure at every scale and the flight never runs out of it, the way a
/// self-similar Misiurewicz point or a minibrot nucleus both do. It also needs
/// no magic constant: no hard-coded coordinate can outlast its own digits.
///
/// Everything it drives climbs on its own: iteration counts, precision bits, BLA
/// rebuilds, and — because the centre keeps moving — the reference search, which
/// a fixed target never exercises at all.
///
/// The path is a function of the frame number and nothing else. It starts from
/// the default view, steers in units of `zoom.x`, and sizes its budget from a
/// fixed pixel width, so the window it is displayed in cannot alter it: the same
/// build flies the same route on every machine, and a run is the same run twice.
#[derive(Clone, Copy)]
struct Flight {
    started: Instant,
    frames: u64,
    /// Where the camera is aiming, as an offset from the view centre in units of
    /// `zoom.x`. Zooming towards it leaves it in place on screen and shrinks the
    /// offset and `zoom.x` by the same factor, so the number is unchanged from
    /// one frame to the next without needing to be re-derived.
    aim: Complex64,
    /// The aim's velocity, in the same units per frame. Carried because the
    /// follow is second-order: a filter with no memory of its own motion cannot
    /// arrive anywhere smoothly.
    velocity: Complex64,
    /// Last probe, for the panel readout.
    deepest: usize,
    capped: f64,
}

impl Flight {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            frames: 0,
            aim: Complex64::ZERO,
            velocity: Complex64::ZERO,
            deepest: 0,
            capped: 0.0,
        }
    }

    /// One step: look at the view, aim at the structure in it, zoom, and size the
    /// iteration budget to what the new view will need. Returns false once the
    /// view has gone as deep as f64 reaches.
    ///
    /// Reads nothing about the window — not its size, not its aspect — so the
    /// same frame number is the same view on every machine, which is the whole
    /// point of a benchmark.
    fn advance(&mut self, mandelbrot: &mut Mandelbrot) -> bool {
        let probe = mandelbrot.probe(FLIGHT_PROBE_GRID, (self.aim.re, self.aim.im));
        self.frames += 1;

        let Some(probe) = probe else {
            // Nothing escaping anywhere in the frame: the camera has sunk inside a
            // component, where there is no signal to steer by and no iteration
            // count that would produce one. Back out until structure reappears —
            // recovering beats both stopping and zooming blindly into black.
            self.deepest = 0;
            self.capped = 1.0;
            self.aim = Complex64::ZERO;
            self.velocity = Complex64::ZERO;
            mandelbrot.zoom_toward_offset((0.0, 0.0), 1.0 / FLIGHT_ZOOM_PER_FRAME);
            return true;
        };

        self.deepest = probe.deep;
        self.capped = probe.capped;

        // Critically damped: `v += ω²·(target - x) - 2ω·v`, the discrete form of
        // a spring with its damping set exactly at the value that reaches the
        // target in the least time without crossing it. No overshoot means no
        // ringing, and ringing at a steering rate is the shake.
        let focus = Complex64::new(probe.focus.0, probe.focus.1);
        self.velocity += (focus - self.aim) * (FLIGHT_AIM_RESPONSE * FLIGHT_AIM_RESPONSE)
            - self.velocity * (2.0 * FLIGHT_AIM_RESPONSE);
        let speed = self.velocity.norm();
        if speed > FLIGHT_AIM_SPEED {
            self.velocity *= FLIGHT_AIM_SPEED / speed;
        }
        self.aim += self.velocity;

        let zoom = mandelbrot.zoom.x;
        mandelbrot.zoom_toward_offset((self.aim.re * zoom, self.aim.im * zoom), FLIGHT_ZOOM_PER_FRAME);
        mandelbrot.max_iterations = mandelbrot.suggested_max_iterations(FLIGHT_REFERENCE_WIDTH);

        mandelbrot.zoom.x > FLIGHT_FLOOR
    }
}

/// A CPU render of `mandelbrot` at its own resolution, as RGBA bytes.
fn render_cpu(mandelbrot: &Mandelbrot) -> Vec<u8> {
    let mut pixels = vec![0u8; mandelbrot.width * mandelbrot.height * 4];
    mandelbrot.render(&mut pixels);
    pixels
}

/// Saves `pixels`, a render of `mandelbrot` at its own resolution, as a PNG.
fn save_png(path: &str, mandelbrot: &Mandelbrot, pixels: Vec<u8>) {
    image::RgbaImage::from_raw(mandelbrot.width as u32, mandelbrot.height as u32, pixels)
        .expect("a render fills its buffer")
        .save(path)
        .unwrap_or_else(|e| panic!("Failed to write {path}: {e}"));
}

impl App {
    /// Starts the flight from the default view, so a run is reproducible: the
    /// steering is a function of the render state alone.
    fn start_flight(&mut self) {
        self.mandelbrot.reset_view();
        self.mandelbrot.max_iterations = Mandelbrot::default().max_iterations;
        self.flight = Some(Flight::new());
    }

    fn debug_dump(&mut self) {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let dir = &format!("debug_dump_{timestamp}");
        std::fs::create_dir_all(dir).unwrap();

        let json = serde_json::to_string_pretty(&self.mandelbrot).unwrap();
        std::fs::write(format!("{dir}/state.json"), &json).unwrap();

        // At the fractal viewport's size, which the panel keeps the state at.
        save_png(
            &format!("{dir}/cpu_render.png"),
            &self.mandelbrot,
            render_cpu(&self.mandelbrot),
        );
        if let Some(graphics) = &mut self.graphics {
            let (gpu, resources) = graphics.gpu_and_fractal();
            let pixels = resources
                .renderer
                .render_to_image(&gpu.device, &gpu.queue, &self.mandelbrot);
            save_png(&format!("{dir}/gpu_render.png"), &self.mandelbrot, pixels);
        }

        eprintln!("Debug dump saved to {dir}/");
    }

    fn run_egui(&mut self) -> egui::FullOutput {
        let raw_input = {
            let graphics = self.graphics.as_mut().expect("only called with a window");
            graphics.egui_state.take_egui_input(&graphics.window)
        };

        let mut do_debug_dump = false;
        let mut do_reset = false;
        let mut toggle_flight = false;

        let egui_ctx = self.egui_ctx.clone();
        let output = egui_ctx.run_ui(raw_input, |root_ui| {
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
                        let palette_names: Vec<&str> =
                            self.mandelbrot.palettes().iter().map(|(n, _)| n.as_str()).collect();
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
                            do_debug_dump = true;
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
                    // which spreads scroll across frames, causing perturbation jitter)
                    let raw_scroll: f64 = if response.hovered() {
                        ui.input(|i| {
                            i.events
                                .iter()
                                .map(|e| match e {
                                    egui::Event::MouseWheel { delta, .. } => delta.y as f64,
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
        });

        if do_debug_dump {
            self.debug_dump();
        }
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

        output
    }

    /// Prepares this frame of the fractal for [`FractalCallback::prepare`] to
    /// draw, after egui has applied this frame's input. Re-renders only when
    /// the [`FrameKey`] changed: on the CPU path a render is the whole cost.
    fn prepare_fractal(&mut self) {
        self.mandelbrot.update_perturbation_state();

        let (gpu, resources) = self
            .graphics
            .as_mut()
            .expect("only called with a window")
            .gpu_and_fractal();
        resources.renderer.sync(&gpu.device, &gpu.queue, &self.mandelbrot);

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

        // Reclaim last frame's buffer so the two ping-pong.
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
}

/// The adapter both entry points render with, and a device on it. `surface`,
/// when there is a window, is one the adapter has to be able to present to.
fn request_device(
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

impl ApplicationHandler for App {
    /// `WaitUntil` deadlines set below are egui asking to repaint (animations,
    /// tooltip delays, text cursor blink); turn them back into a redraw.
    fn new_events(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::ResumeTimeReached { .. })
            && let Some(graphics) = &self.graphics
        {
            graphics.window.request_redraw();
        }
    }

    fn resumed(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        let size = LogicalSize::new(MIN_WIDTH as f64, MIN_HEIGHT as f64);
        let window = match event_loop.create_window(
            Window::default_attributes()
                .with_title("rsfractal")
                .with_min_inner_size(size),
        ) {
            Ok(w) => Arc::new(w),
            Err(_) => {
                event_loop.exit();
                return;
            }
        };

        let window_size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone()).unwrap();
        let (adapter, device, queue) = request_device(&instance, Some(&surface));

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: window_size.width.max(1),
            height: window_size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let fractal_renderer = MandelbrotRenderer::new(&device, &queue, &self.mandelbrot, surface_format);

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let mut egui_renderer = egui_wgpu::Renderer::new(&device, surface_format, Default::default());

        egui_renderer.callback_resources.insert(FractalResources {
            renderer: fractal_renderer,
            frame: None,
            needs_render: true,
        });

        window.request_redraw();
        self.graphics = Some(Graphics {
            window,
            gpu: GpuContext {
                device,
                queue,
                surface,
                surface_config,
            },
            egui_state,
            egui_renderer,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        // Feed events to egui (skip RedrawRequested to avoid infinite repaint loop)
        if !matches!(event, WindowEvent::RedrawRequested)
            && let Some(graphics) = &mut self.graphics
        {
            let response = graphics.egui_state.on_window_event(&graphics.window, &event);
            let is_cursor_move = matches!(event, WindowEvent::CursorMoved { .. });
            if response.repaint
                && (!is_cursor_move || self.egui_ctx.is_pointer_over_egui() || self.egui_ctx.egui_is_using_pointer())
            {
                graphics.window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(graphics) = &mut self.graphics {
                    let gpu = &mut graphics.gpu;
                    gpu.surface_config.width = size.width.max(1);
                    gpu.surface_config.height = size.height.max(1);
                    gpu.surface.configure(&gpu.device, &gpu.surface_config);
                    graphics.window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    winit::event::KeyEvent {
                        physical_key: winit::keyboard::PhysicalKey::Code(key),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match key {
                winit::keyboard::KeyCode::Escape => event_loop.exit(),
                winit::keyboard::KeyCode::KeyH => {
                    self.show_ui = !self.show_ui;
                    if let Some(graphics) = &self.graphics {
                        graphics.window.request_redraw();
                    }
                }
                _ => (),
            },
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                if let Some(last) = self.last_frame {
                    let dt = now.duration_since(last).as_secs_f64();
                    if dt > 0.0 {
                        self.fps = 1.0 / dt;
                    }
                }
                self.last_frame = Some(now);

                // Before egui, so the panel's readouts describe the frame it is
                // about to trigger, and while the perturbation state still
                // matches the view the probe is sampling.
                if let Some(mut flight) = self.flight {
                    let alive = flight.advance(&mut self.mandelbrot);
                    self.flight = alive.then_some(flight);
                }

                if self.graphics.is_none() {
                    return;
                }

                // Run egui FIRST (processes scroll/drag input, modifies mandelbrot state)
                let full_output = self.run_egui();
                let repaint_delay = full_output
                    .viewport_output
                    .get(&egui::ViewportId::ROOT)
                    .map(|v| v.repaint_delay)
                    .unwrap_or(std::time::Duration::MAX);

                // Update perturbation and coloring AFTER egui has applied zoom/pan/settings
                self.prepare_fractal();

                let graphics = self.graphics.as_mut().expect("checked above");
                let (window, gpu) = (&graphics.window, &graphics.gpu);
                graphics
                    .egui_state
                    .handle_platform_output(window, full_output.platform_output);
                let paint_jobs = self
                    .egui_ctx
                    .tessellate(full_output.shapes, full_output.pixels_per_point);

                let egui_renderer = &mut graphics.egui_renderer;
                // `TexturesDelta` asserts on drop that every delta was applied, so drain it.
                let mut textures_delta = full_output.textures_delta;
                for (id, deltas) in textures_delta.set.drain() {
                    for delta in deltas {
                        egui_renderer.update_texture(&gpu.device, &gpu.queue, id, &delta);
                    }
                }

                let screen_descriptor = egui_wgpu::ScreenDescriptor {
                    size_in_pixels: [gpu.surface_config.width, gpu.surface_config.height],
                    pixels_per_point: window.scale_factor() as f32,
                };

                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                // Calls FractalCallback::prepare(), rendering the fractal offscreen
                let extra_cmds = egui_renderer.update_buffers(
                    &gpu.device,
                    &gpu.queue,
                    &mut encoder,
                    &paint_jobs,
                    &screen_descriptor,
                );

                // egui's contract: the command buffers `update_buffers` collects from
                // callback `prepare()`s run before the pass that consumes them.
                let mut commands = extra_cmds;

                let surface_texture = match gpu.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
                    _ => None,
                };
                if let Some(surface_texture) = &surface_texture {
                    let surface_view = surface_texture
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor::default());

                    {
                        let mut rpass = encoder
                            .begin_render_pass(&wgpu::RenderPassDescriptor {
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: &surface_view,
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
                        // Calls FractalCallback::paint(), blitting the fractal under the widgets
                        egui_renderer.render(&mut rpass, &paint_jobs, &screen_descriptor);
                    }
                }

                // Submitted even when there was no frame to present, so queued writes
                // (egui's staging belt) are flushed instead of growing unbounded.
                commands.push(encoder.finish());
                gpu.queue.submit(commands);
                if let Some(surface_texture) = surface_texture {
                    gpu.queue.present(surface_texture);
                }

                // Freed after painting: this frame's paint jobs may still reference them.
                for id in textures_delta.free.drain() {
                    egui_renderer.free_texture(&id);
                }

                if self.flight.is_some() || repaint_delay.is_zero() {
                    window.request_redraw();
                } else if let Some(deadline) = Instant::now().checked_add(repaint_delay) {
                    event_loop.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(deadline));
                } else {
                    event_loop.set_control_flow(winit::event_loop::ControlFlow::Wait);
                }
            }
            _ => (),
        }
    }
}

fn main() -> Result<()> {
    // Headless re-render mode — runs where no event loop can be created at all.
    if let Some(arg) = std::env::args().nth(1) {
        return rerender_dump(&arg);
    }

    let event_loop = EventLoop::new()?;
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}

fn wgpu_block_on<F: std::future::Future>(f: F) -> F::Output {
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

fn rerender_dump(arg: &str) -> Result<()> {
    let (dir, state_path) = if arg.ends_with(".json") {
        (
            std::path::Path::new(arg)
                .parent()
                .unwrap()
                .to_str()
                .unwrap()
                .to_string(),
            arg.to_string(),
        )
    } else {
        (arg.to_string(), format!("{arg}/state.json"))
    };
    let json = std::fs::read_to_string(&state_path).unwrap_or_else(|e| panic!("Failed to read {state_path}: {e}"));
    let mut mandelbrot = Mandelbrot::load_state(&json).unwrap_or_else(|e| panic!("Failed to parse {state_path}: {e}"));

    eprintln!(
        "Re-rendering {dir}/ at {}x{}, max_iter={}",
        mandelbrot.width, mandelbrot.height, mandelbrot.max_iterations
    );

    let t = std::time::Instant::now();
    mandelbrot.update_perturbation_state();
    let cpu = render_cpu(&mandelbrot);
    eprintln!("  CPU: {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    save_png(&format!("{dir}/cpu_render.png"), &mandelbrot, cpu);

    let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
    // No window, so no surface format: the blit is never drawn here.
    let mut renderer = MandelbrotRenderer::new(&device, &queue, &mandelbrot, wgpu::TextureFormat::Rgba8UnormSrgb);

    let t = std::time::Instant::now();
    let gpu = renderer.render_to_image(&device, &queue, &mandelbrot);
    eprintln!(
        "  GPU: {:.1}ms (perturbation={})",
        t.elapsed().as_secs_f64() * 1000.0,
        mandelbrot.perturbation_active
    );
    save_png(&format!("{dir}/gpu_render.png"), &mandelbrot, gpu);

    eprintln!("Done. Images written to {dir}/");
    Ok(())
}
