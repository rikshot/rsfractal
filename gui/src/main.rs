#![recursion_limit = "256"]

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use renderer::{FractalCallback, FractalResources, FrameRenderParams, MandelbrotRenderer};
use rsfractal_mandelbrot::mandelbrot::{Coloring, Mandelbrot, Rendering};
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

struct App {
    mandelbrot: Mandelbrot,
    gpu: Option<GpuContext>,
    window: Option<Arc<Window>>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    egui_renderer: Option<egui_wgpu::Renderer>,
    fractal_logical_size: (u32, u32),
    cpu_pixels: Vec<u8>,
    last_render_hash: u64,
    gpu_rendering: bool,
    last_frame: Option<Instant>,
    fps: f64,
    show_ui: bool,
}

impl Default for App {
    fn default() -> Self {
        Self {
            mandelbrot: Mandelbrot::default(),
            gpu: None,
            window: None,
            egui_ctx: egui::Context::default(),
            egui_state: None,
            egui_renderer: None,
            fractal_logical_size: (1280, 720),
            cpu_pixels: Vec::new(),
            last_render_hash: 0,
            gpu_rendering: true,
            last_frame: None,
            fps: 0.0,
            show_ui: true,
        }
    }
}

const MIN_WIDTH: u32 = 1280;
const MIN_HEIGHT: u32 = 720;

impl App {
    fn render_state_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.mandelbrot.position.x.to_bits().hash(&mut h);
        self.mandelbrot.position.y.to_bits().hash(&mut h);
        self.mandelbrot.zoom.x.to_bits().hash(&mut h);
        self.mandelbrot.max_iterations.hash(&mut h);
        self.mandelbrot.exponent.to_bits().hash(&mut h);
        std::mem::discriminant(&self.mandelbrot.coloring).hash(&mut h);
        std::mem::discriminant(&self.mandelbrot.rendering).hash(&mut h);
        self.mandelbrot.selected_palette.hash(&mut h);
        self.gpu_rendering.hash(&mut h);
        self.show_ui.hash(&mut h);
        self.fractal_logical_size.hash(&mut h);
        h.finish()
    }

    fn fractal_resources(&self) -> Option<&FractalResources> {
        self.egui_renderer
            .as_ref()
            .and_then(|r| r.callback_resources.get::<FractalResources>())
    }

    fn debug_dump(&mut self) {
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let dir = format!("debug_dump_{timestamp}");
        self.debug_dump_to(&dir);
    }

    fn debug_dump_to(&mut self, dir: &str) {
        std::fs::create_dir_all(dir).unwrap();

        let json = serde_json::to_string_pretty(&self.mandelbrot).unwrap();
        std::fs::write(format!("{dir}/state.json"), &json).unwrap();

        // Use the fractal viewport size (CentralPanel), not the full window
        let (width, height) = (self.fractal_logical_size.0.max(1), self.fractal_logical_size.1.max(1));

        let saved_size = (self.mandelbrot.width, self.mandelbrot.height);
        self.mandelbrot.set_resolution(width as usize, height as usize);
        let mut cpu_buf = vec![0u8; (width * height * 4) as usize];
        self.mandelbrot.render(&mut cpu_buf);
        self.mandelbrot.set_resolution(saved_size.0, saved_size.1);

        let img = image::RgbaImage::from_raw(width, height, cpu_buf).unwrap();
        img.save(format!("{dir}/cpu_render.png")).unwrap();

        if let (Some(gpu), Some(resources)) = (&self.gpu, self.fractal_resources()) {
            let gpu_buf = resources.renderer.render_to_image(
                &gpu.device,
                &gpu.queue,
                &self.mandelbrot,
                width,
                height,
                self.mandelbrot.perturbation_active,
            );
            let img = image::RgbaImage::from_raw(width, height, gpu_buf).unwrap();
            img.save(format!("{dir}/gpu_render.png")).unwrap();
        }

        eprintln!("Debug dump saved to {dir}/");
    }

    fn run_egui(&mut self, window: &Window) -> egui::FullOutput {
        let egui_state = self.egui_state.as_mut().unwrap();
        let raw_input = egui_state.take_egui_input(window);

        let mut do_debug_dump = false;
        let mut do_reset = false;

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
                            egui::Slider::new(&mut log_iter, 4..=16)
                                .step_by(1.0)
                                .text("Max Iterations"),
                        )
                        .changed()
                    {
                        self.mandelbrot.max_iterations = 1 << log_iter;
                        self.mandelbrot.perturbation_dirty = true;
                    }
                    ui.label(format!("  = {}", self.mandelbrot.max_iterations));

                    ui.separator();

                    ui.label(format!(
                        "Position: ({:.6}, {:.6})",
                        self.mandelbrot.position.x, self.mandelbrot.position.y
                    ));
                    ui.label(format!("Zoom: {:.2e}", self.mandelbrot.zoom.x));

                    if self.mandelbrot.perturbation_active {
                        ui.colored_label(egui::Color32::LIGHT_GREEN, "Perturbation: active");
                        if let Some(orbit) = &self.mandelbrot.reference_orbit {
                            ui.label(format!("  Orbit: {} iters", orbit.escape_iteration));
                            if let Some(sa) = &orbit.sa_coefficients {
                                ui.label(format!("  SA skip: {}", sa.skip_iterations));
                            }
                        }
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

                    // Sync mandelbrot dimensions and zoom.y to the actual viewport
                    // so all coordinate mappings are consistent.
                    let vp_w = (available.x as usize).max(1);
                    let vp_h = (available.y as usize).max(1);
                    if self.mandelbrot.width != vp_w || self.mandelbrot.height != vp_h {
                        self.mandelbrot.set_resolution(vp_w, vp_h);
                    }
                    self.mandelbrot.zoom.y = self.mandelbrot.zoom.x * (vp_h as f64 / vp_w as f64);

                    if response.dragged() {
                        let delta = response.drag_delta();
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
                        let zoom_factor = f64::powf(0.997, raw_scroll);

                        if let Some(pos) = response.hover_pos() {
                            let size = rect.size();
                            let cx = (pos.x - rect.left()) as f64 / size.x as f64;
                            let cy = (pos.y - rect.top()) as f64 / size.y as f64;

                            self.mandelbrot.zoom_hp(cx, cy, zoom_factor);

                            let pos_re = self.mandelbrot.position.x as f64;
                            let pos_im = self.mandelbrot.position.y as f64;
                            let zoom_re = self.mandelbrot.zoom.x;
                            let zoom_im = self.mandelbrot.zoom.y;

                            let target_re = pos_re + (2.0 * cx - 1.0) * zoom_re;
                            let target_im = pos_im + (2.0 * cy - 1.0) * zoom_im;

                            self.mandelbrot.zoom.x = zoom_re * zoom_factor;
                            self.mandelbrot.zoom.y = zoom_im * zoom_factor;
                            self.mandelbrot.position.x = (target_re + (pos_re - target_re) * zoom_factor) as f32;
                            self.mandelbrot.position.y = (target_im + (pos_im - target_im) * zoom_factor) as f32;

                            if let Some(hp) = &self.mandelbrot.high_precision_position {
                                let [x, y] = rsfractal_mandelbrot::perturbation::to_f64_parts(hp);
                                (self.mandelbrot.position.x, self.mandelbrot.position.y) = (x as f32, y as f32);
                            }
                        }
                    }

                    self.fractal_logical_size = (rect.width() as u32, rect.height() as u32);

                    ui.painter()
                        .add(egui_wgpu::Callback::new_paint_callback(rect, FractalCallback));
                });
        });

        if do_debug_dump {
            self.debug_dump();
        }
        if do_reset {
            let defaults = Mandelbrot::default();
            self.mandelbrot.position = defaults.position;
            self.mandelbrot.zoom = defaults.zoom;
            self.mandelbrot.high_precision_position = None;
            self.mandelbrot.reference_point = None;
            self.mandelbrot.perturbation_dirty = true;
        }

        output
    }
}

impl ApplicationHandler for App {
    /// `WaitUntil` deadlines set below are egui asking to repaint (animations,
    /// tooltip delays, text cursor blink); turn them back into a redraw.
    fn new_events(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::ResumeTimeReached { .. })
            && let Some(window) = &self.window
        {
            window.request_redraw();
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
        let adapter = wgpu_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("No GPU adapter found");

        let (device, queue) =
            wgpu_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("Failed to create device");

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
            frame_params: None,
            needs_render: true,
        });

        self.egui_state = Some(egui_state);
        self.egui_renderer = Some(egui_renderer);
        self.gpu = Some(GpuContext {
            device,
            queue,
            surface,
            surface_config,
        });
        self.window = Some(window);
        self.window.as_ref().unwrap().request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        // Feed events to egui (skip RedrawRequested to avoid infinite repaint loop)
        if !matches!(event, WindowEvent::RedrawRequested)
            && let Some(egui_state) = &mut self.egui_state
            && let Some(window) = &self.window
        {
            let response = egui_state.on_window_event(window, &event);
            let is_cursor_move = matches!(event, WindowEvent::CursorMoved { .. });
            if response.repaint
                && (!is_cursor_move || self.egui_ctx.is_pointer_over_egui() || self.egui_ctx.egui_is_using_pointer())
            {
                window.request_redraw();
            }
        }

        let prev_coloring = self.mandelbrot.coloring;
        let prev_palette = self.mandelbrot.selected_palette;

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.gpu {
                    gpu.surface_config.width = size.width.max(1);
                    gpu.surface_config.height = size.height.max(1);
                    gpu.surface.configure(&gpu.device, &gpu.surface_config);
                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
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
                    if let Some(window) = &self.window {
                        window.request_redraw();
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

                if self.gpu.is_none() || self.window.is_none() || self.egui_renderer.is_none() {
                    return;
                }

                // Run egui FIRST (processes scroll/drag input, modifies mandelbrot state)
                let window = self.window.clone().unwrap();
                let full_output = self.run_egui(&window);
                let repaint_delay = full_output
                    .viewport_output
                    .get(&egui::ViewportId::ROOT)
                    .map(|v| v.repaint_delay)
                    .unwrap_or(std::time::Duration::MAX);

                // Update perturbation and coloring AFTER egui has applied zoom/pan/settings
                {
                    let was_dirty = self.mandelbrot.perturbation_dirty;
                    let was_active = self.mandelbrot.perturbation_active;
                    self.mandelbrot.update_perturbation_state();

                    let coloring_changed =
                        self.mandelbrot.coloring != prev_coloring || self.mandelbrot.selected_palette != prev_palette;

                    let current_hash = self.render_state_hash();

                    let gpu = self.gpu.as_ref().unwrap();
                    let egui_renderer = self.egui_renderer.as_mut().unwrap();
                    let resources = egui_renderer.callback_resources.get_mut::<FractalResources>().unwrap();

                    if self.mandelbrot.perturbation_active
                        && (!was_active || was_dirty)
                        && let Some(orbit) = &self.mandelbrot.reference_orbit
                    {
                        resources.renderer.update_perturbation(&gpu.device, orbit);
                    }

                    if coloring_changed {
                        resources
                            .renderer
                            .update_coloring(&gpu.device, &gpu.queue, &self.mandelbrot);
                    }

                    let state_changed = current_hash != self.last_render_hash || resources.frame_params.is_none();

                    // Reclaim last frame's buffer so the two ping-pong; safe because
                    // frame_params is replaced wholesale whenever state changed.
                    if state_changed
                        && let Some(previous) = resources.frame_params.as_mut().and_then(|p| p.cpu_pixels.take())
                    {
                        self.cpu_pixels = previous;
                    }

                    // After the perturbation update, which sets reference_offset. Gated like
                    // the GPU path, or every egui repaint would force a full CPU render.
                    let cpu_pixels = if !self.gpu_rendering && state_changed {
                        let (lw, lh) = self.fractal_logical_size;
                        let w = (lw as usize).max(1);
                        let h = (lh as usize).max(1);
                        if self.mandelbrot.width != w || self.mandelbrot.height != h {
                            self.mandelbrot.set_resolution(w, h);
                        }
                        let mut buffer = std::mem::take(&mut self.cpu_pixels);
                        buffer.resize(w * h * 4, 0);
                        self.mandelbrot.render(&mut buffer);
                        Some(buffer)
                    } else {
                        None
                    };

                    if state_changed {
                        self.last_render_hash = current_hash;
                        let (lw, lh) = self.fractal_logical_size;
                        resources.frame_params = Some(FrameRenderParams::from_mandelbrot(
                            &self.mandelbrot,
                            self.gpu_rendering,
                            lw,
                            lh,
                            cpu_pixels,
                        ));
                        resources.needs_render = true;
                    }
                }

                let gpu = self.gpu.as_ref().unwrap();
                let egui_state = self.egui_state.as_mut().unwrap();
                egui_state.handle_platform_output(&window, full_output.platform_output);
                let paint_jobs = self
                    .egui_ctx
                    .tessellate(full_output.shapes, full_output.pixels_per_point);

                let egui_renderer = self.egui_renderer.as_mut().unwrap();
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

                if repaint_delay.is_zero() {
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

    let width = mandelbrot.width as u32;
    let height = mandelbrot.height as u32;
    eprintln!(
        "Re-rendering {dir}/ at {width}x{height}, max_iter={}",
        mandelbrot.max_iterations
    );

    let t = std::time::Instant::now();
    mandelbrot.reference_point = None;
    mandelbrot.perturbation_dirty = true;
    mandelbrot.update_perturbation_state();
    let mut cpu_buf = vec![0u8; (width * height * 4) as usize];
    mandelbrot.render(&mut cpu_buf);
    eprintln!("  CPU: {:.1}ms", t.elapsed().as_secs_f64() * 1000.0);
    image::RgbaImage::from_raw(width, height, cpu_buf)
        .unwrap()
        .save(format!("{dir}/cpu_render.png"))
        .unwrap();

    let instance = wgpu::Instance::default();
    let adapter = wgpu_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .expect("No GPU adapter");
    let (device, queue) =
        wgpu_block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("Failed to create device");

    let texture_format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let mut renderer = MandelbrotRenderer::new(&device, &queue, &mandelbrot, texture_format);

    if mandelbrot.perturbation_active
        && let Some(orbit) = &mandelbrot.reference_orbit
    {
        renderer.update_perturbation(&device, orbit);
    }

    let t = std::time::Instant::now();
    let gpu_buf = renderer.render_to_image(
        &device,
        &queue,
        &mandelbrot,
        width,
        height,
        mandelbrot.perturbation_active,
    );
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    eprintln!(
        "  GPU: {:.1}ms (perturbation={})",
        t.elapsed().as_secs_f64() * 1000.0,
        mandelbrot.perturbation_active
    );

    image::RgbaImage::from_raw(width, height, gpu_buf)
        .unwrap()
        .save(format!("{dir}/gpu_render.png"))
        .unwrap();

    eprintln!("Done. Images written to {dir}/");
    Ok(())
}
