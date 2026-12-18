//! The window: winit's event loop, the surface, and presenting. Everything a
//! frame does short of that is the [`Viewer`]'s, which runs without a window.

use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use egui_wgpu::wgpu;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, StartCause, WindowEvent};
use winit::event_loop::EventLoop;
use winit::window::Window;

mod flight;
mod headless;
mod renderer;
mod viewer;

use viewer::Viewer;

const MIN_WIDTH: u32 = 1280;
const MIN_HEIGHT: u32 = 720;

struct GpuContext {
    /// Kept to recreate the surface if it is lost.
    instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
}

/// What asking the surface for the next frame came to.
enum Acquired {
    /// A frame to draw into. `stale` when it no longer matches the surface, which
    /// wants configuring again once it is presented.
    Frame { texture: wgpu::SurfaceTexture, stale: bool },
    /// No frame, but the surface is back in step: draw again straight away.
    Retry,
    /// No frame, and nothing to gain by asking again before something changes —
    /// the window is hidden, say.
    Skip,
}

impl GpuContext {
    fn configure(&self) {
        self.surface.configure(&self.device, &self.surface_config);
    }

    /// The next frame to draw into. A surface that has fallen out of step is
    /// brought back — configured again when outdated, recreated when lost — so
    /// the frame after can draw, where silently skipping would leave the window
    /// frozen until something else reconfigured it.
    fn acquire(&mut self, window: &Arc<Window>) -> Acquired {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => Acquired::Frame { texture, stale: false },
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Acquired::Frame { texture, stale: true },
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.configure();
                Acquired::Retry
            }
            wgpu::CurrentSurfaceTexture::Lost => match self.instance.create_surface(window.clone()) {
                Ok(surface) => {
                    self.surface = surface;
                    self.configure();
                    Acquired::Retry
                }
                Err(e) => {
                    eprintln!("Could not recreate the lost surface: {e}");
                    Acquired::Skip
                }
            },
            wgpu::CurrentSurfaceTexture::Timeout => Acquired::Retry,
            _ => Acquired::Skip,
        }
    }
}

/// Everything that exists once there is a window, created together in
/// `resumed` and so present or absent together.
struct Graphics {
    window: Arc<Window>,
    gpu: GpuContext,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

#[derive(Default)]
struct App {
    viewer: Viewer,
    graphics: Option<Graphics>,
    egui_ctx: egui::Context,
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
        let (adapter, device, queue) = headless::request_device(&instance, Some(&surface));

        // A linear surface, which is what egui draws into correctly; at an sRGB
        // one it warns and blends its widgets in the wrong space. The blit
        // encodes the fractal to sRGB on the way in.
        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| !f.is_srgb())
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

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = renderer::egui_renderer(&device, &queue, &self.viewer.mandelbrot, surface_format);

        window.request_redraw();
        self.graphics = Some(Graphics {
            window,
            gpu: GpuContext {
                instance,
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
        let Some(graphics) = &mut self.graphics else {
            return;
        };

        // Feed events to egui (skip RedrawRequested to avoid infinite repaint loop)
        let mut egui_consumed = false;
        if !matches!(event, WindowEvent::RedrawRequested) {
            let response = graphics.egui_state.on_window_event(&graphics.window, &event);
            egui_consumed = response.consumed;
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
                let gpu = &mut graphics.gpu;
                gpu.surface_config.width = size.width.max(1);
                gpu.surface_config.height = size.height.max(1);
                gpu.configure();
                graphics.window.request_redraw();
            }
            WindowEvent::Occluded(false) => {
                // Frames were skipped while hidden; draw one now it shows again.
                graphics.window.request_redraw();
            }
            // Only keys egui left alone: Escape cancels an edit in a text field,
            // and H is a letter typed into one, before either is a shortcut.
            WindowEvent::KeyboardInput {
                event:
                    winit::event::KeyEvent {
                        physical_key: winit::keyboard::PhysicalKey::Code(key),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } if !egui_consumed => {
                if self.viewer.on_key(key) {
                    event_loop.exit();
                } else {
                    graphics.window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                let raw_input = graphics.egui_state.take_egui_input(&graphics.window);
                let screen = egui_wgpu::ScreenDescriptor {
                    size_in_pixels: [graphics.gpu.surface_config.width, graphics.gpu.surface_config.height],
                    pixels_per_point: graphics.window.scale_factor() as f32,
                };
                let mut frame = self.viewer.begin_frame(
                    &self.egui_ctx,
                    raw_input,
                    &graphics.gpu.device,
                    &graphics.gpu.queue,
                    &mut graphics.egui_renderer,
                    screen,
                );
                graphics
                    .egui_state
                    .handle_platform_output(&graphics.window, std::mem::take(&mut frame.platform_output));
                let repaint_delay = frame.repaint_delay;

                // Acquired only now, after the frame's CPU work, so that work is
                // not held up waiting for the surface.
                let (surface_texture, stale, retry) = match graphics.gpu.acquire(&graphics.window) {
                    Acquired::Frame { texture, stale } => (Some(texture), stale, false),
                    Acquired::Retry => (None, false, true),
                    Acquired::Skip => (None, false, false),
                };
                let view = surface_texture
                    .as_ref()
                    .map(|t| t.texture.create_view(&Default::default()));
                frame.finish(&graphics.gpu.queue, &mut graphics.egui_renderer, view.as_ref());
                if let Some(surface_texture) = surface_texture {
                    graphics.gpu.queue.present(surface_texture);
                }
                // A stale frame is still drawn; the surface is configured again
                // after it is presented, and a frame is drawn again in either case.
                if stale {
                    graphics.gpu.configure();
                }

                if self.viewer.flight.is_some() || repaint_delay.is_zero() || stale || retry {
                    graphics.window.request_redraw();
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
        return headless::rerender_dump(&arg);
    }

    let event_loop = EventLoop::new()?;
    let mut app = App::default();
    event_loop.run_app(&mut app)?;
    Ok(())
}
