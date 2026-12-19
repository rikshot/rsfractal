//! The window: winit's event loop, the surface, and presenting. Everything a
//! frame does short of that is the [`Viewer`]'s, which runs without a window.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use egui_wgpu::wgpu;
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{ElementState, StartCause, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::window::Window;

mod bench;
mod flight;
mod headless;
mod renderer;
mod viewer;

use renderer::FractalResources;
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

        let surface_config = surface_config(
            &surface.get_capabilities(&adapter),
            window_size,
            device.limits().max_texture_dimension_2d,
        );
        surface.configure(&device, &surface_config);

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let mut egui_renderer =
            renderer::egui_renderer(&device, &queue, &self.viewer.mandelbrot, surface_config.format);
        // Built while the window opens and the first views are looked at, so
        // that turning on the shading or the stripes does not stall a frame.
        FractalResources::of(&mut egui_renderer).renderer.precompile();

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
            if wants_redraw(response.repaint, is_cursor_move, || {
                self.egui_ctx.is_pointer_over_egui() || self.egui_ctx.egui_is_using_pointer()
            }) {
                graphics.window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                let gpu = &mut graphics.gpu;
                (gpu.surface_config.width, gpu.surface_config.height) =
                    surface_size(size, gpu.device.limits().max_texture_dimension_2d);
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

                match after_frame(
                    self.viewer.flight.is_some(),
                    repaint_delay,
                    stale || retry,
                    Instant::now(),
                ) {
                    Some(control_flow) => event_loop.set_control_flow(control_flow),
                    None => graphics.window.request_redraw(),
                }
            }
            _ => (),
        }
    }
}

/// The surface's configuration, for a window of `size` on a surface that can
/// do `caps`: presented in step with the display, at most two frames ahead.
fn surface_config(
    caps: &wgpu::SurfaceCapabilities,
    size: PhysicalSize<u32>,
    max_side: u32,
) -> wgpu::SurfaceConfiguration {
    let (width, height) = surface_size(size, max_side);
    wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format: surface_format(&caps.formats),
        color_space: wgpu::SurfaceColorSpace::Auto,
        width,
        height,
        present_mode: wgpu::PresentMode::AutoVsync,
        alpha_mode: caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 2,
    }
}

/// A linear surface format, which is what egui draws into correctly; at an
/// sRGB one it warns and blends its widgets in the wrong space. The blit
/// encodes the fractal to sRGB on the way in. `formats` is the surface's, best
/// first, and never empty for a surface the adapter can present to.
fn surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    formats.iter().find(|f| !f.is_srgb()).copied().unwrap_or(formats[0])
}

/// The surface's size for a window of `size`. At least a pixel a side, which a
/// minimised window is not, and no larger than the device can make a texture:
/// a window past that shows the surface stretched, where configuring it at
/// the window's size would fail validation and panic.
fn surface_size(size: PhysicalSize<u32>, max_side: u32) -> (u32, u32) {
    (size.width.clamp(1, max_side), size.height.clamp(1, max_side))
}

/// Whether an event egui asked to repaint for is worth a frame. A cursor moving
/// over the fractal alone is not: egui asks on every move, and the frame would
/// be the same. `on_egui` is asked only for a cursor move.
fn wants_redraw(repaint: bool, is_cursor_move: bool, on_egui: impl FnOnce() -> bool) -> bool {
    repaint && (!is_cursor_move || on_egui())
}

/// What the event loop does once a frame is drawn: `None` to draw the next one
/// at once — for a flight, for egui asking for it, or for a surface that wants
/// another try, configured again after a stale frame or with no frame to give —
/// or else wait for egui's next repaint, or for an event if it wants none.
fn after_frame(flying: bool, repaint_delay: Duration, retry: bool, now: Instant) -> Option<ControlFlow> {
    if flying || repaint_delay.is_zero() || retry {
        None
    } else {
        Some(
            now.checked_add(repaint_delay)
                .map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        )
    }
}

/// What the command line asks for.
#[derive(Debug, PartialEq)]
enum Mode<'a> {
    Flight(&'a [String]),
    Bench(&'a [String]),
    Rerender(&'a [String]),
    Window,
}

/// The headless modes, which run where no event loop can be created at all, or
/// else the window.
fn mode(args: &[String]) -> Mode<'_> {
    match args.first().map(String::as_str) {
        Some("--flight") => Mode::Flight(&args[1..]),
        Some("--bench") => Mode::Bench(&args[1..]),
        Some(_) => Mode::Rerender(args),
        None => Mode::Window,
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match mode(&args) {
        Mode::Flight(args) => headless::fly(args),
        Mode::Bench(args) => bench::bench_states(args),
        Mode::Rerender(args) => headless::rerender(args),
        Mode::Window => {
            let event_loop = EventLoop::new()?;
            let mut app = App::default();
            event_loop.run_app(&mut app)?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::TextureFormat;

    #[test]
    fn the_surface_is_linear_when_it_can_be() {
        let formats = [
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba16Float,
        ];
        assert_eq!(surface_format(&formats), TextureFormat::Bgra8Unorm);
        // A surface that offers only sRGB gets its first.
        let srgb = [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb];
        assert_eq!(surface_format(&srgb), TextureFormat::Rgba8UnormSrgb);
    }

    #[test]
    fn the_surface_is_configured_from_what_it_can_do() {
        let caps = wgpu::SurfaceCapabilities {
            formats: vec![TextureFormat::Bgra8UnormSrgb, TextureFormat::Bgra8Unorm],
            alpha_modes: vec![
                wgpu::CompositeAlphaMode::PostMultiplied,
                wgpu::CompositeAlphaMode::Opaque,
            ],
            ..Default::default()
        };
        let config = surface_config(&caps, PhysicalSize::new(3024, 1964), 16384);
        assert_eq!((config.width, config.height), (3024, 1964));
        assert_eq!(config.format, TextureFormat::Bgra8Unorm);
        assert_eq!(config.alpha_mode, wgpu::CompositeAlphaMode::PostMultiplied);
        assert_eq!(config.present_mode, wgpu::PresentMode::AutoVsync);
        assert!(config.view_formats.is_empty());
    }

    #[test]
    fn the_surface_is_sized_within_what_the_device_takes() {
        assert_eq!(surface_size(PhysicalSize::new(2560, 1440), 8192), (2560, 1440));
        // Minimised.
        assert_eq!(surface_size(PhysicalSize::new(0, 0), 8192), (1, 1));
        // Across screens wider than a texture can be.
        assert_eq!(surface_size(PhysicalSize::new(10_240, 1440), 8192), (8192, 1440));
    }

    #[test]
    fn a_cursor_move_redraws_only_over_egui() {
        let unasked = || unreachable!("only a cursor move asks where the pointer is");
        assert!(wants_redraw(true, false, unasked));
        assert!(!wants_redraw(false, false, unasked));
        assert!(!wants_redraw(false, true, unasked));
        assert!(wants_redraw(true, true, || true));
        assert!(!wants_redraw(true, true, || false));
    }

    #[test]
    fn a_frame_is_followed_at_once_only_when_one_is_due() {
        let now = Instant::now();
        let idle = Duration::from_millis(500);
        assert_eq!(
            after_frame(false, idle, false, now),
            Some(ControlFlow::WaitUntil(now + idle))
        );
        // egui wants no repaint at all: wait for an event.
        assert_eq!(after_frame(false, Duration::MAX, false, now), Some(ControlFlow::Wait));
        assert_eq!(after_frame(true, idle, false, now), None);
        assert_eq!(after_frame(false, Duration::ZERO, false, now), None);
        assert_eq!(after_frame(false, idle, true, now), None);
    }

    #[test]
    fn the_command_line_picks_the_mode() {
        let args = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(mode(&[]), Mode::Window);
        let flight = args(&["--flight", "100"]);
        assert_eq!(mode(&flight), Mode::Flight(&flight[1..]));
        let bench = args(&["--bench"]);
        assert_eq!(mode(&bench), Mode::Bench(&[]));
        let dump = args(&["dumps/state.json", "--ignored"]);
        assert_eq!(mode(&dump), Mode::Rerender(&dump));
    }
}
