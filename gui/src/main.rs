//! The native window: winit's event loop, the surface and presenting. [`Shell`]
//! does the rest of each frame.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::{Parser, Subcommand};
use rsfractal_gpu::{device::request_device, wgpu};
use winit::application::ApplicationHandler;
use winit::dpi::{LogicalSize, PhysicalSize};
use winit::event::{ElementState, StartCause, WindowEvent};
use winit::event_loop::{ControlFlow, EventLoop};
use winit::keyboard::KeyCode;
use winit::window::Window;

mod bench;
mod by_hand;
mod headless;
mod shell;

use rsfractal_viewer::paint;
use shell::Shell;

const MIN_WIDTH: u32 = 1280;
const MIN_HEIGHT: u32 = 720;

struct GpuContext {
    /// Needed to recreate a lost surface.
    instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
}

impl GpuContext {
    fn configure(&self) {
        self.surface.configure(&self.device, &self.surface_config);
    }

    /// Returns the frame, and whether to redraw at once: a restored surface has no
    /// frame yet. If there is a frame too, configure the surface after presenting it.
    fn acquire(&mut self, window: &Arc<Window>) -> (Option<wgpu::SurfaceTexture>, bool) {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => (Some(texture), false),
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => (Some(texture), true),
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.configure();
                (None, true)
            }
            wgpu::CurrentSurfaceTexture::Lost => match self.instance.create_surface(window.clone()) {
                Ok(surface) => {
                    self.surface = surface;
                    self.configure();
                    (None, true)
                }
                Err(e) => {
                    eprintln!("Could not recreate the lost surface: {e}");
                    (None, false)
                }
            },
            wgpu::CurrentSurfaceTexture::Timeout => (None, true),
            _ => (None, false),
        }
    }
}

struct Graphics {
    window: Arc<Window>,
    gpu: GpuContext,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
}

#[derive(Default)]
struct App {
    shell: Shell,
    graphics: Option<Graphics>,
    egui_ctx: egui::Context,
}

impl ApplicationHandler for App {
    /// `WaitUntil` deadlines are repaints that egui asked for.
    fn new_events(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop, cause: StartCause) {
        if matches!(cause, StartCause::ResumeTimeReached { .. })
            && let Some(graphics) = &self.graphics
        {
            graphics.window.request_redraw();
        }
    }

    fn resumed(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        let size = LogicalSize::new(MIN_WIDTH, MIN_HEIGHT);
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
        let mut egui_renderer = paint::egui_renderer(&device, &queue, surface_config.format);
        // In the background, so that turning on shading or stripes doesn't stall a
        // frame.
        paint::resources(&mut egui_renderer).renderer.precompile();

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

        // Passing `RedrawRequested` to egui would cause endless repaints.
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
                // Frames are skipped while the window is hidden.
                graphics.window.request_redraw();
            }
            // Not if egui used the key: Escape can also cancel a text edit.
            WindowEvent::KeyboardInput {
                event:
                    winit::event::KeyEvent {
                        physical_key: winit::keyboard::PhysicalKey::Code(key),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } if !egui_consumed => {
                if key == KeyCode::Escape {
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
                let mut frame = self.shell.begin_frame(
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

                // Acquired last, so waiting for it doesn't hold up the CPU work.
                let (surface_texture, again) = graphics.gpu.acquire(&graphics.window);
                let view = surface_texture
                    .as_ref()
                    .map(|t| t.texture.create_view(&Default::default()));
                frame.finish(&graphics.gpu.queue, &mut graphics.egui_renderer, view.as_ref());
                if let Some(surface_texture) = surface_texture {
                    graphics.gpu.queue.present(surface_texture);
                    if again {
                        graphics.gpu.configure();
                    }
                }

                match after_frame(repaint_delay, again, Instant::now()) {
                    Some(control_flow) => event_loop.set_control_flow(control_flow),
                    None => graphics.window.request_redraw(),
                }
            }
            _ => (),
        }
    }
}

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

/// egui blends wrongly on sRGB surfaces. The blit does its own sRGB encoding.
fn surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    formats.iter().find(|f| !f.is_srgb()).copied().unwrap_or(formats[0])
}

/// Minimised windows have size 0 and large ones can exceed the texture limit;
/// configuring either would panic.
fn surface_size(size: PhysicalSize<u32>, max_side: u32) -> (u32, u32) {
    (size.width.clamp(1, max_side), size.height.clamp(1, max_side))
}

/// egui asks for a repaint on every cursor move, even over the fractal.
fn wants_redraw(repaint: bool, is_cursor_move: bool, on_egui: impl FnOnce() -> bool) -> bool {
    repaint && (!is_cursor_move || on_egui())
}

/// `None` draws the next frame at once.
fn after_frame(repaint_delay: Duration, again: bool, now: Instant) -> Option<ControlFlow> {
    if repaint_delay.is_zero() || again {
        None
    } else {
        Some(
            now.checked_add(repaint_delay)
                .map_or(ControlFlow::Wait, ControlFlow::WaitUntil),
        )
    }
}

/// Explores the Mandelbrot set in a window.
///
/// Given a saved view, renders it on the CPU and the GPU instead. `--flight` and
/// `--bench` measure performance. None of these opens a window.
#[derive(Parser)]
#[command(args_conflicts_with_subcommands = true)]
struct Args {
    #[command(subcommand)]
    mode: Option<Mode>,
    #[command(flatten)]
    rerender: headless::Rerender,
}

/// Also accepted as flags, the only form older builds take, for `tools/ab_rotate.py`.
#[derive(Subcommand)]
enum Mode {
    #[command(long_flag = "flight")]
    Flight(headless::Flight),
    #[command(long_flag = "bench")]
    Bench(bench::Bench),
    #[command(long_flag = "by-hand")]
    ByHand(by_hand::ByHand),
}

impl Args {
    /// Only the window may create an event loop, which fails without a display.
    fn run(self) -> Result<()> {
        match (self.mode, self.rerender.state) {
            (Some(Mode::Flight(flight)), _) => flight.run(),
            (Some(Mode::Bench(bench)), _) => bench.run(),
            (Some(Mode::ByHand(by_hand)), _) => by_hand.run(),
            (None, Some(state)) => headless::rerender(&state, self.rerender.samples, self.rerender.idle),
            (None, None) => Ok(EventLoop::new()?.run_app(&mut App::default())?),
        }
    }
}

fn main() -> Result<()> {
    Args::parse().run()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use clap::CommandFactory;
    use wgpu::TextureFormat;

    fn parse(args: &[&str]) -> Result<Args, clap::Error> {
        Args::try_parse_from(std::iter::once(&"rsfractal-gui").chain(args))
    }

    pub(crate) fn run(args: &[&str]) -> Result<()> {
        assert!(!args.is_empty(), "no arguments open the window");
        parse(args)?.run()
    }

    #[test]
    fn the_surface_is_linear_when_it_can_be() {
        let formats = [
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba16Float,
        ];
        assert_eq!(surface_format(&formats), TextureFormat::Bgra8Unorm);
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
        assert_eq!(surface_size(PhysicalSize::new(0, 0), 8192), (1, 1));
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
        assert_eq!(after_frame(idle, false, now), Some(ControlFlow::WaitUntil(now + idle)));
        assert_eq!(after_frame(Duration::MAX, false, now), Some(ControlFlow::Wait));
        assert_eq!(after_frame(Duration::ZERO, false, now), None);
        assert_eq!(after_frame(idle, true, now), None);
    }

    #[test]
    fn the_command_line_picks_the_mode() {
        Args::command().debug_assert();
        let window = parse(&[]).unwrap();
        assert!(window.mode.is_none() && window.rerender.state.is_none());
        let dump = parse(&["dumps/state.json", "--samples", "4"]).unwrap();
        assert!(dump.mode.is_none() && dump.rerender.state.as_deref() == Some("dumps/state.json"));
        for flight in ["--flight", "flight"] {
            assert!(matches!(
                parse(&[flight, "100", "--skip", "3"]).unwrap().mode,
                Some(Mode::Flight(_))
            ));
        }
        assert!(matches!(
            parse(&["--bench", "a", "b"]).unwrap().mode,
            Some(Mode::Bench(_))
        ));
        for bad in [
            &["--samples", "4"][..],
            &["--idle", "5"],
            &["a", "b"],
            &["a", "--fast"],
            &["a", "--flight"],
            &["a", "--samples"],
            &["a", "--samples", "x"],
            &["a", "--samples", "0"],
            &["a", "--samples", "1000000"],
            &["a", "--idle"],
            &["a", "--idle", "x"],
            &["--flight", "many"],
            &["--flight", "2", "--skip"],
            &["--bench"],
            &["--bench", "--frames", "5"],
            &["--bench", "a", "--frames"],
            &["--bench", "a", "--frames", "x"],
            &["--bench", "a", "--frames", "0"],
            &["--bench", "a", "--size", "64"],
            &["--bench", "a", "--size", "0x4"],
            &["--bench", "a", "--size", "ax4"],
            &["--bench", "a", "--out"],
            &["--bench", "a", "--fast"],
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
    }
}
