//! Draws the fractal offscreen and blits it into egui's frame.

use egui_wgpu::CallbackTrait;
use rsfractal_gpu::{FractalResources, MandelbrotRenderer, wgpu};

pub fn egui_renderer(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> egui_wgpu::Renderer {
    let mut renderer = egui_wgpu::Renderer::new(device, format, Default::default());
    let resources = FractalResources::new(MandelbrotRenderer::new(device, queue, format));
    install(&mut renderer, resources);
    renderer
}

pub fn install(renderer: &mut egui_wgpu::Renderer, resources: FractalResources) {
    renderer.callback_resources.insert(resources);
}

pub fn resources(renderer: &mut egui_wgpu::Renderer) -> &mut FractalResources {
    renderer
        .callback_resources
        .get_mut()
        .expect("the renderer was given the fractal's resources")
}

/// Carries no data: the parameters are in [`FractalResources`].
pub struct FractalCallback;

impl CallbackTrait for FractalCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        callback_resources
            .get_mut::<FractalResources>()
            .unwrap()
            .draw(device, queue, encoder);
        Vec::new()
    }

    fn paint<'a>(
        &'a self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &'a egui_wgpu::CallbackResources,
    ) {
        callback_resources.get::<FractalResources>().unwrap().paint(render_pass);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsfractal_gpu::testing::gpu;
    use rsfractal_gpu::{ColourParams, FRACTAL_FORMAT, Frame, cleared, read_back, texture};
    use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

    fn painted(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        resources: &egui_wgpu::CallbackResources,
        (width, height): (u32, u32),
        format: wgpu::TextureFormat,
    ) -> Vec<u8> {
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let target = texture(device, "surface", (width, height), format, usage);
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[cleared(&view, wgpu::Color::WHITE)],
                    ..Default::default()
                })
                .forget_lifetime();
            let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width as f32, height as f32));
            let info = egui::PaintCallbackInfo {
                viewport: rect,
                clip_rect: rect,
                pixels_per_point: 1.0,
                screen_size_px: [width, height],
            };
            FractalCallback.paint(info, &mut pass, resources);
        }
        queue.submit(std::iter::once(encoder.finish()));
        read_back(device, queue, &target)
    }

    /// Linear surfaces are encoded to sRGB in the shader, sRGB ones by the hardware.
    #[test]
    fn the_callback_draws_offscreen_and_blits_to_either_surface() {
        let (device, queue) = gpu();
        let size @ (width, height) = (48u32, 32u32);
        let mut m = Mandelbrot::default();
        m.set_resolution(width as usize, height as usize);
        let pixels = m.image(1);

        for surface in [wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Rgba8Unorm] {
            let mut renderer = egui_renderer(&device, &queue, surface);
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [width, height],
                pixels_per_point: 1.0,
            };
            let prepare = |renderer: &mut egui_wgpu::Renderer| {
                let mut encoder = device.create_command_encoder(&Default::default());
                let resources = &mut renderer.callback_resources;
                let commands = FractalCallback.prepare(&device, &queue, &screen, &mut encoder, resources);
                assert!(commands.is_empty());
                queue.submit(std::iter::once(encoder.finish()));
            };
            let offscreen = |renderer: &mut egui_wgpu::Renderer| resources(renderer).shown().cloned();

            prepare(&mut renderer);
            assert!(offscreen(&mut renderer).is_none());

            assert!(resources(&mut renderer).renderer.sync(&device, &queue, &m));
            resources(&mut renderer).put(Frame::of(&m, ColourParams::of(&m), 0));
            prepare(&mut renderer);
            let texture = offscreen(&mut renderer).unwrap();
            assert!(read_back(&device, &queue, &texture) == pixels);

            prepare(&mut renderer);
            resources(&mut renderer).needs_render = true;
            prepare(&mut renderer);
            assert!(offscreen(&mut renderer).unwrap() == texture);

            resources(&mut renderer).upload(&device, &queue, size, &pixels);
            prepare(&mut renderer);
            assert!(offscreen(&mut renderer).unwrap() == texture);

            let blitted = painted((&device, &queue), &renderer.callback_resources, size, surface);
            assert!(blitted.iter().zip(&pixels).all(|(a, b)| a.abs_diff(*b) <= 1));
        }
    }

    #[test]
    fn paint_before_any_frame_draws_nothing() {
        let (device, queue) = gpu();
        let renderer = egui_renderer(&device, &queue, FRACTAL_FORMAT);
        let surface = painted((&device, &queue), &renderer.callback_resources, (4, 4), FRACTAL_FORMAT);
        assert!(surface.iter().all(|&b| b == 0xFF));
    }
}
