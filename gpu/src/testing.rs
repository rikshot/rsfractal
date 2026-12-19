//! What tests of the renderer share, this crate's and those of the crates that
//! draw with it: devices, and views worth drawing.

use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Rendering};
use rsfractal_mandelbrot::vector::Vector;

use crate::device::{device_with_limits, request_device};
use crate::{FRACTAL_FORMAT, FractalResources, MandelbrotRenderer};

/// A device for tests that render. These tests need a GPU: without one the
/// renderer cannot be exercised at all, so they fail rather than pass by
/// skipping.
pub fn gpu() -> (wgpu::Device, wgpu::Queue) {
    let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
    (device, queue)
}

/// A device that binds storage buffers of at most `bytes`, for what does not
/// fit in one.
pub fn gpu_binding_at_most(bytes: u64) -> (wgpu::Device, wgpu::Queue) {
    let (adapter, _, _) = request_device(&wgpu::Instance::default(), None);
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: bytes,
        ..Default::default()
    };
    device_with_limits(&adapter, limits)
}

/// The fractal's resources as the window has them, drawing in `m`'s colours.
pub fn resources(device: &wgpu::Device, queue: &wgpu::Queue, m: &Mandelbrot) -> FractalResources {
    FractalResources::new(MandelbrotRenderer::new(device, queue, m, FRACTAL_FORMAT))
}

/// Seahorse Valley at `zoom`, `width × height`, its perturbation state up to
/// date: a view the perturbation path draws once `zoom` is deep.
pub fn seahorse(zoom: f64, width: usize, height: usize, max_iterations: usize) -> Mandelbrot {
    let mut m = Mandelbrot::default();
    m.max_iterations = max_iterations;
    m.rendering = Rendering::Smooth;
    m.set_resolution(width, height);
    m.position = Vector::new(-0.743_643_9, 0.131_825_9);
    m.set_zoom(zoom);
    m.update_perturbation_state();
    m
}

/// `m` moved to the centre of the period-3 bulb, whose reference never escapes:
/// its orbit runs the whole budget.
pub fn in_the_bulb(mut m: Mandelbrot) -> Mandelbrot {
    m.high_precision_position = None;
    m.position = Vector::new(-0.122_561_17, 0.744_861_8);
    m.update_perturbation_state();
    m
}
