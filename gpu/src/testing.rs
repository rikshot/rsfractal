//! Test devices and views, shared with the crates that draw with this one.

use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Rendering};
use rsfractal_mandelbrot::vector::Vector;

use crate::device::{device_with_limits, request_device};
use crate::renderer::{WORKGROUP, bind_group, buffer, storage};
use crate::{FRACTAL_FORMAT, FractalResources, MandelbrotRenderer, read_buffer};

/// Panics without a GPU, so that tests fail instead of being skipped.
pub fn gpu() -> (wgpu::Device, wgpu::Queue) {
    let (_, device, queue) = request_device(&wgpu::Instance::default(), None);
    (device, queue)
}

/// In bytes: just enough for the palette and encode tables, which every draw
/// binds.
pub const SMALL_BINDING: usize = 128 << 10;

/// For testing what happens when a buffer is too big to bind.
pub fn small_gpu() -> (wgpu::Device, wgpu::Queue) {
    let (adapter, _, _) = request_device(&wgpu::Instance::default(), None);
    let limits = wgpu::Limits {
        max_storage_buffer_binding_size: SMALL_BINDING as u64,
        ..Default::default()
    };
    device_with_limits(&adapter, limits)
}

pub fn resources(device: &wgpu::Device, queue: &wgpu::Queue) -> FractalResources {
    FractalResources::new(MandelbrotRenderer::new(device, queue, FRACTAL_FORMAT))
}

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

/// Moves `m` to the centre of the period-3 bulb, where the reference never
/// escapes and its orbit runs the whole budget.
pub fn in_the_bulb(mut m: Mandelbrot) -> Mandelbrot {
    m.high_precision_position = None;
    m.position = Vector::new(-0.122_561_17, 0.744_861_8);
    m.update_perturbation_state();
    m
}

/// A view whose reference orbit is too big for [`small_gpu`].
pub fn unbindable(zoom: f64, width: usize, height: usize) -> Mandelbrot {
    in_the_bulb(seahorse(zoom, width, height, 10_000))
}

/// Returns `outputs` values, one per invocation. The shader needs workgroups of
/// 64, `input` at binding 0 of group 0 and its output at binding 1.
pub fn run_kernel(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    module: &wgpu::ShaderModule,
    entry: &str,
    input: &[[f32; 4]],
    outputs: usize,
) -> Vec<[f32; 4]> {
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    use wgpu::BufferUsages as Usage;
    let size = (outputs * size_of::<[f32; 4]>()) as u64;
    let input = storage(device, queue, bytemuck::cast_slice(input));
    let output = buffer(device, "output", size, Usage::STORAGE | Usage::COPY_SRC);
    let staging = buffer(device, "staging", size, Usage::MAP_READ | Usage::COPY_DST);
    let group = bind_group(
        device,
        &pipeline.get_bind_group_layout(0),
        &[input.as_entire_binding(), output.as_entire_binding()],
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((outputs as u32).div_ceil(WORKGROUP), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
    queue.submit(std::iter::once(encoder.finish()));
    read_buffer(device, &staging, bytemuck::pod_collect_to_vec)
}
