use std::sync::{Arc, Weak};

use egui_wgpu::wgpu::{self, util::DeviceExt};
use rsfractal_mandelbrot::mandelbrot::{COLORING_LUT_SIZE, Coloring, Mandelbrot};
use rsfractal_mandelbrot::perturbation::{OrbitValue, ReferenceOrbit};

/// The format every fractal target is rendered in — the offscreen texture, the
/// image a dump reads back, the CPU path's upload. Fixed rather than the
/// surface's, since only the blit writes to the surface: pixels are RGBA end to
/// end and nothing swaps channels for a BGRA swapchain.
const FRACTAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Params {
    /// `c = pixel.x * step_x + pixel.y * step_y + origin`. Two step vectors
    /// rather than one, because a rotated view no longer moves along the axes.
    step_x: [f32; 2],
    step_y: [f32; 2],
    origin: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    exponent: f32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct PerturbationParams {
    /// The same map as [`Params`], carrying `d` pre-divided by the initial
    /// scale `2^scale_exponent` so every term stays of order one at any depth.
    d_step_x: [f32; 2],
    d_step_y: [f32; 2],
    d_origin: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    exponent: f32,
    bla_levels: u32,
    bla_level0: u32,
    scale_exponent: i32,
}

/// A uniform struct is bound at the size WGSL rounds it up to, which is larger
/// than the bytes Rust packs the fields into. Only the trailing gap differs, so
/// a short write into a buffer of this size leaves nothing the shader reads.
const fn uniform_size<T>() -> u64 {
    (size_of::<T>() as u64).next_multiple_of(16)
}

// WGSL gives vec2f an alignment of 8, Rust gives [f32; 2] one of 4, and the two
// layouts agree only because every vec2f member lands on an 8-aligned offset.
// Inserting a scalar would silently desync the shader, so pin the offsets.
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(offset_of!(Params, step_x) == 0);
    assert!(offset_of!(Params, step_y) == 8);
    assert!(offset_of!(Params, origin) == 16);
    assert!(offset_of!(Params, bailout) == 24);
    assert!(offset_of!(Params, max_iterations) == 28);
    assert!(offset_of!(Params, exponent) == 32);
    assert!(size_of::<Params>() == 36);

    assert!(offset_of!(PerturbationParams, d_step_x) == 0);
    assert!(offset_of!(PerturbationParams, d_step_y) == 8);
    assert!(offset_of!(PerturbationParams, d_origin) == 16);
    assert!(offset_of!(PerturbationParams, bailout) == 24);
    assert!(offset_of!(PerturbationParams, max_iterations) == 28);
    assert!(offset_of!(PerturbationParams, exponent) == 32);
    assert!(offset_of!(PerturbationParams, bla_levels) == 36);
    assert!(offset_of!(PerturbationParams, bla_level0) == 40);
    assert!(offset_of!(PerturbationParams, scale_exponent) == 44);
    assert!(size_of::<PerturbationParams>() == 48);
};

impl Params {
    fn from_mandelbrot(mandelbrot: &Mandelbrot, viewport_width: f32, viewport_height: f32) -> Self {
        // Shared with the CPU path, so the two cannot disagree about where a
        // pixel is or which way the view is turned.
        let basis = mandelbrot.view_basis(viewport_width as f64, viewport_height as f64);
        Params {
            step_x: basis.step_x,
            step_y: basis.step_y,
            origin: basis.origin,
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            exponent: mandelbrot.exponent,
        }
    }
}

impl PerturbationParams {
    /// `bla` is the bound table's `(levels, level-0 entry count)`; an empty
    /// table is `(0, 0)`, and the shader then takes every iteration exactly.
    fn from_mandelbrot(
        mandelbrot: &Mandelbrot,
        viewport_width: f32,
        viewport_height: f32,
        bla: (usize, usize),
    ) -> Self {
        // Shared with the CPU path, so the two cannot disagree about where a
        // pixel is or how the correction is scaled.
        let basis = mandelbrot.perturbation_basis(viewport_width as f64, viewport_height as f64);

        PerturbationParams {
            d_step_x: basis.d_step_x,
            d_step_y: basis.d_step_y,
            d_origin: basis.d_origin,
            scale_exponent: basis.scale_exponent,
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            exponent: mandelbrot.exponent,
            bla_levels: bla.0 as u32,
            bla_level0: bla.1 as u32,
        }
    }
}

/// The uniforms one draw takes, and so which pipeline draws it.
#[derive(Clone, Copy)]
pub(crate) enum Uniforms {
    Direct(Params),
    Perturbation(PerturbationParams),
}

impl Uniforms {
    fn bytes(&self) -> &[u8] {
        match self {
            Uniforms::Direct(params) => bytemuck::bytes_of(params),
            Uniforms::Perturbation(params) => bytemuck::bytes_of(params),
        }
    }
}

/// Bitwise, as the GPU would see them: equal uniforms draw the same image.
impl PartialEq for Uniforms {
    fn eq(&self, other: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other) && self.bytes() == other.bytes()
    }
}

/// All three pipelines draw a full-screen triangle with identical fixed-function
/// state; only the shader, its bind group layout and the target differ.
fn fullscreen_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    fragment_entry: &str,
    bind_group_layout: &wgpu::BindGroupLayout,
    texture_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: texture_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent::REPLACE,
                    alpha: wgpu::BlendComponent::REPLACE,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        cache: None,
        multiview_mask: None,
    })
}

/// A fractal shader: `common.wgsl`, which both share, followed by its own file.
macro_rules! fractal_shader {
    ($file:literal) => {
        wgpu::ShaderModuleDescriptor {
            label: Some($file),
            source: wgpu::ShaderSource::Wgsl(concat!(include_str!("common.wgsl"), include_str!($file)).into()),
        }
    };
}

/// Clears the target and draws one full-screen triangle through `pipeline`.
fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
) {
    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        ..Default::default()
    });
    rpass.set_pipeline(pipeline);
    rpass.set_bind_group(0, bind_group, &[]);
    rpass.draw(0..3, 0..1);
}

fn uniform_entry(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn layout(device: &wgpu::Device, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries })
}

/// A bind group with `resources` at bindings 0, 1, 2, … in order.
fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    resources: &[wgpu::BindingResource],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = resources
        .iter()
        .enumerate()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

/// The direct pipeline's bindings: its uniforms, the palette and its sampler.
fn direct_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    coloring: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    bind_group(
        device,
        layout,
        &[
            params.as_entire_binding(),
            wgpu::BindingResource::TextureView(coloring),
            wgpu::BindingResource::Sampler(sampler),
        ],
    )
}

/// The palette as the shaders sample it: [`Mandelbrot::coloring_lut`] in an
/// sRGB texture, so the hardware decodes and blends it in linear light.
fn coloring_view(device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> wgpu::TextureView {
    device
        .create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some("coloring"),
                size: wgpu::Extent3d {
                    width: COLORING_LUT_SIZE as u32,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            mandelbrot.coloring_lut().as_flattened(),
        )
        .create_view(&Default::default())
}

pub(crate) struct MandelbrotRenderer {
    sampler: wgpu::Sampler,
    coloring_view: wgpu::TextureView,
    /// The colouring the palette texture was baked from, so [`Self::sync`]
    /// rebakes it only when that changes.
    coloring_baked: (Coloring, usize),
    params_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    render_pipeline: wgpu::RenderPipeline,
    perturbation_params_buffer: wgpu::Buffer,
    perturbation_bind_group_layout: wgpu::BindGroupLayout,
    perturbation_pipeline: wgpu::RenderPipeline,
    perturbation: Option<PerturbationBuffers>,
    // Render at logical resolution, then scale to surface
    offscreen: Option<OffscreenTarget>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
}

/// The orbit and its BLA table, bound together by the perturbation pipeline.
struct PerturbationBuffers {
    /// What these were built from, so a repeat upload can be skipped and the
    /// uniforms can never describe a table the GPU is not holding. Weak, so an
    /// orbit the view has dropped is freed rather than kept for comparison —
    /// and its address, held, cannot be reused by the next one meanwhile.
    source: Weak<ReferenceOrbit>,
    /// The orbit's values alone: a table rebuilt for a wider view shares them,
    /// and keeps this buffer.
    values: Weak<Vec<OrbitValue>>,
    orbit: wgpu::Buffer,
    bla_coefficients: wgpu::Buffer,
    bla_radii: wgpu::Buffer,
    /// `(levels, level-0 entry count)`, `(0, 0)` for an empty table.
    bla: (usize, usize),
    bind_group: wgpu::BindGroup,
}

struct OffscreenTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

/// A storage buffer holding `contents`. A zero-length storage buffer fails
/// validation; the shader guards both cases anyway — it rejects a reference
/// shorter than two entries, and an empty table reaches it as zero levels.
fn storage(device: &wgpu::Device, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: if contents.is_empty() { &[0u8; 16] } else { contents },
        usage: wgpu::BufferUsages::STORAGE,
    })
}

impl MandelbrotRenderer {
    /// `surface_format` is the blit's target, the only one that is the window's.
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let uniform_buffer = |size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let coloring_view = coloring_view(device, queue, mandelbrot);

        let params_buffer = uniform_buffer(uniform_size::<Params>());
        let bind_group_layout = layout(
            device,
            &[
                uniform_entry(0, uniform_size::<Params>()),
                texture_entry(1),
                sampler_entry(2),
            ],
        );
        let module = device.create_shader_module(fractal_shader!("mandelbrot.wgsl"));
        let render_pipeline = fullscreen_pipeline(device, &module, "fs_main", &bind_group_layout, FRACTAL_FORMAT);

        let perturbation_params_buffer = uniform_buffer(uniform_size::<PerturbationParams>());
        let perturbation_bind_group_layout = layout(
            device,
            &[
                uniform_entry(0, uniform_size::<PerturbationParams>()),
                texture_entry(1),
                sampler_entry(2),
                storage_entry(3),
                storage_entry(4),
                storage_entry(5),
            ],
        );
        let perturbation_module = device.create_shader_module(fractal_shader!("perturbation.wgsl"));
        let perturbation_pipeline = fullscreen_pipeline(
            device,
            &perturbation_module,
            "fs_main",
            &perturbation_bind_group_layout,
            FRACTAL_FORMAT,
        );

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blit_bind_group_layout = layout(device, &[texture_entry(0), sampler_entry(1)]);
        let blit_module = device.create_shader_module(wgpu::include_wgsl!("blit.wgsl"));
        // The fractal is sampled in linear light; a linear surface needs it encoded.
        let blit_entry = if surface_format.is_srgb() {
            "fs_main"
        } else {
            "fs_encode"
        };
        let blit_pipeline = fullscreen_pipeline(
            device,
            &blit_module,
            blit_entry,
            &blit_bind_group_layout,
            surface_format,
        );

        Self {
            bind_group: direct_bind_group(device, &bind_group_layout, &params_buffer, &coloring_view, &sampler),
            sampler,
            coloring_view,
            coloring_baked: (mandelbrot.coloring, mandelbrot.selected_palette),
            params_buffer,
            bind_group_layout,
            render_pipeline,
            perturbation_params_buffer,
            perturbation_bind_group_layout,
            perturbation_pipeline,
            perturbation: None,
            offscreen: None,
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
        }
    }

    fn perturbation_bind_group(
        &self,
        device: &wgpu::Device,
        orbit: &wgpu::Buffer,
        bla_coefficients: &wgpu::Buffer,
        bla_radii: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        bind_group(
            device,
            &self.perturbation_bind_group_layout,
            &[
                self.perturbation_params_buffer.as_entire_binding(),
                wgpu::BindingResource::TextureView(&self.coloring_view),
                wgpu::BindingResource::Sampler(&self.sampler),
                orbit.as_entire_binding(),
                bla_coefficients.as_entire_binding(),
                bla_radii.as_entire_binding(),
            ],
        )
    }

    /// Brings what the GPU holds up to date with `mandelbrot`: the palette when
    /// the colouring changed, and the reference orbit and its table when a new
    /// one is active. Does nothing when nothing changed, so it is called every
    /// frame rather than on the changes a caller would have to spot.
    pub(crate) fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) {
        let coloring = (mandelbrot.coloring, mandelbrot.selected_palette);
        if coloring != self.coloring_baked {
            self.coloring_view = coloring_view(device, queue, mandelbrot);
            self.coloring_baked = coloring;
            self.bind_group = direct_bind_group(
                device,
                &self.bind_group_layout,
                &self.params_buffer,
                &self.coloring_view,
                &self.sampler,
            );
            if let Some(buffers) = &self.perturbation {
                let bind_group =
                    self.perturbation_bind_group(device, &buffers.orbit, &buffers.bla_coefficients, &buffers.bla_radii);
                self.perturbation.as_mut().unwrap().bind_group = bind_group;
            }
        }
        if let Some(orbit) = mandelbrot.active_orbit() {
            self.upload_orbit(device, orbit);
        }
    }

    /// Upload `orbit` and its BLA table, unless they are already resident.
    fn upload_orbit(&mut self, device: &wgpu::Device, orbit: &Arc<ReferenceOrbit>) {
        if let Some(buffers) = &self.perturbation
            && Weak::as_ptr(&buffers.source) == Arc::as_ptr(orbit)
        {
            return;
        }

        let values = match self.perturbation.take() {
            Some(buffers) if Weak::as_ptr(&buffers.values) == Arc::as_ptr(&orbit.values) => buffers.orbit,
            _ => storage(device, bytemuck::cast_slice(&orbit.values)),
        };
        let bla = &orbit.bla;
        let bla_coefficients = storage(device, bytemuck::cast_slice(bla.coefficients()));
        let bla_radii = storage(device, bytemuck::cast_slice(bla.radii()));
        let bind_group = self.perturbation_bind_group(device, &values, &bla_coefficients, &bla_radii);
        self.perturbation = Some(PerturbationBuffers {
            source: Arc::downgrade(orbit),
            values: Arc::downgrade(&orbit.values),
            orbit: values,
            bla_coefficients,
            bla_radii,
            bla: (bla.levels(), bla.level0()),
            bind_group,
        });
    }

    /// The uniforms for drawing `mandelbrot` on a `width × height` target. A
    /// deep view's describe the table the GPU holds, which [`Self::sync`] has
    /// made the view's own.
    pub(crate) fn uniforms(&self, mandelbrot: &Mandelbrot, width: u32, height: u32) -> Uniforms {
        let (width, height) = (width as f32, height as f32);
        match (mandelbrot.active_orbit(), &self.perturbation) {
            (Some(_), Some(buffers)) => Uniforms::Perturbation(PerturbationParams::from_mandelbrot(
                mandelbrot,
                width,
                height,
                buffers.bla,
            )),
            _ => Uniforms::Direct(Params::from_mandelbrot(mandelbrot, width, height)),
        }
    }

    /// Writes `uniforms` and draws the pipeline they belong to over `target`.
    fn draw(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        uniforms: &Uniforms,
    ) {
        match uniforms {
            Uniforms::Direct(params) => {
                queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(params));
                draw_fullscreen(encoder, target, &self.render_pipeline, &self.bind_group);
            }
            Uniforms::Perturbation(params) => {
                if let Some(buffers) = &self.perturbation {
                    queue.write_buffer(&self.perturbation_params_buffer, 0, bytemuck::bytes_of(params));
                    draw_fullscreen(encoder, target, &self.perturbation_pipeline, &buffers.bind_group);
                }
            }
        }
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if let Some(off) = &self.offscreen
            && off.width == width
            && off.height == height
        {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FRACTAL_FORMAT,
            // COPY_SRC so what was drawn can be read back and checked.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let bind_group = bind_group(
            device,
            &self.blit_bind_group_layout,
            &[
                wgpu::BindingResource::TextureView(&view),
                wgpu::BindingResource::Sampler(&self.blit_sampler),
            ],
        );
        self.offscreen = Some(OffscreenTarget {
            texture,
            view,
            bind_group,
            width,
            height,
        });
    }

    /// Draws `mandelbrot` on the GPU at its own resolution and reads it back as
    /// RGBA bytes, for a dump.
    pub(crate) fn render_to_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
    ) -> Vec<u8> {
        let (width, height) = (mandelbrot.width as u32, mandelbrot.height as u32);
        self.sync(device, queue, mandelbrot);
        let uniforms = self.uniforms(mandelbrot, width, height);

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("debug_offscreen"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FRACTAL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&Default::default());

        let mut encoder = device.create_command_encoder(&Default::default());
        self.draw(queue, &mut encoder, &texture_view, &uniforms);
        queue.submit(std::iter::once(encoder.finish()));
        read_back(device, queue, &texture)
    }
}

/// The contents of a 4-byte-per-texel `texture`, read back row by row without
/// the padding a copy to a buffer has to have.
pub(crate) fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let (width, height) = (texture.width(), texture.height());
    let unpadded_bytes_per_row = width * 4;
    let padded_bytes_per_row = wgpu::util::align_to(unpadded_bytes_per_row, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);

    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded_bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let buffer_slice = staging_buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).unwrap();
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver.recv().unwrap().unwrap();

    let data = buffer_slice.get_mapped_range().unwrap();
    let result = data
        .chunks(padded_bytes_per_row as usize)
        .flat_map(|row| &row[..unpadded_bytes_per_row as usize])
        .copied()
        .collect();
    drop(data);
    staging_buffer.unmap();
    result
}

/// egui's renderer for a `format` target, holding the fractal's resources for
/// its paint callback: what the window draws with, and the frame tests too.
pub(crate) fn egui_renderer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mandelbrot: &Mandelbrot,
    format: wgpu::TextureFormat,
) -> egui_wgpu::Renderer {
    let mut renderer = egui_wgpu::Renderer::new(device, format, Default::default());
    renderer.callback_resources.insert(FractalResources {
        renderer: MandelbrotRenderer::new(device, queue, mandelbrot, format),
        frame: None,
        needs_render: true,
    });
    renderer
}

/// Persistent GPU resources for the fractal, stored in egui's CallbackResources.
pub(crate) struct FractalResources {
    pub renderer: MandelbrotRenderer,
    /// Replaced, after the perturbation update, whenever the view changed.
    pub frame: Option<Frame>,
    /// Set true when `frame` is replaced. prepare() clears after rendering.
    pub needs_render: bool,
}

/// One frame of the fractal at `width × height`, drawn into the offscreen
/// texture by [`FractalCallback::prepare`].
pub(crate) struct Frame {
    pub width: u32,
    pub height: u32,
    pub content: FrameContent,
}

pub(crate) enum FrameContent {
    /// Drawn by the GPU from these uniforms.
    Gpu(Uniforms),
    /// Rendered on the CPU already: RGBA, row-major, uploaded as they are.
    Cpu(Vec<u8>),
}

/// Lightweight per-frame marker passed as an egui PaintCallback.
/// Actual params are in FractalResources (updated after perturbation).
pub(crate) struct FractalCallback;

impl egui_wgpu::CallbackTrait for FractalCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let res = callback_resources.get_mut::<FractalResources>().unwrap();
        if !res.needs_render {
            return Vec::new();
        }
        res.needs_render = false;

        let Some(frame) = &res.frame else {
            return Vec::new();
        };
        res.renderer.ensure_offscreen(device, frame.width, frame.height);
        let offscreen = res.renderer.offscreen.as_ref().unwrap();

        match &frame.content {
            FrameContent::Gpu(uniforms) => res.renderer.draw(queue, encoder, &offscreen.view, uniforms),
            FrameContent::Cpu(pixels) => queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &offscreen.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(frame.width * 4),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
            ),
        }

        Vec::new()
    }

    fn paint<'a>(
        &'a self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &'a egui_wgpu::CallbackResources,
    ) {
        let res = callback_resources.get::<FractalResources>().unwrap();

        if let Some(offscreen) = &res.renderer.offscreen {
            render_pass.set_pipeline(&res.renderer.blit_pipeline);
            render_pass.set_bind_group(0, &offscreen.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::render_cpu;
    use crate::headless::tests::gpu;
    use egui_wgpu::CallbackTrait;
    use rsfractal_mandelbrot::mandelbrot::Rendering;
    use rsfractal_mandelbrot::vector::Vector;

    /// Seahorse Valley at `zoom`, `width × height`, its perturbation state up
    /// to date — a view the perturbation path draws once `zoom` is deep.
    fn seahorse(zoom: f64, width: usize, height: usize, max_iterations: usize) -> Mandelbrot {
        let mut m = Mandelbrot::default();
        m.max_iterations = max_iterations;
        m.rendering = Rendering::Smooth;
        m.set_resolution(width, height);
        m.position = Vector::new(-0.743_643_9, 0.131_825_9);
        m.zoom_toward_offset((0.0, 0.0), zoom / m.zoom.x);
        m.update_perturbation_state();
        m
    }

    /// Share of pixels whose channels differ by more than `threshold`.
    fn differing(a: &[u8], b: &[u8], threshold: u8) -> f64 {
        let n = a
            .chunks(4)
            .zip(b.chunks(4))
            .filter(|(p, q)| p.iter().zip(*q).any(|(x, y)| x.abs_diff(*y) > threshold));
        n.count() as f64 / (a.len() / 4) as f64
    }

    /// The CPU and the GPU run the same arithmetic and sample the same palette,
    /// so they draw the same image — but for boundary pixels, where the GPU
    /// driver's reassociation of the same expressions tips an escape by an
    /// iteration. That was measured at 0.2–4.7% of pixels when the two paths
    /// were unified, and this holds them to it.
    #[test]
    fn the_gpu_draws_what_the_cpu_draws() {
        let (device, queue) = gpu();
        let mut shallow = seahorse(0.01, 96, 64, 500);
        shallow.coloring = rsfractal_mandelbrot::mandelbrot::Coloring::Palette;
        let deep = seahorse(1e-20, 96, 64, 3000);
        assert!(!shallow.perturbation_active && deep.perturbation_active);
        for m in [shallow, deep] {
            let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
            let gpu = renderer.render_to_image(&device, &queue, &m);
            let cpu = render_cpu(&m);
            let off = differing(&cpu, &gpu, 16);
            assert!(off < 0.05, "{:.2}% of pixels differ visibly", off * 100.0);
        }
    }

    #[test]
    fn uniforms_compare_bitwise_and_by_kind() {
        let deep = seahorse(1e-20, 32, 32, 1000);
        let mut other = deep.clone();
        other.exponent = 2.0;
        let direct = |m: &Mandelbrot| Uniforms::Direct(Params::from_mandelbrot(m, 32.0, 32.0));
        let perturbed =
            |m: &Mandelbrot| Uniforms::Perturbation(PerturbationParams::from_mandelbrot(m, 32.0, 32.0, (3, 64)));
        assert!(direct(&deep) == direct(&deep.clone()));
        assert!(direct(&deep) != direct(&other));
        assert!(perturbed(&deep) == perturbed(&deep.clone()));
        assert!(perturbed(&deep) != perturbed(&other));
        assert!(direct(&deep) != perturbed(&deep));
    }

    /// An orbit is uploaded once; a table rebuilt around the same orbit keeps
    /// the orbit's buffer; a new colouring rebakes the palette and rebinds it.
    #[test]
    fn sync_uploads_only_what_changed() {
        let (device, queue) = gpu();
        let mut m = seahorse(1e-20, 64, 48, 3000);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
        renderer.sync(&device, &queue, &m);
        let uploaded = |r: &MandelbrotRenderer| {
            let b = r.perturbation.as_ref().unwrap();
            (
                b.orbit.clone(),
                b.bla_radii.clone(),
                b.bind_group.clone(),
                Weak::as_ptr(&b.source),
            )
        };
        let first = uploaded(&renderer);
        assert_eq!(first.3, Arc::as_ptr(m.active_orbit().unwrap()));

        renderer.sync(&device, &queue, &m);
        assert!(uploaded(&renderer) == first, "the same orbit is not uploaded again");

        // A wider view rebuilds the table around the same orbit.
        m.zoom_toward_offset((0.0, 0.0), 1.5);
        m.update_perturbation_state();
        renderer.sync(&device, &queue, &m);
        let rebuilt = uploaded(&renderer);
        assert!(rebuilt.0 == first.0, "the orbit's buffer is kept");
        assert!(rebuilt.1 != first.1 && rebuilt.3 != first.3, "the table is new");

        let before = renderer.bind_group.clone();
        m.coloring = rsfractal_mandelbrot::mandelbrot::Coloring::Palette;
        renderer.sync(&device, &queue, &m);
        assert_eq!(renderer.coloring_baked, (m.coloring, m.selected_palette));
        assert!(renderer.bind_group != before);
        assert!(
            uploaded(&renderer).2 != rebuilt.2,
            "the perturbation bindings see the new palette"
        );
    }

    /// A deep view is drawn with the perturbation pipeline, and with no table
    /// uploaded it is drawn directly rather than not at all.
    #[test]
    fn uniforms_follow_the_view_and_the_uploaded_table() {
        let (device, queue) = gpu();
        let deep = seahorse(1e-20, 32, 32, 3000);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &deep, FRACTAL_FORMAT);
        assert!(matches!(renderer.uniforms(&deep, 32, 32), Uniforms::Direct(_)));
        renderer.sync(&device, &queue, &deep);
        let Uniforms::Perturbation(params) = renderer.uniforms(&deep, 32, 32) else {
            panic!("a deep view is drawn by perturbation");
        };
        let table = &deep.active_orbit().unwrap().bla;
        assert_eq!(
            (params.bla_levels, params.bla_level0),
            (table.levels() as u32, table.level0() as u32)
        );
    }

    /// The paint callback: `prepare` draws or uploads the frame offscreen, and
    /// `paint` blits it to the surface — encoding to sRGB in the shader for a
    /// linear surface, and leaving it to the hardware for an sRGB one, to the
    /// same bytes.
    #[test]
    fn the_callback_draws_offscreen_and_blits_to_either_surface() {
        let (device, queue) = gpu();
        let (width, height) = (48u32, 32u32);
        let mut m = Mandelbrot::default();
        m.set_resolution(width as usize, height as usize);
        let pixels = render_cpu(&m);

        let mut blitted = Vec::new();
        for surface in [wgpu::TextureFormat::Rgba8UnormSrgb, wgpu::TextureFormat::Rgba8Unorm] {
            let mut resources = egui_wgpu::CallbackResources::default();
            resources.insert(FractalResources {
                renderer: MandelbrotRenderer::new(&device, &queue, &m, surface),
                frame: None,
                needs_render: true,
            });
            let screen = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [width, height],
                pixels_per_point: 1.0,
            };
            let prepare = |resources: &mut egui_wgpu::CallbackResources| {
                let mut encoder = device.create_command_encoder(&Default::default());
                let commands = FractalCallback.prepare(&device, &queue, &screen, &mut encoder, resources);
                assert!(commands.is_empty());
                queue.submit(std::iter::once(encoder.finish()));
            };

            // Nothing to draw yet: no offscreen target is made.
            prepare(&mut resources);
            assert!(
                resources
                    .get::<FractalResources>()
                    .unwrap()
                    .renderer
                    .offscreen
                    .is_none()
            );

            // A CPU frame is uploaded as it is.
            let res = resources.get_mut::<FractalResources>().unwrap();
            res.frame = Some(Frame {
                width,
                height,
                content: FrameContent::Cpu(pixels.clone()),
            });
            res.needs_render = true;
            prepare(&mut resources);
            let res = resources.get::<FractalResources>().unwrap();
            let offscreen = res.renderer.offscreen.as_ref().unwrap();
            assert_eq!(read_back(&device, &queue, &offscreen.texture), pixels);
            let texture = offscreen.texture.clone();

            // Nothing changed, nothing redrawn, and a same-size target is kept.
            prepare(&mut resources);
            let res = resources.get_mut::<FractalResources>().unwrap();
            res.needs_render = true;
            prepare(&mut resources);
            assert!(
                resources
                    .get::<FractalResources>()
                    .unwrap()
                    .renderer
                    .offscreen
                    .as_ref()
                    .unwrap()
                    .texture
                    == texture
            );

            // The blit, one texel per pixel.
            let target = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("surface"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: surface,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = target.create_view(&Default::default());
            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &view,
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
                let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width as f32, height as f32));
                let info = egui::PaintCallbackInfo {
                    viewport: rect,
                    clip_rect: rect,
                    pixels_per_point: 1.0,
                    screen_size_px: [width, height],
                };
                FractalCallback.paint(info, &mut pass, &resources);
            }
            queue.submit(std::iter::once(encoder.finish()));
            blitted.push(read_back(&device, &queue, &target));
        }
        // Either way, the surface holds the frame's own sRGB bytes.
        for surface in &blitted {
            assert_eq!(differing(surface, &pixels, 1), 0.0);
        }
    }

    /// With nothing drawn offscreen there is nothing to blit.
    #[test]
    fn paint_before_any_frame_draws_nothing() {
        let (device, queue) = gpu();
        let m = Mandelbrot::default();
        let mut resources = egui_wgpu::CallbackResources::default();
        resources.insert(FractalResources {
            renderer: MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT),
            frame: None,
            needs_render: false,
        });
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FRACTAL_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                })
                .forget_lifetime();
            let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(4.0, 4.0));
            let info = egui::PaintCallbackInfo {
                viewport: rect,
                clip_rect: rect,
                pixels_per_point: 1.0,
                screen_size_px: [4, 4],
            };
            FractalCallback.paint(info, &mut pass, &resources);
        }
        queue.submit(std::iter::once(encoder.finish()));
        assert!(read_back(&device, &queue, &target).iter().all(|&b| b == 0xFF));
    }
}
