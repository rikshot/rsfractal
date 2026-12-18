use std::sync::Arc;

use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::ReferenceOrbit;
use wgpu::{self, util::DeviceExt};

const COLORING_SIZE: u32 = 4096;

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

fn is_bgra(format: wgpu::TextureFormat) -> bool {
    matches!(
        format,
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// Swaps the R and B channels. Self-inverse, so it converts either direction.
fn swap_rb(pixels: &[u8]) -> Vec<u8> {
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect()
}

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
    /// `bla` is the uploaded table's `(levels, level-0 entry count)`, or `None`
    /// when nothing is bound — the shader then takes every iteration exactly.
    fn from_mandelbrot(
        mandelbrot: &Mandelbrot,
        viewport_width: f32,
        viewport_height: f32,
        bla: Option<(usize, usize)>,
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
            bla_levels: bla.map_or(0, |(levels, _)| levels as u32),
            bla_level0: bla.map_or(0, |(_, level0)| level0 as u32),
        }
    }
}

/// All three pipelines draw a full-screen triangle with identical fixed-function
/// state; only the shader module and its bind group layout differ.
fn fullscreen_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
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
            entry_point: Some("fs_main"),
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

/// Clears the target and draws one full-screen triangle through `pipeline`.
fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    clip_rect: (u32, u32, u32, u32),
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
    rpass.set_scissor_rect(clip_rect.0, clip_rect.1, clip_rect.2, clip_rect.3);
    rpass.draw(0..3, 0..1);
}

/// Fractal shader bindings: params uniform, coloring LUT, sampler.
fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    coloring: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(coloring),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// The fractal bindings plus the orbit and SA storage buffers.
fn make_perturbation_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    params: &wgpu::Buffer,
    coloring: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    buffers: &PerturbationBuffers,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(coloring),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: buffers.orbit.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: buffers.bla_coefficients.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: buffers.bla_radii.as_entire_binding(),
            },
        ],
    })
}

fn bake_coloring_data(mandelbrot: &Mandelbrot) -> Vec<u8> {
    let mut data = vec![0; (COLORING_SIZE * 4) as usize];
    for i in 0..COLORING_SIZE {
        let s = i as f32 / (COLORING_SIZE - 1) as f32;
        let color = mandelbrot.color_at(s);
        data[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&color.to_rgba8());
    }
    data
}

fn upload_coloring_texture(device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) -> wgpu::Texture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: COLORING_SIZE,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(COLORING_SIZE * 4),
            rows_per_image: None,
        },
        wgpu::Extent3d {
            width: COLORING_SIZE,
            height: 1,
            depth_or_array_layers: 1,
        },
    );

    texture
}

pub(crate) struct MandelbrotRenderer {
    params_buffer: wgpu::Buffer,
    coloring_texture: wgpu::Texture,
    coloring_texture_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    render_pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    perturbation_pipeline: wgpu::RenderPipeline,
    perturbation_bind_group_layout: wgpu::BindGroupLayout,
    perturbation_params_buffer: wgpu::Buffer,
    perturbation_bind_group: Option<wgpu::BindGroup>,
    perturbation_buffers: Option<PerturbationBuffers>,
    // Render at logical resolution, then scale to surface
    offscreen: Option<OffscreenTarget>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    texture_format: wgpu::TextureFormat,
}

/// The orbit and its BLA table, bound together by the perturbation pipeline.
struct PerturbationBuffers {
    /// The orbit these were built from, so a repeat upload can be skipped and
    /// the params can never describe a table the GPU is not holding.
    source: Arc<ReferenceOrbit>,
    orbit: wgpu::Buffer,
    bla_coefficients: wgpu::Buffer,
    bla_radii: wgpu::Buffer,
    /// `(levels, level-0 entry count)`, or `None` for an empty table.
    bla: Option<(usize, usize)>,
}

struct OffscreenTarget {
    #[allow(dead_code)] // kept alive for the view
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

impl MandelbrotRenderer {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        texture_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = wgpu::include_wgsl!("mandelbrot.wgsl");
        let module = device.create_shader_module(shader);

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: uniform_size::<Params>(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let data = bake_coloring_data(mandelbrot);
        let coloring_texture = upload_coloring_texture(device, queue, &data);
        let coloring_texture_view = coloring_texture.create_view(&Default::default());

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(uniform_size::<Params>()),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = make_bind_group(
            device,
            &bind_group_layout,
            &params_buffer,
            &coloring_texture_view,
            &sampler,
        );

        let render_pipeline = fullscreen_pipeline(device, &module, &bind_group_layout, texture_format);

        let perturbation_params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: uniform_size::<PerturbationParams>(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let perturbation_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(uniform_size::<PerturbationParams>()),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let perturbation_module = device.create_shader_module(wgpu::include_wgsl!("perturbation.wgsl"));
        let perturbation_pipeline = fullscreen_pipeline(
            device,
            &perturbation_module,
            &perturbation_bind_group_layout,
            texture_format,
        );

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blit_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_module = device.create_shader_module(wgpu::include_wgsl!("blit.wgsl"));
        let blit_pipeline = fullscreen_pipeline(device, &blit_module, &blit_bind_group_layout, texture_format);

        Self {
            params_buffer,
            coloring_texture,
            coloring_texture_view,
            sampler,
            render_pipeline,
            bind_group_layout,
            bind_group,
            perturbation_pipeline,
            perturbation_bind_group_layout,
            perturbation_params_buffer,
            perturbation_bind_group: None,
            perturbation_buffers: None,
            offscreen: None,
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
            texture_format,
        }
    }

    fn build_perturbation_bind_group(&self, device: &wgpu::Device, buffers: &PerturbationBuffers) -> wgpu::BindGroup {
        make_perturbation_bind_group(
            device,
            &self.perturbation_bind_group_layout,
            &self.perturbation_params_buffer,
            &self.coloring_texture_view,
            &self.sampler,
            buffers,
        )
    }

    pub(crate) fn update_coloring(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) {
        let data = bake_coloring_data(mandelbrot);
        self.coloring_texture = upload_coloring_texture(device, queue, &data);
        self.coloring_texture_view = self.coloring_texture.create_view(&Default::default());
        self.bind_group = make_bind_group(
            device,
            &self.bind_group_layout,
            &self.params_buffer,
            &self.coloring_texture_view,
            &self.sampler,
        );

        if let Some(buffers) = &self.perturbation_buffers {
            let bind_group = self.build_perturbation_bind_group(device, buffers);
            self.perturbation_bind_group = Some(bind_group);
        }
    }

    pub(crate) fn set_params(
        &self,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        viewport_width: f32,
        viewport_height: f32,
    ) {
        let params = Params::from_mandelbrot(mandelbrot, viewport_width, viewport_height);
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));
    }

    pub(crate) fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_target: &wgpu::TextureView,
        clip_rect: (u32, u32, u32, u32),
    ) {
        draw_fullscreen(
            encoder,
            render_target,
            &self.render_pipeline,
            &self.bind_group,
            clip_rect,
        );
    }

    /// Upload `orbit` and its BLA table, unless they are already resident.
    pub(crate) fn update_perturbation(&mut self, device: &wgpu::Device, orbit: &Arc<ReferenceOrbit>) {
        if self
            .perturbation_buffers
            .as_ref()
            .is_some_and(|b| Arc::ptr_eq(&b.source, orbit))
        {
            return;
        }

        let storage = |contents: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                // A zero-length storage buffer fails validation. The shader
                // guards both cases anyway: it rejects a reference shorter than
                // two entries, and an empty table reaches it as zero levels.
                contents: if contents.is_empty() { &[0u8; 16] } else { contents },
                usage: wgpu::BufferUsages::STORAGE,
            })
        };

        let bla = &orbit.bla;
        let buffers = PerturbationBuffers {
            source: orbit.clone(),
            orbit: storage(bytemuck::cast_slice(&orbit.values)),
            bla_coefficients: storage(bytemuck::cast_slice(bla.coefficients())),
            bla_radii: storage(bytemuck::cast_slice(bla.radii())),
            bla: (bla.levels() > 0).then_some((bla.levels(), bla.level0())),
        };
        self.perturbation_bind_group = Some(self.build_perturbation_bind_group(device, &buffers));
        self.perturbation_buffers = Some(buffers);
    }

    /// The table the GPU is holding, as `(levels, level-0 entry count)`.
    pub(crate) fn uploaded_bla(&self) -> Option<(usize, usize)> {
        self.perturbation_buffers.as_ref().and_then(|b| b.bla)
    }

    pub(crate) fn set_perturbation_params(
        &self,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        viewport_width: f32,
        viewport_height: f32,
    ) {
        let params =
            PerturbationParams::from_mandelbrot(mandelbrot, viewport_width, viewport_height, self.uploaded_bla());
        queue.write_buffer(&self.perturbation_params_buffer, 0, bytemuck::bytes_of(&params));
    }

    pub(crate) fn render_perturbation(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_target: &wgpu::TextureView,
        clip_rect: (u32, u32, u32, u32),
    ) {
        if let Some(bind_group) = &self.perturbation_bind_group {
            draw_fullscreen(
                encoder,
                render_target,
                &self.perturbation_pipeline,
                bind_group,
                clip_rect,
            );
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
            format: self.texture_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.blit_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });
        self.offscreen = Some(OffscreenTarget {
            texture,
            view,
            bind_group,
            width,
            height,
        });
    }

    pub(crate) fn render_to_image(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        width: u32,
        height: u32,
        use_perturbation: bool,
    ) -> Vec<u8> {
        let texture_format = self.texture_format;
        if use_perturbation {
            self.set_perturbation_params(queue, mandelbrot, width as f32, height as f32);
        } else {
            self.set_params(queue, mandelbrot, width as f32, height as f32);
        }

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
            format: texture_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texture_view = texture.create_view(&Default::default());

        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;

        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("debug_staging"),
            size: (padded_bytes_per_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&Default::default());

        if use_perturbation {
            self.render_perturbation(&mut encoder, &texture_view, (0, 0, width, height));
        } else {
            self.render(&mut encoder, &texture_view, (0, 0, width, height));
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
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

        let mut result = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let offset = (row * padded_bytes_per_row) as usize;
            let row_data = &data[offset..offset + unpadded_bytes_per_row as usize];
            result.extend_from_slice(row_data);
        }

        if is_bgra(texture_format) {
            result = swap_rb(&result);
        }

        drop(data);
        staging_buffer.unmap();
        result
    }
}

/// Persistent GPU resources for the fractal, stored in egui's CallbackResources.
pub(crate) struct FractalResources {
    pub renderer: MandelbrotRenderer,
    /// Updated each frame AFTER perturbation state is finalized.
    pub frame_params: Option<FrameRenderParams>,
    /// Set true when frame_params change. prepare() clears after rendering.
    pub needs_render: bool,
}

/// All parameters needed to render one frame, set after perturbation update.
pub(crate) struct FrameRenderParams {
    pub gpu_rendering: bool,
    pub use_perturbation: bool,
    pub params: Params,
    pub perturbation_params: PerturbationParams,
    pub logical_width: u32,
    pub logical_height: u32,
    pub cpu_pixels: Option<Vec<u8>>,
    pub cpu_width: u32,
    pub cpu_height: u32,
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

        let Some(fp) = &res.frame_params else {
            return Vec::new();
        };

        let w = fp.logical_width.max(1);
        let h = fp.logical_height.max(1);

        if fp.gpu_rendering {
            res.renderer.ensure_offscreen(device, w, h);
            let offscreen_view = &res.renderer.offscreen.as_ref().unwrap().view;

            if fp.use_perturbation {
                queue.write_buffer(
                    &res.renderer.perturbation_params_buffer,
                    0,
                    bytemuck::bytes_of(&fp.perturbation_params),
                );
                res.renderer.render_perturbation(encoder, offscreen_view, (0, 0, w, h));
            } else {
                queue.write_buffer(&res.renderer.params_buffer, 0, bytemuck::bytes_of(&fp.params));
                res.renderer.render(encoder, offscreen_view, (0, 0, w, h));
            }
        } else if let Some(pixels) = &fp.cpu_pixels {
            res.renderer.ensure_offscreen(device, fp.cpu_width, fp.cpu_height);
            let offscreen = res.renderer.offscreen.as_ref().unwrap();

            // CPU renders RGBA, but offscreen texture may be BGRA — swap if needed
            let upload_data;
            let upload_ref: &[u8] = if is_bgra(res.renderer.texture_format) {
                upload_data = swap_rb(pixels);
                &upload_data
            } else {
                pixels
            };

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &offscreen.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                upload_ref,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(fp.cpu_width * 4),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: fp.cpu_width,
                    height: fp.cpu_height,
                    depth_or_array_layers: 1,
                },
            );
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

impl FrameRenderParams {
    pub(crate) fn from_mandelbrot(
        mandelbrot: &Mandelbrot,
        gpu_rendering: bool,
        logical_width: u32,
        logical_height: u32,
        cpu_pixels: Option<Vec<u8>>,
        bla: Option<(usize, usize)>,
    ) -> Self {
        let vp_w = logical_width as f32;
        let vp_h = logical_height as f32;

        let params = Params::from_mandelbrot(mandelbrot, vp_w, vp_h);
        let perturbation_params = PerturbationParams::from_mandelbrot(mandelbrot, vp_w, vp_h, bla);

        Self {
            gpu_rendering,
            use_perturbation: mandelbrot.perturbation_active,
            cpu_pixels,
            cpu_width: mandelbrot.width as u32,
            cpu_height: mandelbrot.height as u32,
            params,
            perturbation_params,
            logical_width,
            logical_height,
        }
    }
}
