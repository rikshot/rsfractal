use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::ReferenceOrbit;
use rsfractal_mandelbrot::range::Range;
use wgpu::{self, util::DeviceExt};

const COLORING_SIZE: u32 = 4096;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct Params {
    real_range: Range,
    imaginary_range: Range,
    viewport: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    exponent: f32,
    _padding: [u8; 12],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(crate) struct PerturbationParams {
    viewport: [f32; 2],
    zoom: [f32; 2],
    reference_offset: [f32; 2],
    center: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    orbit_length: u32,
    exponent: f32,
    skip_iterations: u32,
    num_sa_terms: u32,
    sa_zoom_norm: [f32; 2],
    sa_ref_offset_norm: [f32; 2],
}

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
        let ranges = mandelbrot.ranges();
        Params {
            real_range: ranges[2],
            imaginary_range: ranges[3],
            viewport: [viewport_width, viewport_height],
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            exponent: mandelbrot.exponent,
            _padding: [0u8; 12],
        }
    }
}

impl PerturbationParams {
    fn from_mandelbrot(mandelbrot: &Mandelbrot, viewport_width: f32, viewport_height: f32) -> Self {
        let orbit_length = mandelbrot
            .reference_orbit
            .as_ref()
            .map(|o| o.escape_iteration.min(mandelbrot.max_iterations))
            .unwrap_or(0) as u32;

        let (skip_iterations, num_sa_terms, sa_scale) = mandelbrot
            .reference_orbit
            .as_ref()
            .and_then(|o| o.sa_coefficients.as_ref())
            .map(|sa| (sa.skip_iterations as u32, sa.coefficients.len() as u32, sa.scale))
            .unwrap_or((0, 0, 1.0));

        let sa_zoom_norm = if sa_scale > 0.0 {
            [
                (mandelbrot.zoom.x / sa_scale) as f32,
                (mandelbrot.zoom.y / sa_scale) as f32,
            ]
        } else {
            [0.0, 0.0]
        };
        let sa_ref_offset_norm = if sa_scale > 0.0 {
            [
                (mandelbrot.reference_offset.0 / sa_scale) as f32,
                (mandelbrot.reference_offset.1 / sa_scale) as f32,
            ]
        } else {
            [0.0, 0.0]
        };

        PerturbationParams {
            viewport: [viewport_width, viewport_height],
            zoom: [mandelbrot.zoom.x as f32, mandelbrot.zoom.y as f32],
            reference_offset: [
                mandelbrot.reference_offset.0 as f32,
                mandelbrot.reference_offset.1 as f32,
            ],
            center: [mandelbrot.position.x, mandelbrot.position.y],
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            orbit_length,
            exponent: mandelbrot.exponent,
            skip_iterations,
            num_sa_terms,
            sa_zoom_norm,
            sa_ref_offset_norm,
        }
    }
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

#[allow(dead_code)]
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
    reference_orbit_buffer: Option<wgpu::Buffer>,
    sa_coefficient_buffer: Option<wgpu::Buffer>,
    // Render at logical resolution, then scale to surface
    offscreen: Option<OffscreenTarget>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    texture_format: wgpu::TextureFormat,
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

        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &[0u8; std::mem::size_of::<Params>()],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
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
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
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

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&coloring_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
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
        });

        let perturbation_params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &[0u8; std::mem::size_of::<PerturbationParams>()],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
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
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<PerturbationParams>() as u64),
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
            ],
        });

        let perturbation_pipeline = {
            let perturbation_shader = wgpu::include_wgsl!("perturbation.wgsl");
            let perturbation_module = device.create_shader_module(perturbation_shader);

            let perturbation_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(&perturbation_bind_group_layout)],
                immediate_size: 0,
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&perturbation_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &perturbation_module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &perturbation_module,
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
        };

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
        let blit_shader = wgpu::include_wgsl!("blit.wgsl");
        let blit_module = device.create_shader_module(blit_shader);
        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&blit_bind_group_layout)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_module,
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
        });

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
            reference_orbit_buffer: None,
            sa_coefficient_buffer: None,
            offscreen: None,
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
            texture_format,
        }
    }

    pub(crate) fn update_coloring(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) {
        let data = bake_coloring_data(mandelbrot);
        self.coloring_texture = upload_coloring_texture(device, queue, &data);
        self.coloring_texture_view = self.coloring_texture.create_view(&Default::default());
        self.bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.coloring_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        if let (Some(orbit_buffer), Some(sa_buffer)) = (&self.reference_orbit_buffer, &self.sa_coefficient_buffer) {
            self.perturbation_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.perturbation_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.perturbation_params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.coloring_texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: orbit_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: sa_buffer.as_entire_binding(),
                    },
                ],
            }));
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
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: render_target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            ..Default::default()
        });
        rpass.set_pipeline(&self.render_pipeline);
        rpass.set_bind_group(0, &self.bind_group, &[]);
        rpass.set_scissor_rect(clip_rect.0, clip_rect.1, clip_rect.2, clip_rect.3);
        rpass.draw(0..3, 0..1);
    }

    pub(crate) fn update_perturbation(&mut self, device: &wgpu::Device, orbit: &ReferenceOrbit) {
        let orbit_values: Vec<[f32; 2]> = orbit.values.iter().map(|v| [v[0] as f32, v[1] as f32]).collect();
        let orbit_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&orbit_values),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let sa_coeffs: Vec<[f32; 2]> = orbit
            .sa_coefficients
            .as_ref()
            .map(|sa| sa.coefficients.iter().map(|c| [c[0] as f32, c[1] as f32]).collect())
            .unwrap_or_else(|| vec![[0.0, 0.0]]);
        let sa_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&sa_coeffs),
            usage: wgpu::BufferUsages::STORAGE,
        });

        self.perturbation_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.perturbation_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.perturbation_params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.coloring_texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: orbit_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: sa_buffer.as_entire_binding(),
                },
            ],
        }));

        self.reference_orbit_buffer = Some(orbit_buffer);
        self.sa_coefficient_buffer = Some(sa_buffer);
    }

    pub(crate) fn set_perturbation_params(
        &self,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        viewport_width: f32,
        viewport_height: f32,
    ) {
        let params = PerturbationParams::from_mandelbrot(mandelbrot, viewport_width, viewport_height);
        queue.write_buffer(&self.perturbation_params_buffer, 0, bytemuck::bytes_of(&params));
    }

    pub(crate) fn render_perturbation(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        render_target: &wgpu::TextureView,
        clip_rect: (u32, u32, u32, u32),
    ) {
        if let Some(bind_group) = &self.perturbation_bind_group {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: render_target,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            });
            rpass.set_pipeline(&self.perturbation_pipeline);
            rpass.set_bind_group(0, bind_group, &[]);
            rpass.set_scissor_rect(clip_rect.0, clip_rect.1, clip_rect.2, clip_rect.3);
            rpass.draw(0..3, 0..1);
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
    ) -> Self {
        let vp_w = logical_width as f32;
        let vp_h = logical_height as f32;

        let params = Params::from_mandelbrot(mandelbrot, vp_w, vp_h);
        let perturbation_params = PerturbationParams::from_mandelbrot(mandelbrot, vp_w, vp_h);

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
