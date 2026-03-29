use pixels::wgpu::{self, util::DeviceExt};
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::ReferenceOrbit;
use rsfractal_mandelbrot::range::Range;

const COLORING_SIZE: u32 = 4096;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Params {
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
struct PerturbationParams {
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
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::ImageDataLayout {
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
    pub(crate) fn new(pixels: &pixels::Pixels, mandelbrot: &Mandelbrot) -> Self {
        Self::create(
            pixels.device(),
            pixels.queue(),
            mandelbrot,
            pixels.render_texture_format(),
        )
    }

    pub(crate) fn new_headless(device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> Self {
        Self::create(device, queue, mandelbrot, wgpu::TextureFormat::Bgra8UnormSrgb)
    }

    fn create(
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
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: "vs_main",
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent::REPLACE,
                        alpha: wgpu::BlendComponent::REPLACE,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
        });

        // Perturbation pipeline setup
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
                bind_group_layouts: &[&perturbation_bind_group_layout],
                push_constant_ranges: &[],
            });

            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: None,
                layout: Some(&perturbation_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &perturbation_module,
                    entry_point: "vs_main",
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &perturbation_module,
                    entry_point: "fs_main",
                    targets: &[Some(wgpu::ColorTargetState {
                        format: texture_format,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent::REPLACE,
                            alpha: wgpu::BlendComponent::REPLACE,
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview: None,
            })
        };

        // Blit pipeline: scales offscreen texture to surface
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
            bind_group_layouts: &[&blit_bind_group_layout],
            push_constant_ranges: &[],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_module,
                entry_point: "vs_main",
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_module,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent::REPLACE,
                        alpha: wgpu::BlendComponent::REPLACE,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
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
        let ranges = mandelbrot.ranges();
        let params = Params {
            real_range: ranges[2],
            imaginary_range: ranges[3],
            viewport: [viewport_width, viewport_height],
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            exponent: mandelbrot.exponent,
            _padding: [0u8; 12],
        };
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

        // zoom_norm and ref_offset_norm computed in f64 on CPU to avoid
        // FTZ and precision loss, then cast to f32 for GPU upload.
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

        let params = PerturbationParams {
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
        };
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
        if let Some(off) = &self.offscreen {
            if off.width == width && off.height == height {
                return;
            }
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
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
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

    /// Render fractal at logical_size, then blit scaled to the surface.
    pub(crate) fn render_scaled(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surface: &wgpu::TextureView,
        mandelbrot: &Mandelbrot,
        logical_width: u32,
        logical_height: u32,
        use_perturbation: bool,
    ) {
        self.ensure_offscreen(device, logical_width, logical_height);
        let offscreen = self.offscreen.as_ref().unwrap();

        // Pass 1: render fractal to offscreen at logical resolution
        if use_perturbation {
            self.set_perturbation_params(queue, mandelbrot, logical_width as f32, logical_height as f32);
            self.render_perturbation(encoder, &offscreen.view, (0, 0, logical_width, logical_height));
        } else {
            self.set_params(queue, mandelbrot, logical_width as f32, logical_height as f32);
            self.render(encoder, &offscreen.view, (0, 0, logical_width, logical_height));
        }

        // Pass 2: blit offscreen to surface (scaled to fill)
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        rpass.set_pipeline(&self.blit_pipeline);
        rpass.set_bind_group(0, &offscreen.bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    pub(crate) fn render_to_image(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        width: u32,
        height: u32,
        use_perturbation: bool,
        texture_format: wgpu::TextureFormat,
    ) -> Vec<u8> {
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
        let padded_bytes_per_row = (unpadded_bytes_per_row + align - 1) / align * align;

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
            wgpu::ImageCopyTexture {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::ImageCopyBuffer {
                buffer: &staging_buffer,
                layout: wgpu::ImageDataLayout {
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
        device.poll(wgpu::Maintain::Wait);
        receiver.recv().unwrap().unwrap();

        let data = buffer_slice.get_mapped_range();
        let is_bgra = matches!(
            texture_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let mut result = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let offset = (row * padded_bytes_per_row) as usize;
            let row_data = &data[offset..offset + unpadded_bytes_per_row as usize];
            if is_bgra {
                for pixel in row_data.chunks_exact(4) {
                    result.extend_from_slice(&[pixel[2], pixel[1], pixel[0], pixel[3]]);
                }
            } else {
                result.extend_from_slice(row_data);
            }
        }

        drop(data);
        staging_buffer.unmap();
        result
    }
}
