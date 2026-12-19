use clap::Parser;
use egui_wgpu::wgpu;
use rsfractal_mandelbrot::mandelbrot::linear_to_srgb;
use rsfractal_tools::rng::Rng;
use rsfractal_tools::timing::quantile;

/// How this machine's GPU does the f32 arithmetic the shaders rely on, measured
/// against what the CPU does — the questions behind every CPU/GPU pixel
/// difference.
///
/// - Contraction: whether `a*b + c` written plainly comes back fused, and whether
///   an explicit `fma` does.
/// - Transcendentals: `log`, `log2`, `exp2` and `pow` in ulps from the correctly
///   rounded answer.
/// - `round` of a half, and whether subnormal results are flushed to zero.
/// - The palette texture: how finely the sampler's linear filter weights are
///   quantised, and how the sRGB render target rounds on the way out against the
///   CPU's encode table.
///
/// wgpu compiles every shader with the Metal compiler's defaults, which is fast
/// math: so this is the arithmetic the GUI's shaders actually get.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args;

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

/// A f32 with a full mantissa, uniform in `[lo, hi)`.
fn uniform(rng: &mut Rng, lo: f64, hi: f64) -> f32 {
    (lo + (hi - lo) * rng.unit()) as f32
}

/// Uniform in its logarithm.
fn log_uniform(rng: &mut Rng, lo: f64, hi: f64) -> f32 {
    (lo.ln() + (hi.ln() - lo.ln()) * rng.unit()).exp() as f32
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn bytes(v: &[[f32; 4]]) -> Vec<u8> {
    v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect()
}

fn texels(b: &[u8]) -> Vec<[f32; 4]> {
    b.as_chunks::<16>()
        .0
        .iter()
        .map(|t| std::array::from_fn(|i| f32::from_le_bytes(t[4 * i..4 * i + 4].try_into().unwrap())))
        .collect()
}

impl Gpu {
    fn new() -> Self {
        let instance = wgpu::Instance::default();
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("a GPU adapter");
        println!("adapter: {:?}", adapter.get_info().name);
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("a device");
        Gpu { device, queue }
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        slice.get_mapped_range().unwrap().to_vec()
    }

    /// `output[i] = <body>` over `input`, where the body sees `v = input[i]`.
    fn compute(&self, body: &str, input: &[[f32; 4]]) -> Vec<[f32; 4]> {
        use wgpu::util::DeviceExt;
        let source = format!(
            "@group(0) @binding(0) var<storage, read> input: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    if i >= arrayLength(&input) {{ return; }}
    let v = input[i];
    {body}
}}"
        );
        let device = &self.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let size = (input.len() * 16) as u64;
        let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &bytes(input),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output.as_entire_binding(),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((input.len() as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        self.queue.submit(std::iter::once(encoder.finish()));
        texels(&self.read(&staging))
    }

    /// A fragment pass, one pixel per input in rows of 256, into a `format`
    /// target.
    /// The shader sees `v = input[pixel]` and the palette as `palette` with
    /// the GUI's sampler `palette_sampler`, and returns `<body>`.
    fn fragment(&self, body: &str, input: &[[f32; 4]], palette: &[[u8; 4]], format: wgpu::TextureFormat) -> Vec<u8> {
        use wgpu::util::DeviceExt;
        let device = &self.device;
        let source = format!(
            "@group(0) @binding(0) var<storage, read> input: array<vec4f>;
@group(0) @binding(1) var palette: texture_2d<f32>;
@group(0) @binding(2) var palette_sampler: sampler;
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4f {{
    var positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[vertex_index], 0.0, 1.0);
}}
@fragment
fn fs_main(@builtin(position) p: vec4f) -> @location(0) vec4f {{
    let v = input[u32(p.y) * 256u + u32(p.x)];
    {body}
}}"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            cache: None,
            multiview_mask: None,
        });
        let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &bytes(input),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let palette = device
            .create_texture_with_data(
                &self.queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: palette.len() as u32,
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
                palette.as_flattened(),
            )
            .create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // Only the bindings the body uses survive into the layout.
        let layout = pipeline.get_bind_group_layout(0);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: input_buffer.as_entire_binding(),
        }];
        if body.contains("palette") {
            entries.push(wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&palette),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(&sampler),
            });
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &entries,
        });
        assert!(input.len().is_multiple_of(256));
        let (width, height) = (256u32, input.len() as u32 / 256);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texel = format.block_copy_size(None).unwrap();
        let row = (width * texel).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(std::iter::once(encoder.finish()));
        let data = self.read(&staging);
        data.chunks(row as usize)
            .flat_map(|r| &r[..(width * texel) as usize])
            .copied()
            .collect()
    }
}

/// Distance in ulps between `got` and the correctly rounded `exact`.
fn ulps(got: f32, exact: f64) -> f64 {
    let rounded = exact as f32;
    if got == rounded {
        return 0.0;
    }
    let ulp = (f32::from_bits(rounded.abs().to_bits() + 1) - rounded.abs()) as f64;
    (got as f64 - exact).abs() / ulp
}

fn histogram(name: &str, errors: &[f64]) {
    let exact = errors.iter().filter(|e| **e == 0.0).count();
    let mut sorted = errors.to_vec();
    sorted.sort_by(f64::total_cmp);
    println!(
        "  {name:<34} correctly rounded {:6.2}%, ulps p50 {:.2} p99 {:.2} max {:.2}",
        100.0 * exact as f64 / errors.len() as f64,
        quantile(&sorted, 0.5),
        quantile(&sorted, 0.99),
        quantile(&sorted, 1.0)
    );
}

fn share(matches: usize, of: usize) -> String {
    format!("{:6.2}%", 100.0 * matches as f64 / of as f64)
}

fn main() {
    Args::parse();
    let gpu = Gpu::new();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    const N: usize = 1 << 16;

    // Contraction.
    let input: Vec<[f32; 4]> = (0..N)
        .map(|_| std::array::from_fn(|_| uniform(&mut rng, -2.0, 2.0)))
        .collect();
    let out = gpu.compute(
        "output[i] = vec4f(v.x * v.y + v.z, fma(v.x, v.y, v.z), v.x * v.y - v.z * v.w, v.x * v.x + v.y * v.y);",
        &input,
    );
    let count = |f: &dyn Fn(&[f32; 4], &[f32; 4]) -> bool| input.iter().zip(&out).filter(|(v, o)| f(v, o)).count();
    // Only the inputs where fusing changes the answer say anything.
    let telling = count(&|v, _| v[0].mul_add(v[1], v[2]) != v[0] * v[1] + v[2]);
    println!("contraction ({telling} of {N} inputs where fusing changes a*b + c):");
    println!(
        "  a*b + c written plainly: fused {}  unfused {}",
        share(
            count(&|v, o| o[0] == v[0].mul_add(v[1], v[2]) && v[0].mul_add(v[1], v[2]) != v[0] * v[1] + v[2]),
            telling
        ),
        share(
            count(&|v, o| o[0] == v[0] * v[1] + v[2] && v[0].mul_add(v[1], v[2]) != v[0] * v[1] + v[2]),
            telling
        ),
    );
    println!(
        "  fma(a, b, c):            fused {}",
        share(count(&|v, o| o[1] == v[0].mul_add(v[1], v[2])), N)
    );
    println!(
        "  a*b - c*d: unfused {}  fma(a,b,-cd) {}  fma(-c,d,ab) {}",
        share(count(&|v, o| o[2] == v[0] * v[1] - v[2] * v[3]), N),
        share(count(&|v, o| o[2] == v[0].mul_add(v[1], -(v[2] * v[3]))), N),
        share(count(&|v, o| o[2] == (-v[2]).mul_add(v[3], v[0] * v[1])), N),
    );
    println!(
        "  a*a + b*b: unfused {}  fma(a,a,bb) {}  fma(b,b,aa) {}",
        share(count(&|v, o| o[3] == v[0] * v[0] + v[1] * v[1]), N),
        share(count(&|v, o| o[3] == v[0].mul_add(v[0], v[1] * v[1])), N),
        share(count(&|v, o| o[3] == v[1].mul_add(v[1], v[0] * v[0])), N),
    );

    let out = gpu.compute("output[i] = vec4f(v.x / v.y, sqrt(abs(v.z)), 0.0, 0.0);", &input);
    let count = |f: &dyn Fn(&[f32; 4], &[f32; 4]) -> bool| input.iter().zip(&out).filter(|(v, o)| f(v, o)).count();
    println!(
        "correctly rounded: a / b {}, sqrt {}",
        share(count(&|v, o| o[0] == v[0] / v[1]), N),
        share(count(&|v, o| o[1] == v[2].abs().sqrt()), N),
    );

    // Transcendentals, over the ranges the smooth colouring feeds them.
    let input: Vec<[f32; 4]> = (0..N)
        .map(|i| {
            [
                log_uniform(&mut rng, 1.0, 1e30),
                uniform(&mut rng, 0.5, 3.0),
                uniform(&mut rng, -20.0, 0.0),
                [0.7f32, 1.0, 1.3][i % 3],
            ]
        })
        .collect();
    let out = gpu.compute(
        "output[i] = vec4f(log(v.x), log2(v.y), exp2(v.z), pow(fract(v.x * 1e-3) + 1e-4, v.w));",
        &input,
    );
    println!("transcendentals ({N} inputs):");
    let errors = |f: &dyn Fn(&[f32; 4], &[f32; 4]) -> f64| -> Vec<f64> {
        input.iter().zip(&out).map(|(v, o)| f(v, o)).collect()
    };
    histogram(
        "log(x), x in [1, 1e30]",
        &errors(&|v, o| ulps(o[0], (v[0] as f64).ln())),
    );
    histogram(
        "log2(x), x in [0.5, 3]",
        &errors(&|v, o| ulps(o[1], (v[1] as f64).log2())),
    );
    histogram(
        "exp2(x), x in [-20, 0]",
        &errors(&|v, o| ulps(o[2], (v[2] as f64).exp2())),
    );
    // `fract` of a product is itself rounded on the GPU, so the base is
    // recomputed the GPU's way: only exact products are kept.
    let pow_errors: Vec<f64> = input
        .iter()
        .zip(&out)
        .filter_map(|(v, o)| {
            let base = (v[0] * 1e-3).fract() + 1e-4;
            (o[3].is_finite()).then(|| ulps(o[3], (base as f64).powf(v[3] as f64)))
        })
        .collect();
    histogram("pow(x, {0.7, 1, 1.3}), x in (0, 1]", &pow_errors);
    let cpu: Vec<f64> = input.iter().map(|v| ulps(v[0].ln(), (v[0] as f64).ln())).collect();
    histogram("CPU f32::ln, for comparison", &cpu);

    // round() of halves and subnormal results.
    let input: Vec<[f32; 4]> = (0..64)
        .map(|i| [i as f32 - 31.5, 1.5e-39, 1e-20, -130.0 + (i % 8) as f32])
        .collect();
    let out = gpu.compute(
        "output[i] = vec4f(round(v.x), v.y * 0.5, v.z * v.z, ldexp(1.0, i32(v.w)));",
        &input,
    );
    let even = input
        .iter()
        .zip(&out)
        .filter(|(v, o)| o[0] == v[0].round_ties_even())
        .count();
    let away = input.iter().zip(&out).filter(|(v, o)| o[0] == v[0].round()).count();
    println!("round(k + 0.5): ties to even {even}/64, away from zero {away}/64");
    println!(
        "subnormals: 1.5e-39 * 0.5 = {:e}, 1e-20^2 = {:e}, ldexp(1, -130) = {:e}  (CPU: {:e}, {:e}, {:e})",
        out[0][1],
        out[0][2],
        out[0][3],
        1.5e-39f32 * 0.5,
        1e-20f32 * 1e-20,
        (-130f32).exp2()
    );

    // The palette sampler: filter weights. A two-texel palette, black and
    // white, sampled across the gap between their centres.
    let samples = 4096;
    let input: Vec<[f32; 4]> = (0..samples)
        .map(|i| [(1.0 + i as f32 / samples as f32) / 4.0, 0.0, 0.0, 0.0])
        .collect();
    let palette = [
        [0u8, 0, 0, 255],
        [0, 0, 0, 255],
        [255, 255, 255, 255],
        [255, 255, 255, 255],
    ];
    let out = texels(&gpu.fragment(
        "return textureSampleLevel(palette, palette_sampler, vec2f(v.x, 0.5), 0.0);",
        &input,
        &palette,
        wgpu::TextureFormat::Rgba32Float,
    ));
    let weights: std::collections::BTreeSet<u32> = out.iter().map(|o| o[0].to_bits()).collect();
    let worst = input
        .iter()
        .zip(&out)
        .map(|(v, o)| (o[0] as f64 - (v[0] as f64 * 4.0 - 1.5).clamp(0.0, 1.0)).abs())
        .fold(0.0, f64::max);
    println!(
        "palette sampler: {} distinct filter weights across a texel (2^{:.1}), worst weight error {worst:.2e}",
        weights.len(),
        (weights.len() as f64).log2()
    );

    // The sRGB target's encode against the exact curve and the CPU's table.
    let values: Vec<[f32; 4]> = (0..N).map(|_| [uniform(&mut rng, 0.0, 1.0), 0.0, 0.0, 1.0]).collect();
    let out = gpu.fragment(
        "return vec4f(v.x, v.x, v.x, 1.0);",
        &values,
        &[[0; 4]; 2],
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    let exact = |l: f64| -> u8 {
        let e = if l <= 0.0031308 {
            12.92 * l
        } else {
            1.055 * l.powf(1.0 / 2.4) - 0.055
        };
        (e * 255.0).round() as u8
    };
    let (mut vs_exact, mut vs_cpu, mut cpu_vs_exact) = (0, 0, 0);
    for (v, o) in values.iter().zip(out.as_chunks::<4>().0) {
        let cpu = linear_to_srgb(v[0]);
        vs_exact += (o[0] != exact(v[0] as f64)) as usize;
        vs_cpu += (o[0] != cpu) as usize;
        cpu_vs_exact += (cpu != exact(v[0] as f64)) as usize;
    }
    println!(
        "sRGB target encode, {N} values: GPU vs exact {vs_exact}, GPU vs CPU table {vs_cpu}, CPU table vs exact {cpu_vs_exact}"
    );
}
