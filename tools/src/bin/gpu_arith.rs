use clap::Parser;
use rsfractal_gpu::device::request_device;
use rsfractal_gpu::testing::run_kernel;
use rsfractal_gpu::{cleared, read_back, texture, wgpu};
use rsfractal_mandelbrot::mandelbrot::linear_to_srgb;
use rsfractal_tools::rng::Rng;
use rsfractal_tools::timing::{quantile, sorted};

/// Measures how this machine's GPU does f32 arithmetic in shaders, compared with
/// the CPU: fused multiply-adds, transcendentals, `round`, subnormals, texture
/// filter weights and sRGB encoding.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args;

fn uniform(rng: &mut Rng, lo: f64, hi: f64) -> f32 {
    (lo + (hi - lo) * rng.unit()) as f32
}

fn log_uniform(rng: &mut Rng, lo: f64, hi: f64) -> f32 {
    (lo.ln() + (hi.ln() - lo.ln()) * rng.unit()).exp() as f32
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    fn new() -> Self {
        let (adapter, device, queue) = request_device(&wgpu::Instance::default(), None);
        println!("adapter: {:?}", adapter.get_info().name);
        Gpu { device, queue }
    }

    fn compute(&self, body: &str, input: &[[f32; 4]]) -> Vec<[f32; 4]> {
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
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        run_kernel(&self.device, &self.queue, &module, "main", input, input.len())
    }

    /// One pixel per input, 256 to a row. `body` returns the colour, from `v` (its input), `palette` and
    /// `palette_sampler`.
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
                targets: &[Some(format.into())],
            }),
            cache: None,
            multiview_mask: None,
        });
        let input_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(input),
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
        // The automatic layout only has the bindings that `body` uses.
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
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC;
        let target = texture(device, "target", (width, height), format, usage);
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[cleared(&view, wgpu::Color::BLACK)],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        read_back(device, &self.queue, &target)
    }
}

fn ulps(got: f32, exact: f64) -> f64 {
    let rounded = exact as f32;
    if got == rounded {
        return 0.0;
    }
    let ulp = (f32::from_bits(rounded.abs().to_bits() + 1) - rounded.abs()) as f64;
    (got as f64 - exact).abs() / ulp
}

fn histogram(name: &str, errors: Vec<f64>) {
    let exact = errors.iter().filter(|e| **e == 0.0).count();
    let sorted = sorted(errors);
    println!(
        "  {name:<34} correctly rounded {:6.2}%, ulps p50 {:.2} p99 {:.2} max {:.2}",
        100.0 * exact as f64 / sorted.len() as f64,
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

    let input: Vec<[f32; 4]> = (0..N)
        .map(|_| std::array::from_fn(|_| uniform(&mut rng, -2.0, 2.0)))
        .collect();
    let out = gpu.compute(
        "output[i] = vec4f(v.x * v.y + v.z, fma(v.x, v.y, v.z), v.x * v.y - v.z * v.w, v.x * v.x + v.y * v.y);",
        &input,
    );
    let count = |f: &dyn Fn(&[f32; 4], &[f32; 4]) -> bool| input.iter().zip(&out).filter(|(v, o)| f(v, o)).count();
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
    let out = gpu.compute("output[i] = vec4f(log(v.x), log2(v.y), exp2(v.z), 0.0);", &input);
    println!("transcendentals ({N} inputs):");
    let errors = |f: &dyn Fn(&[f32; 4], &[f32; 4]) -> f64| -> Vec<f64> {
        input.iter().zip(&out).map(|(v, o)| f(v, o)).collect()
    };
    histogram("log(x), x in [1, 1e30]", errors(&|v, o| ulps(o[0], (v[0] as f64).ln())));
    histogram(
        "log2(x), x in [0.5, 3]",
        errors(&|v, o| ulps(o[1], (v[1] as f64).log2())),
    );
    histogram(
        "exp2(x), x in [-20, 0]",
        errors(&|v, o| ulps(o[2], (v[2] as f64).exp2())),
    );
    let powers: Vec<[f32; 4]> = input
        .iter()
        .map(|v| [(v[0] * 1e-3).fract() + 1e-4, v[3], 0.0, 0.0])
        .collect();
    let raised = gpu.compute("output[i] = vec4f(pow(v.x, v.y), 0.0, 0.0, 0.0);", &powers);
    let pow_errors = powers
        .iter()
        .zip(&raised)
        .map(|(v, o)| ulps(o[0], (v[0] as f64).powf(v[1] as f64)))
        .collect();
    histogram("pow(x, {0.7, 1, 1.3}), x in (0, 1]", pow_errors);
    let cpu: Vec<f64> = input.iter().map(|v| ulps(v[0].ln(), (v[0] as f64).ln())).collect();
    histogram("CPU f32::ln, for comparison", cpu);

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
    let out = bytemuck::pod_collect_to_vec::<u8, [f32; 4]>(&gpu.fragment(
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
