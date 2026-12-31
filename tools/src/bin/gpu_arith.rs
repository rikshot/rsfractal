use clap::Parser;
use rsfractal_gpu::device::request_device;
use rsfractal_gpu::testing::run_kernel;
use rsfractal_gpu::wgpu;
use rsfractal_tools::rng::Rng;
use rsfractal_tools::timing::{percent, quantile, sorted};

/// Measures how this machine's GPU does f32 arithmetic in shaders, compared with
/// the CPU: fused multiply-adds, transcendentals, `round` and subnormals.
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
        percent(exact, sorted.len()),
        quantile(&sorted, 0.5),
        quantile(&sorted, 0.99),
        quantile(&sorted, 1.0)
    );
}

fn share(matches: usize, of: usize) -> String {
    format!("{:6.2}%", percent(matches, of))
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
}
