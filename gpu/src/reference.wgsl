// What the perturbation shaders need: the view's parameters and the reference orbit.

// Must match `PerturbationParams` in renderer.rs.
struct PerturbationParams {
    stripes: Stripes,
    // Pixel to d0, which is dc over 2^scale_exponent.
    d_step_x: vec2f,
    d_step_y: vec2f,
    d_origin: vec2f,
    bailout: f32,
    max_iterations: u32,
    // The BLA table's levels and the size of the lowest; each is half the one below.
    bla_levels: u32,
    bla_level0: u32,
    scale_exponent: i32,
    distance_scale: i32,
    distance_bias: f32,
    // `Stripes::steps`
    stripe_steps: u32,
    // From the c of the view's jumps to the reference.
    jump_offset: vec2f,
    // `Limits` in jumps.rs.
    apart: i32,
    landing: i32,
    // `Starts::power` and `Starts::spread`.
    power: i32,
    start_spread: i32,
}

@group(0) @binding(0)
var<uniform> params: PerturbationParams;

// The orbit's values as plain f32, zero below its range.
@group(0) @binding(2)
var<storage, read> reference: array<vec2f>;

// (Z + z)*w + d, which is 2*Z*delta + delta^2 + dc over S.
fn exact_step(reference_z: vec2f, z: vec2f, w: vec2f, d: vec2f) -> vec2f {
    return along(reference_z + z, w, d);
}

// dc over 2^scale_exponent.
fn d_of(pixel: vec2u) -> vec2f {
    let point = centre_of(pixel);
    return fma(vec2f(point.x), params.d_step_x, point.y * params.d_step_y) + params.d_origin;
}

// dc over S.
fn moved_c(pixel: vec2u) -> vec2f {
    return scaled(d_of(pixel), params.scale_exponent - PINNED);
}

fn finish(pixel: vec2u, escaped: bool, n: u32, size: f32, z: vec2f, stripes: f32, dz: Dzdc) {
    let distance = Distance(params.distance_scale, params.distance_bias);
    keep(pixel, escaped, n, size, z, stripes, dz, distance);
}
