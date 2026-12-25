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
    // Where the first rows begin in la_starts.
    la_words: u32,
    // From the c of the view's jumps to the reference.
    jump_offset: vec2f,
    // `Limits` in jumps.rs.
    apart: i32,
    landing: i32,
    // `Starts::power` and `Starts::spread`.
    power: i32,
    start_spread: i32,
    // `Stripes::steps`
    stripe_steps: u32,
}

@group(0) @binding(0)
var<uniform> params: PerturbationParams;

// The orbit's values as plain f32, zero below its range.
@group(0) @binding(2)
var<storage, read> reference: array<vec2f>;

// The scale for pinned corrections, the log2 |delta| to pin at, the least |w| to stay pinned,
// and the largest bailout to pin under.
const PINNED: i32 = -24;
const PIN_BITS: i32 = -22;
const PINNED_LEAST: f32 = 1.0;
const PINNED_BAILOUT: f32 = 274877906944.0;
// For a view with no table to go back to.
const PINNED_LEAST_ALONE: f32 = 3.7252902984619140625e-9;
const PIN_BITS_ALONE: i32 = -50;

// (Z + z)*w + d, which is 2*Z*delta + delta^2 + dc over S.
fn exact_step(reference_z: vec2f, z: vec2f, w: vec2f, d: vec2f) -> vec2f {
    let t = reference_z + z;
    return vec2f(
        fma(t.x, w.x, fma(-t.y, w.y, d.x)),
        fma(t.x, w.y, fma(t.y, w.x, d.y)),
    );
}

fn finish(pixel: vec2u, escaped: bool, n: u32, size: f32, z: vec2f, dz: Dzdc) {
    let distance = Distance(params.distance_scale, params.distance_bias);
    keep(pixel, escaped, n, size, z, 0.0, dz, distance);
}
