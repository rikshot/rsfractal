// What both perturbation shaders need: the reference orbit, and where each pixel starts.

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
}

@group(0) @binding(0)
var<uniform> params: PerturbationParams;

// The orbit's values as plain f32, zero below its range.
@group(0) @binding(2)
var<storage, read> reference: array<vec2f>;

// `Start`s in series.rs, ten texels each. A row of tiles is a row of texels.
@group(3) @binding(0)
var starts: texture_2d<u32>;

const CEILING: i32 = 60;

// WGSL leaves large exponents indeterminate, and the ceiling keeps a square finite.
fn scale_by(v: f32, exponent: i32) -> f32 {
    return ldexp(v, clamp(exponent, -149, CEILING));
}

fn scaled(v: vec2f, e: i32) -> vec2f {
    return vec2f(scale_by(v.x, e), scale_by(v.y, e));
}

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

// `Start::correction` and `Start::slope`.
struct Start {
    // delta over 2^k.
    w: vec2f,
    k: i32,
    m: u32,
    // Zero if there is no head start.
    n: u32,
    // dz/dc over 2^(k - scale_exponent).
    slope: vec2f,
}

// Two terms to a texel.
fn horner(first: vec2u, u: vec2f) -> vec2f {
    var q = vec2f(0.0, 0.0);
    for (var i = TERMS / 2u; i > 0u; i--) {
        let c = bitcast<vec4f>(textureLoad(starts, first + vec2u(i - 1u, 0u), 0));
        q = vec2f(fma(u.x, q.x, fma(-u.y, q.y, c.z)), fma(u.x, q.y, fma(u.y, q.x, c.w)));
        q = vec2f(fma(u.x, q.x, fma(-u.y, q.y, c.x)), fma(u.x, q.y, fma(u.y, q.x, c.y)));
    }
    return q;
}

// `PerturbationBasis::head`, for a point in pixels.
fn start_of(at: vec2f) -> Start {
    let tiles = textureDimensions(starts) / vec2u(TERMS + 2u, 1u);
    let cell = min(vec2u(max(at / TILE, vec2f(0.0))), tiles - 1u);
    let first = vec2u(cell.x * (TERMS + 2u), cell.y);
    let head = textureLoad(starts, first, 0);
    let skip = textureLoad(starts, first + vec2u(1u, 0u), 0).x;
    if skip == 0u {
        return Start(vec2f(0.0, 0.0), 0, 0u, 0u, vec2f(0.0, 0.0));
    }
    let e = at - (vec2f(cell) + 0.5) * TILE;
    let u = fma(vec2f(e.x), params.d_step_x, e.y * params.d_step_y);
    let w = bitcast<vec2f>(head.xy) + cmul(u, horner(first + vec2u(2u, 0u), u));
    var slope = vec2f(0.0, 0.0);
    if SHADED {
        slope = horner(first + vec2u(2u + TERMS / 2u, 0u), u);
    }
    return Start(w, bitcast<i32>(head.z), head.w, skip, slope);
}
