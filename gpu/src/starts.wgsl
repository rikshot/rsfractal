// Where each pixel starts. The shader's own `params` has to have d_step_x and d_step_y.

// `Start`s in series.rs, TERMS + 2 texels each. A row of tiles is a row of texels.
@group(3) @binding(0)
var starts: texture_2d<u32>;

// Keeps a square finite.
const CEILING: i32 = 60;

fn scale_by(v: f32, exponent: i32) -> f32 {
    return v * pow2(clamp(exponent, -127, CEILING));
}

fn scaled(v: vec2f, e: i32) -> vec2f {
    return v * pow2(clamp(e, -127, CEILING));
}

// `Start::correction` and `Start::slope`.
struct Start {
    // delta over 2^k.
    w: vec2f,
    k: i32,
    m: u32,
    // Zero if there is no head start.
    n: u32,
    // See `Spread` in jumps.rs.
    spread: i32,
    // dz/dc over 2^(k - scale_exponent).
    slope: vec2f,
}

// Two terms to a texel.
fn two_of_start(sum: vec2f, first: vec2u, i: u32, u: vec2f) -> vec2f {
    let c = bitcast<vec4f>(textureLoad(starts, first + vec2u(i, 0u), 0));
    let q = vec2f(fma(u.x, sum.x, fma(-u.y, sum.y, c.z)), fma(u.x, sum.y, fma(u.y, sum.x, c.w)));
    return vec2f(fma(u.x, q.x, fma(-u.y, q.y, c.x)), fma(u.x, q.y, fma(u.y, q.x, c.y)));
}

// Written out, as a loop is slower.
fn horner(first: vec2u, u: vec2f) -> vec2f {
    var q = vec2f(0.0, 0.0);
    if TERMS == 16u {
        q = two_of_start(q, first, 7u, u);
        q = two_of_start(q, first, 6u, u);
        q = two_of_start(q, first, 5u, u);
        q = two_of_start(q, first, 4u, u);
    }
    q = two_of_start(q, first, 3u, u);
    q = two_of_start(q, first, 2u, u);
    q = two_of_start(q, first, 1u, u);
    return two_of_start(q, first, 0u, u);
}

fn tiles_of_starts() -> vec2u {
    return textureDimensions(starts) / vec2u(TERMS + 2u, 1u);
}

// The tile of a point in pixels. Points just outside belong to the tiles at the edge.
fn tile_of(at: vec2f) -> vec2u {
    return min(vec2u(max(at / TILE, vec2f(0.0))), tiles_of_starts() - 1u);
}

// `PerturbationBasis::head`, for a point in pixels.
fn start_of(at: vec2f) -> Start {
    let cell = tile_of(at);
    let first = vec2u(cell.x * (TERMS + 2u), cell.y);
    let head = textureLoad(starts, first, 0);
    let more = textureLoad(starts, first + vec2u(1u, 0u), 0);
    let skip = more.x;
    if skip == 0u {
        return Start(vec2f(0.0, 0.0), 0, 0u, 0u, 0, vec2f(0.0, 0.0));
    }
    let e = at - (vec2f(cell) + 0.5) * TILE;
    let u = fma(vec2f(e.x), params.d_step_x, e.y * params.d_step_y);
    let w = bitcast<vec2f>(head.xy) + cmul(u, horner(first + vec2u(2u, 0u), u));
    var slope = vec2f(0.0, 0.0);
    if SHADED {
        slope = horner(first + vec2u(2u + TERMS / 2u, 0u), u);
    }
    return Start(w, bitcast<i32>(head.z), head.w, skip, bitcast<i32>(more.y), slope);
}
