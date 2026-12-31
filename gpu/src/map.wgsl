// The terms of `Map` in returns.rs, and what else both loops of an inner view of a bent minibrot need.

// Must match `ReturnParams` in renderer.rs.
struct Params {
    // The pixels' steps over 2^unit, for the starts of the tiles.
    d_step_x: vec2f,
    d_step_y: vec2f,
    // `Places`: the first part of c', and the second.
    exact_x: vec2f,
    exact_y: vec2f,
    exact_origin: vec2f,
    rest_x: vec2f,
    rest_y: vec2f,
    rest_origin: vec2f,
    tau_x: vec2f,
    tau_y: vec2f,
    tau_origin: vec2f,
    // `JumpingReturns::offset`
    jump_offset: vec2f,
    // The unit's exponent, which the shaders of the starts call the scale's.
    scale_exponent: i32,
    // The returns of the reference, if pixels follow it.
    returns: u32,
    max_iterations: u32,
    // `Map::curve`
    curve: f32,
    // `Limits`, `Starts::power` and `Starts::spread`, for pixels that jump.
    apart: i32,
    landing: i32,
    power: i32,
    start_spread: i32,
}

@group(0) @binding(0)
var<uniform> params: Params;

// `Map::words`: two values to a texel. The terms, the reference, and its tails.
@group(3) @binding(1)
var map: texture_2d<u32>;

// `black::Tile`s, five texels each. A row of tiles is a row of texels.
@group(3) @binding(2)
var black: texture_2d<u32>;

const BLACK_TEXELS: u32 = 5u;

// The highest degree of the terms.
override DEGREE: u32;
const MOST: u32 = 8u;

const BAILOUT: f32 = 4.0;

// Returns between checks for a finished pixel.
const RETURNS: u32 = 16u;

fn map_value(row: u32, at: u32) -> vec2f {
    let across = textureDimensions(map).x;
    let word = at / 2u;
    let two = bitcast<vec4f>(textureLoad(map, vec2u(word % across, row + word / across), 0));
    return select(two.xy, two.zw, (at & 1u) == 1u);
}

fn reference_at(m: u32) -> vec2f {
    return map_value(MOST + 1u, m);
}

fn tail_at(m: u32) -> vec2f {
    return map_value((MOST + 1u + textureDimensions(map).y) / 2u, m);
}

// The term of zeta^2^i * tau^j.
fn term(i: u32, j: u32) -> vec2f {
    return map_value(i, j);
}

// `place` in returns.rs
fn place(at: vec2f, step_x: vec2f, step_y: vec2f, origin: vec2f) -> vec2f {
    return fma(vec2f(at.x), step_x, fma(vec2f(at.y), step_y, origin));
}

// A term for each power of zeta^2.
alias Own = array<vec2f, MOST + 1u>;

// `Trap` in returns.rs.
struct Trap {
    old: vec2f,
    radii: vec4f,
    power: u32,
    left: u32,
}

const RADII: vec4f = vec4f(0.03125, 0.001953125, 0.0001220703125, 0.000003814697265625);
const USED: f32 = 0.95;

fn trap_at(at: vec2f) -> Trap {
    return Trap(at, RADII, 1u, 1u);
}

fn closes(trap: ptr<function, Trap>, at: vec2f, slope: vec2f) -> bool {
    let radii = (length(slope) + params.curve * (*trap).radii) * (*trap).radii;
    (*trap).radii = radii;
    if any(length(at - (*trap).old) + radii <= USED * RADII) {
        return true;
    }
    (*trap).left -= 1u;
    if (*trap).left == 0u {
        let power = 2u * (*trap).power;
        *trap = Trap(at, RADII, power, power);
    }
    return false;
}

fn keep_leaving(pixel: vec2u, escaped: bool, n: u32, size: f32, zeta: vec2f, dz: Dzdc) {
    // Leaving with the last return counts as staying.
    let left = escaped && n < params.max_iterations;
    keep(pixel, left, n, size, zeta, 0.0, dz, Distance(0, 0.0));
}

// `Black::covers`, for a point in pixels.
fn is_black(at: vec2f) -> bool {
    let size = textureDimensions(black);
    if size.x < BLACK_TEXELS {
        return false;
    }
    let tiles = size / vec2u(BLACK_TEXELS, 1u);
    let cell = min(vec2u(max(at / BLACK_TILE, vec2f(0.0))), tiles - 1u);
    let first = vec2u(cell.x * BLACK_TEXELS, cell.y);
    let head = textureLoad(black, first, 0);
    if head.x != 2u {
        return head.x == 1u;
    }
    let more = bitcast<vec4f>(textureLoad(black, first + vec2u(1u, 0u), 0));
    let a = bitcast<vec4f>(textureLoad(black, first + vec2u(2u, 0u), 0));
    let b = bitcast<vec4f>(textureLoad(black, first + vec2u(3u, 0u), 0));
    let c = bitcast<vec4f>(textureLoad(black, first + vec2u(4u, 0u), 0));
    let e = at - (vec2f(cell) + 0.5) * BLACK_TILE;
    let u = fma(vec2f(e.x), bitcast<vec2f>(head.zw), e.y * more.xy);
    var off = along(u, c.zw, c.xy);
    off = along(u, off, b.zw);
    off = along(u, off, b.xy);
    off = along(u, off, a.zw);
    off = along(u, off, a.xy);
    off = cmul(u, off);
    let centre = more.zw;
    let farther = fma(2.0 * centre.x + off.x, off.x, (2.0 * centre.y + off.y) * off.y);
    return norm_sq(u) <= 1.1 && bitcast<f32>(head.y) + farther < 0.0;
}
