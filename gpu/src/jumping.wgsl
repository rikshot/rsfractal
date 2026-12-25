// What the loops need besides the table of jumps if a step is an iteration of the view.

// dc over 2^scale_exponent.
fn d_of(pixel: vec2u) -> vec2f {
    let point = centre_of(pixel);
    return fma(vec2f(point.x), params.d_step_x, point.y * params.d_step_y) + params.d_origin;
}

// dc over S.
fn moved_c(pixel: vec2u) -> vec2f {
    return scaled(d_of(pixel), params.scale_exponent - PINNED);
}

fn off_of(pixel: vec2u) -> vec2f {
    return fma(vec2f(S), moved_c(pixel), params.jump_offset);
}

// `Cell::escape`: the steps to the escape, |z|^2 then, and the slope across them.
struct Escape {
    steps: u32,
    size: f32,
    slope: vec2f,
}

fn escape_from(cell: Cell, landed: Landed) -> Escape {
    let log_bailout = log2_(params.bailout);
    // How often the logarithm has doubled since the escape, and what it was then.
    let bits = bitcast<u32>(landed.value.x);
    let doubled = i32(bits >> 23u) - 127;
    let then = bitcast<f32>((bits & 0x7fffffu) | 0x3f800000u);
    let steps = u32(max(i32(cell.head & STEP_BITS) - doubled, 1));
    var slope = vec2f(0.0, 0.0);
    if SHADED {
        let scale = exp2_(fma(log_bailout, 0.5 * then, log2_(0.3465735902799726 * log_bailout)));
        slope = landed.slope * scale * pow2(max(-doubled, -127));
    }
    return Escape(steps, exp2_(log_bailout * then), slope);
}

struct Point {
    z: vec2f,
    size: f32,
    dz: Dzdc,
}

// From a cell that escapes, step by step. An inner view needs z itself. Returns the steps, at most
// `most`.
fn step_out(at: ptr<function, Point>, c: vec2f, most: u32) -> u32 {
    var n = 0u;
    while n < most && (*at).size <= params.bailout {
        let z = (*at).z;
        (*at).dz = dz_step((*at).dz, 2.0 * z);
        (*at).z = vec2f(fma(z.x - z.y, z.x + z.y, c.x), fma(2.0 * z.x, z.y, c.y));
        (*at).size = norm_sq((*at).z);
        n++;
    }
    return n;
}
