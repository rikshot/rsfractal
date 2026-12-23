// Shared by both fractal shaders, the colour pass and the histogram's. Each is
// compiled as this file followed by its own, so these helpers mean the same
// thing in all four.
//
// The arithmetic is written to come out bit for bit as the CPU's does
// (mandelbrot/src/float.rs). wgpu compiles under Metal's fast math, which fuses
// some a*b + c into an fma and leaves others, at the compiler's whim, and
// rounds log, pow and division loosely. An explicit fma it honours. So every
// multiply that feeds an add is one, nested as the CPU nests it; there is no
// division; and log2 and exp2 are built from fmas rather than taken from the
// library. Keep it that way: a plain `a * b + c` here is a CPU/GPU difference.

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4f {
    var positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[vertex_index], 0.0, 1.0);
}

// What a pixel's iteration leaves for the colour pass, colour.wgsl, in two
// integer planes, so that no conversion touches a bit: its escape count and
// |z|^2, or NOT_ESCAPED for a pixel drawn black; and, where the frame stripes or
// shades, its stripe average, the log2 of its distance estimate and its
// relief's normal. Mandelbrot::escape_frame is the CPU's.
struct Planes {
    @location(0) escape: vec2u,
    @location(1) extra: vec4u,
}

const NOT_ESCAPED: u32 = 0xFFFFFFFFu;

fn not_escaped() -> Planes {
    return Planes(vec2u(NOT_ESCAPED, 0u), vec4u(0u));
}

// |z|^2, in the one order both renderers evaluate it.
fn norm_sq(z: vec2f) -> f32 {
    return fma(z.x, z.x, z.y * z.y);
}

// float::log2: the exponent from the bits, the mantissa in [sqrt(1/2), sqrt(2))
// through Cephes' logf polynomial. Anything below the smallest normal counts as
// it, so the result is always finite.
fn log2_(x: f32) -> f32 {
    return log2_offset(x, 0);
}

// float::log2_offset: log2(x) + offset, the whole number added to the exponent
// before the one rounding, where a plain + after it the compiler may regroup.
fn log2_offset(x: f32, offset: i32) -> f32 {
    let bits = bitcast<u32>(max(x, 1.17549435e-38));
    var exponent = i32(bits >> 23u) - 127;
    var m = bitcast<f32>((bits & 0x007FFFFFu) | 0x3F800000u);
    if m > 1.41421356 {
        m *= 0.5;
        exponent += 1;
    }
    let t = m - 1.0;
    var p = 7.0376836e-2;
    p = fma(p, t, -1.1514610e-1);
    p = fma(p, t, 1.1676999e-1);
    p = fma(p, t, -1.2420141e-1);
    p = fma(p, t, 1.4249323e-1);
    p = fma(p, t, -1.6668058e-1);
    p = fma(p, t, 2.0000715e-1);
    p = fma(p, t, -2.4999994e-1);
    p = fma(p, t, 3.333333e-1);
    let t2 = t * t;
    let ln = fma(t2 * t, p, fma(-0.5, t2, t));
    return fma(ln, 1.44269504, f32(exponent + offset));
}

// float::exp2: the integer part into the exponent, the fraction through
// Cephes' exp2f polynomial, saturating at 2^-126 and 2^127.
fn exp2_(y_in: f32) -> f32 {
    let y = clamp(y_in, -126.0, 127.0);
    let whole = round(y);
    let f = y - whole;
    var p = 1.5353369e-4;
    p = fma(p, f, 1.3398874e-3);
    p = fma(p, f, 9.618437e-3);
    p = fma(p, f, 5.5503325e-2);
    p = fma(p, f, 2.4022647e-1);
    p = fma(p, f, 6.931472e-1);
    let scale = bitcast<f32>(u32(i32(whole) + 127) << 23u);
    return fma(p, f, 1.0) * scale;
}

// float::pow, for x >= 0.
fn pow_(x: f32, e: f32) -> f32 {
    if e == 1.0 {
        return x;
    }
    if x <= 0.0 {
        return 0.0;
    }
    return exp2_(e * log2_(x));
}

// Mandelbrot::smoothed: the fractional count n + 1 - log2(log2 |z|), not
// below zero, which every mapping and the histogram take.
fn smoothed_count(norm_sq: f32, iterations: u32) -> f32 {
    let nu = log2_(0.5 * log2_(norm_sq));
    return max(f32(iterations) + 1.0 - nu, 0.0);
}

// mandelbrot::fold: x >= 0 onto the ramp there and back. Exact, as the CPU's.
fn fold(x: f32) -> f32 {
    let along = 2.0 * (x - floor(x));
    return select(along, 2.0 - along, along > 1.0);
}

// mandelbrot::wrap: x onto the ramp round and round. As the CPU's.
fn wrap(x: f32) -> f32 {
    return x - floor(x);
}

// ---------------------------------------------------------------------------
// Shading from dz/dc: mandelbrot/src/shading.rs, operation for operation. The
// loops carry it only where SHADED (pixels.wgsl).

// ShadingParams' scale and bias, all the loops need of the shading: what
// turns the distance estimate into pixels. The light is the colour pass's.
struct Distance {
    // log2(2 ln 2 / pixel spacing): its whole part, and the rest in bias.
    scale: i32,
    bias: f32,
}

// Dzdc: dz/dc as v * 2^e, e >= 0, with one = 2^-e.
struct Dzdc {
    v: vec2f,
    e: i32,
    one: f32,
}

fn dz_new() -> Dzdc {
    return Dzdc(vec2f(0.0, 0.0), 0, 1.0);
}

// frexp's exponent from the bits: -126 for zero, as the CPU reads a subnormal.
fn exponent_of(v: f32) -> i32 {
    return i32((bitcast<u32>(v) >> 23u) & 0xffu) - 126;
}

// 2^-e for e >= 0, zero once it would be subnormal.
fn dz_unit(e: i32) -> f32 {
    return select(ldexp(1.0, -min(e, 126)), 0.0, e > 126);
}

// The mantissa back to an exponent of zero once its larger part leaves
// [2^-30, 2^30], never taking e below zero.
fn dz_normalise(d: Dzdc) -> Dzdc {
    let size = max(abs(d.v.x), abs(d.v.y));
    if size > 1073741824.0 || (size < 9.313225746154785e-10 && d.e > 0) {
        let shift = max(clamp(exponent_of(size), -60, 60), -d.e);
        let e = d.e + shift;
        return Dzdc(vec2f(ldexp(d.v.x, -shift), ldexp(d.v.y, -shift)), e, dz_unit(e));
    }
    return d;
}

// dz/dc <- 2z dz/dc + 1, for t = 2z.
fn dz_step(d: Dzdc, t: vec2f) -> Dzdc {
    let v = vec2f(fma(t.x, d.v.x, fma(-t.y, d.v.y, d.one)), fma(t.x, d.v.y, t.y * d.v.x));
    return dz_normalise(Dzdc(v, d.e, d.one));
}

// The same for 2z = t * 2^te, a z past f32's range: the product on a scale of
// its own, the one added on the larger of the two.
fn dz_step_scaled(d: Dzdc, t: vec2f, te: i32) -> Dzdc {
    if te == 0 {
        return dz_step(d, t);
    }
    let p = vec2f(fma(t.x, d.v.x, -(t.y * d.v.y)), fma(t.x, d.v.y, t.y * d.v.x));
    let e = te + d.e;
    if e >= 0 {
        let one = dz_unit(e);
        return dz_normalise(Dzdc(vec2f(p.x + one, p.y), e, one));
    }
    let scale = max(e, -149);
    return dz_normalise(Dzdc(vec2f(ldexp(p.x, scale) + 1.0, ldexp(p.y, scale)), 0, 1.0));
}

// dz/dc <- 2^exponent (a dz/dc + b) across a BLA run stored over 2^exponent,
// the power moved onto dz/dc's own scale and, below zero, into its mantissa.
fn dz_run(d: Dzdc, a: vec2f, b: vec2f, exponent: i32) -> Dzdc {
    let bo = b * d.one;
    var r = Dzdc(vec2f(fma(a.x, d.v.x, fma(-a.y, d.v.y, bo.x)), fma(a.x, d.v.y, fma(a.y, d.v.x, bo.y))), d.e, d.one);
    if exponent != 0 {
        let e = r.e + exponent;
        if e >= 0 {
            r = Dzdc(r.v, e, dz_unit(e));
        } else {
            let scale = max(e, -149);
            r = Dzdc(vec2f(ldexp(r.v.x, scale), ldexp(r.v.y, scale)), 0, 1.0);
        }
    }
    return dz_normalise(r);
}

// a * b with both products flushed, as cmul_flushed in float.rs has it.
fn cmul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}

// ldexp, zero once it would be subnormal, for e <= 2.
fn lowered(v: f32, e: i32) -> f32 {
    return select(ldexp(v, max(e, -149)), 0.0, e < -149);
}

// dz/dc <- A 2z dz/dc + B across a row of the LA table, A over 2^ae, B over
// 2^be and 2z = t * 2^te: the two terms summed on the larger one's scale.
fn dz_row(d: Dzdc, a: vec2f, ae: i32, b: vec2f, be: i32, t: vec2f, te: i32) -> Dzdc {
    let term = cmul(cmul(a, t), d.v);
    let term_e = ae + te + d.e;
    let term_size = max(abs(term.x), abs(term.y));
    let b_size = max(abs(b.x), abs(b.y));
    if term_size == 0.0 && b_size == 0.0 {
        return dz_new();
    }
    var top = -2147483647;
    if term_size > 0.0 {
        top = exponent_of(term_size) + term_e;
    }
    if b_size > 0.0 {
        top = max(top, exponent_of(b_size) + be);
    }
    let v = vec2f(
        lowered(term.x, term_e - top) + lowered(b.x, be - top),
        lowered(term.y, term_e - top) + lowered(b.y, be - top),
    );
    if top >= 0 {
        return dz_normalise(Dzdc(v, top, dz_unit(top)));
    }
    let scale = max(top, -149);
    return dz_normalise(Dzdc(vec2f(ldexp(v.x, scale), ldexp(v.y, scale)), 0, 1.0));
}

// log2 of the distance estimate 2|z| ln|z| / |dz/dc|, in pixels. No plain add
// has another as an operand, which the compiler would regroup: the whole part
// of the bias, less e, rides in the logarithm's exponent.
fn distance_log2(z_norm_sq: f32, d: Dzdc, distance: Distance) -> f32 {
    let l = log2_(z_norm_sq);
    let nu = log2_(0.5 * l);
    let lv = log2_offset(norm_sq(d.v), 2 * (d.e - distance.scale));
    return fma(0.5, l - lv, nu + distance.bias);
}

// shading::rsqrt: 1/sqrt(x) for x in [1/4, 2), from the bits and three Newton
// steps.
fn rsqrt_(x: f32) -> f32 {
    var y = bitcast<f32>(0x5F375A86u - (bitcast<u32>(x) >> 1u));
    let half = 0.5 * x;
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    return y;
}

// Dzdc::normal: the relief's unit normal, the direction of z/u, z * conj(v),
// which the colour pass lights; zero where that is zero.
fn relief_normal(z: vec2f, d: Dzdc) -> vec2f {
    let p = vec2f(fma(z.x, d.v.x, z.y * d.v.y), fma(z.y, d.v.x, -(z.x * d.v.y)));
    let size = max(abs(p.x), abs(p.y));
    if size > 0.0 {
        let e = -exponent_of(size);
        let q = vec2f(ldexp(p.x, e), ldexp(p.y, e));
        let r = rsqrt_(norm_sq(q));
        return vec2f(q.x * r, q.y * r);
    }
    return vec2f(0.0, 0.0);
}

// A value's bits for a plane, a zero of either sign as +0: fast math keeps no
// sign of zero, which no colour depends on, so the planes compare bitwise.
// In integers, where the compiler cannot fold it away.
fn plane_bits(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    return select(bits, 0u, (bits << 1u) == 0u);
}

// The extra plane of a pixel that escaped at z, |z|^2 = norm_sq: its stripe
// average where the module stripes, and where shaded its distance and normal.
fn extra_plane(stripes: Stripes, sums: StripeSum, norm_sq: f32, z: vec2f, d: Dzdc, distance: Distance, shaded: bool) -> vec4u {
    var extra = vec4u(0u);
    if STRIPED {
        extra.x = plane_bits(stripe_average(stripes, sums, norm_sq));
    }
    if shaded {
        let normal = relief_normal(z, d);
        extra = vec4u(extra.x, plane_bits(distance_log2(norm_sq, d, distance)), plane_bits(normal.x), plane_bits(normal.y));
    }
    return extra;
}

// ---------------------------------------------------------------------------
// The stripe average: mandelbrot/src/stripes.rs, operation for operation. The
// loops sum it only in the pipelines compiled with stripes.wgsl.

// StripeSetup: a frame's stripe constants.
struct Stripes {
    density: u32,
    alpha: f32,
    beta: f32,
    offset: f32,
}

// StripeSum: a pixel's weighted stripe sum and its weight, and both before
// the term its last pass landed on.
struct StripeSum {
    sum: f32,
    weight: f32,
    sum_before: f32,
    weight_before: f32,
}

fn stripe_new() -> StripeSum {
    return StripeSum(0.0, 0.0, 0.0, 0.0);
}

// Where the reference's sums start in the stripe table, after the runs'
// constants: stripes::STRIPE_RUNS.
const STRIPE_RUNS: u32 = 64u;

// 2^-112: below it a term is a half (stripes::TERM_FLOOR).
const STRIPE_TERM_FLOOR: f32 = 1.925929944387236e-34;

// stripes::rsqrt: the exponent halved from the bits, then two Newton steps,
// each fused so that the result comes out of an fma: a product of a single-use
// product the compiler may reassociate, a(yf) into (ay)f.
fn stripe_rsqrt(x: f32) -> f32 {
    let half = 0.5 * x;
    var y = bitcast<f32>(0x5F3759DFu - (bitcast<u32>(x) >> 1u));
    y = fma(y, fma(-(half * y), y, 0.5), y);
    y = fma(y, fma(-(half * y), y, 0.5), y);
    return y;
}

// stripes::recip: an estimate from the bits, then three Newton steps, fused
// as stripe_rsqrt's are.
fn stripe_recip(x: f32) -> f32 {
    var y = bitcast<f32>(0x7EF311C7u - bitcast<u32>(x));
    y = fma(y, fma(-x, y, 1.0), y);
    y = fma(y, fma(-x, y, 1.0), y);
    y = fma(y, fma(-x, y, 1.0), y);
    return y;
}

// stripes::stripe_term: 1/2 + sin(s arg z)/2 as Im((z/|z|)^s), by squaring.
// The squares' real parts are fused: their parts are plain products.
fn stripe_term(z: vec2f, density: u32) -> f32 {
    let x = norm_sq(z);
    if x < STRIPE_TERM_FLOOR {
        return 0.5;
    }
    var base = z * stripe_rsqrt(x);
    var power = vec2f(0.0, 0.0);
    var have = false;
    var e = density;
    for (var bit = 0u; bit < 6u; bit++) {
        if (e & 1u) != 0u {
            if have {
                power = vec2f(fma(power.x, base.x, -(power.y * base.y)), fma(power.x, base.y, power.y * base.x));
            } else {
                power = base;
                have = true;
            }
        }
        e >>= 1u;
        if e == 0u {
            break;
        }
        base = vec2f(fma(base.x, base.x, -(base.y * base.y)), 2.0 * base.x * base.y);
    }
    return fma(0.5, power.y, 0.5);
}

// StripeSum::pass for a pass landing on z, after `before`, the sum and weight
// before its last term, has been carried over what the pass skipped.
fn stripe_add(stripes: Stripes, before: vec2f, z: vec2f) -> StripeSum {
    let t = stripe_term(z, stripes.density);
    return StripeSum(
        fma(stripes.beta, before.x, stripes.alpha * t),
        fma(stripes.beta, before.y, stripes.alpha),
        before.x,
        before.y,
    );
}

// stripes::average: the stripe average with the last term and without,
// interpolated by the escape's smooth fraction. The colour pass blends it in.
fn stripe_average(stripes: Stripes, sums: StripeSum, norm_sq: f32) -> f32 {
    let nu = log2_(0.5 * log2_(norm_sq));
    let fraction = clamp(stripes.offset - nu, 0.0, 1.0);
    let inverse = stripe_recip(sums.weight);
    var average = sums.sum * inverse;
    if sums.weight_before > 0.0 {
        let before = sums.sum_before * stripe_recip(sums.weight_before);
        average = fma(fraction, fma(sums.sum, inverse, -before), before);
    }
    return average;
}
