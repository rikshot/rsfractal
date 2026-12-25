// The shaders must match mandelbrot/src bit for bit, so change both together. Metal's fast math
// regroups plain expressions and rounds log, pow and division loosely, but it honours an
// explicit fma. So every multiply that feeds an add is an fma, nested as in the Rust code, and
// there is no float division or library log2, exp2 or pow.
//
// wgpu's loop bounding is off for the fractal shaders (`fractal_module` in renderer.rs), so
// every loop needs its own limit.

fn norm_sq(z: vec2f) -> f32 {
    return fma(z.x, z.x, z.y * z.y);
}

// 2^e for -127 <= e <= 127, where the lowest gives zero.
fn pow2(e: i32) -> f32 {
    return bitcast<f32>(u32(e + 127) << 23u);
}

fn chebyshev(v: vec2f) -> f32 {
    return max(abs(v.x), abs(v.y));
}

// `float::cmul_flushed`.
fn cmul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(fma(a.x, b.x, -(a.y * b.y)), fma(a.x, b.y, a.y * b.x));
}

// frexp's exponent; -126 for zero.
fn exponent_of(v: f32) -> i32 {
    return i32((bitcast<u32>(v) >> 23u) & 0xffu) - 126;
}

const NO_SCALE: i32 = -2147483647;

// The exponent of v * 2^e's larger part.
fn scale_of(v: vec2f, e: i32) -> i32 {
    let largest = chebyshev(v);
    return select(NO_SCALE, exponent_of(largest) + e, largest > 0.0);
}

fn log2_(x: f32) -> f32 {
    return log2_offset(x, 0);
}

// log2(x) + offset, by Cephes' logf. The compiler could regroup a plain + after the call.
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

// Cephes' exp2f, saturating at 2^-126 and 2^127.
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

// For x >= 0.
fn pow_(x: f32, e: f32) -> f32 {
    if e == 1.0 {
        return x;
    }
    if x <= 0.0 {
        return 0.0;
    }
    return exp2_(e * log2_(x));
}

// log2(log2 |z|).
fn escape_fraction(norm_sq: f32) -> f32 {
    return log2_(0.5 * log2_(norm_sq));
}

// n + 1 - log2(log2 |z|).
fn smoothed_count(norm_sq: f32, iterations: u32) -> f32 {
    return max(f32(iterations) + 1.0 - escape_fraction(norm_sq), 0.0);
}

// A triangle wave.
fn fold(x: f32) -> f32 {
    let along = 2.0 * (x - floor(x));
    return select(along, 2.0 - along, along > 1.0);
}

fn wrap(x: f32) -> f32 {
    return x - floor(x);
}

// log2(2 ln 2 / pixel spacing), split into a whole part and the rest.
struct Distance {
    scale: i32,
    bias: f32,
}

// dz/dc = v * 2^e, with e >= 0 and one = 2^-e.
struct Dzdc {
    v: vec2f,
    e: i32,
    one: f32,
}

fn dz_new() -> Dzdc {
    return Dzdc(vec2f(0.0, 0.0), 0, 1.0);
}

// 2^-e, or zero if that is subnormal.
fn dz_unit(e: i32) -> f32 {
    return pow2(-min(e, 127));
}

// A negative exponent goes into the mantissa.
fn dz_over(v: vec2f, e: i32) -> Dzdc {
    if e >= 0 {
        return Dzdc(v, e, dz_unit(e));
    }
    return Dzdc(v * pow2(max(e, -127)), 0, 1.0);
}

// Keeps v within [2^-30, 2^30] where e >= 0 allows.
fn dz_normalise(d: Dzdc) -> Dzdc {
    let size = chebyshev(d.v);
    if size > 1073741824.0 || (size < 9.313225746154785e-10 && d.e > 0) {
        let shift = max(clamp(exponent_of(size), -60, 60), -d.e);
        let e = d.e + shift;
        return Dzdc(d.v * pow2(-shift), e, dz_unit(e));
    }
    return d;
}

// The slope v * 2^e.
fn dz_from(v: vec2f, e: i32) -> Dzdc {
    return dz_normalise(Dzdc(v, e, dz_unit(e)));
}

// dz/dc <- 2z * dz/dc + 1, for t = 2z. The caller normalises at least every four steps.
fn dz_advance(d: Dzdc, t: vec2f) -> Dzdc {
    let v = vec2f(fma(t.x, d.v.x, fma(-t.y, d.v.y, d.one)), fma(t.x, d.v.y, t.y * d.v.x));
    return Dzdc(v, d.e, d.one);
}

fn dz_step(d: Dzdc, t: vec2f) -> Dzdc {
    return dz_normalise(dz_advance(d, t));
}

// dz_step for 2z = t * 2^te.
fn dz_step_scaled(d: Dzdc, t: vec2f, te: i32) -> Dzdc {
    if te == 0 {
        return dz_step(d, t);
    }
    let p = cmul(t, d.v);
    let e = te + d.e;
    if e >= 0 {
        let one = dz_unit(e);
        return dz_normalise(Dzdc(vec2f(p.x + one, p.y), e, one));
    }
    let scale = pow2(max(e, -127));
    return dz_normalise(Dzdc(vec2f(fma(p.x, scale, 1.0), p.y * scale), 0, 1.0));
}

// dz/dc <- 2^exponent * (a * dz/dc + b).
fn dz_run(d: Dzdc, a: vec2f, b: vec2f, exponent: i32) -> Dzdc {
    let bo = b * d.one;
    var r = Dzdc(vec2f(fma(a.x, d.v.x, fma(-a.y, d.v.y, bo.x)), fma(a.x, d.v.y, fma(a.y, d.v.x, bo.y))), d.e, d.one);
    if exponent != 0 {
        r = dz_over(r.v, r.e + exponent);
    }
    return dz_normalise(r);
}

// dz/dc <- A * 2z * dz/dc + B, for A = a * 2^ae, B = b * 2^be and 2z = t * 2^te.
fn dz_row(d: Dzdc, a: vec2f, ae: i32, b: vec2f, be: i32, t: vec2f, te: i32) -> Dzdc {
    let term = cmul(cmul(a, t), d.v);
    let term_e = ae + te + d.e;
    let top = max(scale_of(term, term_e), scale_of(b, be));
    if top == NO_SCALE {
        return dz_new();
    }
    let v = term * pow2(max(term_e - top, -127)) + b * pow2(max(be - top, -127));
    return dz_normalise(dz_over(v, top));
}

// log2 of 2|z| ln|z| / |dz/dc|, in pixels. No plain add feeds another: the compiler could
// regroup them.
fn distance_log2(z_norm_sq: f32, d: Dzdc, distance: Distance) -> f32 {
    let l = log2_(z_norm_sq);
    let nu = log2_(0.5 * l);
    let lv = log2_offset(norm_sq(d.v), 2 * (d.e - distance.scale));
    return fma(0.5, l - lv, nu + distance.bias);
}

// `shading::rsqrt`, for x in [1/4, 2).
fn rsqrt_(x: f32) -> f32 {
    var y = bitcast<f32>(0x5F375A86u - (bitcast<u32>(x) >> 1u));
    let half = 0.5 * x;
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    return y;
}

// The direction of z * conj(dz/dc).
fn relief_normal(z: vec2f, d: Dzdc) -> vec2f {
    let p = vec2f(fma(z.x, d.v.x, z.y * d.v.y), fma(z.y, d.v.x, -(z.x * d.v.y)));
    let size = chebyshev(p);
    if size > 0.0 {
        let e = -exponent_of(size);
        let q = p * pow2(e);
        let r = rsqrt_(norm_sq(q));
        return vec2f(q.x * r, q.y * r);
    }
    return vec2f(0.0, 0.0);
}

// Maps -0 to +0, since fast math loses the sign of zero and the planes are compared bitwise. In
// integers, or the compiler could drop the test.
fn plane_bits(v: f32) -> u32 {
    let bits = bitcast<u32>(v);
    return select(bits, 0u, (bits << 1u) == 0u);
}

struct Stripes {
    density: u32,
    alpha: f32,
    beta: f32,
    offset: f32,
}

// Now, and before the last term.
struct StripeSum {
    sum: f32,
    weight: f32,
    sum_before: f32,
    weight_before: f32,
}

fn stripe_new() -> StripeSum {
    return StripeSum(0.0, 0.0, 0.0, 0.0);
}

// 2^-112.
const STRIPE_TERM_FLOOR: f32 = 1.925929944387236e-34;

// `stripes::rsqrt`. Ends in an fma, or the compiler could regroup a product taken of the
// result.
fn stripe_rsqrt(x: f32) -> f32 {
    let half = 0.5 * x;
    var y = bitcast<f32>(0x5F3759DFu - (bitcast<u32>(x) >> 1u));
    y = fma(y, fma(-(half * y), y, 0.5), y);
    y = fma(y, fma(-(half * y), y, 0.5), y);
    return y;
}

// `float::recip`, ending in an fma likewise.
fn stripe_recip(x: f32) -> f32 {
    var y = bitcast<f32>(0x7EF311C7u - bitcast<u32>(x));
    y = fma(y, fma(-x, y, 1.0), y);
    y = fma(y, fma(-x, y, 1.0), y);
    y = fma(y, fma(-x, y, 1.0), y);
    return y;
}

// Ends in fmas, or the compiler could merge it with the use of the result.
fn stripe_square(z: vec2f) -> vec2f {
    return vec2f(fma(z.x, z.x, -(z.y * z.y)), fma(z.x, z.y, z.x * z.y));
}

// 1/2 + sin(density * arg z) / 2, by squaring z/|z|.
fn stripe_term(z: vec2f, density: u32) -> f32 {
    let x = norm_sq(z);
    if x < STRIPE_TERM_FLOOR {
        return 0.5;
    }
    var base = z * stripe_rsqrt(x);
    // Bit by bit. Written out, so that a DENSITY known to the compiler leaves only what it needs.
    var power = base;
    if density >= 2u {
        base = stripe_square(base);
        if (density & 2u) != 0u {
            power = select(cmul(power, base), base, (density & 1u) == 0u);
        }
    }
    if density >= 4u {
        base = stripe_square(base);
        if (density & 4u) != 0u {
            power = select(cmul(power, base), base, (density & 3u) == 0u);
        }
    }
    if density >= 8u {
        base = stripe_square(base);
        if (density & 8u) != 0u {
            power = select(cmul(power, base), base, (density & 7u) == 0u);
        }
    }
    if density >= 16u {
        base = stripe_square(base);
        if (density & 16u) != 0u {
            power = select(cmul(power, base), base, (density & 15u) == 0u);
        }
    }
    if density >= 32u {
        base = stripe_square(base);
        if (density & 32u) != 0u {
            power = select(cmul(power, base), base, (density & 31u) == 0u);
        }
    }
    return fma(0.5, power.y, 0.5);
}

fn stripe_add(stripes: Stripes, density: u32, before: vec2f, z: vec2f) -> StripeSum {
    let t = stripe_term(z, density);
    return StripeSum(
        fma(stripes.beta, before.x, stripes.alpha * t),
        fma(stripes.beta, before.y, stripes.alpha),
        before.x,
        before.y,
    );
}

// Blends the averages with and without the last term by the escape's fraction.
fn stripe_average(stripes: Stripes, sums: StripeSum, norm_sq: f32) -> f32 {
    let fraction = clamp(stripes.offset - escape_fraction(norm_sq), 0.0, 1.0);
    let inverse = stripe_recip(sums.weight);
    var average = sums.sum * inverse;
    if sums.weight_before > 0.0 {
        let before = sums.sum_before * stripe_recip(sums.weight_before);
        average = fma(fraction, fma(sums.sum, inverse, -before), before);
    }
    return average;
}
