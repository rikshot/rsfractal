@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4f {
    var positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[vertex_index], 0.0, 1.0);
}

struct PerturbationParams {
    // d = pixel * step + origin, already divided by the initial scale 2^k, so
    // both terms are of order one however deep the view is.
    d_step: vec2f,
    d_origin: vec2f,
    bailout: f32,
    max_iterations: u32,
    exponent: f32,
    // Levels of the BLA table, and how many entries the lowest one holds.
    // Each level above it is half the size, so those two walk the whole table.
    bla_levels: u32,
    bla_level0: u32,
    // Exponent of the initial scale S = 2^k.
    scale_exponent: i32,
    // Two scalars rather than a vec2u, which would need 8-byte alignment and
    // round the struct to 56 rather than the 48 Rust reports.
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0)
var<uniform> params: PerturbationParams;

@group(0) @binding(1)
var color_texture: texture_2d<f32>;

@group(0) @binding(2)
var color_sampler: sampler;

// (re_mantissa, re_exponent, im_mantissa, im_exponent). The exponents carry
// the reference past f32's range, which the rebase test below needs.
@group(0) @binding(3)
var<storage, read> reference_orbit: array<vec4f>;

// (a_re, a_im, b_re, b_im) per entry, with radii alongside.
@group(0) @binding(4)
var<storage, read> bla_coefficients: array<vec4f>;

@group(0) @binding(5)
var<storage, read> bla_radii: array<f32>;

const LN2: f32 = 0.6931471805599453;

fn color_pixel(norm_sq: f32, iterations: u32) -> vec4f {
    let zn = log(norm_sq) / 2.0;
    let nu = log(zn / LN2) / LN2;
    let smoothed = max(f32(iterations) + 1.0 - nu, 0.0);
    let s = pow(smoothed / f32(params.max_iterations), params.exponent);
    return textureSampleLevel(color_texture, color_sampler, vec2f(s, 0.5), 0.0);
}

// ldexp, clamped. WGSL leaves the result indeterminate for a large exponent,
// and the callers want saturation rather than an infinity -- which the spec
// also lets an implementation assume away. The ceiling keeps a squared value
// finite.
fn scale_by(v: f32, exponent: i32) -> f32 {
    return ldexp(v, clamp(exponent, -149, 60));
}

// A BLA radius in scaled units, r/S. Unlike scale_by this saturates the value,
// not the exponent: at depth -k runs past a hundred, and clamping it there
// would shrink the radius by many orders and reject valid runs.
fn scaled_radius(r: f32, k: i32) -> f32 {
    return min(ldexp(r, clamp(-k, -149, 100)), 1e18);
}

// |Z| is bounded by the bailout, so its exponent needs no ceiling; a value far
// below f32's range underflows to zero, which is the right answer here.
fn reference_at(index: u32) -> vec2f {
    let z = reference_orbit[index];
    return vec2f(ldexp(z.x, max(i32(z.y), -149)), ldexp(z.z, max(i32(z.w), -149)));
}

// Z/S. It only matters where it is of order one -- the only place a rebase can
// fire -- so saturating further out gives the same answer.
fn reference_over_scale(index: u32, k: i32) -> vec2f {
    let z = reference_orbit[index];
    return vec2f(scale_by(z.x, i32(z.y) - k), scale_by(z.z, i32(z.w) - k));
}

fn cmul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// The longest run available from reference index `m` for a scaled correction of
// `w_norm_sq = |w|^2`, capped at `max_stride`. Returns the run length in `x` and
// the table index in `y`, a length of one meaning nothing worth taking. Merging
// only ever shrinks a radius, so the first level that fails ends the search.
fn bla_lookup(m: u32, w_norm_sq: f32, k: i32, max_stride: u32) -> vec2u {
    var found = vec2u(1u, 0u);
    var offset = 0u;
    var count = params.bla_level0;
    for (var level = 0u; level < params.bla_levels; level++) {
        let stride = 1u << level;
        // A run starts only where the index is a multiple of its stride.
        if stride > max_stride || (m & (stride - 1u)) != 0u {
            break;
        }
        let index = m >> level;
        if index >= count {
            break;
        }
        // The stored radius bounds |delta| = |S*w|, and the loop carries w, so
        // bring it into the same units.
        let r = scaled_radius(bla_radii[offset + index], k);
        if w_norm_sq >= r * r {
            break;
        }
        found = vec2u(stride, offset + index);
        offset += count;
        count = count / 2u;
    }
    return found;
}

// Everything here is f32: perturbation needs only relative precision, so 24 bits
// of mantissa reach any depth. Range is what f32 lacks, so the loop carries the
// correction scaled, as delta = S*w with S = 2^k, keeping |w| near one and
// putting the depth in the exponent where it costs nothing.
//
// No series approximation, and no cardioid early-out -- both were tried. The
// series measured 10x worse than plain iteration at this precision, and the
// interior test would run on a view centre that only reaches the shader as f32,
// misclassifying points up to ~8e-9 out and blacking out the frame.
@fragment
fn fs_main(@builtin(position) input: vec4f) -> @location(0) vec4f {
    // Scaled by 2^k on the way in, so of order one, and it tracks every later
    // change of scale since d is dc/S.
    var d = input.xy * params.d_step + params.d_origin;

    let orbit_len = arrayLength(&reference_orbit);
    // Rebasing restarts at Z_0 and immediately needs Z_1.
    if orbit_len < 2u {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // z_n = Z_m + S*w. `m` advances with `n` until the reference stops
    // dominating the correction, then rebases onto Z_0 = 0, which is exact.
    //
    // Invariant: m + 1 < orbit_len on entry to each pass, so reference_orbit[m]
    // is in bounds after the increment; the rebase test below restores it.
    var w = vec2f(0.0, 0.0);
    var k = params.scale_exponent;
    var m = 0u;
    var n = 0u;
    // Both change only where they are written below, so neither is recomputed
    // per pass; Z(m) is the value the escape test already loaded.
    var s = scale_by(1.0, k);
    var z = reference_at(0u);

    while n < params.max_iterations {
        // A run has to stop one short of the end so the escape test below still
        // has a reference value to read.
        let max_stride = min(params.max_iterations - n, orbit_len - 1u - m);
        let found = bla_lookup(m, dot(w, w), k, max_stride);
        if found.x > 1u {
            // delta(n+l) = a*delta(n) + b*dc over `found.x` iterations. Both
            // sides carry the same factor of S, so this holds unchanged for w.
            let c = bla_coefficients[found.y];
            w = cmul(c.xy, w) + cmul(c.zw, d);
        } else {
            // w(n+1) = 2*Z(n)*w(n) + S*w(n)^2 + d. The squared term underflows
            // to zero exactly where it stops mattering, so it needs no guard.
            let sq = vec2f(w.x * w.x - w.y * w.y, 2.0 * w.x * w.y);
            w = 2.0 * cmul(z, w) + s * sq + d;
        }
        n += found.x;
        m += found.x;

        // Escape is decided unscaled: Z is of order one there, and S*w is
        // either of order one too or so small that z = Z, which is the answer.
        z = reference_at(m);
        let full = z + s * w;
        let norm_sq = dot(full, full);
        if norm_sq > params.bailout {
            return color_pixel(norm_sq, n);
        }
        // Rebasing is decided scaled, where both sides are of order S.
        let sum = reference_over_scale(m, k) + w;
        if m + 1u >= orbit_len || dot(sum, sum) < dot(w, w) {
            w = sum;
            m = 0u;
            z = vec2f(0.0, 0.0);
        }

        // Keep |w| near one. |Z| is bounded, so this is rare.
        let mag_sq = dot(w, w);
        if mag_sq > 1e12 || (mag_sq < 1e-12 && mag_sq > 0.0) {
            let shift = i32(round(log2(mag_sq) * 0.5));
            w = vec2f(scale_by(w.x, -shift), scale_by(w.y, -shift));
            d = vec2f(scale_by(d.x, -shift), scale_by(d.y, -shift));
            k += shift;
            s = scale_by(1.0, k);
        }
    }

    return vec4f(0.0, 0.0, 0.0, 1.0);
}
