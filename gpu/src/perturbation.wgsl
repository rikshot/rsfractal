// The perturbation loop, as iterate_carrying in mandelbrot/src/perturbation.rs
// runs it, operation for operation: the two draw the same image to the bit.
// That holds only while every multiply feeding an add here is an explicit fma,
// nested as the CPU nests it -- see the invariant at the top of
// mandelbrot/src/float.rs and in common.wgsl. Change one side, change both.
//
// Compiled, like mandelbrot.wgsl and common.wgsl, without wgpu's guard against
// loops that never end (fractal_module in renderer.rs): every loop here has to
// count up to a bound on its own.

struct PerturbationParams {
    // Read only where the module stripes (stripes.wgsl). First, where a struct
    // in a uniform starts on 16 bytes without padding.
    stripes: Stripes,
    // d = pixel.x * d_step_x + pixel.y * d_step_y + d_origin, already divided by
    // the initial scale 2^k so every term is of order one however deep the view
    // is. Two step vectors because a rotated view does not step along the axes.
    d_step_x: vec2f,
    d_step_y: vec2f,
    d_origin: vec2f,
    bailout: f32,
    max_iterations: u32,
    // Levels of the BLA table, and how many entries the lowest one -- the runs
    // of two -- holds. Each level above it is half the size, so those two walk
    // the whole table.
    bla_levels: u32,
    bla_level0: u32,
    // Exponent of the initial scale S = 2^k.
    scale_exponent: i32,
    // Distance's two, read only by the *_shaded entry points, which also
    // carry dz/dc. Apart, since a struct in a uniform starts on 16 bytes.
    distance_scale: i32,
    distance_bias: f32,
}

@group(0) @binding(0)
var<uniform> params: PerturbationParams;

// (re_mantissa, re_exponent, im_mantissa, im_exponent). The exponents carry
// the reference past f32's range, which the rebase test below needs.
@group(0) @binding(1)
var<storage, read> reference_orbit: array<vec4f>;

// The same values whole, as reference_value in perturbation.rs reassembles them
// -- the CPU's own values, uploaded rather than redone here with two ldexp an
// iteration. |Z| is bounded by the bailout, so its exponent needs no ceiling; a
// value below f32's range is zero, and the step that would need it goes
// through rescaled_step.
@group(0) @binding(2)
var<storage, read> reference: array<vec2f>;

// (a_re, a_im, b_re, b_im) per entry: mantissas, over the power of two held in
// the entry's word of bla_radii.
@group(0) @binding(3)
var<storage, read> bla_coefficients: array<vec4f>;

// Each entry's radius and its coefficients' exponent, packed as pack in
// perturbation.rs packs them: the radius's exponent, negated, in the top eleven
// bits, the coefficients' exponent plus 1024 in the next eleven, and the
// radius's mantissa below its leading one in the low ten. Zero for a run that
// never applies.
@group(0) @binding(4)
var<storage, read> bla_radii: array<u32>;

// Whether any run of the bound table is stored over an exponent: false for a
// table whose coefficients f32 holds as they are, which is drawn by pipelines
// with the reading of it compiled out (renderer.rs). Taken or not, that code
// cost views made of exact steps several percent.
override SCALED_RUNS: bool = true;

// ldexp, clamped. WGSL leaves the result indeterminate for a large exponent,
// and the callers want saturation rather than an infinity -- which the spec
// also lets an implementation assume away. The ceiling keeps a squared value
// finite.
fn scale_by(v: f32, exponent: i32) -> f32 {
    return ldexp(v, clamp(exponent, -149, 60));
}

// A run's radius in scaled units, r/S, from its word. Unlike scale_by this
// saturates the value, not the exponent: at depth -k runs to hundreds, and
// clamping it would shrink the radius by many orders and reject valid runs --
// past 1e-30, every run.
//
// Built from the word's fields as an f32's bits wherever the result is normal,
// and past either end worked out without ldexp, which is indeterminate there:
// no frexp and ldexp on every level a lookup visits. Below the normal range the
// radius is zero, where its square was already.
fn scaled_radius(word: u32, k: i32) -> f32 {
    let x = -i32(word >> 21u) - k;
    if word == 0u || x < -126 {
        return 0.0;
    }
    if x >= 60 {
        return 1e18;
    }
    return min(bitcast<f32>((u32(x + 127) << 23u) | ((word & 0x3ffu) << 13u)), 1e18);
}

// The larger magnitude of the two parts, for deciding a scale: exact, where
// |w|^2 rounds.
fn chebyshev(v: vec2f) -> f32 {
    return max(abs(v.x), abs(v.y));
}

// Below this a step's result is redone by rescaled_step: past it a term f32 had
// to drop for range could be as large as the result's own rounding. 2^-56.
const TINY: f32 = 1.3877787807814457e-17;

// What TINY becomes while d is out of range: f32's largest, which every result
// short of an overflow is below, so every pass is redone by rescaled_step.
const OUT_OF_RANGE: f32 = 3.4028234663852886e38;

// The peak of |dz/dz1| has to fall by this many bits from one window to the
// next, two windows running, before a pixel is called inside; the first window
// ends at CONTRACTION_START and each after is twice the one before. NO_PEAK is
// the log of a derivative of exactly zero.
const CONTRACTION_BITS: i32 = 16;
const CONTRACTION_START: u32 = 128u;
const NO_PEAK: i32 = -536870912;

struct Rescaled {
    w: vec2f,
    k: i32,
}

// One exact step, delta' = 2*Z*delta + delta^2 + dc, with every term carried as
// an f32 mantissa and an exponent and the result put on a scale of its own: the
// step that shrinks delta past f32's range, where Z, S or d = dc/S is below
// 1e-38 and the scaled step has nothing left to add up. rescaled_step in
// perturbation.rs, operation for operation.
fn rescaled_step(index: u32, w: vec2f, k: i32, d0: vec2f, k0: i32) -> Rescaled {
    let z = reference_orbit[index];
    // Z with one exponent for both parts: the larger, a part that is zero
    // having none.
    let e_re = select(i32(z.y), -1073741824, z.x == 0.0);
    let e_im = select(i32(z.w), -1073741824, z.z == 0.0);
    let e_z = max(e_re, e_im);
    let zm = vec2f(scale_by(z.x, e_re - e_z), scale_by(z.z, e_im - e_z));
    let linear = 2.0 * vec2f(fma(zm.x, w.x, -(zm.y * w.y)), fma(zm.x, w.y, zm.y * w.x));
    let square = vec2f((w.x - w.y) * (w.x + w.y), 2.0 * w.x * w.y);
    let e_linear = e_z + k;
    let e_square = 2 * k;
    // Every term zero is the pixel at the reference itself, which keeps its
    // scale.
    var scale = -2147483647;
    if chebyshev(linear) > 0.0 {
        scale = max(scale, frexp(chebyshev(linear)).exp + e_linear);
    }
    if chebyshev(square) > 0.0 {
        scale = max(scale, frexp(chebyshev(square)).exp + e_square);
    }
    if chebyshev(d0) > 0.0 {
        scale = max(scale, frexp(chebyshev(d0)).exp + k0);
    }
    if scale == -2147483647 {
        scale = k;
    }
    let total = (vec2f(scale_by(linear.x, e_linear - scale), scale_by(linear.y, e_linear - scale))
        + vec2f(scale_by(square.x, e_square - scale), scale_by(square.y, e_square - scale)))
        + vec2f(scale_by(d0.x, k0 - scale), scale_by(d0.y, k0 - scale));
    return Rescaled(total, scale);
}

// 2z for a z = Z + S*w too small for f32, as a value and a scale of its own:
// the larger of Z's and S*w's, so neither term is cut off as Z/S saturates.
// twice_scaled in perturbation.rs, for the interior watch's dz/dz1 and the
// shading's dz/dc.
fn twice_scaled(index: u32, w: vec2f, k: i32) -> Rescaled {
    let z = reference_orbit[index];
    let e_re = select(i32(z.y) + 1, -1073741824, z.x == 0.0);
    let e_im = select(i32(z.w) + 1, -1073741824, z.z == 0.0);
    let e_w = (i32((bitcast<u32>(chebyshev(w)) >> 23u) & 0xffu) - 126) + k;
    let scale = max(max(e_re, e_im), e_w);
    let sum = vec2f(scale_by(z.x, i32(z.y) - scale), scale_by(z.z, i32(z.w) - scale))
        + vec2f(scale_by(w.x, k - scale), scale_by(w.y, k - scale));
    return Rescaled(2.0 * sum, scale);
}

// Z/S. It only matters where it is of order one -- the only place a rebase can
// fire -- so saturating further out gives the same answer.
fn reference_over_scale(index: u32, k: i32) -> vec2f {
    let z = reference_orbit[index];
    return vec2f(scale_by(z.x, i32(z.y) - k), scale_by(z.z, i32(z.w) - k));
}

// Whether the rebase test could pass, from exponents alone: false only where
// |Z/S| is at least four times |w| -- |Z|^2 at least 2^6 times |w|^2 S^2, a
// power of two to spare for rounding -- so |Z/S + w| < |w| cannot hold. That
// skips the test's two ldexp on nearly every iteration, and never changes its
// answer. Inconclusive (true) where |Z|^2 is not a normal f32, since Z/S can
// still be of order one there, and where |w|^2 reaches 2^112, near the top of
// f32's range, which only a long run leaves and the test takes on a scale of
// its own (rebase_shift).
fn may_rebase(z_sq: f32, w_sq: f32, k: i32) -> bool {
    let ez = i32(bitcast<u32>(z_sq) >> 23u) - 127;
    let ew = i32(bitcast<u32>(w_sq) >> 23u) - 127;
    return ez == -127 || ew >= 112 || ez - 2 * k < ew + 6;
}

// How many powers of two the rebase test takes both of its sides down by: none
// unless |w|^2 reaches 2^101, and then enough to bring it under. Z/S saturates
// at 2^60, which only a w well under that can be sure to stay clear of, and a
// run can leave w past 2^59 before the rescale below brings it back: there a
// saturated Z/S could cancel w and rebase a pixel onto a z near zero that it
// was nowhere near. Exact, as scaling by a power of two is. rebase_shift in
// perturbation.rs.
fn rebase_shift(w_sq: f32) -> i32 {
    return max(i32(bitcast<u32>(w_sq) >> 23u) - 127 - 100, 0) >> 1u;
}

// The exponent entry `index`'s coefficients are stored over, from its word.
fn coefficient_exponent(index: u32) -> i32 {
    return i32((bla_radii[index] >> 10u) & 0x7ffu) - 1024;
}

// The longest run available from reference index `m`, which is odd, for a
// scaled correction of `w_norm_sq = |w|^2`, capped at `max_stride`. Returns the
// run length in `x` and the table index in `y`, a length of one meaning nothing
// worth taking. Merging only ever shrinks a radius, so the first level that
// fails ends the search.
//
// The first level, the runs of two, is tested ahead of the loop, as the loop
// would test it: an odd `m` is one past a multiple of two. Nearly every lookup
// on a view of exact steps, which is most of a deep flight's, ends there, and
// entering the loop for it cost such views 4-10% of the frame.
fn bla_lookup(m: u32, w_norm_sq: f32, k: i32, max_stride: u32) -> vec2u {
    let start = m - 1u;
    let first = start >> 1u;
    if max_stride < 2u || first >= params.bla_level0 {
        return vec2u(1u, 0u);
    }
    let r0 = scaled_radius(bla_radii[first], k);
    if w_norm_sq >= r0 * r0 {
        return vec2u(1u, 0u);
    }
    var found = vec2u(2u, first);
    var offset = params.bla_level0;
    var count = params.bla_level0 / 2u;
    for (var level = 1u; level < params.bla_levels; level++) {
        let stride = 2u << level;
        // A run starts only one past a multiple of its stride.
        if stride > max_stride || (start & (stride - 1u)) != 0u {
            break;
        }
        let index = start >> (level + 1u);
        if index >= count {
            break;
        }
        // The stored radius bounds |delta| = |S*w|, and the loop carries w, so
        // bring it into the same units.
        let word = bla_radii[offset + index];
        let r = scaled_radius(word, k);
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
// misclassifying points up to ~8e-9 out and blacking out the frame. The test
// that does run, around a reference that never escaped, needs no centre at all
// (Contraction in perturbation.rs), and has an entry point of its own so that
// the pixels that never watch for it carry none of its state.
@fragment
fn fs_main(@builtin(position) input: vec4f) -> @location(0) vec2u {
    return perturb(input, false, false).escape;
}

@fragment
fn fs_main_interior(@builtin(position) input: vec4f) -> @location(0) vec2u {
    return perturb(input, true, false).escape;
}

// The two again writing the extra plane as well, for the modules that
// stripe; and the same two carrying dz/dc for the shading, as
// iterate_carrying does with a Dzdc: entry points of their own, so that a
// frame drawn without shading carries none of its state.
@fragment
fn fs_main_extra(@builtin(position) input: vec4f) -> Planes {
    return perturb(input, false, false);
}

@fragment
fn fs_main_interior_extra(@builtin(position) input: vec4f) -> Planes {
    return perturb(input, true, false);
}

@fragment
fn fs_main_shaded(@builtin(position) input: vec4f) -> Planes {
    return perturb(input, false, true);
}

@fragment
fn fs_main_interior_shaded(@builtin(position) input: vec4f) -> Planes {
    return perturb(input, true, true);
}

fn perturb(input: vec4f, watching: bool, shaded: bool) -> Planes {
    // Scaled by 2^k on the way in, so of order one, and it tracks every later
    // change of scale since d is dc/S. Re-derived from where it started at each
    // change, rather than rescaled in place: once rescaled into f32's underflow
    // it could never come back when S shrinks again.
    let d0 = fma(vec2f(input.x), params.d_step_x, input.y * params.d_step_y) + params.d_origin;
    let k0 = params.scale_exponent;
    var d = d0;
    // d is d0 * 2^(k0 - k) exactly only while scale_by's ceiling holds it,
    // more than 2^60 down: past it the pass is taken by rescaled_step, which
    // reads d0 and k0 themselves. A d0 of zero is zero at any scale. The test
    // is the one a result too small to trust takes, against a bound that is
    // infinite meanwhile, written only where k is.
    let d0_zero = all(d0 == vec2f(0.0));
    var tiny = TINY;

    let orbit_len = arrayLength(&reference_orbit);
    // Rebasing restarts at Z_0 and immediately needs Z_1.
    if orbit_len < 2u {
        return not_escaped();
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
    var z = reference[0];
    // dz/dz1 as cv * 2^ce, its log2 to the bit, and that log's peak over the
    // current window and the two before; and 2z for the next step, as a value
    // and an exponent: z itself where it is in f32's range, z/S where not.
    var cv = vec2f(1.0, 0.0);
    var ce = 0;
    var clog = 0;
    var cpeak = 0;
    var clast = vec2i(NO_PEAK, NO_PEAK);
    var cnext = CONTRACTION_START;
    var twice_z = vec2f(0.0, 0.0);
    var twice_e = 0;
    // dz/dc, and 2z for its next step, as twice_z but kept apart from the
    // watch's.
    var dz = dz_new();
    var dz_twice = vec2f(0.0, 0.0);
    var dz_twice_e = 0;
    var sums = stripe_new();

    while n < params.max_iterations {
        // A run has to stop one short of the end so the escape test below still
        // has a reference value to read.
        let max_stride = min(params.max_iterations - n, orbit_len - 1u - m);
        // Every multiply that feeds an add is an explicit fma, nested as
        // iterate_carrying nests them: see common.wgsl.
        // The table's size is uniform, so for an empty one the compiler takes
        // the lookup out of the loop altogether. Every run is at least two long
        // and starts one past a multiple of its length, so at an even index
        // there is nothing to look up either.
        var found = vec2u(1u, 0u);
        if params.bla_levels > 0u && (m & 1u) == 1u {
            found = bla_lookup(m, norm_sq(w), k, max_stride);
        }
        var next: vec2f;
        var stride = found.x;
        var exponent = 0;
        if found.x > 1u {
            // delta(n+l) = a*delta(n) + b*dc over `found.x` iterations. Both
            // sides carry the same factor of S, so this holds unchanged for w --
            // over 2^exponent, which the stored coefficients are, and which
            // moves to the scale below.
            let c = bla_coefficients[found.y];
            next = vec2f(
                fma(c.x, w.x, fma(-c.y, w.y, fma(c.z, d.x, -(c.w * d.y)))),
                fma(c.x, w.y, fma(c.y, w.x, fma(c.z, d.y, c.w * d.x))),
            );
            if SCALED_RUNS {
                exponent = coefficient_exponent(found.y);
            }
        } else {
            // w(n+1) = 2*Z(n)*w(n) + S*w(n)^2 + d. The squared term underflows
            // to zero where it stops mattering, and where the result is too
            // small for that to hold it is redone below.
            let sq = vec2f((w.x - w.y) * (w.x + w.y), 2.0 * w.x * w.y);
            let z2 = 2.0 * z;
            next = vec2f(
                fma(s, sq.x, fma(z2.x, w.x, fma(-z2.y, w.y, d.x))),
                fma(s, sq.y, fma(z2.x, w.y, fma(z2.y, w.x, d.y))),
            );
        }
        let rescaled = chebyshev(next) < tiny;
        // Both ways the scale moves share one branch, off the common path:
        // with a second copy of it there, taken or not, views made of exact
        // steps drew 3-14% slower. A run whose coefficients f32 holds as they
        // are leaves the scale alone (pack in perturbation.rs).
        if rescaled || exponent != 0 {
            if rescaled {
                // Too small a result for its terms to have been in range, or d
                // out of its: one exact step instead, on a scale of its own.
                let step = rescaled_step(m, w, k, d0, k0);
                w = step.w;
                k = step.k;
                stride = 1u;
            } else {
                // A run over 2^exponent: its result is in units of S*2^exponent.
                w = next;
                k += exponent;
            }
            d = vec2f(scale_by(d0.x, k0 - k), scale_by(d0.y, k0 - k));
            s = scale_by(1.0, k);
            tiny = select(OUT_OF_RANGE, TINY, k0 - k <= 60 || d0_zero);
        } else {
            w = next;
        }
        if watching && n > 0u {
            // One pass's factor: a step's 2z, or a run's a.
            var factor = twice_z;
            var factor_e = twice_e;
            if stride > 1u {
                factor = bla_coefficients[found.y].xy;
                factor_e = exponent;
            }
            cv = vec2f(fma(factor.x, cv.x, -(factor.y * cv.y)), fma(factor.x, cv.y, factor.y * cv.x));
            ce += factor_e;
            let size = chebyshev(cv);
            if size > 0.0 {
                let shift = frexp(size).exp;
                clog = ce + shift;
                if shift < -30 || shift > 30 {
                    let applied = clamp(shift, -60, 60);
                    cv = vec2f(scale_by(cv.x, -applied), scale_by(cv.y, -applied));
                    ce += applied;
                }
            } else {
                clog = NO_PEAK;
            }
            cpeak = max(cpeak, clog);
        }
        // dz/dc through the same pass: a run's a*u + b, over its exponent, or a
        // step's 2z*u + 1 with the z recorded below on the pass before.
        if shaded {
            if stride > 1u {
                let c = bla_coefficients[found.y];
                dz = dz_run(dz, c.xy, c.zw, exponent);
            } else {
                dz = dz_step_scaled(dz, dz_twice, dz_twice_e);
            }
        }
        n += stride;
        m += stride;

        // Escape is decided unscaled: Z is of order one there, and S*w is
        // either of order one too or so small that z = Z, which is the answer.
        z = reference[m];
        let full = fma(vec2f(s), w, z);
        let full_norm_sq = norm_sq(full);
        if shaded {
            if chebyshev(full) >= TINY {
                dz_twice = 2.0 * full;
                dz_twice_e = 0;
            } else {
                let twice = twice_scaled(m, w, k);
                dz_twice = twice.w;
                dz_twice_e = twice.k;
            }
        }
        if STRIPED {
            // StripeSum::pass: a run's skipped terms are the reference's, from
            // the table; the term landed on is this pass's own, or below TINY
            // the scaled value's, as iterate_carrying hands it over.
            var before = vec2f(sums.sum, sums.weight);
            if stride > 1u {
                let start = m - stride;
                let level = countTrailingZeros(stride) - 1u;
                let decay = stripe_table_at(2u * level);
                before = vec2f(
                    fma(
                        decay,
                        sums.sum - stripe_table_at(STRIPE_RUNS + start),
                        stripe_table_at(STRIPE_RUNS + start + stride - 1u),
                    ),
                    fma(decay, sums.weight, stripe_table_at(2u * level + 1u)),
                );
            }
            var landed = full;
            if chebyshev(full) < TINY {
                landed = reference_over_scale(m, k) + w;
            }
            sums = stripe_add(params.stripes, before, landed);
        }
        if full_norm_sq > params.bailout {
            // Escaping on the last iteration the budget allows is reaching the
            // cap, as the CPU shades it: a run can end exactly there.
            if n >= params.max_iterations {
                return not_escaped();
            }
            return Planes(
                vec2u(n, bitcast<u32>(full_norm_sq)),
                extra_plane(params.stripes, sums, full_norm_sq, full, dz, Distance(params.distance_scale, params.distance_bias), shaded),
            );
        }
        if watching {
            if n >= cnext {
                cnext *= 2u;
                // A derivative of exactly zero passed through zero itself,
                // which only the cycle of a nucleus does.
                let settled = clog == NO_PEAK
                    || (cpeak < clast.x - CONTRACTION_BITS && clast.x < clast.y - CONTRACTION_BITS);
                clast = vec2i(cpeak, clast.x);
                cpeak = clog;
                if settled {
                    return not_escaped();
                }
            }
            if chebyshev(full) >= TINY {
                twice_z = 2.0 * full;
                twice_e = 0;
            } else {
                let twice = twice_scaled(m, w, k);
                twice_z = twice.w;
                twice_e = twice.k;
            }
        }
        // Rebasing is decided scaled, where both sides are of order S.
        let w_sq = norm_sq(w);
        if m + 1u >= orbit_len || may_rebase(norm_sq(z), w_sq, k) {
            var sum = reference_over_scale(m, k) + w;
            var closer = norm_sq(sum) < w_sq;
            // On a scale where w is clear of the 2^60 Z/S saturates at.
            let shift = rebase_shift(w_sq);
            if shift != 0 {
                let ws = vec2f(scale_by(w.x, -shift), scale_by(w.y, -shift));
                let shifted = reference_over_scale(m, k + shift) + ws;
                closer = norm_sq(shifted) < norm_sq(ws);
                sum = vec2f(scale_by(shifted.x, shift), scale_by(shifted.y, shift));
            }
            if m + 1u >= orbit_len || closer {
                w = sum;
                m = 0u;
                z = vec2f(0.0, 0.0);
            }
        }

        // Keep |w| near one. |Z| is bounded, so this is rare.
        let mag_sq = norm_sq(w);
        if mag_sq > 1e12 || (mag_sq < 1e-12 && mag_sq > 0.0) {
            // Halving the exponent brings |w|^2 into [1/2, 2), read from the
            // bits rather than through a log2 the CPU would round otherwise.
            // Within the 2^60 scale_by moves a value by, so that w and k move
            // together; a w further out takes another pass.
            let shift = clamp(frexp(mag_sq).exp >> 1u, -60, 60);
            w = vec2f(scale_by(w.x, -shift), scale_by(w.y, -shift));
            k += shift;
            d = vec2f(scale_by(d0.x, k0 - k), scale_by(d0.y, k0 - k));
            s = scale_by(1.0, k);
            tiny = select(OUT_OF_RANGE, TINY, k0 - k <= 60 || d0_zero);
        }
    }

    return not_escaped();
}
