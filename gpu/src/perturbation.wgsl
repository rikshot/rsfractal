// The perturbation loop. Must match `iterate_carrying` in perturbation.rs bit for bit; see
// common.wgsl.
//
// The correction to the reference orbit is delta = S * w, with S = 2^k and |w| near one,
// because f32 has the precision for any depth but not the range.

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
    // series.rs: each term's coefficient and the derivative's, over 2^skip_exponent.
    skip: u32,
    skip_exponent: i32,
    series: array<vec4f, TERMS>,
}

@group(0) @binding(0)
var<uniform> params: PerturbationParams;

// (re_mantissa, re_exponent, im_mantissa, im_exponent).
@group(0) @binding(1)
var<storage, read> reference_orbit: array<vec4f>;

// The same values as plain f32, zero below its range.
@group(0) @binding(2)
var<storage, read> reference: array<vec2f>;

// (a_re, a_im, b_re, b_im), over 2^coefficient_exponent.
@group(0) @binding(3)
var<storage, read> bla_coefficients: array<vec4f>;

// Packed by `pack` in perturbation.rs, from the top: the radius's exponent negated (11 bits),
// the coefficients' exponent + 1024 (11), the radius's mantissa (10). Zero never applies.
@group(0) @binding(4)
var<storage, read> bla_radii: array<u32>;

// `PackedRow` in la.rs.
struct Row {
    a: vec2f,
    b: vec2f,
    a_exp: i32,
    b_exp: i32,
    t: f32,
    t_exp: i32,
    tc: f32,
    tc_exp: i32,
    len: u32,
    coarser: u32,
}

@group(0) @binding(5)
var<storage, read> la_rows: array<Row>;
// `Starts::packed` in la.rs.
@group(0) @binding(6)
var<storage, read> la_starts: array<vec4u>;

// `stripes::StripeTable`: a decay and a weight per run level, then from STRIPE_RUNS on the
// reference's sums.
@group(1) @binding(0)
var<storage, read> stripe_table: array<f32>;

const NO_ROW: u32 = 0xffffffffu;

// Whether to use the LA table.
override ROWS: bool;

// Whether any run has a nonzero coefficient_exponent.
override SCALED_RUNS: bool;

// Whether one scale fits the whole view (`fixed_scale` in perturbation.rs).
override FIXED_SCALE: bool;

// Whether the one-scale loop takes runs. An override, because the code slows the loop even when
// not taken.
override RUNS: bool;

// Whether to detect pixels settling inside the set.
override WATCHED: bool;

const CEILING: i32 = 60;

// WGSL leaves large exponents indeterminate, and the ceiling keeps a square finite.
fn scale_by(v: f32, exponent: i32) -> f32 {
    return ldexp(v, clamp(exponent, -149, CEILING));
}

fn scaled(v: vec2f, e: i32) -> vec2f {
    return vec2f(scale_by(v.x, e), scale_by(v.y, e));
}

// Saturates the value, not the exponent: -k can be in the hundreds, and scale_by would then
// reject valid runs.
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

// 2^-56. A smaller result is redone by rescaled_step: the terms f32 dropped could matter.
const TINY: f32 = 1.3877787807814457e-17;

// Replaces TINY while d is out of range, to send every step to rescaled_step.
const OUT_OF_RANGE: f32 = 3.4028234663852886e38;

// A pixel is inside once the peak of |dz/dz1| falls by this many bits in each of two windows
// running.
const CONTRACTION_BITS: i32 = 16;
const CONTRACTION_START: u32 = 128u;
// log2 of a zero derivative.
const NO_PEAK: i32 = -536870912;

// The scale for pinned corrections, the log2 |delta| to pin at, the least |w| to stay pinned,
// and the largest bailout to pin under.
const PINNED: i32 = -24;
const PIN_BITS: i32 = -22;
const PINNED_LEAST: f32 = 1.0;
const PINNED_BAILOUT: f32 = 274877906944.0;

fn outgrown(w_sq: f32, k: i32) -> bool {
    return exponent_of(w_sq) - 1 + 2 * k >= 2 * PIN_BITS;
}

// dc/S, S, and the size below which a step is redone.
struct Scale {
    d: vec2f,
    s: f32,
    tiny: f32,
}

// Starts from dc = d0 * 2^k0 every time, as a d that underflowed can't be scaled back.
fn scale_at(k: i32, d0: vec2f, k0: i32) -> Scale {
    let holds = k0 - k <= CEILING || all(d0 == vec2f(0.0));
    return Scale(scaled(d0, k0 - k), scale_by(1.0, k), select(OUT_OF_RANGE, TINY, holds));
}

struct Rescaled {
    w: vec2f,
    k: i32,
}

// `fallback` is the scale if both terms are zero.
fn rescaled_sum(a: vec2f, ea: i32, b: vec2f, eb: i32, fallback: i32) -> Rescaled {
    var scale = max(scale_of(a, ea), scale_of(b, eb));
    if scale == NO_SCALE {
        scale = fallback;
    }
    return Rescaled(scaled(a, ea - scale) + scaled(b, eb - scale), scale);
}

// 2*Z*delta over 2^e_linear, and delta^2 over 2^2k.
struct StepTerms {
    linear: vec2f,
    square: vec2f,
    e_linear: i32,
}

fn step_terms(index: u32, w: vec2f, k: i32) -> StepTerms {
    let z = reference_orbit[index];
    let e_re = select(i32(z.y), -1073741824, z.x == 0.0);
    let e_im = select(i32(z.w), -1073741824, z.z == 0.0);
    let e_z = max(e_re, e_im);
    let zm = vec2f(scale_by(z.x, e_re - e_z), scale_by(z.z, e_im - e_z));
    return StepTerms(
        2.0 * cmul(zm, w),
        vec2f((w.x - w.y) * (w.x + w.y), 2.0 * w.x * w.y),
        e_z + k,
    );
}

// `Starts::at`: the first row to try from index m.
fn la_start(m: u32) -> u32 {
    let word = la_starts[m >> 6u];
    let bit = 1u << (m & 31u);
    let high = (m & 32u) != 0u;
    let bits = select(word.x, word.y, high);
    if (bits & bit) == 0u {
        return NO_ROW;
    }
    let before = countOneBits(bits & (bit - 1u)) + select(0u, countOneBits(word.x), high);
    let at = word.z + before;
    return la_starts[params.la_words + (at >> 2u)][at & 3u];
}

struct Size {
    e: i32,
    mantissa: u32,
}

fn size_of(v: vec2f, e: i32) -> Size {
    let largest = chebyshev(v);
    if largest == 0.0 {
        return Size(NO_SCALE, 0u);
    }
    return Size(exponent_of(largest) + e, bitcast<u32>(largest) & 0x7fffffu);
}

fn below(size: Size, t: f32, t_exp: i32) -> bool {
    return t != 0.0 && (size.e < t_exp || (size.e == t_exp && size.mantissa < (bitcast<u32>(t) & 0x7fffffu)));
}

// The row taken and the correction after it. If `failed`, don't try again until the next
// rebase.
struct Climb {
    row: u32,
    failed: bool,
    w: vec2f,
    k: i32,
}

// `LaTable::pass`: the longest row from m that holds, if no shorter than `longer_than`.
fn climb(m: u32, w: vec2f, k: i32, d0: vec2f, k0: i32, max_stride: u32, longer_than: u32) -> Climb {
    let first = la_start(m);
    if first == NO_ROW {
        return Climb(NO_ROW, false, w, k);
    }
    let dc = size_of(d0, k0);
    var candidate = la_rows[first];
    if candidate.len > max_stride || !below(dc, candidate.tc, candidate.tc_exp) {
        return Climb(NO_ROW, true, w, k);
    }
    // p = 2*Z*delta + delta^2.
    let terms = step_terms(m, w, k);
    let p = rescaled_sum(terms.linear, terms.e_linear, terms.square, 2 * k, k);
    let size = size_of(p.w, p.k);
    var found = NO_ROW;
    var row = first;
    // `MAX_STAGES` in la.rs.
    for (var i = 0u; i < 64u; i++) {
        if candidate.len > max_stride
            || !below(dc, candidate.tc, candidate.tc_exp)
            || !below(size, candidate.t, candidate.t_exp) {
            break;
        }
        found = row;
        row = candidate.coarser;
        if row == NO_ROW {
            break;
        }
        candidate = la_rows[row];
    }
    if found == NO_ROW {
        return Climb(NO_ROW, true, w, k);
    }
    let taken = la_rows[found];
    if taken.len < longer_than {
        return Climb(NO_ROW, false, w, k);
    }
    let landed = rescaled_sum(cmul(taken.a, p.w), taken.a_exp + p.k, cmul(taken.b, d0), taken.b_exp + k0, k);
    return Climb(found, false, landed.w, landed.k);
}

// 2*Z*delta + delta^2 + dc with an exponent per term, for values out of f32's range.
fn rescaled_step(index: u32, w: vec2f, k: i32, d0: vec2f, k0: i32) -> Rescaled {
    let terms = step_terms(index, w, k);
    var scale = max(max(scale_of(terms.linear, terms.e_linear), scale_of(terms.square, 2 * k)), scale_of(d0, k0));
    if scale == NO_SCALE {
        scale = k;
    }
    return Rescaled(
        (scaled(terms.linear, terms.e_linear - scale) + scaled(terms.square, 2 * k - scale)) + scaled(d0, k0 - scale),
        scale,
    );
}

// 2z for a z too small for f32.
fn twice_scaled(index: u32, w: vec2f, k: i32) -> Rescaled {
    let z = reference_orbit[index];
    let e_re = select(i32(z.y) + 1, -1073741824, z.x == 0.0);
    let e_im = select(i32(z.w) + 1, -1073741824, z.z == 0.0);
    let e_w = exponent_of(chebyshev(w)) + k;
    let scale = max(max(e_re, e_im), e_w);
    return Rescaled(2.0 * (reference_over_scale(index, scale) + scaled(w, k - scale)), scale);
}

// Z/S, saturating at 2^60. Rebasing only needs it where it is about one.
fn reference_over_scale(index: u32, k: i32) -> vec2f {
    let z = reference_orbit[index];
    return vec2f(scale_by(z.x, i32(z.y) - k), scale_by(z.z, i32(z.w) - k));
}

// False only if |Z/S| > 4|w|, where the rebase test must fail. Cheap, to skip that test on most
// iterations.
fn may_rebase(z_sq: f32, w_sq: f32, k: i32) -> bool {
    let ez = i32(bitcast<u32>(z_sq) >> 23u) - 127;
    let ew = i32(bitcast<u32>(w_sq) >> 23u) - 127;
    return ez == -127 || ew >= 112 || ez - 2 * k < ew + 6;
}

// How many powers of two to scale the rebase test down by. A large w could otherwise cancel
// with a Z/S saturated at 2^60 and rebase wrongly.
fn rebase_shift(w_sq: f32) -> i32 {
    return max(i32(bitcast<u32>(w_sq) >> 23u) - 127 - 100, 0) >> 1u;
}

fn coefficient_exponent(index: u32) -> i32 {
    return i32((bla_radii[index] >> 10u) & 0x7ffu) - 1024;
}

// The longest run from an odd index m, as (length, table index), or length one for none. Radii
// only shrink up the levels, so the first failure ends the search. Most lookups end at the
// lowest level, hence its test before the loop.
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
        // Runs start one past a multiple of their length.
        if stride > max_stride || (start & (stride - 1u)) != 0u {
            break;
        }
        let index = start >> (level + 1u);
        if index >= count {
            break;
        }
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

// `Contraction` in perturbation.rs: dz/dz1 = v * 2^e, its log2, and the peaks of that.
struct Watch {
    v: vec2f,
    e: i32,
    log: i32,
    peak: i32,
    last: vec2i,
    next: u32,
}

fn watch_new() -> Watch {
    return Watch(vec2f(1.0, 0.0), 0, 0, 0, vec2i(NO_PEAK, NO_PEAK), CONTRACTION_START);
}

fn watch_apply(before: Watch, f: vec2f, fe: i32) -> Watch {
    var watch = before;
    watch.v = cmul(f, before.v);
    watch.e += fe;
    let size = chebyshev(watch.v);
    if size > 0.0 {
        let shift = exponent_of(size);
        watch.log = watch.e + shift;
        if shift < -30 || shift > 30 {
            let applied = clamp(shift, -CEILING, CEILING);
            watch.v = scaled(watch.v, -applied);
            watch.e += applied;
        }
    } else {
        watch.log = NO_PEAK;
    }
    watch.peak = max(watch.peak, watch.log);
    return watch;
}

// Only a nucleus's cycle gives a zero derivative.
fn watch_settled(watch: Watch) -> bool {
    return watch.log == NO_PEAK
        || (watch.peak < watch.last.x - CONTRACTION_BITS && watch.last.x < watch.last.y - CONTRACTION_BITS);
}

fn watch_window(before: Watch) -> Watch {
    var watch = before;
    watch.next *= 2u;
    watch.last = vec2i(before.peak, before.last.x);
    watch.peak = before.log;
    return watch;
}

fn twice(full: vec2f, index: u32, w: vec2f, k: i32) -> Rescaled {
    if chebyshev(full) >= TINY {
        return Rescaled(2.0 * full, 0);
    }
    return twice_scaled(index, w, k);
}

// A run's skipped terms come from the reference's sums.
fn stripe_pass(sums: StripeSum, m: u32, stride: u32, full: vec2f, w: vec2f, k: i32) -> StripeSum {
    var before = vec2f(sums.sum, sums.weight);
    if stride > 1u {
        let start = m - stride;
        let level = countTrailingZeros(stride) - 1u;
        let decay = stripe_table[2u * level];
        before = vec2f(
            fma(
                decay,
                sums.sum - stripe_table[STRIPE_RUNS + start],
                stripe_table[STRIPE_RUNS + start + stride - 1u],
            ),
            fma(decay, sums.weight, stripe_table[2u * level + 1u]),
        );
    }
    var landed = full;
    if chebyshev(full) < TINY {
        landed = reference_over_scale(m, k) + w;
    }
    return stripe_add(params.stripes, before, landed);
}

// (Z + z)*w + d, which is 2*Z*delta + delta^2 + dc over S.
fn exact_step(reference_z: vec2f, z: vec2f, w: vec2f, d: vec2f) -> vec2f {
    let t = reference_z + z;
    return vec2f(
        fma(t.x, w.x, fma(-t.y, w.y, d.x)),
        fma(t.x, w.y, fma(t.y, w.x, d.y)),
    );
}

// a*w + b*d, over 2^coefficient_exponent(entry).
fn run(entry: u32, w: vec2f, d: vec2f) -> vec2f {
    let c = bla_coefficients[entry];
    return vec2f(
        fma(c.x, w.x, fma(-c.y, w.y, fma(c.z, d.x, -(c.w * d.y)))),
        fma(c.x, w.y, fma(c.y, w.x, fma(c.z, d.y, c.w * d.x))),
    );
}

// Steps between checks for a finished pixel. Tuned: refilling puts neighbouring workers out of
// step.
const PASSES: u32 = 256u;
const TABLE_PASSES: u32 = 512u;

// `Series::horner`: the correction over d, and the derivative.
fn series(d: vec2f) -> vec4f {
    var q = params.series[TERMS - 1u];
    for (var i = 2u; i <= TERMS; i++) {
        let c = params.series[TERMS - i];
        q = vec4f(
            fma(d.x, q.x, fma(-d.y, q.y, c.x)),
            fma(d.x, q.y, fma(d.y, q.x, c.y)),
            fma(d.x, q.z, fma(-d.y, q.w, c.z)),
            fma(d.x, q.w, fma(d.y, q.z, c.w)),
        );
    }
    return q;
}

// No cardioid test: the view centre is too imprecise in f32.
@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let k0 = params.scale_exponent;
    let k_start = select(k0, k0 / 2, FIXED_SCALE);
    let one_k = select(PINNED, k_start, FIXED_SCALE);
    let one_s = ldexp(1.0, one_k);
    let one_s_sq = one_s * one_s;
    let one_s_inverse = ldexp(1.0, -one_k);
    let pins = params.bailout <= PINNED_BAILOUT;
    let orbit_len = arrayLength(&reference_orbit);
    // A rebase needs Z_1.
    let cap = select(params.max_iterations, 0u, orbit_len < 2u);
    let pixels = region_pixels();

    var pixel: vec2u;
    var d0: vec2f;
    // z_n = Z_m + S*w, with m + 1 < orbit_len at the start of each pass.
    var w: vec2f;
    var k: i32;
    var m: u32;
    var n: u32;
    var at_k: Scale;
    // Z_m, not z_n.
    var z: vec2f;
    var watch: Watch;
    var dz: Dzdc;
    // 2 * z_n.
    var twice_z: Rescaled;
    var sums: StripeSum;
    // z_n.
    var full: vec2f;
    var full_norm_sq: f32;
    var escaped: bool;
    var done = true;
    // Off from a failed climb until the next rebase.
    var armed: bool;
    var pinned: bool;

    loop {
        if done {
            let index = take_pixel();
            if index >= pixels {
                break;
            }
            pixel = pixel_at(index);
            if !in_region(pixel) {
                continue;
            }
            let at = centre_of(pixel);
            d0 = fma(vec2f(at.x), params.d_step_x, at.y * params.d_step_y) + params.d_origin;
            w = vec2f(0.0, 0.0);
            k = k_start;
            at_k = scale_at(k, d0, k0);
            m = 0u;
            n = 0u;
            z = vec2f(0.0, 0.0);
            full = vec2f(0.0, 0.0);
            if WATCHED {
                watch = watch_new();
            }
            if SHADED {
                dz = dz_new();
            }
            if SHADED || WATCHED {
                twice_z = Rescaled(vec2f(0.0, 0.0), 0);
            }
            if STRIPED {
                sums = stripe_new();
            }
            escaped = false;
            done = false;
            pinned = FIXED_SCALE;
            armed = true;
            if params.skip > 0u {
                let start = series(d0);
                w = cmul(d0, start.xy);
                k = params.skip_exponent;
                m = params.skip;
                n = params.skip;
                z = reference[m];
                if FIXED_SCALE {
                    w = scaled(w, k - k_start);
                    k = k_start;
                } else {
                    if pins && outgrown(norm_sq(w), k) {
                        w = scaled(w, k - PINNED);
                        k = PINNED;
                        pinned = true;
                    }
                    at_k = scale_at(k, d0, k0);
                }
                full = fma(vec2f(at_k.s), w, z);
                if SHADED {
                    let e = params.skip_exponent - k0;
                    dz = dz_normalise(Dzdc(start.zw, e, dz_unit(e)));
                }
                if WATCHED {
                    watch.next = max(CONTRACTION_START, 2u << firstLeadingBit(n));
                }
                if SHADED || WATCHED {
                    twice_z = twice(full, m, w, k);
                }
            }
        }
        // The one-scale loop: all of a FIXED_SCALE pixel, or the rest of one that outgrew the
        // table.
        var passes = 0u;
        if pinned {
            passes = min(PASSES, min(cap - n, orbit_len - 1u - m));
            done = n >= cap;
        }
        for (var i = 0u; i < passes; i++) {
            if RUNS && (n >= cap || m + 1u >= orbit_len) {
                break;
            }
            // Runs start at odd indices, and must land on a stored reference value.
            var found = vec2u(1u, 0u);
            if RUNS && (m & 1u) == 1u {
                found = bla_lookup(m, norm_sq(w), one_k, min(cap - n, orbit_len - 1u - m));
            }
            let stride = found.x;
            let ran = RUNS && stride > 1u;
            var next: vec2f;
            if ran {
                next = run(found.y, w, at_k.d);
            } else {
                next = exact_step(z, full, w, at_k.d);
            }
            if !FIXED_SCALE && chebyshev(next) < PINNED_LEAST {
                // Unpin, and redo this step in the table loop.
                pinned = false;
                at_k.tiny = OUT_OF_RANGE;
                break;
            }
            w = next;
            if WATCHED && n > 0u {
                if ran {
                    watch = watch_apply(watch, bla_coefficients[found.y].xy, 0);
                } else {
                    watch = watch_apply(watch, twice_z.w, twice_z.k);
                }
            }
            if SHADED {
                if ran {
                    let c = bla_coefficients[found.y];
                    dz = dz_run(dz, c.xy, c.zw, 0);
                } else {
                    dz = dz_step_scaled(dz, twice_z.w, twice_z.k);
                }
            }
            n += stride;
            m += stride;
            z = reference[m];
            full = fma(vec2f(one_s), w, z);
            full_norm_sq = norm_sq(full);
            if SHADED || WATCHED {
                twice_z = twice(full, m, w, one_k);
            }
            if STRIPED {
                sums = stripe_pass(sums, m, stride, full, w, one_k);
            }
            if full_norm_sq > params.bailout {
                // Escaping on the last iteration counts as reaching the cap.
                escaped = n < cap;
                done = true;
                break;
            }
            if WATCHED && n >= watch.next {
                if watch_settled(watch) {
                    done = true;
                    break;
                }
                watch = watch_window(watch);
            }
            // The rebase test, on z itself as both sides are in range.
            if full_norm_sq < norm_sq(w) * one_s_sq {
                w = full * one_s_inverse;
                m = 0u;
                armed = true;
                z = vec2f(0.0, 0.0);
                if !FIXED_SCALE && norm_sq(w) < PINNED_LEAST {
                    break;
                }
            }
        }
        if pinned && !done {
            if m + 1u >= orbit_len {
                w = full * one_s_inverse;
                m = 0u;
                armed = true;
                z = vec2f(0.0, 0.0);
            }
            let mag_sq = norm_sq(w);
            if !FIXED_SCALE && m == 0u && mag_sq < PINNED_LEAST {
                // Small enough for the table again.
                let shift = select(clamp(exponent_of(mag_sq) >> 1u, -CEILING, CEILING), 0, mag_sq < 1.17549435e-38);
                w = scaled(w, -shift);
                k = PINNED + shift;
                at_k = scale_at(k, d0, k0);
                pinned = false;
            }
            done = n >= cap;
        }
        // The table loop, whose scale follows the correction.
        for (var i = 0u; !FIXED_SCALE && !pinned && !done && i < TABLE_PASSES; i++) {
            if n >= cap {
                done = true;
                break;
            }
            var found = vec2u(1u, 0u);
            if params.bla_levels > 0u && (m & 1u) == 1u {
                found = bla_lookup(m, norm_sq(w), k, min(cap - n, orbit_len - 1u - m));
            }
            var next: vec2f;
            var stride = found.x;
            var exponent = 0;
            if stride > 1u {
                next = run(found.y, w, at_k.d);
                if SCALED_RUNS {
                    exponent = coefficient_exponent(found.y);
                }
            } else {
                next = exact_step(z, full, w, at_k.d);
            }
            // Take a row of the LA table if it's no shorter than the run or step.
            var row = NO_ROW;
            if ROWS && armed && at_k.tiny == TINY {
                let up = climb(m, w, k, d0, k0, min(cap - n, orbit_len - 1u - m), stride);
                armed = !up.failed;
                if up.row != NO_ROW {
                    row = up.row;
                    next = up.w;
                    stride = la_rows[row].len;
                    exponent = up.k - k;
                }
            }
            let rescaled = chebyshev(next) < at_k.tiny;
            // One branch for both changes of scale: a second slows down every pass, even
            // untaken.
            if rescaled || exponent != 0 {
                if rescaled {
                    let step = rescaled_step(m, w, k, d0, k0);
                    w = step.w;
                    k = step.k;
                    stride = 1u;
                } else {
                    w = next;
                    k += exponent;
                }
                at_k = scale_at(k, d0, k0);
            } else {
                w = next;
            }
            if WATCHED && n > 0u {
                if ROWS && row != NO_ROW {
                    watch = watch_apply(watch, cmul(la_rows[row].a, twice_z.w), la_rows[row].a_exp + twice_z.k);
                } else if stride > 1u {
                    watch = watch_apply(watch, bla_coefficients[found.y].xy, exponent);
                } else {
                    watch = watch_apply(watch, twice_z.w, twice_z.k);
                }
            }
            if SHADED {
                if ROWS && row != NO_ROW {
                    let r = la_rows[row];
                    dz = dz_row(dz, r.a, r.a_exp, r.b, r.b_exp, twice_z.w, twice_z.k);
                } else if stride > 1u {
                    let c = bla_coefficients[found.y];
                    dz = dz_run(dz, c.xy, c.zw, exponent);
                } else {
                    dz = dz_step_scaled(dz, twice_z.w, twice_z.k);
                }
            }
            n += stride;
            m += stride;

            z = reference[m];
            full = fma(vec2f(at_k.s), w, z);
            full_norm_sq = norm_sq(full);
            if SHADED || WATCHED {
                twice_z = twice(full, m, w, k);
            }
            if STRIPED {
                sums = stripe_pass(sums, m, stride, full, w, k);
            }
            if full_norm_sq > params.bailout {
                escaped = n < cap;
                done = true;
                break;
            }
            if WATCHED && n >= watch.next {
                if watch_settled(watch) {
                    done = true;
                    break;
                }
                watch = watch_window(watch);
            }
            let w_sq = norm_sq(w);
            if m + 1u >= orbit_len || may_rebase(norm_sq(z), w_sq, k) {
                var sum = reference_over_scale(m, k) + w;
                var closer = norm_sq(sum) < w_sq;
                let shift = rebase_shift(w_sq);
                if shift != 0 {
                    let ws = scaled(w, -shift);
                    let shifted = reference_over_scale(m, k + shift) + ws;
                    closer = norm_sq(shifted) < norm_sq(ws);
                    sum = scaled(shifted, shift);
                }
                if m + 1u >= orbit_len || closer {
                    w = sum;
                    m = 0u;
                    armed = true;
                    z = vec2f(0.0, 0.0);
                }
            }

            // Bring |w| back near one, or pin it.
            let mag_sq = norm_sq(w);
            let drifted = mag_sq > 1e12 || (mag_sq < 1e-12 && mag_sq > 0.0);
            let pin = pins && outgrown(mag_sq, k);
            if drifted || pin {
                // Brings |w|^2 into [1/2, 2), within what scale_by can apply so that w and k
                // change together.
                var shift = clamp(exponent_of(mag_sq) >> 1u, -CEILING, CEILING);
                if pin {
                    shift = PINNED - k;
                    pinned = true;
                }
                w = scaled(w, -shift);
                k += shift;
                at_k = scale_at(k, d0, k0);
            }
        }
        if done {
            let distance = Distance(params.distance_scale, params.distance_bias);
            keep(pixel, escaped, n, full_norm_sq, full, params.stripes, sums, dz, distance);
        }
    }
}
