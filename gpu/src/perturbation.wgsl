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
    // Distance's two, read only where SHADED, which also carries dz/dc. Apart, since a struct in a uniform starts on 16 bytes.
    distance_scale: i32,
    distance_bias: f32,
    // Where the starts' first rows begin in la_starts.
    la_words: u32,
    // The iterations every pixel starts past, and the power series in d that
    // gives its correction there, over 2^skip_exponent: for each term its
    // coefficient, and the derivative's. mandelbrot/src/series.rs.
    skip: u32,
    skip_exponent: i32,
    series: array<vec4f, TERMS>,
}

const TERMS: u32 = 8u;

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

// The LA table, mandelbrot/src/la.rs, in a view that takes its rows: PackedRow,
// and Starts as Starts::packed packs it.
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
@group(0) @binding(6)
var<storage, read> la_starts: array<vec4u>;

const NO_ROW: u32 = 0xffffffffu;

// Whether pixels take its rows.
override ROWS: bool = false;

// Whether any run of the bound table is stored over an exponent: false for a
// table whose coefficients f32 holds as they are, which is drawn by pipelines
// with the reading of it compiled out (renderer.rs). Taken or not, that code
// cost views made of exact steps several percent.
override SCALED_RUNS: bool = true;

// Whether the view is shallow enough for one scale to hold every correction a
// pixel can have, from its own dc to the bailout, with its square in f32's
// range too (fixed_scale in renderer.rs). S is then half way down to the
// view's, in powers of two, and never moves, and all that moves it or tests
// whether to is compiled out: the rescaled step, the renormalising and the
// rebase test's exponents. Scaling by a power of two is exact, so the pixels
// come out as the CPU's loop draws them, which keeps its scale near w as ever.
// Those views are mostly exact steps, which the rest cost 4x on an RTX 3060.
override FIXED_SCALE: bool = false;

// Whether the bound table has any runs. A uniform says so too, but the compiler
// leaves the lookup and the run in the loop for that, and not taken they still
// cost views without a table, most of a flight's, 1.7x.
override TABLED: bool = true;

// Whether the loop on one scale takes runs.
override RUNS: bool = FIXED_SCALE && TABLED;

// Whether pixels are watched for settling inside the set.
override WATCHED: bool = false;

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

// The scale a correction that has outgrown the table is pinned to, and what
// |w|^2's exponent plus 2k, log2 |delta|^2, has to reach for it; what |w| must
// stay at, and the largest bailout any is pinned under. See PINNED in
// perturbation.rs.
const PINNED: i32 = -24;
const PIN_BITS: i32 = -22;
const PINNED_LEAST: f32 = 1.0;
const PINNED_BAILOUT: f32 = 274877906944.0;

struct Rescaled {
    w: vec2f,
    k: i32,
}

const NO_SCALE: i32 = -2147483647;

fn scaled(v: vec2f, e: i32) -> vec2f {
    return vec2f(scale_by(v.x, e), scale_by(v.y, e));
}

// 2*Z*delta over 2^e_linear and delta^2 over 2^2k, for delta = w * 2^k:
// step_terms in perturbation.rs.
struct StepTerms {
    linear: vec2f,
    square: vec2f,
    e_linear: i32,
}

fn step_terms(index: u32, w: vec2f, k: i32) -> StepTerms {
    let z = reference_orbit[index];
    // Z with one exponent for both parts: the larger, a part that is zero
    // having none.
    let e_re = select(i32(z.y), -1073741824, z.x == 0.0);
    let e_im = select(i32(z.w), -1073741824, z.z == 0.0);
    let e_z = max(e_re, e_im);
    let zm = vec2f(scale_by(z.x, e_re - e_z), scale_by(z.z, e_im - e_z));
    return StepTerms(
        2.0 * vec2f(fma(zm.x, w.x, -(zm.y * w.y)), fma(zm.x, w.y, zm.y * w.x)),
        vec2f((w.x - w.y) * (w.x + w.y), 2.0 * w.x * w.y),
        e_z + k,
    );
}

// The larger term's exponent, or NO_SCALE where both are zero.
fn largest_scale(terms: StepTerms, k: i32) -> i32 {
    var scale = NO_SCALE;
    if chebyshev(terms.linear) > 0.0 {
        scale = max(scale, exponent_of(chebyshev(terms.linear)) + terms.e_linear);
    }
    if chebyshev(terms.square) > 0.0 {
        scale = max(scale, exponent_of(chebyshev(terms.square)) + 2 * k);
    }
    return scale;
}

// The row a climb from reference index m tests first, or NO_ROW: Starts::at.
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

// |v| * 2^e, as its frexp exponent and its mantissa's bits, and whether that is
// below the bound t * 2^t_exp: size_of and below in la.rs.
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

// What a climb found: the row taken, or NO_ROW, and where it lands; and whether
// its first row did not hold, so that none is tried until the next rebase.
struct Climb {
    row: u32,
    failed: bool,
    w: vec2f,
    k: i32,
}

// LaTable::pass: the longest row from index m that holds for the correction
// (w, k) beside dc = (d0, k0), if it is at least as long as the run found.
fn climb(m: u32, w: vec2f, k: i32, d0: vec2f, k0: i32, max_stride: u32, longer_than: u32) -> Climb {
    let first = la_start(m);
    if first == NO_ROW {
        return Climb(NO_ROW, false, w, k);
    }
    // Its length and T_c first, which need no Prepare.
    let dc = size_of(d0, k0);
    var candidate = la_rows[first];
    if candidate.len > max_stride || !below(dc, candidate.tc, candidate.tc_exp) {
        return Climb(NO_ROW, true, w, k);
    }
    // Prepare, p = 2*Z*delta + delta^2, on a scale of its own.
    let terms = step_terms(m, w, k);
    var kp = largest_scale(terms, k);
    if kp == NO_SCALE {
        kp = k;
    }
    let p = scaled(terms.linear, terms.e_linear - kp) + scaled(terms.square, 2 * k - kp);
    let size = size_of(p, kp);
    var found = NO_ROW;
    var row = first;
    // As many turns as there are stages, at most (MAX_STAGES in la.rs).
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
    // delta' = A*p + B*dc, each on an exponent of its own.
    let ap = cmul(taken.a, p);
    let bd = cmul(taken.b, d0);
    var scale = NO_SCALE;
    if chebyshev(ap) > 0.0 {
        scale = max(scale, exponent_of(chebyshev(ap)) + taken.a_exp + kp);
    }
    if chebyshev(bd) > 0.0 {
        scale = max(scale, exponent_of(chebyshev(bd)) + taken.b_exp + k0);
    }
    if scale == NO_SCALE {
        scale = k;
    }
    return Climb(found, false, scaled(ap, taken.a_exp + kp - scale) + scaled(bd, taken.b_exp + k0 - scale), scale);
}

// One exact step, delta' = 2*Z*delta + delta^2 + dc, with every term carried as
// an f32 mantissa and an exponent and the result put on a scale of its own: the
// step that shrinks delta past f32's range, where Z, S or d = dc/S is below
// 1e-38 and the scaled step has nothing left to add up. rescaled_step in
// perturbation.rs, operation for operation.
fn rescaled_step(index: u32, w: vec2f, k: i32, d0: vec2f, k0: i32) -> Rescaled {
    let terms = step_terms(index, w, k);
    // Every term zero is the pixel at the reference itself, which keeps its
    // scale.
    var scale = largest_scale(terms, k);
    if chebyshev(d0) > 0.0 {
        scale = max(scale, exponent_of(chebyshev(d0)) + k0);
    }
    if scale == NO_SCALE {
        scale = k;
    }
    return Rescaled(
        (scaled(terms.linear, terms.e_linear - scale) + scaled(terms.square, 2 * k - scale)) + scaled(d0, k0 - scale),
        scale,
    );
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

// Contraction in perturbation.rs: dz/dz1 as v * 2^e, its log2 to the bit, and
// that log's peak over the current window and the two before.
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

// Contraction::apply: one pass's factor, f * 2^fe.
fn watch_apply(before: Watch, f: vec2f, fe: i32) -> Watch {
    var watch = before;
    watch.v = vec2f(fma(f.x, before.v.x, -(f.y * before.v.y)), fma(f.x, before.v.y, f.y * before.v.x));
    watch.e += fe;
    let size = chebyshev(watch.v);
    if size > 0.0 {
        let shift = frexp(size).exp;
        watch.log = watch.e + shift;
        if shift < -30 || shift > 30 {
            let applied = clamp(shift, -60, 60);
            watch.v = vec2f(scale_by(watch.v.x, -applied), scale_by(watch.v.y, -applied));
            watch.e += applied;
        }
    } else {
        watch.log = NO_PEAK;
    }
    watch.peak = max(watch.peak, watch.log);
    return watch;
}

// Contraction::settled, at the end of a window: a derivative of exactly zero
// passed through zero itself, which only the cycle of a nucleus does.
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

// 2z for the next step of a derivative, as a value and an exponent: z itself
// where it is in f32's range, Z/S + w where not.
fn twice(full: vec2f, index: u32, w: vec2f, k: i32) -> Rescaled {
    if chebyshev(full) >= TINY {
        return Rescaled(2.0 * full, 0);
    }
    return twice_scaled(index, w, k);
}

// StripeSum::pass: a run's skipped terms are the reference's, from the table;
// the term landed on is this pass's own, or below TINY the scaled value's, as
// iterate_carrying hands it over.
fn stripe_pass(sums: StripeSum, m: u32, stride: u32, full: vec2f, w: vec2f, k: i32) -> StripeSum {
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
    return stripe_add(params.stripes, before, landed);
}

// w(n+1) = (Z(n) + z(n))*w(n) + d, one exact step: 2*Z*delta + delta^2 is
// (2*Z + delta)*delta, and the pass before left z = Z + delta. Where the result
// is too small for what f32 dropped of it not to matter, it is redone by
// rescaled_step. Every multiply that feeds an add is an explicit fma, nested as
// iterate_carrying nests them: see common.wgsl.
fn exact_step(reference_z: vec2f, z: vec2f, w: vec2f, d: vec2f) -> vec2f {
    let t = reference_z + z;
    return vec2f(
        fma(t.x, w.x, fma(-t.y, w.y, d.x)),
        fma(t.x, w.y, fma(t.y, w.x, d.y)),
    );
}

// delta(n+l) = a*delta(n) + b*dc over a run's l iterations. Both sides carry
// the same factor of S, so this holds unchanged for w -- over 2^exponent, which
// the stored coefficients are, and which moves to the scale after it.
fn run(entry: u32, w: vec2f, d: vec2f) -> vec2f {
    let c = bla_coefficients[entry];
    return vec2f(
        fma(c.x, w.x, fma(-c.y, w.y, fma(c.z, d.x, -(c.w * d.y)))),
        fma(c.x, w.y, fma(c.y, w.x, fma(c.z, d.y, c.w * d.x))),
    );
}

// Everything here is f32: perturbation needs only relative precision, so 24 bits
// of mantissa reach any depth. Range is what f32 lacks, so the loop carries the
// correction scaled, as delta = S*w with S = 2^k, keeping |w| near one and
// putting the depth in the exponent where it costs nothing.
//
// No cardioid early-out: the interior test would run on a view centre that only
// reaches the shader as f32, misclassifying points up to ~8e-9 out and blacking
// out the frame. The test that does run, around a reference that never escaped,
// needs no centre at all (Contraction in perturbation.rs), and is compiled in by
// WATCHED alone, so that the pixels that never watch for it carry none of its
// state.

// Passes between looks at whether a worker needs a new pixel, on one scale and
// over the table. More than the direct loop's: workers in step read the same
// stretch of the reference, and take the same runs of the table together, and
// each refill puts one out of step. On an RTX 3060, for the benchmark flight's
// frames, PASSES of 64 took up to 1.3x the time, and of 2048 up to 1.6x; and
// beside minibrots TABLE_PASSES of 8 took 1.3x.
const PASSES: u32 = 256u;
const TABLE_PASSES: u32 = 512u;

// The frame's series at d: sum of b_j d^(j-1) in xy, which d times is the
// correction, and the derivative's in zw. Series::horner in series.rs.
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

// Every pixel of the region, shared out among the invocations as pixels.wgsl
// has it: each takes a pixel, iterates it PASSES passes at a time, keeps it
// once it is done and takes another.
@compute @workgroup_size(64)
fn iterate() {
    let k0 = params.scale_exponent;
    let k_start = select(k0, k0 / 2, FIXED_SCALE);
    let s_start = scale_by(1.0, k_start);
    let d_scale = ldexp(1.0, k0 - k_start);
    // The one scale of the loop that holds it: the view's, or the pin.
    let one_k = select(PINNED, k_start, FIXED_SCALE);
    let one_s = ldexp(1.0, one_k);
    let one_s_sq = one_s * one_s;
    let one_s_inverse = ldexp(1.0, -one_k);
    let pins = params.bailout <= PINNED_BAILOUT;
    let orbit_len = arrayLength(&reference_orbit);
    // Rebasing restarts at Z_0 and immediately needs Z_1: without it, no passes.
    let cap = select(params.max_iterations, 0u, orbit_len < 2u);
    let pixels = region_pixels();

    // A pixel's state, set where it is taken.
    var pixel = vec2u(0u);
    // Scaled by 2^k on the way in, so of order one, and it tracks every later
    // change of scale since d is dc/S. Re-derived from where it started at each
    // change, rather than rescaled in place: once rescaled into f32's underflow
    // it could never come back when S shrinks again.
    var d0 = vec2f(0.0, 0.0);
    var d = vec2f(0.0, 0.0);
    // d is d0 * 2^(k0 - k) exactly only while scale_by's ceiling holds it,
    // more than 2^60 down: past it the pass is taken by rescaled_step, which
    // reads d0 and k0 themselves. A d0 of zero is zero at any scale. The test
    // is the one a result too small to trust takes, against a bound that is
    // infinite meanwhile, written only where k is.
    var d0_zero = false;
    var tiny = TINY;
    // z_n = Z_m + S*w. `m` advances with `n` until the reference stops
    // dominating the correction, then rebases onto Z_0 = 0, which is exact.
    //
    // Invariant: m + 1 < orbit_len on entry to each pass, so reference_orbit[m]
    // is in bounds after the increment; the rebase test below restores it.
    var w = vec2f(0.0, 0.0);
    var k = k_start;
    var m = 0u;
    var n = 0u;
    // Both change only where they are written below, so neither is recomputed
    // per pass; Z(m) is the value the escape test already loaded.
    var s = s_start;
    var z = vec2f(0.0, 0.0);
    // The watch for settling, and 2z for its next step.
    var watch = watch_new();
    var twice_z = Rescaled(vec2f(0.0, 0.0), 0);
    // dz/dc, and 2z for its next step, as twice_z but kept apart from the
    // watch's.
    var dz = dz_new();
    var dz_twice = Rescaled(vec2f(0.0, 0.0), 0);
    var sums = stripe_new();
    // The last value reached, which is what an escape is coloured by.
    var full = vec2f(0.0, 0.0);
    var full_norm_sq = 0.0;
    var escaped = false;
    var done = true;
    // Whether to try the LA table's rows: not after a climb fails at its first
    // row, until the next rebase.
    var armed = true;
    // Whether it is on the one scale.
    var pinned = FIXED_SCALE;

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
            d = d0 * d_scale;
            d0_zero = all(d0 == vec2f(0.0));
            tiny = TINY;
            w = vec2f(0.0, 0.0);
            k = k_start;
            m = 0u;
            n = 0u;
            s = s_start;
            z = vec2f(0.0, 0.0);
            full = vec2f(0.0, 0.0);
            if WATCHED {
                watch = watch_new();
                twice_z = Rescaled(vec2f(0.0, 0.0), 0);
            }
            if SHADED {
                dz = dz_new();
                dz_twice = Rescaled(vec2f(0.0, 0.0), 0);
            }
            if STRIPED {
                sums = stripe_new();
            }
            escaped = false;
            done = false;
            pinned = FIXED_SCALE;
            armed = true;
            // Past the iterations the whole frame makes alike, as the foot of a
            // pass there would leave it: see Series in series.rs.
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
                    if pins && exponent_of(norm_sq(w)) - 1 + 2 * k >= 2 * PIN_BITS {
                        w = scaled(w, k - PINNED);
                        k = PINNED;
                        pinned = true;
                    }
                    d = scaled(d0, k0 - k);
                    s = scale_by(1.0, k);
                    tiny = select(OUT_OF_RANGE, TINY, k0 - k <= 60 || d0_zero);
                }
                full = fma(vec2f(select(s, one_s, pinned)), w, z);
                if SHADED {
                    let e = params.skip_exponent - k0;
                    dz = dz_normalise(Dzdc(start.zw, e, dz_unit(e)));
                    dz_twice = twice(full, m, w, k);
                }
                if WATCHED {
                    watch.next = max(CONTRACTION_START, 2u << firstLeadingBit(n));
                    twice_z = twice(full, m, w, k);
                }
            }
        }
        // On one scale: in a view of FIXED_SCALE the whole pixel, and in others
        // what is left of one that outgrew the table, exact steps alone. Most
        // passes of most deep views are made here, so it holds no more than
        // they need.
        //
        // A pass ends this at the budget or the orbit's end too, so without runs
        // one count stands for all three; a rebase only moves the latter away.
        var passes = 0u;
        if pinned {
            passes = min(PASSES, min(cap - n, orbit_len - 1u - m));
            done = n >= cap;
        }
        for (var i = 0u; i < passes; i++) {
            if RUNS && (n >= cap || m + 1u >= orbit_len) {
                break;
            }
            // A run starts one past a multiple of its length, at least two, so
            // at an even index there is none, and stops one short of the end so
            // that the escape test below still has a reference value to read.
            var found = vec2u(1u, 0u);
            if RUNS && (m & 1u) == 1u {
                found = bla_lookup(m, norm_sq(w), one_k, min(cap - n, orbit_len - 1u - m));
            }
            let stride = found.x;
            let ran = RUNS && stride > 1u;
            var next: vec2f;
            if ran {
                next = run(found.y, w, d);
            } else {
                next = exact_step(z, full, w, d);
            }
            if !FIXED_SCALE && chebyshev(next) < PINNED_LEAST {
                // Off the pin, this step redone on a scale of its own below.
                pinned = false;
                k = PINNED;
                s = one_s;
                tiny = OUT_OF_RANGE;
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
                    dz = dz_step_scaled(dz, dz_twice.w, dz_twice.k);
                }
            }
            n += stride;
            m += stride;
            z = reference[m];
            full = fma(vec2f(one_s), w, z);
            full_norm_sq = norm_sq(full);
            if SHADED {
                dz_twice = twice(full, m, w, one_k);
            }
            if STRIPED {
                sums = stripe_pass(sums, m, stride, full, w, one_k);
            }
            if full_norm_sq > params.bailout {
                // Escaping on the last iteration the budget allows is reaching
                // the cap, as the CPU shades it: a run can end exactly there.
                escaped = n < cap;
                done = true;
                break;
            }
            if WATCHED {
                if n >= watch.next {
                    if watch_settled(watch) {
                        done = true;
                        break;
                    }
                    watch = watch_window(watch);
                }
                twice_z = twice(full, m, w, one_k);
            }
            // The rebase test on z itself, which the escape test has: both
            // sides are in range, and z/S is exact.
            if full_norm_sq < norm_sq(w) * one_s_sq {
                w = full * one_s_inverse;
                m = 0u;
                armed = true;
                z = vec2f(0.0, 0.0);
                let mag_sq = norm_sq(w);
                if !FIXED_SCALE && mag_sq < PINNED_LEAST {
                    // Small enough for the table again: off the pin, with |w|
                    // brought near one.
                    let shift = select(clamp(exponent_of(mag_sq) >> 1u, -60, 60), 0, mag_sq < 1.17549435e-38);
                    w = vec2f(scale_by(w.x, -shift), scale_by(w.y, -shift));
                    k = PINNED + shift;
                    d = vec2f(scale_by(d0.x, k0 - k), scale_by(d0.y, k0 - k));
                    s = scale_by(1.0, k);
                    tiny = select(OUT_OF_RANGE, TINY, k0 - k <= 60 || d0_zero);
                    pinned = false;
                    break;
                }
            }
        }
        if pinned && !done {
            if m + 1u >= orbit_len {
                // The orbit has run out: the pixel goes on from its start.
                w = full * one_s_inverse;
                m = 0u;
                armed = true;
                z = vec2f(0.0, 0.0);
                let mag_sq = norm_sq(w);
                if !FIXED_SCALE && mag_sq < PINNED_LEAST {
                    // Small enough for the table again: off the pin, with |w|
                    // brought near one.
                    let shift = select(clamp(exponent_of(mag_sq) >> 1u, -60, 60), 0, mag_sq < 1.17549435e-38);
                    w = vec2f(scale_by(w.x, -shift), scale_by(w.y, -shift));
                    k = PINNED + shift;
                    d = vec2f(scale_by(d0.x, k0 - k), scale_by(d0.y, k0 - k));
                    s = scale_by(1.0, k);
                    tiny = select(OUT_OF_RANGE, TINY, k0 - k <= 60 || d0_zero);
                    pinned = false;
                }
            }
            done = n >= cap;
        }
        // On a scale that follows the correction, over the table.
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
                next = run(found.y, w, d);
                if SCALED_RUNS {
                    exponent = coefficient_exponent(found.y);
                }
            } else {
                next = exact_step(z, full, w, d);
            }
            // A row of the LA table, where one starts here, holds, and is at
            // least as long as the run just found: its result in place of the
            // run's or the step's, on its own scale. Not while d is out of
            // range, where every pass is an exact step.
            var row = NO_ROW;
            if ROWS {
                if m == 0u {
                    armed = true;
                }
                if armed && tiny == TINY {
                    let up = climb(m, w, k, d0, k0, min(cap - n, orbit_len - 1u - m), stride);
                    armed = !up.failed;
                    if up.row != NO_ROW {
                        row = up.row;
                        next = up.w;
                        stride = la_rows[row].len;
                        exponent = up.k - k;
                    }
                }
            }
            let rescaled = chebyshev(next) < tiny;
            // Both ways the scale moves share one branch, off the common path:
            // with a second copy of it there, taken or not, views made of exact
            // steps drew 3-14% slower. A run whose coefficients f32 holds as
            // they are leaves the scale alone (pack in perturbation.rs).
            if rescaled || exponent != 0 {
                if rescaled {
                    // Too small a result for its terms to have been in range,
                    // or d out of its: one exact step instead, on a scale of its
                    // own.
                    let step = rescaled_step(m, w, k, d0, k0);
                    w = step.w;
                    k = step.k;
                    stride = 1u;
                } else {
                    // A run over 2^exponent: its result is in units of
                    // S*2^exponent.
                    w = next;
                    k += exponent;
                }
                d = vec2f(scale_by(d0.x, k0 - k), scale_by(d0.y, k0 - k));
                s = scale_by(1.0, k);
                tiny = select(OUT_OF_RANGE, TINY, k0 - k <= 60 || d0_zero);
            } else {
                w = next;
            }
            // One pass's factor: a step's 2z, or a run's a.
            if WATCHED && n > 0u {
                if ROWS && row != NO_ROW {
                    // A row multiplies dz/dz1 by A*2*z.
                    watch = watch_apply(watch, cmul(la_rows[row].a, twice_z.w), la_rows[row].a_exp + twice_z.k);
                } else if stride > 1u {
                    watch = watch_apply(watch, bla_coefficients[found.y].xy, exponent);
                } else {
                    watch = watch_apply(watch, twice_z.w, twice_z.k);
                }
            }
            // dz/dc through the same pass: a run's a*u + b, over its exponent,
            // or a step's 2z*u + 1 with the z recorded below on the pass before.
            if SHADED {
                if ROWS && row != NO_ROW {
                    let r = la_rows[row];
                    dz = dz_row(dz, r.a, r.a_exp, r.b, r.b_exp, dz_twice.w, dz_twice.k);
                } else if stride > 1u {
                    let c = bla_coefficients[found.y];
                    dz = dz_run(dz, c.xy, c.zw, exponent);
                } else {
                    dz = dz_step_scaled(dz, dz_twice.w, dz_twice.k);
                }
            }
            n += stride;
            m += stride;

            // Escape is decided unscaled: Z is of order one there, and S*w is
            // either of order one too or so small that z = Z, which is the
            // answer.
            z = reference[m];
            full = fma(vec2f(s), w, z);
            full_norm_sq = norm_sq(full);
            if SHADED {
                dz_twice = twice(full, m, w, k);
            }
            if STRIPED {
                sums = stripe_pass(sums, m, stride, full, w, k);
            }
            if full_norm_sq > params.bailout {
                escaped = n < cap;
                done = true;
                break;
            }
            if WATCHED {
                if n >= watch.next {
                    if watch_settled(watch) {
                        done = true;
                        break;
                    }
                    watch = watch_window(watch);
                }
                twice_z = twice(full, m, w, k);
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

            // Keep |w| near one, |Z| being bounded; and once it has outgrown
            // the table, pin it.
            let mag_sq = norm_sq(w);
            let drifted = mag_sq > 1e12 || (mag_sq < 1e-12 && mag_sq > 0.0);
            let outgrown = pins && exponent_of(mag_sq) - 1 + 2 * k >= 2 * PIN_BITS;
            if drifted || outgrown {
                // Halving the exponent brings |w|^2 into [1/2, 2), read from the
                // bits rather than through a log2 the CPU would round otherwise.
                // Within the 2^60 scale_by moves a value by, so that w and k
                // move together; a w further out takes another pass.
                var shift = clamp(exponent_of(mag_sq) >> 1u, -60, 60);
                if outgrown {
                    shift = PINNED - k;
                    pinned = true;
                }
                w = vec2f(scale_by(w.x, -shift), scale_by(w.y, -shift));
                k += shift;
                d = vec2f(scale_by(d0.x, k0 - k), scale_by(d0.y, k0 - k));
                s = scale_by(1.0, k);
                tiny = select(OUT_OF_RANGE, TINY, k0 - k <= 60 || d0_zero);
            }
        }
        if done {
            var planes = not_escaped();
            if escaped {
                planes.escape = vec2u(n, bitcast<u32>(full_norm_sq));
                if EXTRA {
                    let distance = Distance(params.distance_scale, params.distance_bias);
                    planes.extra = extra_plane(params.stripes, sums, full_norm_sq, full, dz, distance, SHADED);
                }
            }
            keep(pixel, planes);
        }
    }
}
