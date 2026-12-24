// The perturbation loop for views without a table, which are most of the heavy ones. A single
// loop at the scale PINNED, because just having a way out to another loop slows every pixel down.
//
// Must match `iterate_carrying` bit for bit. The few pixels whose correction gets too small for
// this scale are left to perturbation.wgsl.

const S: f32 = 5.9604644775390625e-8;
const S_INVERSE: f32 = 16777216.0;
const S_SQ: f32 = S * S;

// Of |w|^2, a little above where `iterate_carrying` leaves the scale.
const LEAST_SQ: f32 = 5.551115123125783e-17;
const LEAST_START_SQ: f32 = 2.220446049250313e-16;

// Steps between checks for a finished pixel.
const PASSES: u32 = 64u;

struct Point {
    // z_n, and |z_n|^2.
    full: vec2f,
    size: f32,
    dz: Dzdc,
}

// z_n = Z_m + S*w.
struct Orbit {
    w: vec2f,
    m: u32,
    // Z_m, not z_n.
    z: vec2f,
    at: Point,
    // Of |w|^2 so far.
    least: f32,
}

fn advance(o: ptr<function, Orbit>, d: vec2f) {
    (*o).w = exact_step((*o).z, (*o).at.full, (*o).w, d);
    if SHADED {
        (*o).at.dz = dz_advance((*o).at.dz, 2.0 * (*o).at.full);
    }
    (*o).m += 1u;
    (*o).z = reference[(*o).m];
    (*o).at.full = fma(vec2f(S), (*o).w, (*o).z);
    (*o).at.size = norm_sq((*o).at.full);
}

fn rebase(o: ptr<function, Orbit>) {
    (*o).w = (*o).at.full * S_INVERSE;
    (*o).m = 0u;
    (*o).z = vec2f(0.0, 0.0);
}

fn rebase_if_closer(o: ptr<function, Orbit>) {
    let w_sq = norm_sq((*o).w);
    (*o).least = min((*o).least, w_sq);
    if (*o).at.size < w_sq * S_SQ {
        rebase(o);
    }
}

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let orbit_len = arrayLength(&reference);
    let cap = params.max_iterations;
    let bailout = params.bailout;
    let pixels = region_pixels();

    var pixel: vec2u;
    var d: vec2f;
    var o: Orbit;
    var n: u32;
    var done = true;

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
            let d0 = fma(vec2f(at.x), params.d_step_x, at.y * params.d_step_y) + params.d_origin;
            d = scaled(d0, params.scale_exponent - PINNED);
            let start = start_of(at);
            o.w = scaled(start.w, start.k - PINNED);
            o.m = start.m;
            n = start.n;
            o.z = reference[o.m];
            o.at.full = fma(vec2f(S), o.w, o.z);
            // Without a head start w is zero.
            o.least = select(1.0, 0.0, norm_sq(o.w) < LEAST_START_SQ);
            if SHADED {
                let e = start.k - params.scale_exponent;
                o.at.dz = dz_normalise(Dzdc(start.slope, e, dz_unit(e)));
            }
            done = o.least == 0.0;
        }
        let passes = select(min(PASSES, min(cap - n, orbit_len - 1u - o.m)), 0u, done);
        var escaped = false;
        // Four steps at a time, as the checks cost as much as the steps. A point that escapes
        // only gets larger, up to infinity or NaN, so the last step tells.
        for (var i = passes / 4u; i > 0u; i--) {
            advance(&o, d);
            let first = o.at;
            rebase_if_closer(&o);
            advance(&o, d);
            let second = o.at;
            rebase_if_closer(&o);
            advance(&o, d);
            let third = o.at;
            rebase_if_closer(&o);
            advance(&o, d);
            let last = o.at;
            if bitcast<u32>(last.size) > bitcast<u32>(bailout) {
                n += 1u;
                if first.size > bailout {
                    o.at = first;
                } else if second.size > bailout {
                    o.at = second;
                    n += 1u;
                } else if third.size > bailout {
                    o.at = third;
                    n += 2u;
                } else {
                    n += 3u;
                }
                escaped = true;
                break;
            }
            if SHADED {
                o.at.dz = dz_normalise(o.at.dz);
            }
            rebase_if_closer(&o);
            n += 4u;
        }
        for (var i = select(passes % 4u, 0u, escaped); i > 0u; i--) {
            advance(&o, d);
            n += 1u;
            if o.at.size > bailout {
                escaped = true;
                break;
            }
            rebase_if_closer(&o);
        }
        if SHADED {
            o.at.dz = dz_normalise(o.at.dz);
        }
        if !done && !escaped && o.m + 1u >= orbit_len {
            rebase(&o);
        }
        done = done || escaped || n >= cap;
        if done {
            if o.least < LEAST_SQ {
                stray(pixel);
            } else {
                let distance = Distance(params.distance_scale, params.distance_bias);
                // Escaping on the last iteration counts as reaching the cap.
                keep(pixel, escaped && n < cap, n, o.at.size, o.at.full, params.stripes, stripe_new(), o.at.dz, distance);
            }
        }
    }
}
