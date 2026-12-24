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
const PASSES: u32 = 32u;

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let orbit_len = arrayLength(&reference);
    let cap = params.max_iterations;
    let pixels = region_pixels();

    var pixel: vec2u;
    var d: vec2f;
    // z_n = Z_m + S*w.
    var w: vec2f;
    var m: u32;
    var n: u32;
    // Z_m, not z_n.
    var z: vec2f;
    // z_n.
    var full: vec2f;
    var full_norm_sq: f32;
    var least: f32;
    var dz: Dzdc;
    var escaped: bool;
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
            w = scaled(start.w, start.k - PINNED);
            m = start.m;
            n = start.n;
            z = reference[m];
            full = fma(vec2f(S), w, z);
            // Without a head start w is zero.
            least = select(1.0, 0.0, norm_sq(w) < LEAST_START_SQ);
            if SHADED {
                let e = start.k - params.scale_exponent;
                dz = dz_normalise(Dzdc(start.slope, e, dz_unit(e)));
            }
            escaped = false;
            done = least == 0.0;
        }
        let passes = select(min(PASSES, min(cap - n, orbit_len - 1u - m)), 0u, done);
        for (var i = 0u; i < passes; i++) {
            w = exact_step(z, full, w, d);
            if SHADED {
                dz = dz_step(dz, 2.0 * full);
            }
            n += 1u;
            m += 1u;
            z = reference[m];
            full = fma(vec2f(S), w, z);
            full_norm_sq = norm_sq(full);
            let w_sq = norm_sq(w);
            least = min(least, w_sq);
            if full_norm_sq > params.bailout {
                // Escaping on the last iteration counts as reaching the cap.
                escaped = n < cap;
                done = true;
                break;
            }
            if full_norm_sq < w_sq * S_SQ {
                w = full * S_INVERSE;
                m = 0u;
                z = vec2f(0.0, 0.0);
            }
        }
        if !done && m + 1u >= orbit_len {
            w = full * S_INVERSE;
            m = 0u;
            z = vec2f(0.0, 0.0);
        }
        done = done || n >= cap;
        if done {
            if least < LEAST_SQ {
                stray(pixel);
            } else {
                let distance = Distance(params.distance_scale, params.distance_bias);
                keep(pixel, escaped, n, full_norm_sq, full, params.stripes, stripe_new(), dz, distance);
            }
        }
    }
}
