// The inner view of a bent minibrot, from one return next to zero to the next. Must match `Map::run`
// in returns.rs bit for bit.

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let pixels = region_pixels();

    var pixel: vec2u;
    var c: Split;
    // The terms of each power of zeta^2 for the pixel's tau, and their slopes in it.
    var own: Own;
    var own_slopes: Own;
    var z: Split;
    var full: vec2f;
    var dz: Dzdc;
    var n: u32;
    var trap: Trap;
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
            if is_black(at) {
                keep_leaving(pixel, false, params.max_iterations, 0.0, vec2f(0.0, 0.0), dz_new());
                continue;
            }
            c = c_at(at);
            let tau = place(at, params.tau_x, params.tau_y, params.tau_origin);
            own_terms(tau, &own, &own_slopes);
            z = Split(vec2f(0.0, 0.0), vec2f(0.0, 0.0));
            full = vec2f(0.0, 0.0);
            dz = dz_new();
            n = 0u;
            trap = trap_at(full);
        }
        var escaped = false;
        var size = 0.0;
        for (var i = min(RETURNS, params.max_iterations - n); i > 0u; i--) {
            let v = squared_once(full);
            let bend = bend_of(&own, v);
            let by_v = slope_of(&own, v);
            let by_tau = bend_of(&own_slopes, v);
            let slope = cmul(2.0 * full, vec2f(1.0 + by_v.x, by_v.y));
            dz = dz_run(dz, slope, vec2f(1.0 + by_tau.x, by_tau.y), 0);
            z = squared(z, Split(c.base, c.rest + bend));
            full = z.base + z.rest;
            n += 1u;
            size = norm_sq(full);
            escaped = size > BAILOUT;
            if escaped {
                break;
            }
            if closes(&trap, full, slope) {
                n = params.max_iterations;
                break;
            }
        }
        done = escaped || n >= params.max_iterations;
        if done {
            keep_leaving(pixel, escaped, n, size, full, dz);
        }
    }
}
