// The inner view of a bent minibrot, from one return next to zero to the next. Must match `Map::run`
// in returns.rs bit for bit.

// For split.wgsl. Pixels don't jump here, so their cells are those of `WIDE` in cells.rs, which have one width. As
// constants, because every step needs them.
fn level_of(size: f32) -> i32 {
    return -1;
}

fn width_at(level: i32) -> i32 {
    return WIDE_WIDTH;
}

fn finest() -> i32 {
    return WIDE_WIDTH;
}

struct Run {
    z: Split,
    full: vec2f,
    dz: Dzdc,
    n: u32,
    trap: Trap,
    size: f32,
    escaped: bool,
}

// Some returns, with the terms up to this degree.
fn go_on(run: ptr<function, Run>, c: Split, own: ptr<function, Own>, own_slopes: ptr<function, Own>, degree: u32) {
    var z = (*run).z;
    var full = (*run).full;
    var dz = (*run).dz;
    var n = (*run).n;
    var trap = (*run).trap;
    var escaped = false;
    var size = 0.0;
    for (var i = min(RETURNS, params.max_iterations - n); i > 0u; i--) {
        let v = squared_once(full);
        let bend = bend_of(own, v, degree);
        let by_v = slope_of(own, v, degree);
        let by_tau = bend_of(own_slopes, v, degree);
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
    *run = Run(z, full, dz, n, trap, size, escaped);
}

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let pixels = region_pixels();

    var pixel: vec2u;
    var c: Split;
    // The terms of each power of zeta^2 for the pixel's tau, and their slopes in it.
    var own: Own;
    var own_slopes: Own;
    var run: Run;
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
            let zero = vec2f(0.0, 0.0);
            run = Run(Split(zero, zero), zero, dz_new(), 0u, trap_at(zero), 0.0, false);
        }
        // A loop for each of three degrees, as a branch within it would slow every step.
        if settings.degree > 5u {
            go_on(&run, c, &own, &own_slopes, 8u);
        } else if settings.degree > 2u {
            go_on(&run, c, &own, &own_slopes, 5u);
        } else {
            go_on(&run, c, &own, &own_slopes, 2u);
        }
        done = run.escaped || run.n >= params.max_iterations;
        if done {
            keep_leaving(pixel, run.escaped, run.n, run.size, run.full, run.dz);
        }
    }
}
