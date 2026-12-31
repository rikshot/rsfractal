// The inner view of a bent minibrot for pixels that follow the reference from return to return, by
// how far they are from it. Must match `Map::follow` in returns.rs bit for bit.

struct Sums {
    // The terms without tau: at the reference, and how much they differ at the pixel, divided by the
    // difference of the two zeta^2.
    at_near: vec2f,
    differ: vec2f,
    // The terms at the pixel, their slope, and that in tau.
    at: vec2f,
    by_v: vec2f,
    by_tau: vec2f,
}

fn add_term(s: ptr<function, Sums>, v_near: vec2f, v: vec2f, alone: vec2f, with_tau: vec2f) {
    let at_near = along(v_near, (*s).at_near, alone);
    let at = (*s).at;
    *s = Sums(
        at_near,
        along(v, (*s).differ, at_near),
        along(v, at, alone),
        along(v, (*s).by_v, at),
        along(v, (*s).by_tau, with_tau),
    );
}

// Written out, as `bend_of` is.
fn summed(v_near: vec2f, v: vec2f, alone: ptr<function, Own>, with_tau: ptr<function, Own>) -> Sums {
    var sums: Sums;
    if settings.degree > 5u {
        add_term(&sums, v_near, v, (*alone)[8], (*with_tau)[8]);
        add_term(&sums, v_near, v, (*alone)[7], (*with_tau)[7]);
        add_term(&sums, v_near, v, (*alone)[6], (*with_tau)[6]);
    }
    if settings.degree > 2u {
        add_term(&sums, v_near, v, (*alone)[5], (*with_tau)[5]);
        add_term(&sums, v_near, v, (*alone)[4], (*with_tau)[4]);
        add_term(&sums, v_near, v, (*alone)[3], (*with_tau)[3]);
    }
    add_term(&sums, v_near, v, (*alone)[2], (*with_tau)[2]);
    add_term(&sums, v_near, v, (*alone)[1], (*with_tau)[1]);
    sums.by_v = along(v, sums.by_v, sums.at);
    sums.by_tau = along(v, sums.by_tau, (*with_tau)[0]);
    return sums;
}

fn alone_term(i: u32) -> vec2f {
    if i > settings.degree {
        return vec2f(0.0, 0.0);
    }
    return term(i, 0u);
}

// The terms with tau, over tau.
fn term_with_tau(tau: vec2f, i: u32) -> vec2f {
    var sum = vec2f(0.0, 0.0);
    for (var j = i32(settings.degree) - i32(i); j >= 1; j--) {
        sum = along(tau, sum, term(i, u32(j)));
    }
    return sum;
}

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let jumps = settings.jumps != 0u;
    let pixels = region_pixels();
    var alone = Own(alone_term(0u), alone_term(1u), alone_term(2u), alone_term(3u), alone_term(4u), alone_term(5u), alone_term(6u), alone_term(7u), alone_term(8u));

    var pixel: vec2u;
    var tau: vec2f;
    // The terms with tau, over tau.
    var with_tau: Own;
    var off: vec2f;
    var m: u32;
    var near: vec2f;
    var full: vec2f;
    var dz: Dzdc;
    var n: u32;
    var trap: Trap;
    var done = true;
    // With jumps: the pixel's own map, the spread from which to try, and the way while it jumps.
    var c: Split;
    var own: Own;
    var own_slopes: Own;
    var jump_off: vec2f;
    var spread: Spread;
    var ready: i32;
    var walk: Walk;
    walk.state = STAYS;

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
            tau = place(at, params.tau_x, params.tau_y, params.tau_origin);
            with_tau = Own(term_with_tau(tau, 0u), term_with_tau(tau, 1u), term_with_tau(tau, 2u), term_with_tau(tau, 3u), term_with_tau(tau, 4u), term_with_tau(tau, 5u), term_with_tau(tau, 6u), term_with_tau(tau, 7u), term_with_tau(tau, 8u));
            off = vec2f(0.0, 0.0);
            m = 0u;
            n = 0u;
            dz = dz_new();
            let start = start_of(at);
            if start.n > 0u {
                off = scaled(start.w, start.k);
                m = start.m;
                n = start.n;
                dz = dz_of(start);
            }
            near = reference_at(m);
            full = near + off;
            trap = trap_at(full);
            spread = Spread(1.0, select(-0x40000000, start.spread, start.n > 0u));
            done = false;
            if jumps {
                c = c_at(at);
                jump_off = tau + params.jump_offset;
                own_terms(tau, &own, &own_slopes);
                ready = params.landing;
            }
        }
        if jumps && walk.state == JUMPING {
            walk_some(&walk, c, jump_off, &own, &own_slopes);
            if walk.state == JUMPING {
                continue;
            }
            if walk.state != CLOSE {
                keep_leaving(pixel, walk.state == LEFT, min(walk.n, params.max_iterations), walk.size, walk.zeta, walk.dz);
                done = true;
                continue;
            }
            // It follows the reference again, from its start.
            off = walk.at.base + walk.at.rest;
            m = 0u;
            near = vec2f(0.0, 0.0);
            full = off;
            n = walk.n;
            dz = walk.dz;
            spread = walk.spread;
            ready = spread.exponent + PATIENCE;
            trap = trap_at(full);
        }
        var escaped = false;
        var size = 0.0;
        for (var i = min(RETURNS, params.max_iterations - n); i > 0u; i--) {
            if jumps && spread.exponent >= ready {
                walk = Walk(landing_beside(near, off, tail_at(m)).at, n, spread, dz, vec2f(0.0, 0.0), 0.0, JUMPING);
                break;
            }
            let sums = summed(squared_once(near), squared_once(full), &alone, &with_tau);
            let by_tau = vec2f(1.0 + sums.by_tau.x, sums.by_tau.y);
            let slope = cmul(2.0 * full, vec2f(1.0 + sums.by_v.x, sums.by_v.y));
            dz = dz_run(dz, slope, by_tau, 0);
            spread = times(spread, norm_sq(slope));
            let omega = cmul(fma(vec2f(2.0), near, off), off);
            off = along(tau, by_tau, along(omega, sums.differ, omega));
            m += 1u;
            near = reference_at(m);
            full = near + off;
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
            if size < norm_sq(off) || m >= params.returns {
                off = full;
                m = 0u;
                near = vec2f(0.0, 0.0);
            }
        }
        done = escaped || (n >= params.max_iterations && walk.state != JUMPING);
        if done {
            keep_leaving(pixel, escaped, n, size, full, dz);
        }
    }
}
