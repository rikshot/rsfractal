// The return map of one pixel: the terms of `Map` for its own tau, by the power of zeta^2.

// `for_pixel` in returns.rs: the terms, and their slopes in tau.
fn own_terms(tau: vec2f, own: ptr<function, Own>, own_slopes: ptr<function, Own>) {
    for (var i = 0u; i <= DEGREE; i++) {
        var sum = vec2f(0.0, 0.0);
        var slope = vec2f(0.0, 0.0);
        for (var j = i32(DEGREE - i); j >= 0; j--) {
            slope = along(tau, slope, sum);
            sum = along(tau, sum, term(i, u32(j)));
        }
        (*own)[i] = sum;
        (*own_slopes)[i] = slope;
    }
}

// `Places::at`
fn c_at(at: vec2f) -> Split {
    let near = settled(vec2f(0.0, 0.0), place(at, params.exact_x, params.exact_y, params.exact_origin));
    return Split(near.base, place(at, params.rest_x, params.rest_y, params.rest_origin + near.rest));
}

// A series in v with these terms. Written out, as a loop is slower.
fn bend_of(own: ptr<function, Own>, v: vec2f) -> vec2f {
    var q = vec2f(0.0, 0.0);
    if DEGREE >= 8u {
        q = along(v, q, (*own)[8]);
    }
    if DEGREE >= 7u {
        q = along(v, q, (*own)[7]);
    }
    if DEGREE >= 6u {
        q = along(v, q, (*own)[6]);
    }
    if DEGREE >= 5u {
        q = along(v, q, (*own)[5]);
    }
    if DEGREE >= 4u {
        q = along(v, q, (*own)[4]);
    }
    if DEGREE >= 3u {
        q = along(v, q, (*own)[3]);
    }
    q = along(v, q, (*own)[2]);
    q = along(v, q, (*own)[1]);
    q = along(v, q, (*own)[0]);
    return q;
}

// Its slope in v.
fn slope_of(own: ptr<function, Own>, v: vec2f) -> vec2f {
    var q = vec2f(0.0, 0.0);
    var s = vec2f(0.0, 0.0);
    if DEGREE >= 8u {
        s = along(v, s, q);
        q = along(v, q, (*own)[8]);
    }
    if DEGREE >= 7u {
        s = along(v, s, q);
        q = along(v, q, (*own)[7]);
    }
    if DEGREE >= 6u {
        s = along(v, s, q);
        q = along(v, q, (*own)[6]);
    }
    if DEGREE >= 5u {
        s = along(v, s, q);
        q = along(v, q, (*own)[5]);
    }
    if DEGREE >= 4u {
        s = along(v, s, q);
        q = along(v, q, (*own)[4]);
    }
    if DEGREE >= 3u {
        s = along(v, s, q);
        q = along(v, q, (*own)[3]);
    }
    s = along(v, s, q);
    q = along(v, q, (*own)[2]);
    s = along(v, s, q);
    q = along(v, q, (*own)[1]);
    s = along(v, s, q);
    q = along(v, q, (*own)[0]);
    return s;
}
