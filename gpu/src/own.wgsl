// The return map of one pixel: the terms of `Map` for its own tau, by the power of zeta^2.

// `for_pixel` in returns.rs, for one i: the term, then its slope in tau.
fn own_term(tau: vec2f, i: u32) -> vec4f {
    var sum = vec2f(0.0, 0.0);
    var slope = vec2f(0.0, 0.0);
    for (var j = i32(settings.degree) - i32(i); j >= 0; j--) {
        slope = along(tau, slope, sum);
        sum = along(tau, sum, term(i, u32(j)));
    }
    return vec4f(sum, slope);
}

// All of them. Written out, as an index that the compiler doesn't know would keep them out of the registers.
fn own_terms(tau: vec2f, own: ptr<function, Own>, own_slopes: ptr<function, Own>) {
    let t0 = own_term(tau, 0u);
    let t1 = own_term(tau, 1u);
    let t2 = own_term(tau, 2u);
    let t3 = own_term(tau, 3u);
    let t4 = own_term(tau, 4u);
    let t5 = own_term(tau, 5u);
    let t6 = own_term(tau, 6u);
    let t7 = own_term(tau, 7u);
    let t8 = own_term(tau, 8u);
    *own = Own(t0.xy, t1.xy, t2.xy, t3.xy, t4.xy, t5.xy, t6.xy, t7.xy, t8.xy);
    *own_slopes = Own(t0.zw, t1.zw, t2.zw, t3.zw, t4.zw, t5.zw, t6.zw, t7.zw, t8.zw);
}

// `Places::at`
fn c_at(at: vec2f) -> Split {
    let near = settled(vec2f(0.0, 0.0), place(at, params.exact_x, params.exact_y, params.exact_origin));
    return Split(near.base, place(at, params.rest_x, params.rest_y, params.rest_origin + near.rest));
}

// A series in v with these terms, of which those past the degree are zero. Written out, as a loop is slower.
fn bend_of(own: ptr<function, Own>, v: vec2f, degree: u32) -> vec2f {
    var q = vec2f(0.0, 0.0);
    if degree > 5u {
        q = along(v, q, (*own)[8]);
        q = along(v, q, (*own)[7]);
        q = along(v, q, (*own)[6]);
    }
    if degree > 2u {
        q = along(v, q, (*own)[5]);
        q = along(v, q, (*own)[4]);
        q = along(v, q, (*own)[3]);
    }
    q = along(v, q, (*own)[2]);
    q = along(v, q, (*own)[1]);
    q = along(v, q, (*own)[0]);
    return q;
}

// Its slope in v.
fn slope_of(own: ptr<function, Own>, v: vec2f, degree: u32) -> vec2f {
    var q = vec2f(0.0, 0.0);
    var s = vec2f(0.0, 0.0);
    if degree > 5u {
        s = along(v, s, q);
        q = along(v, q, (*own)[8]);
        s = along(v, s, q);
        q = along(v, q, (*own)[7]);
        s = along(v, s, q);
        q = along(v, q, (*own)[6]);
    }
    if degree > 2u {
        s = along(v, s, q);
        q = along(v, q, (*own)[5]);
        s = along(v, s, q);
        q = along(v, q, (*own)[4]);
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
