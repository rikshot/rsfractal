// Points held in two parts, as in jumps.rs.

// The square for points this far from zero, by the larger part, or a negative number for the largest
// one.
fn level_of(size: f32) -> i32 {
    return min(NEAR - exponent_of(size), i32(LEVELS) - 1);
}

// The exponent of the width of the cells there.
fn width_at(level: i32) -> i32 {
    return select(FINEST + i32(LEVELS) - 1 - level, WIDTH, level < 0);
}

// A point as the centre of a cell near it and the rest.
struct Split {
    base: vec2f,
    rest: vec2f,
}

// c0 + u*c1 for complex numbers.
fn along(u: vec2f, c1: vec2f, c0: vec2f) -> vec2f {
    return vec2f(fma(u.x, c1.x, fma(-u.y, c1.y, c0.x)), fma(u.x, c1.y, fma(u.y, c1.x, c0.y)));
}

struct Landing {
    at: Split,
    // The square it is in, see `level_of`.
    level: i32,
    // The cell's centre in half cells, or zero for a point next to zero.
    place: vec2f,
}

// The same point, split around the cell it is in. The rest has to come out of an fma, or the
// compiler could regroup the sums.
fn landing_at(base: vec2f, rest: vec2f) -> Landing {
    return landing_beside(base, rest, vec2f(0.0, 0.0));
}

// With a tail that is too small to matter for which cell it is, or next to zero.
fn landing_beside(base: vec2f, rest: vec2f, tail: vec2f) -> Landing {
    let z = base + rest;
    let size = chebyshev(z);
    let level = level_of(size);
    let half = width_at(level) - 1;
    let wide = pow2(half);
    let per_half = pow2(-half);
    if size < pow2(FINEST) {
        return Landing(Split(vec2f(0.0, 0.0), z), level, vec2f(0.0, 0.0));
    }
    // A point on an edge belongs to the cell farther from zero, as its square does.
    let place = 2.0 * trunc(z * (0.5 * per_half)) + select(vec2f(1.0), vec2f(-1.0), z < vec2f(0.0));
    // By how many half cells the base moves.
    let moved = fma(base, vec2f(per_half), -place);
    return Landing(Split(place * wide, fma(moved, vec2f(wide), rest + tail)), level, place);
}

fn settled(base: vec2f, rest: vec2f) -> Split {
    return landing_at(base, rest).at;
}

fn squared_once(z: vec2f) -> vec2f {
    return vec2f(fma(z.x - z.y, z.x + z.y, 0.0), fma(2.0 * z.x, z.y, 0.0));
}

// z^2 + c. What the bases alone give is exact.
fn squared(z: Split, c: Split) -> Split {
    return squared_landing(z, c).at;
}

fn squared_landing(z: Split, c: Split) -> Landing {
    // The square of a base near zero has more digits than fit beside those of c.
    let near = chebyshev(z.base) < 0.0625;
    let b = select(z.base, vec2f(0.0, 0.0), near);
    let r = select(z.rest, z.base + z.rest, near);
    let b2 = 2.0 * b;
    let exact = vec2f(fma(b.x, b.x, fma(-b.y, b.y, c.base.x)), fma(b2.x, b.y, c.base.y));
    let moved = vec2f(
        fma(b2.x, r.x, fma(-b2.y, r.y, fma(r.x - r.y, r.x + r.y, c.rest.x))),
        fma(b2.x, r.y, fma(b2.y, r.x, fma(2.0 * r.x, r.y, c.rest.y))),
    );
    return landing_at(exact, moved);
}
