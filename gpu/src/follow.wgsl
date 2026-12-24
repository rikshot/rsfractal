// The loop for the pixels that jump.wgsl leaves out. While a pixel is too close to its neighbours to
// jump, it follows the reference in exact steps. Must match `Jumps::run` in jumps.rs bit for bit.
//
// The few pixels that come too close to the reference for the scale used here are left to
// perturbation.wgsl.

// What rounding the orbit to f32 left out.
@group(0) @binding(3)
var<storage, read> tails: array<vec2f>;

// Jumps, and fours of exact steps, between checks for a finished pixel.
const JUMPS: u32 = 8u;
const STEPS: u32 = 8u;

// The point z + tail + S*w.
fn split_near(z: vec2f, tail: vec2f, w: vec2f) -> Split {
    let whole = floor(z * (1.0 / WIDTH)) + 0.5;
    let off = fma(-whole, vec2f(WIDTH), z);
    return settled(whole * WIDTH, fma(vec2f(S), w, off + tail));
}

// z^2 + c. What the bases alone give is exact.
fn squared(z: Split, c: Split) -> Split {
    let b = z.base;
    let r = z.rest;
    let b2 = 2.0 * b;
    let exact = vec2f(fma(b.x, b.x, fma(-b.y, b.y, c.base.x)), fma(b2.x, b.y, c.base.y));
    let moved = vec2f(
        fma(b2.x, r.x, fma(-b2.y, r.y, fma(r.x - r.y, r.x + r.y, c.rest.x))),
        fma(b2.x, r.y, fma(b2.y, r.x, fma(2.0 * r.x, r.y, c.rest.y))),
    );
    return settled(exact, moved);
}

struct Point {
    z: vec2f,
    size: f32,
    dz: Dzdc,
}

struct Orbit {
    // z = origin + S*w while the pixel follows the reference, else z = w + origin, a `Split`.
    w: vec2f,
    origin: vec2f,
    m: u32,
    at: Point,
    spread: Spread,
    // The least |w|^2 so far.
    least: f32,
}

fn advance(o: ptr<function, Orbit>, d: vec2f) {
    (*o).spread = times((*o).spread, 4.0 * (*o).at.size);
    if SHADED {
        (*o).at.dz = dz_advance((*o).at.dz, 2.0 * (*o).at.z);
    }
    (*o).w = exact_step((*o).origin, (*o).at.z, (*o).w, d);
    (*o).m += 1u;
    (*o).origin = reference[(*o).m];
    (*o).at.z = fma(vec2f(S), (*o).w, (*o).origin);
    (*o).at.size = norm_sq((*o).at.z);
}

fn rebase(o: ptr<function, Orbit>) {
    (*o).w = (*o).at.z * S_INVERSE;
    (*o).m = 0u;
    (*o).origin = vec2f(0.0, 0.0);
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
    // The pixel's place in the list of strays.
    var slot: u32;
    var d: vec2f;
    var o: Orbit;
    // Whether the pixel jumps, or follows the reference.
    var apart: bool;
    // The spread from which to try a jump, and the exact steps since the last test for it.
    var ready: i32;
    var phase: u32;
    var n: u32;
    var done = true;

    loop {
        if done {
            let index = take_pixel();
            if index >= pixels {
                break;
            }
            slot = index;
            pixel = pixel_at(index);
            if !in_region(pixel) {
                continue;
            }
            d = moved_c(pixel);
            let place = start_place(pixel);
            let cell = cell_at(place.word);
            let landed = jump(cell, place.square);
            o.spread = times(Spread(1.0, params.start_spread), growth(cell, place.square));
            o.least = 1.0;
            apart = o.spread.exponent >= params.landing;
            phase = 0u;
            if apart {
                n = cell.head;
                if SHADED {
                    o.at.dz = dz_across(dz_first(), landed.slope, Entry(place.square, place.twice, vec2f(0.0, 0.0)));
                }
                let at = settled(base_of(cell), landed.value);
                o.w = at.base;
                o.origin = at.rest;
                o.at.z = at.base + at.rest;
            } else {
                let start = start_of(centre_of(pixel));
                n = start.n;
                o.spread = Spread(1.0, start.spread);
                if SHADED {
                    let e = start.k - params.scale_exponent;
                    o.at.dz = dz_normalise(Dzdc(start.slope, e, dz_unit(e)));
                }
                o.w = scaled(start.w, start.k - PINNED);
                o.m = start.m;
                o.origin = reference[o.m];
                o.at.z = fma(vec2f(S), o.w, o.origin);
                o.least = select(1.0, 0.0, norm_sq(o.w) < LEAST_START_SQ);
            }
            ready = max(o.spread.exponent, params.landing);
            o.at.size = norm_sq(o.at.z);
            done = o.least == 0.0;
        }
        var escaped = false;
        for (var i = 0u; i < JUMPS && !done && n < cap; i++) {
            var at = Split(o.w, o.origin);
            if !apart {
                if phase > 0u || o.spread.exponent < ready {
                    break;
                }
                at = split_near(o.origin, tails[o.m], o.w);
            }
            let off = fma(vec2f(S), d, params.jump_offset);
            let place = place_of(at, off);
            let cell = cell_at(place.word);
            let entry = entered(place, cell, off);
            let steps = select(0u, cell.head & STEP_BITS, place.word != NOWHERE);
            if steps > 0u && (cell.head & ESCAPES) != 0u {
                let escape = escape_from(cell, jump(cell, entry.u));
                if SHADED {
                    o.at.dz = dz_across(o.at.dz, escape.slope, entry);
                }
                n += escape.steps;
                o.at.size = escape.size;
                o.at.z = vec2f(1.0, 0.0);
                escaped = true;
                break;
            }
            var next = times(o.spread, 4.0 * o.at.size);
            // A single step rounds as little as holding the point does.
            let lossy = apart && exponent_of(o.at.size) > o.spread.exponent + REBASED;
            let steps_exactly = next.exponent >= params.landing && (steps == 0u || lossy);
            var jumps = false;
            if steps > 0u {
                let inside = times(o.spread, norm_sq(entry.across));
                let landing = times(inside, growth(cell, entry.u));
                let lands = landing.exponent >= params.landing || cell.base == NEXT_TO_ZERO;
                jumps = inside.exponent >= params.apart && lands;
                if jumps {
                    next = landing;
                }
            }
            if !jumps && !steps_exactly {
                if apart {
                    // z is small enough here for one f32 to hold it.
                    rebase(&o);
                }
                apart = false;
                phase = 0u;
                ready = o.spread.exponent + PATIENCE;
                break;
            }
            o.spread = next;
            apart = true;
            if jumps {
                let landed = jump(cell, entry.u);
                if SHADED {
                    o.at.dz = dz_across(o.at.dz, landed.slope, entry);
                }
                at = settled(base_of(cell), landed.value);
                n += steps;
            } else {
                if SHADED {
                    o.at.dz = dz_step(o.at.dz, 2.0 * o.at.z);
                }
                at = squared(at, split_near(reference[1], tails[1], d));
                n += 1u;
            }
            o.w = at.base;
            o.origin = at.rest;
            o.at.z = at.base + at.rest;
            o.at.size = norm_sq(o.at.z);
            escaped = o.at.size > bailout;
            if escaped {
                break;
            }
        }
        for (var i = 0u; i < STEPS && !apart && !done && !escaped && n < cap; i++) {
            if phase == 0u && o.spread.exponent >= ready {
                break;
            }
            if phase == 0u && min(cap - n, orbit_len - 1u - o.m) >= 4u {
                // Four steps between tests for an escape, as in alone.wgsl.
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
                n += 4u;
                if bitcast<u32>(o.at.size) > bitcast<u32>(bailout) {
                    if first.size > bailout {
                        o.at = first;
                        n -= 3u;
                    } else if second.size > bailout {
                        o.at = second;
                        n -= 2u;
                    } else if third.size > bailout {
                        o.at = third;
                        n -= 1u;
                    }
                    escaped = true;
                    break;
                }
            } else {
                // Near the end of the reference or the budget.
                advance(&o, d);
                n += 1u;
                phase = (phase + 1u) % 4u;
                escaped = o.at.size > bailout;
            }
            if SHADED {
                o.at.dz = dz_normalise(o.at.dz);
            }
            rebase_if_closer(&o);
            if o.m + 1u >= orbit_len {
                rebase(&o);
            }
        }
        done = done || escaped || n >= cap;
        if done {
            if o.least >= LEAST_SQ {
                drawn(slot);
                // Escaping on the last iteration counts as reaching the cap.
                finish(pixel, escaped && n < cap, n, o.at.size, o.at.z, o.at.dz);
            }
        }
    }
}
