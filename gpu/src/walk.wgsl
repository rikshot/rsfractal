// Jumps over the returns of a bent minibrot, and takes them one by one where it can't. Must match
// `Map::walk` in returns.rs bit for bit.

// Rounds of jumps between checks for a finished pixel.
const ROUNDS: u32 = 4u;

const JUMPING: u32 = 0u;
const LEFT: u32 = 1u;
const STAYS: u32 = 2u;
// Too close to its neighbours to go on from there.
const CLOSE: u32 = 3u;

struct Walk {
    at: Split,
    n: u32,
    spread: Spread,
    dz: Dzdc,
    zeta: vec2f,
    size: f32,
    state: u32,
}

// `off` is the pixel's c' from the table's.
fn walk_on(walk: ptr<function, Walk>, c: Split, off: vec2f, own: ptr<function, Own>, own_slopes: ptr<function, Own>, degree: u32) {
    for (var i = 0u; i < ROUNDS; i++) {
        if (*walk).n >= params.max_iterations {
            (*walk).state = STAYS;
            return;
        }
        let at = (*walk).at;
        let source = place_of(at, off);
        let cell = cell_at(source.word);
        let entry = entered(source, cell, off);
        let steps = select(0u, cell.head & STEP_BITS, source.word != NOWHERE);
        let landed = jump(cell, entry.u);
        let landing = landing_at(base_of(cell), landed.value);
        let within = times((*walk).spread, norm_sq(entry.across));
        let next = times(within, growth(cell, entry.u));
        if steps > 0u && within.exponent >= params.apart && next.exponent >= least_spread(landing) {
            (*walk).spread = next;
            (*walk).dz = dz_across((*walk).dz, landed.slope, entry);
            (*walk).at = landing.at;
            (*walk).n += steps;
            continue;
        }
        let full = at.base + at.rest;
        let v = squared_once(full);
        let bend = bend_of(own, v, degree);
        let by_v = slope_of(own, v, degree);
        let by_tau = bend_of(own_slopes, v, degree);
        let slope = cmul(2.0 * full, vec2f(1.0 + by_v.x, by_v.y));
        let there = squared_landing(at, Split(c.base, c.rest + bend));
        let farther = times((*walk).spread, norm_sq(slope));
        let zeta = there.at.base + there.at.rest;
        let size = norm_sq(zeta);
        if size <= BAILOUT && farther.exponent < least_spread(there) {
            (*walk).state = CLOSE;
            return;
        }
        (*walk).dz = dz_run((*walk).dz, slope, vec2f(1.0 + by_tau.x, by_tau.y), 0);
        (*walk).at = there.at;
        (*walk).n += 1u;
        (*walk).spread = farther;
        (*walk).zeta = zeta;
        (*walk).size = size;
        if size > BAILOUT {
            (*walk).state = LEFT;
            return;
        }
    }
}

// A loop for each of three degrees, as a branch within it would slow every step.
fn walk_some(walk: ptr<function, Walk>, c: Split, off: vec2f, own: ptr<function, Own>, own_slopes: ptr<function, Own>) {
    if settings.degree > 5u {
        walk_on(walk, c, off, own, own_slopes, 8u);
    } else if settings.degree > 2u {
        walk_on(walk, c, off, own, own_slopes, 5u);
    } else {
        walk_on(walk, c, off, own, own_slopes, 2u);
    }
}
