// The loop for views whose pixels have nearly the same c. Every round does the same for every pixel:
// look up a cell and evaluate its series. The start is a cell too, one per tile.
//
// Must match `Jumps::run` in jumps.rs bit for bit. The few pixels that have to follow the reference
// for a while are left to follow.wgsl.

const JUMPING: u32 = 0u;
const ESCAPED: u32 = 1u;
const INSIDE: u32 = 2u;
// Too close to its neighbours to jump.
const LOST: u32 = 3u;

// Rounds between checks for a finished pixel. In most rounds some pixel of a group finishes, and
// the whole group waits while it starts another.
const ROUNDS: u32 = 4u;

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let cap = params.max_iterations;
    let pixels = region_pixels();

    var pixel: vec2u;
    var off: vec2f;
    var place: Place;
    var n: u32;
    var spread: Spread;
    var dz: Dzdc;
    var size: f32;
    var z: vec2f;
    var state = ESCAPED;

    loop {
        if state != JUMPING {
            let index = take_pixel();
            if index >= pixels {
                break;
            }
            pixel = pixel_at(index);
            if !in_region(pixel) {
                continue;
            }
            off = off_of(pixel);
            state = JUMPING;
            if settings.nested != 0u {
                let entered = entered_from_inner(pixel);
                let left = entered.left;
                place = place_of(left.at, off);
                n = left.n;
                spread = entered.spread;
                if SHADED {
                    dz = dz_from(left.slope, left.slope_e);
                }
                if entered.inside || n >= cap {
                    n = cap;
                    size = 0.0;
                    state = INSIDE;
                } else if n == 0u {
                    state = LOST;
                }
            } else {
                place = start_place(pixel);
                n = 0u;
                spread = Spread(1.0, params.start_spread);
                if SHADED {
                    dz = dz_first();
                }
            }
        }
        for (var i = 0u; i < ROUNDS && state == JUMPING; i++) {
            // Loaded in one go, as loading its parts one by one would wait for memory each time.
            let cell = cell_at(place.word);
            // The first jump is the tile's.
            var entry = Entry(place.square, place.twice, vec2f(0.0, 0.0));
            var steps = cell.head;
            if n > 0u {
                entry = entered(place, cell, off);
                steps = select(0u, cell.head & STEP_BITS, place.word != NOWHERE);
            }
            let landed = jump(cell, entry.u);
            if n > 0u && steps > 0u && (cell.head & ESCAPES) != 0u {
                if settings.within != 0u {
                    z = 0.5 * place.twice;
                    var at = Point(z, norm_sq(z), dz);
                    n += step_out(&at, fma(vec2f(S), moved_c(pixel), reference[1]), cap - n);
                    z = at.z;
                    size = at.size;
                    dz = at.dz;
                    state = select(INSIDE, ESCAPED, size > params.bailout);
                    break;
                }
                let escape = escape_from(cell, landed);
                if SHADED {
                    dz = dz_across(dz, escape.slope, entry);
                }
                n += escape.steps;
                size = escape.size;
                state = ESCAPED;
                break;
            }
            let within = times(spread, norm_sq(entry.across));
            let next = times(within, growth(cell, entry.u));
            let landing = landing_at(base_of(cell), landed.value);
            let lands = next.exponent >= select(params.landing, least_spread(landing), n > 0u);
            if steps == 0u || within.exponent < params.apart || !lands {
                state = LOST;
                break;
            }
            spread = next;
            if SHADED {
                dz = dz_across(dz, landed.slope, entry);
            }
            n += steps;
            if n >= cap {
                size = 0.0;
                state = INSIDE;
                break;
            }
            place = place_on(landing, off);
        }
        if state == LOST {
            stray(pixel);
        } else if state != JUMPING {
            let left = select(vec2f(1.0, 0.0), z, settings.within != 0u);
            finish(pixel, state == ESCAPED && n < cap, n, size, left, 0.0, dz);
        }
    }
}
