// The loop for views that jump and have stripes. Their sum needs every step, but only the last ones
// matter. So a pixel jumps until it escapes, then once more, to where those begin, and makes them one
// by one. Must match `Jumps::run_striped` in jumps.rs bit for bit.
//
// A SIMD group is slow while some of its pixels jump and others step. So a workgroup takes many
// pixels at a time, and first jumps all of them. The few pixels that have to follow the reference for
// a while are left to follow.wgsl.

const BATCH: u32 = 256u;

// Jumps, and steps, between checks for a finished pixel.
const ROUNDS: u32 = 4u;
const STEPS: u32 = 16u;

// Where the steps of a pixel begin.
struct Begin {
    z: vec2f,
    n: u32,
    // The steps until it escapes and |z|^2 there, from its jumps. Zero steps if there is nothing to do.
    count: u32,
    size: f32,
    dz_e: i32,
    dz: vec2f,
}

var<workgroup> first: u32;
var<workgroup> end: u32;
var<workgroup> taken: atomic<u32>;
var<workgroup> begins: array<Begin, BATCH>;

const JUMPING: u32 = 0u;
// Jumping once more.
const AGAIN: u32 = 1u;
const DONE: u32 = 2u;
const INSIDE: u32 = 3u;
// Too close to its neighbours to jump.
const LOST: u32 = 4u;

fn jump_all(pixels: u32) {
    let cap = params.max_iterations;
    var slot: u32;
    var pixel: vec2u;
    var off: vec2f;
    var place: Place;
    var n: u32;
    // The last of the steps before those that matter.
    var last: u32;
    var spread: Spread;
    var dz: Dzdc;
    var begin: Begin;
    var state = DONE;
    loop {
        if state >= DONE {
            slot = atomicAdd(&taken, 1u);
            if slot >= BATCH {
                break;
            }
            begins[slot].count = 0u;
            if first + slot >= pixels {
                continue;
            }
            pixel = pixel_at(first + slot);
            if !in_region(pixel) {
                continue;
            }
            off = off_of(pixel);
            place = start_place(pixel);
            n = 0u;
            spread = Spread(1.0, params.start_spread);
            if SHADED {
                dz = dz_first();
            }
            state = JUMPING;
        }
        for (var i = 0u; i < ROUNDS && state < DONE; i++) {
            let cell = cell_at(place.word);
            // The first jump is the tile's.
            var entry = Entry(place.square, place.twice, vec2f(0.0, 0.0));
            var steps = cell.head;
            var escapes = false;
            if n > 0u {
                entry = entered(place, cell, off);
                steps = select(0u, cell.head & STEP_BITS, place.word != NOWHERE);
                escapes = steps > 0u && (cell.head & ESCAPES) != 0u;
            }
            if state == AGAIN && (escapes || n + steps > last) {
                begin.z = 0.5 * place.twice;
                begin.n = n;
                state = DONE;
                break;
            }
            let landed = jump(cell, entry.u);
            if escapes {
                let escape = escape_from(cell, landed);
                if SHADED {
                    dz = dz_across(dz, escape.slope, entry);
                    begin.dz = dz.v;
                    begin.dz_e = dz.e;
                }
                n += escape.steps;
                if n >= cap {
                    state = INSIDE;
                    break;
                }
                begin.count = n;
                begin.size = escape.size;
                last = n - min(n, params.stripe_steps);
                n = 0u;
                place = start_place(pixel);
                spread = Spread(1.0, params.start_spread);
                state = AGAIN;
                if cell_at(place.word).head > last {
                    // From the tile's `StripeStart`, if it has one.
                    begin.n = NOWHERE;
                    state = select(LOST, DONE, has_stripe_start(pixel));
                    break;
                }
                continue;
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
            if SHADED && state == JUMPING {
                dz = dz_across(dz, landed.slope, entry);
            }
            n += steps;
            if n >= cap {
                state = INSIDE;
                break;
            }
            place = place_on(landing, off);
        }
        if state == DONE {
            begins[slot] = begin;
        } else if state == LOST {
            stray(pixel);
        } else if state == INSIDE {
            finish(pixel, false, cap, 0.0, vec2f(1.0, 0.0), 0.0, dz);
        }
    }
}

fn step_all() {
    var pixel: vec2u;
    var begin: Begin;
    var path: Path;
    var d: vec2f;
    var done = true;
    loop {
        if done {
            let slot = atomicAdd(&taken, 1u);
            if slot >= BATCH {
                break;
            }
            begin = begins[slot];
            if begin.count == 0u {
                continue;
            }
            pixel = pixel_at(first + slot);
            d = moved_c(pixel);
            if begin.n == NOWHERE {
                path = path_from_start(pixel);
            } else {
                path = path_from(begin.z * S_INVERSE, 0u, begin.n, vec2f(0.0, 0.0));
            }
        }
        done = step_path(&path, STEPS, d, begin.count);
        if done {
            let dz = Dzdc(begin.dz, begin.dz_e, dz_unit(begin.dz_e));
            finish_path(pixel, path, begin.count, begin.size, vec2f(1.0, 0.0), dz);
        }
    }
}

@compute @workgroup_size(WORKGROUP)
fn iterate(@builtin(local_invocation_index) thread: u32) {
    loop {
        if thread == 0u {
            first = atomicAdd(&work.taken, BATCH);
            end = region_pixels();
            atomicStore(&taken, 0u);
        }
        // A browser has to see that all threads agree on this, or it refuses the barriers.
        let pixels = workgroupUniformLoad(&end);
        if workgroupUniformLoad(&first) >= pixels {
            break;
        }
        jump_all(pixels);
        workgroupBarrier();
        if thread == 0u {
            atomicStore(&taken, 0u);
        }
        workgroupBarrier();
        step_all();
        workgroupBarrier();
    }
}
