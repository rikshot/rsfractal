// The last steps of a pixel with stripes, one by one, once it is known when it escapes. Must match the
// end of `Jumps::run_striped` in jumps.rs bit for bit.

// The path: z = origin + S*w.
struct Path {
    w: vec2f,
    origin: vec2f,
    z: vec2f,
    size: f32,
    m: u32,
    n: u32,
    sums: StripeSum,
}

fn path_from(w: vec2f, m: u32, n: u32, sums: vec2f) -> Path {
    let origin = reference[m];
    return Path(w, origin, fma(vec2f(S), w, origin), 0.0, m, n, StripeSum(sums.x, sums.y, 0.0, 0.0));
}

// Two terms to a word, then the sum, its weight, the steps and the index.
const STRIPE_WORDS: u32 = STRIPE_TERMS / 2u + 1u;

// The first word of the `StripeStart` of a pixel's tile. They come after the starts of the tiles.
fn stripe_word(pixel: vec2u) -> u32 {
    let cell = tile_of(centre_of(pixel));
    return after_starts() + STRIPE_WORDS * (cell.y * tiles_of_starts().x + cell.x);
}

fn has_stripe_start(pixel: vec2u) -> bool {
    return bitcast<u32>(words[stripe_word(pixel) + STRIPE_TERMS / 2u].z) > 0u;
}

// For a pixel that escapes soon after its tile starts to jump.
fn path_from_start(pixel: vec2u) -> Path {
    let word = stripe_word(pixel);
    let u = start_place(pixel).square * pow2(-params.power);
    let highest = words[word + STRIPE_TERMS / 2u - 1u];
    var w = along(u, highest.zw, highest.xy);
    for (var i = STRIPE_TERMS / 2u - 1u; i > 0u; i--) {
        w = two_terms(w, u, words[word + i - 1u]);
    }
    let sums = words[word + STRIPE_TERMS / 2u];
    return path_from(w, bitcast<u32>(sums.w), bitcast<u32>(sums.z) - 1u, sums.xy);
}

// Whether the path has ended. It may escape a little sooner or later than the pixel did, after
// `count` steps.
fn step_path(path: ptr<function, Path>, steps: u32, d: vec2f, count: u32) -> bool {
    let len = arrayLength(&reference);
    let until = min(params.max_iterations, count + params.stripe_steps);
    let density = density_of(params.stripes);
    for (var i = 0u; i < steps; i++) {
        (*path).w = exact_step((*path).origin, (*path).z, (*path).w, d);
        (*path).m += 1u;
        (*path).n += 1u;
        (*path).origin = reference[(*path).m];
        let z = fma(vec2f(S), (*path).w, (*path).origin);
        let size = norm_sq(z);
        (*path).z = z;
        (*path).size = size;
        (*path).sums = stripe_add(params.stripes, density, vec2f((*path).sums.sum, (*path).sums.weight), z);
        if size > params.bailout || (*path).n >= until {
            return true;
        }
        if size < norm_sq((*path).w) * S_SQ || (*path).m + 1u >= len {
            (*path).w = z * S_INVERSE;
            (*path).m = 0u;
            (*path).origin = vec2f(0.0, 0.0);
        }
    }
    return false;
}

// Keeps what the pixel's jumps found, with the stripes of this path.
fn finish_path(pixel: vec2u, path: Path, count: u32, size: f32, z: vec2f, dz: Dzdc) {
    let distance = Distance(params.distance_scale, params.distance_bias);
    let stripes = stripe_average(params.stripes, path.sums, path.size);
    keep(pixel, true, count, size, z, stripes, dz, distance);
}
