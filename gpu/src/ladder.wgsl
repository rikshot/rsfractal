// The way out of a minibrot, for a view drawn through an inner one. Must match ladder.rs bit for bit.

// Whether pixels come from an inner view.
override NESTED: bool;

// What it kept, see `keep` in pixels.wgsl: the returns and the slope's exponent, then zeta and the
// slope.
@group(3) @binding(1)
var inner_returns: texture_2d<u32>;
@group(3) @binding(2)
var inner_leaving: texture_2d<u32>;

// A rung is six words: base, exponent and steps; rest; and the terms.
const RUNG_WORDS: u32 = 6u;
// Smaller squares are too small for the table of jumps.
const SMALLEST: i32 = WIDEST_RUNG - i32(RUNGS) + 2;

const MOST_RUNGS: u32 = 1000u;

struct Left {
    // Whether there is a way out for it.
    found: bool,
    n: u32,
    at: Split,
    // dz/dc over 2^slope_e.
    slope: vec2f,
    slope_e: i32,
}

// 2^e, or zero if that is too small.
fn least_pow2(e: i32) -> f32 {
    return pow2(max(e, -127));
}

// The exponent of the squared distance to the neighbours.
fn spread_of(slope: vec2f, exponent: i32) -> Spread {
    let pixels = params.start_spread - 2 * params.power;
    return times(Spread(1.0, pixels + 2 * (exponent + params.scale_exponent)), norm_sq(slope));
}

// `Ladder::leave`. The pixel's dc is d0 * 2^k0.
fn leave(zeta: vec2f, by_inner: vec2f, exponent: i32, d0: vec2f, k0: i32) -> Left {
    let first = after_starts();
    // 1/a^2 and the first rung's exponent; kappa, the period and the number of rungs; 1/a; a*kappa.
    let back = words[first];
    let kappa = words[first + 1u];
    let root = words[first + 2u];
    let by_root = words[first + 3u];
    let lowest = bitcast<i32>(back.w);
    let rungs = bitcast<i32>(kappa.w);

    // z^2 + kappa*dc, as u*2^e.
    let own = cmul(kappa.xy, d0);
    var e = bitcast<i32>(back.z);
    var u = fma(own, vec2f(least_pow2(k0 - e)), cmul(back.xy, squared_once(zeta)));
    let twice = cmul(2.0 * zeta, by_inner);
    // du/dc, and z with its own slope.
    var by_u = cmul(kappa.xy, vec2f(twice.x + least_pow2(-exponent), twice.y));
    var by_u_e = exponent;
    var z = cmul(root.xy, zeta);
    var z_e = bitcast<i32>(root.z);
    var left = Left(false, 0u, Split(vec2f(0.0, 0.0), vec2f(0.0, 0.0)), cmul(by_root.xy, by_inner), exponent + bitcast<i32>(by_root.z));
    // Every rung leads to a far larger scale.
    for (var i = 0u; i < MOST_RUNGS; i++) {
        let up = exponent_of(chebyshev(u));
        let at = e + up - lowest;
        // Where the pixel is now, from where it can go on by itself.
        let here = z * least_pow2(z_e);
        left.at = settled(vec2f(0.0, 0.0), here);
        if e + up < WIDEST_RUNG {
            left.at = Split(vec2f(0.0, 0.0), here);
        }
        left.found = e + up >= SMALLEST;
        if at < 0 || at >= rungs {
            break;
        }
        let word = first + 4u + u32(at) * RUNG_WORDS;
        let head = words[word];
        let rest = words[word + 1u].xy;
        let terms = array(words[word + 2u], words[word + 3u], words[word + 4u], words[word + 5u]);
        let landed = series(Cell(0u, 0u, rest, terms), u * pow2(-up), true);
        let rung_e = bitcast<i32>(head.z);
        let by_c = cmul(landed.slope, by_u);
        let shift = exponent_of(chebyshev(by_c));
        let slope = by_c * pow2(-shift);
        let slope_e = by_u_e + rung_e - e - up + shift;
        let steps = bitcast<u32>(head.w);
        if any(head.xy != vec2f(0.0, 0.0)) {
            if spread_of(slope, slope_e).exponent >= params.landing {
                left = Left(true, left.n + steps, settled(head.xy, landed.value), slope, slope_e);
            }
            break;
        }
        left.slope = slope;
        left.slope_e = slope_e;
        left.n += steps;
        // Next to zero once more, on a larger scale.
        z = landed.value;
        z_e = rung_e;
        e = 2 * rung_e;
        u = fma(own, vec2f(least_pow2(k0 - e)), squared_once(z));
        by_u_e = left.slope_e + rung_e;
        by_u = fma(kappa.xy, vec2f(least_pow2(-by_u_e)), cmul(2.0 * z, left.slope));
        left.found = false;
    }
    return left;
}

// A pixel from the inner view: whether it stays inside, or else where it left. It has no iterations
// if it has to follow the reference.
struct Entered {
    inside: bool,
    left: Left,
    spread: Spread,
}

fn entered_from_inner(pixel: vec2u) -> Entered {
    let returns = textureLoad(inner_returns, pixel, 0).xy;
    let period = bitcast<u32>(words[after_starts() + 1u].z);
    let before = returns.x * period;
    var entered: Entered;
    entered.inside = returns.x == NOT_ESCAPED || before >= params.max_iterations;
    if !entered.inside {
        let leaving = bitcast<vec4f>(textureLoad(inner_leaving, pixel, 0));
        var left = leave(leaving.xy, leaving.zw, bitcast<i32>(returns.y), d_of(pixel), params.scale_exponent);
        left.n = select(0u, before + left.n, left.found);
        entered.left = left;
        entered.spread = spread_of(left.slope, left.slope_e);
    }
    return entered;
}
