// The table of jumps, for jump.wgsl and follow.wgsl. Must match jumps.rs bit for bit.

struct Cell {
    // The base in half cells from -32768, 16 bits a part.
    base: u32,
    // The steps, whether all of the cell escapes, and the scale. In the start of a tile, all steps.
    head: u32,
    rest: vec2f,
    // Two to an element, since a few wide loads are faster than many small ones.
    terms: array<vec4f, JUMP_TERMS / 2u>,
}

// The words of the `Shift` after each cell: 0, 3 or 5.
override SHIFT_WORDS: u32;

// The cells of the square's upper half, row by row, then the rungs, and then the start of each of
// the view's tiles, which have no `Shift`.
@group(1) @binding(0)
var<storage, read> words: array<vec4f>;

const CELL_WORDS: u32 = 1u + JUMP_TERMS / 2u;

fn stride() -> u32 {
    return CELL_WORDS + SHIFT_WORDS;
}

fn cell_at(word: u32) -> Cell {
    let head = words[word];
    let terms = array(words[word + 1u], words[word + 2u], words[word + 3u], words[word + 4u]);
    return Cell(bitcast<u32>(head.x), bitcast<u32>(head.y), head.zw, terms);
}

const STEP_BITS: u32 = 0x7ffu;
const ESCAPES: u32 = 0x800u;
const SCALE: u32 = 0xfffff000u;
const NEXT_TO_ZERO: u32 = 0x80008000u;
const WIDEST_RUNG: i32 = -8;

const SIDE: f32 = f32(CELLS);
const WIDTH: f32 = 1.0 / 128.0;

const REBASED: i32 = 23;
const PATIENCE: i32 = 4;

const S: f32 = 5.9604644775390625e-8;
const S_INVERSE: f32 = 16777216.0;
const S_SQ: f32 = S * S;
const LEAST_SQ: f32 = 5.551115123125783e-17;
const LEAST_START_SQ: f32 = 2.220446049250313e-16;

// A point as the centre of a cell near it and the rest.
struct Split {
    base: vec2f,
    rest: vec2f,
}

// c0 + u*c1 for complex numbers.
fn along(u: vec2f, c1: vec2f, c0: vec2f) -> vec2f {
    return vec2f(fma(u.x, c1.x, fma(-u.y, c1.y, c0.x)), fma(u.x, c1.y, fma(u.y, c1.x, c0.y)));
}

// The same point, split around the cell it is in. The rest has to come out of an fma, or the
// compiler could regroup the sums.
fn settled(base: vec2f, rest: vec2f) -> Split {
    let z = base + rest;
    let whole = floor(z * (1.0 / WIDTH)) + 0.5;
    let moved = fma(base, vec2f(2.0 / WIDTH), -2.0 * whole);
    let next_to_zero = chebyshev(z) < WIDTH;
    return Split(
        select(whole * WIDTH, vec2f(0.0, 0.0), next_to_zero),
        select(fma(moved, vec2f(0.5 * WIDTH), rest), z, next_to_zero),
    );
}

// The square of a pixel's distance from its neighbours in the plane, as mantissa * 2^exponent.
struct Spread {
    mantissa: f32,
    exponent: i32,
}

fn times(spread: Spread, growth: f32) -> Spread {
    let bits = bitcast<u32>(spread.mantissa * growth);
    return Spread(
        bitcast<f32>((bits & 0x7fffffu) | 0x3f800000u),
        spread.exponent + i32(bits >> 23u) - 127,
    );
}

// dc over S.
fn moved_c(pixel: vec2u) -> vec2f {
    let point = centre_of(pixel);
    let d0 = fma(vec2f(point.x), params.d_step_x, point.y * params.d_step_y) + params.d_origin;
    return scaled(d0, params.scale_exponent - PINNED);
}

// A cell's first word, how far a point is from the cell's centre after one step, and the slope of
// that.
struct Place {
    word: u32,
    square: vec2f,
    twice: vec2f,
}

const FIRST_START: u32 = CELLS * CELLS / 2u + RUNGS;
const NOWHERE: u32 = 0xffffffffu;

// Where a pixel's tile starts it.
fn start_place(pixel: vec2u) -> Place {
    let at = centre_of(pixel);
    let tiles = textureDimensions(starts) / vec2u(TERMS + 2u, 1u);
    let cell = min(vec2u(max(at / TILE, vec2f(0.0))), tiles - 1u);
    let e = at - (vec2f(cell) + 0.5) * TILE;
    let u = fma(vec2f(e.x), params.d_step_x, e.y * params.d_step_y);
    let word = FIRST_START * stride() + (cell.y * tiles.x + cell.x) * CELL_WORDS;
    return Place(word, u * pow2(params.power), vec2f(1.0, 0.0));
}

// `off` is the pixel's c from the table's.
fn place_of(at: Split, off: vec2f) -> Place {
    let square = along(at.rest, fma(vec2f(2.0), at.base, at.rest), off);
    let twice = fma(vec2f(2.0), at.base, 2.0 * at.rest);
    if all(at.base == vec2f(0.0, 0.0)) {
        let rung = max(WIDEST_RUNG - exponent_of(chebyshev(square)), 0);
        let word = (CELLS * CELLS / 2u + u32(rung)) * stride();
        return Place(select(NOWHERE, word, rung < i32(RUNGS)), square, twice);
    }
    // Below the real axis a point uses the cell of its opposite.
    let mirror = select(1.0, -1.0, at.base.y < 0.0);
    let cell = fma(mirror * at.base, vec2f(1.0 / WIDTH), vec2f(0.5 * SIDE));
    let inside = cell.x >= 0.0 && cell.x < SIDE && cell.y < SIDE;
    let word = ((u32(cell.y) - CELLS / 2u) * CELLS + u32(max(cell.x, 0.0))) * stride();
    return Place(select(NOWHERE, word, inside), square, twice);
}

fn off_of(pixel: vec2u) -> vec2f {
    return fma(vec2f(S), moved_c(pixel), params.jump_offset);
}

// Where in a cell to jump from, and how far a move of z and one of c move that.
struct Entry {
    u: vec2f,
    across: vec2f,
    by_c: vec2f,
}

// `Jumps::cell`
fn entered(place: Place, cell: Cell, off: vec2f) -> Entry {
    let scale = bitcast<f32>(cell.head & SCALE);
    let u = place.square * scale;
    let across = place.twice * scale;
    if SHIFT_WORDS == 0u {
        return Entry(u, across, vec2f(scale, 0.0));
    }
    // `Shift::applied`
    let word = place.word + CELL_WORDS;
    let first = array(words[word], words[word + 1u]);
    let second = words[word + 2u];
    var k3 = first[1].zw;
    var m0 = second.xy;
    var m1 = second.zw;
    var more = array(vec4f(0.0, 0.0, 0.0, 0.0), vec4f(0.0, 0.0, 0.0, 0.0));
    if SHIFT_WORDS == 5u {
        more = array(words[word + 3u], words[word + 4u]);
        k3 = along(u, more[0].xy, k3);
        m0 = along(off, more[1].zw, m0);
        m1 = along(u, along(u, more[1].xy, more[0].zw), m1);
    }
    let k = along(u, along(u, along(u, k3, first[1].xy), first[0].zw), first[0].xy);
    let moved = along(along(off, along(u, m1, m0), k), off, u);
    if !SHADED {
        return Entry(moved, across, vec2f(scale, 0.0));
    }
    let dk = along(u, along(u, along(u, 4.0 * more[0].xy, 3.0 * first[1].zw), 2.0 * first[1].xy), first[0].zw);
    let dm = along(u, along(u, 3.0 * more[1].xy, 2.0 * more[0].zw), second.zw);
    let stretch = along(along(off, dm, dk), off, vec2f(1.0, 0.0));
    let last = along(off, 3.0 * more[1].zw, 2.0 * second.xy);
    let m = along(u, along(u, along(u, 2.0 * more[1].xy, 2.0 * more[0].zw), 2.0 * second.zw), last);
    return Entry(moved, cmul(stretch, across), along(stretch, vec2f(scale, 0.0), along(off, m, k)));
}

// The point that a jump lands on, and the slope across it in units of `u`.
struct Landed {
    value: vec2f,
    slope: vec2f,
}

fn two_terms(sum: vec2f, u: vec2f, pair: vec4f) -> vec2f {
    return along(u, along(u, sum, pair.zw), pair.xy);
}

// Written out, as a loop is slower.
fn jump(cell: Cell, u: vec2f) -> Landed {
    let t = cell.terms;
    var q = two_terms(vec2f(0.0, 0.0), u, t[3]);
    q = two_terms(q, u, t[2]);
    q = two_terms(q, u, t[1]);
    q = two_terms(q, u, t[0]);
    var slope = vec2f(0.0, 0.0);
    if SHADED {
        slope = two_terms(vec2f(0.0, 0.0), u, vec4f(7.0, 7.0, 8.0, 8.0) * t[3]);
        slope = two_terms(slope, u, vec4f(5.0, 5.0, 6.0, 6.0) * t[2]);
        slope = two_terms(slope, u, vec4f(3.0, 3.0, 4.0, 4.0) * t[1]);
        slope = two_terms(slope, u, vec4f(1.0, 1.0, 2.0, 2.0) * t[0]);
    }
    return Landed(along(u, q, cell.rest), slope);
}

fn growth(cell: Cell, u: vec2f) -> f32 {
    return norm_sq(along(u, 2.0 * cell.terms[0].zw, cell.terms[0].xy));
}

fn base_of(cell: Cell) -> vec2f {
    let place = vec2f(vec2u(cell.base & 0xffffu, cell.base >> 16u));
    return (place - 32768.0) * (0.5 * WIDTH);
}

// `Cell::escape`: the steps to the escape, |z|^2 then, and the slope across them.
struct Escape {
    steps: u32,
    size: f32,
    slope: vec2f,
}

fn escape_from(cell: Cell, landed: Landed) -> Escape {
    let log_bailout = log2_(params.bailout);
    // How often the logarithm has doubled since the escape, and what it was then.
    let bits = bitcast<u32>(landed.value.x);
    let doubled = i32(bits >> 23u) - 127;
    let then = bitcast<f32>((bits & 0x7fffffu) | 0x3f800000u);
    let steps = u32(max(i32(cell.head & STEP_BITS) - doubled, 1));
    var slope = vec2f(0.0, 0.0);
    if SHADED {
        let scale = exp2_(fma(log_bailout, 0.5 * then, log2_(0.3465735902799726 * log_bailout)));
        slope = landed.slope * scale * pow2(max(-doubled, -127));
    }
    return Escape(steps, exp2_(log_bailout * then), slope);
}

fn dz_across(dz: Dzdc, slope: vec2f, entry: Entry) -> Dzdc {
    let v = fma(entry.by_c, vec2f(dz.one), cmul(entry.across, dz.v));
    return dz_normalise(Dzdc(cmul(slope, v), dz.e, dz.one));
}

// dz/dc before the first jump, which is from the tile's centre in its own units.
fn dz_first() -> Dzdc {
    let e = params.power - params.scale_exponent;
    return Dzdc(vec2f(1.0, 0.0), e, dz_unit(e));
}
