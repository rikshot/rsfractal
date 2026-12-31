// The table of jumps. Must match jumps.rs bit for bit.

struct Cell {
    // The base in units of 2^UNIT from -32768, 16 bits a part.
    base: u32,
    // The steps, whether all of the cell escapes, and the scale. In the start of a tile, all steps.
    head: u32,
    rest: vec2f,
    // Two to an element, since a few wide loads are faster than many small ones.
    terms: array<vec4f, JUMP_TERMS / 2u>,
}

// The cells of the large square's upper half, row by row, then the rungs, the smaller squares, and
// then the start of each of the view's tiles, which have no `Shift`. After those come the
// `StripeStart`s or the `Ladder`, if the view has them.
@group(1) @binding(0)
var<storage, read> words: array<vec4f>;

const CELL_WORDS: u32 = 1u + JUMP_TERMS / 2u;

fn stride() -> u32 {
    return CELL_WORDS + settings.shift_words;
}

fn cell_at(word: u32) -> Cell {
    let head = words[word];
    let terms = array(words[word + 1u], words[word + 2u], words[word + 3u], words[word + 4u]);
    return Cell(bitcast<u32>(head.x), bitcast<u32>(head.y), head.zw, terms);
}

// The square for points this far from zero, by the larger part, or a negative number for the largest
// one.
fn level_of(size: f32) -> i32 {
    return min(settings.near - exponent_of(size), i32(settings.levels) - 1);
}

// The exponent of the width of the cells there.
fn width_at(level: i32) -> i32 {
    return select(settings.finest + i32(settings.levels) - 1 - level, settings.width, level < 0);
}

// Of the cells next to zero.
fn finest() -> i32 {
    return settings.finest;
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

// A cell's first word, how far a point is from the cell's centre after one step, and the slope of
// that.
struct Place {
    word: u32,
    square: vec2f,
    twice: vec2f,
}

const NOWHERE: u32 = 0xffffffffu;

// The first word after the starts of the tiles.
fn after_starts() -> u32 {
    let tiles = tiles_of_starts();
    return settings.first_start * stride() + tiles.x * tiles.y * CELL_WORDS;
}

// Where a pixel's tile starts it.
fn start_place(pixel: vec2u) -> Place {
    let at = centre_of(pixel);
    let cell = tile_of(at);
    let e = at - (vec2f(cell) + 0.5) * TILE;
    let u = fma(vec2f(e.x), params.d_step_x, e.y * params.d_step_y);
    let word = settings.first_start * stride() + (cell.y * tiles_of_starts().x + cell.x) * CELL_WORDS;
    return Place(word, u * pow2(params.power), vec2f(1.0, 0.0));
}

// `off` is the pixel's c from the table's.
fn place_on(landing: Landing, off: vec2f) -> Place {
    let at = landing.at;
    let square = along(at.rest, fma(vec2f(2.0), at.base, at.rest), off);
    let twice = fma(vec2f(2.0), at.base, 2.0 * at.rest);
    let level = landing.level;
    if landing.place.x == 0.0 {
        let rung = max(WIDEST_RUNG - exponent_of(chebyshev(square)), 0);
        return Place(select(NOWHERE, (settings.large + u32(rung)) * stride(), rung < i32(RUNGS)), square, twice);
    }
    let cells = i32(select(settings.near_cells, settings.cells, level < 0));
    let first = select(settings.large + RUNGS + u32(max(level, 0)) * settings.small, 0u, level < 0);
    // Below the real axis a point uses the cell of its opposite.
    let place = vec2i(select(landing.place, -landing.place, landing.place.y < 0.0));
    let cell = (place + cells) >> vec2u(1u);
    let inside = cell.x >= 0 && cell.x < cells && cell.y < cells;
    let word = (first + u32((cell.y - cells / 2) * cells + cell.x)) * stride();
    return Place(select(NOWHERE, word, inside), square, twice);
}

fn place_of(at: Split, off: vec2f) -> Place {
    let level = level_of(chebyshev(at.base));
    return place_on(Landing(at, level, at.base * pow2(1 - width_at(level))), off);
}

// The least spread to land there with: a smaller cell holds a point more precisely, and next to
// zero anything will do.
fn least_spread(landing: Landing) -> i32 {
    if landing.place.x == 0.0 {
        return -0x7fffffff;
    }
    return params.landing + 2 * (width_at(landing.level) - PRECISE);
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
    if settings.shift_words == 0u {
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
    if settings.shift_words == 5u {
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

fn jump(cell: Cell, u: vec2f) -> Landed {
    return series(cell, u, SHADED);
}

// Written out, as a loop is slower.
fn series(cell: Cell, u: vec2f, sloped: bool) -> Landed {
    let t = cell.terms;
    var q = two_terms(vec2f(0.0, 0.0), u, t[3]);
    q = two_terms(q, u, t[2]);
    q = two_terms(q, u, t[1]);
    q = two_terms(q, u, t[0]);
    var slope = vec2f(0.0, 0.0);
    if sloped {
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
    return (place - 32768.0) * pow2(UNIT);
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
