// Shares a frame's pixels among the invocations of a fractal shader. Each takes another
// when it finishes one, since a slow pixel would otherwise hold up its whole SIMD group.

// Whether to track dz/dc.
override SHADED: bool;

// Whether to sum the stripe average.
override STRIPED: bool;

// The stripes' density if this pipeline is made for one, which is far faster, else zero.
override DENSITY: u32;

fn density_of(stripes: Stripes) -> u32 {
    if DENSITY == 0u {
        return stripes.density;
    }
    return DENSITY;
}

// What else the loops have to know of a view and a pass. Were these overrides too, every combination would be another
// pipeline for a page to compile before it can draw. Must match `Settings` in renderer.rs.
struct Settings {
    // Whether to iterate only the pixels that the pass before left out.
    strays: u32,
    // What to iterate: a region's pixels, or what is listed.
    listed: u32,
    // Whether this is the inner view of another, which goes on from each pixel's last z.
    within: u32,
    // Whether pixels come from an inner view.
    nested: u32,
    // For returns.wgsl and those like it: the highest degree of the map's terms, and whether pixels jump once they are
    // far enough from their neighbours.
    degree: u32,
    jumps: u32,
    // For perturbation.wgsl: whether to detect pixels settling inside the set, whether one scale fits the whole view
    // (`fixed_scale` in perturbation.rs), whether its loop takes runs, and whether any run has a nonzero
    // coefficient_exponent.
    watched: u32,
    fixed_scale: u32,
    runs: u32,
    scaled_runs: u32,
    // The words of the `Shift` after each cell of the table of jumps: 0, 3 or 5.
    shift_words: u32,
    // `Layout` in cells.rs, then the cells of its largest square and of a smaller one, and the first start of a tile.
    cells: u32,
    width: i32,
    near_cells: u32,
    near: i32,
    levels: u32,
    finest: i32,
    large: u32,
    small: u32,
    first_start: u32,
}

@group(2) @binding(5)
var<uniform> settings: Settings;

// For `listed`: the points that carry.wgsl listed, or the tiles that solid.wgsl did.
const POINTS: u32 = 1u;
const TILES: u32 = 2u;

struct Region {
    origin: vec2u,
    size: vec2u,
    // Which of the listed TILES.
    first: u32,
    tiles: u32,
}

@group(2) @binding(0)
var<uniform> region: Region;

struct Work {
    // Must be zeroed before each pass.
    taken: atomic<u32>,
    listed: atomic<u32>,
    strays: atomic<u32>,
    // Where the strays of the last pass end.
    end: u32,
    // x in the low half, y in the high. The strays are listed from the end. Each of the TILES takes LISTED_TILE words: its
    // place, and then a bit for each of its pixels.
    pixels: array<u32>,
}

@group(2) @binding(1)
var<storage, read_write> work: Work;

@group(2) @binding(2)
var escapes_out: texture_storage_2d<rg32uint, write>;

// Unused if the frame has neither stripes nor shading.
@group(2) @binding(3)
var extra_out: texture_storage_2d<rgba32uint, write>;

// The position of each of a lattice's columns, then rows, if its points are listed.
@group(2) @binding(4)
var<uniform> lines: array<vec4f, MOST_LINES / 4u>;

// Indices go through 8x8 tiles so that a group starts on neighbours. They end at
// region_pixels(); those in partial tiles can fall outside the region (in_region).
fn take_pixel() -> u32 {
    return atomicAdd(&work.taken, 1u);
}

fn region_pixels() -> u32 {
    if settings.strays != 0u {
        return work.end;
    }
    if settings.listed != 0u {
        let listed = atomicLoad(&work.listed);
        if settings.listed == TILES {
            return 64u * min(max(listed, region.first) - region.first, region.tiles);
        }
        return listed;
    }
    let tiles = (region.size + 7u) / 8u;
    return 64u * tiles.x * tiles.y;
}

fn pixel_at(index: u32) -> vec2u {
    let strays = settings.strays != 0u;
    if strays || settings.listed != 0u {
        if !strays && settings.listed == TILES {
            let at = LISTED_TILE * (region.first + (index >> 6u));
            let bits = work.pixels[at + 1u + ((index >> 5u) & 1u)];
            let tile = work.pixels[at];
            // Outside the region if it isn't to be iterated.
            let first = select(vec2u(0xfffffff0u), 8u * vec2u(tile & 0xffffu, tile >> 16u), ((bits >> (index & 31u)) & 1u) == 1u);
            return first + vec2u(index & 7u, (index >> 3u) & 7u);
        }
        let pixel = work.pixels[select(index, arrayLength(&work.pixels) - 1u - index, strays)];
        return vec2u(pixel & 0xffffu, pixel >> 16u);
    }
    let across = (region.size.x + 7u) / 8u;
    let tile = index >> 6u;
    // Far cheaper than an integer division, and as good below 2^24.
    let row = u32((f32(tile) + 0.5) / f32(across));
    return region.origin + 8u * vec2u(tile - row * across, row) + vec2u(index & 7u, (index >> 3u) & 7u);
}

fn stray(pixel: vec2u) {
    let last = arrayLength(&work.pixels) - 1u;
    work.pixels[last - atomicAdd(&work.strays, 1u)] = pixel.x | (pixel.y << 16u);
}

// Takes a stray off the list, for the pass after this one.
fn drawn(index: u32) {
    work.pixels[arrayLength(&work.pixels) - 1u - index] = 0xffffffffu;
}

fn in_region(pixel: vec2u) -> bool {
    return all(pixel - region.origin < region.size);
}

fn line_at(line: u32) -> f32 {
    return lines[line / 4u][line % 4u];
}

fn centre_of(pixel: vec2u) -> vec2f {
    if settings.listed == POINTS {
        return vec2f(line_at(pixel.x), line_at(region.size.x + pixel.y));
    }
    return vec2f(pixel) + 0.5;
}

// Stores (count, |z|^2) and (stripe average, log2 distance, relief normal) for the colour pass.
// Must match `Mandelbrot::escape_frame`.
fn keep(
    pixel: vec2u,
    escaped: bool,
    iterations: u32,
    norm_sq: f32,
    z: vec2f,
    stripes: f32,
    d: Dzdc,
    distance: Distance,
) {
    var escape = vec2u(NOT_ESCAPED, 0u);
    var extra = vec4u(0u);
    if settings.within != 0u {
        escape = vec2u(select(NOT_ESCAPED, iterations, escaped), bitcast<u32>(d.e));
        textureStore(escapes_out, pixel, vec4u(escape, 0u, 0u));
        textureStore(extra_out, pixel, bitcast<vec4u>(vec4f(z, d.v)));
        return;
    }
    if escaped {
        escape = vec2u(iterations, bitcast<u32>(norm_sq));
        if STRIPED {
            extra.x = plane_bits(stripes);
        }
        if SHADED {
            let normal = relief_normal(z, d);
            extra.y = plane_bits(distance_log2(norm_sq, d, distance));
            extra.z = plane_bits(normal.x);
            extra.w = plane_bits(normal.y);
        }
    } else if settings.listed == POINTS {
        // How far it was tested. A point that stopped early is inside for good.
        escape.y = select(0xffffffffu, iterations, iterations >= params.max_iterations);
    }
    textureStore(escapes_out, pixel, vec4u(escape, 0u, 0u));
    if SHADED || STRIPED {
        textureStore(extra_out, pixel, extra);
    }
}
