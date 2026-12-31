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

// Whether this is the inner view of another, which goes on from each pixel's last z.
override WITHIN: bool;

struct Region {
    origin: vec2u,
    size: vec2u,
}

@group(2) @binding(0)
var<uniform> region: Region;

// Whether to iterate the points listed by carry.wgsl, not a region's pixels.
override LISTED: bool;

// Whether to iterate only the pixels that the pass before left out.
override STRAYS: bool;

struct Work {
    // Must be zeroed before each pass.
    taken: atomic<u32>,
    listed: atomic<u32>,
    strays: atomic<u32>,
    // Where the strays of the last pass end.
    end: u32,
    // x in the low half, y in the high. The strays are listed from the end.
    pixels: array<u32>,
}

@group(2) @binding(1)
var<storage, read_write> work: Work;

@group(2) @binding(2)
var escapes_out: texture_storage_2d<rg32uint, write>;

// Unused if the frame has neither stripes nor shading.
@group(2) @binding(3)
var extra_out: texture_storage_2d<rgba32uint, write>;

// The position of each of a lattice's columns, then rows, if LISTED.
@group(2) @binding(4)
var<uniform> lines: array<vec4f, MOST_LINES / 4u>;

// Indices go through 8x8 tiles so that a group starts on neighbours. They end at
// region_pixels(); those in partial tiles can fall outside the region (in_region).
fn take_pixel() -> u32 {
    return atomicAdd(&work.taken, 1u);
}

fn region_pixels() -> u32 {
    if STRAYS {
        return work.end;
    }
    if LISTED {
        return atomicLoad(&work.listed);
    }
    let tiles = (region.size + 7u) / 8u;
    return 64u * tiles.x * tiles.y;
}

fn pixel_at(index: u32) -> vec2u {
    if STRAYS || LISTED {
        let pixel = work.pixels[select(index, arrayLength(&work.pixels) - 1u - index, STRAYS)];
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
    if LISTED {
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
    if WITHIN {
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
    } else if LISTED {
        // How far it was tested. A point that stopped early is inside for good.
        escape.y = select(0xffffffffu, iterations, iterations >= params.max_iterations);
    }
    textureStore(escapes_out, pixel, vec4u(escape, 0u, 0u));
    if SHADED || STRIPED {
        textureStore(extra_out, pixel, extra);
    }
}
