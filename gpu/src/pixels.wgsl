// Shares a frame's pixels among the invocations of either fractal shader. Each takes another
// when it finishes one, since a slow pixel would otherwise hold up its whole SIMD group.

// Whether to track dz/dc.
override SHADED: bool;

// Whether to sum the stripe average.
override STRIPED: bool;

struct Region {
    origin: vec2u,
    size: vec2u,
}

@group(2) @binding(0)
var<uniform> region: Region;

// Must be zeroed before each pass.
@group(2) @binding(1)
var<storage, read_write> taken: atomic<u32>;

@group(2) @binding(2)
var escapes_out: texture_storage_2d<rg32uint, write>;

// Unused if the frame has neither stripes nor shading.
@group(2) @binding(3)
var extra_out: texture_storage_2d<rgba32uint, write>;

// Indices go through 8x8 tiles so that a group starts on neighbours. They end at
// region_pixels(); those in partial tiles can fall outside the region (in_region).
fn take_pixel() -> u32 {
    return atomicAdd(&taken, 1u);
}

fn region_pixels() -> u32 {
    let tiles = (region.size + 7u) / 8u;
    return 64u * tiles.x * tiles.y;
}

fn pixel_at(index: u32) -> vec2u {
    let across = (region.size.x + 7u) / 8u;
    let tile = index / 64u;
    let within = index % 64u;
    return region.origin + 8u * vec2u(tile % across, tile / across) + vec2u(within % 8u, within / 8u);
}

fn in_region(pixel: vec2u) -> bool {
    return all(pixel - region.origin < region.size);
}

fn centre_of(pixel: vec2u) -> vec2f {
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
    stripes: Stripes,
    sums: StripeSum,
    d: Dzdc,
    distance: Distance,
) {
    var escape = vec2u(NOT_ESCAPED, 0u);
    var extra = vec4u(0u);
    if escaped {
        escape = vec2u(iterations, bitcast<u32>(norm_sq));
        if STRIPED {
            extra.x = plane_bits(stripe_average(stripes, sums, norm_sq));
        }
        if SHADED {
            let normal = relief_normal(z, d);
            extra.y = plane_bits(distance_log2(norm_sq, d, distance));
            extra.z = plane_bits(normal.x);
            extra.w = plane_bits(normal.y);
        }
    }
    textureStore(escapes_out, pixel, vec4u(escape, 0u, 0u));
    if SHADED || STRIPED {
        textureStore(extra_out, pixel, extra);
    }
}
