// Blackens the pixels that a frame's anti-aliasing subframes leave out, and lists the tiles with
// the rest (TILES in pixels.wgsl). Which ones must match `antialias::Solid`.

@group(0) @binding(0)
var plain: texture_2d<f32>;

// Must match `Work` in pixels.wgsl.
struct Work {
    taken: u32,
    listed: atomic<u32>,
    strays: u32,
    end: u32,
    pixels: array<u32>,
}

@group(0) @binding(1)
var<storage, read_write> work: Work;

// The subframes'.
@group(0) @binding(2)
var escapes_out: texture_storage_2d<rg32uint, write>;

// A tile's pixels and those around it, each way.
const ACROSS: u32 = 8u + 2u * SOLID_MARGIN;

@compute @workgroup_size(8, 8)
fn solid(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(plain);
    let origin = 8u * id.xy;
    if any(origin >= size) {
        return;
    }
    // Of each row, the pixels that are black as far as the margin reaches along it.
    var rows: array<u32, ACROSS>;
    for (var y = 0u; y < ACROSS; y++) {
        var black = 0u;
        for (var x = 0u; x < ACROSS; x++) {
            let at = vec2i(origin + vec2u(x, y)) - i32(SOLID_MARGIN);
            let colour = textureLoad(plain, clamp(at, vec2i(0), vec2i(size) - 1), 0).rgb;
            black |= u32(all(colour == vec3f(0.0))) << x;
        }
        var along = black;
        for (var i = 1u; i <= 2u * SOLID_MARGIN; i++) {
            along &= black >> i;
        }
        rows[y] = along;
    }
    // A bit for each pixel to iterate, row by row.
    var open = vec2u(0u);
    for (var y = 0u; y < 8u; y++) {
        var row = rows[y];
        for (var i = 1u; i <= 2u * SOLID_MARGIN; i++) {
            row &= rows[y + i];
        }
        for (var x = 0u; x < 8u; x++) {
            let pixel = origin + vec2u(x, y);
            if any(pixel >= size) {
                continue;
            }
            if ((row >> x) & 1u) == 1u {
                textureStore(escapes_out, pixel, vec4u(NOT_ESCAPED, 0u, 0u, 0u));
            } else {
                open[y / 4u] |= 1u << (8u * (y % 4u) + x);
            }
        }
    }
    if any(open != vec2u(0u)) {
        let at = LISTED_TILE * atomicAdd(&work.listed, 1u);
        work.pixels[at] = id.x | (id.y << 16u);
        work.pixels[at + 1u] = open.x;
        work.pixels[at + 2u] = open.y;
    }
}
