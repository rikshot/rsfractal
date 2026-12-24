// Copies the points a lattice keeps from the last frame, and lists the rest for the fractal
// shaders to iterate (LISTED in pixels.wgsl).

// Must match `Carry` in lattice.rs.
struct Carry {
    // The lattice's columns and rows.
    size: vec2u,
    budget: u32,
    // log2 of how much larger a pixel was.
    zoom: f32,
    seed: u32,
}

@group(0) @binding(0)
var<uniform> carry: Carry;

// Where each column, then each row, was in the last frame's lattice, or NEW_LINE.
@group(0) @binding(1)
var<storage, read> lines_from: array<u32>;

@group(0) @binding(2)
var old_escapes: texture_2d<u32>;

@group(0) @binding(3)
var old_extra: texture_2d<u32>;

@group(0) @binding(4)
var escapes_out: texture_storage_2d<rg32uint, write>;

@group(0) @binding(5)
var extra_out: texture_storage_2d<rgba32uint, write>;

// Must match `Work` in pixels.wgsl.
struct Work {
    taken: u32,
    listed: atomic<u32>,
    strays: u32,
    end: u32,
    pixels: array<u32>,
}

@group(0) @binding(6)
var<storage, read_write> work: Work;

const NEW_LINE: u32 = 0xffffffffu;

fn list(cell: vec2u) {
    work.pixels[atomicAdd(&work.listed, 1u)] = cell.x | (cell.y << 16u);
}

// Points that reached an older, smaller budget may escape under this one. Retests an eighth of
// them per frame, because they are the slowest.
fn retests(cell: vec2u, reached: u32) -> bool {
    let mixed = (cell.x * 0x9E3779B1u) ^ (cell.y * 0x85EBCA6Bu) ^ (carry.seed * 0xC2B2AE35u);
    return reached < carry.budget && (mixed >> 29u) == 0u;
}

@compute @workgroup_size(8, 8)
fn carry_over(@builtin(global_invocation_id) id: vec3u) {
    let cell = id.xy;
    if any(cell >= carry.size) {
        return;
    }
    let source = vec2u(lines_from[cell.x], lines_from[carry.size.x + cell.y]);
    if any(source == vec2u(NEW_LINE)) {
        list(cell);
        return;
    }
    let escape = textureLoad(old_escapes, source, 0).xy;
    if escape.x == NOT_ESCAPED && retests(cell, escape.y) {
        list(cell);
        return;
    }
    textureStore(escapes_out, cell, vec4u(escape, 0u, 0u));
    if textureDimensions(old_extra).x > 1u {
        var extra = textureLoad(old_extra, source, 0);
        // The distance is in pixels.
        extra.y = bitcast<u32>(bitcast<f32>(extra.y) + carry.zoom);
        textureStore(extra_out, cell, extra);
    }
}
