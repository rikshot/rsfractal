// Anti-aliasing's average: each subframe, drawn by a fractal pipeline as a
// frame is, decoded to linear light and added to a running sum per pixel, and
// the mean encoded into the target. rsfractal_mandelbrot::antialias::Accumulator
// operation for operation, so the CPU and the GPU average the same subframes to
// the same bytes: the sums are f32, added in subframe order; the mean is one
// product by the CPU's own `resolve_scale`, rounded ties to even into the CPU's
// encode table. No product here feeds an add, so there is nothing to fuse.

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4f {
    var positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[vertex_index], 0.0, 1.0);
}

struct Accumulation {
    // resolve_scale(samples): the encode table's last index over the count.
    scale: f32,
}

@group(0) @binding(0)
var<uniform> params: Accumulation;

// The subframe, as the fractal pipeline drew it: sRGB bytes in a unorm target.
@group(0) @binding(1)
var subframe: texture_2d<f32>;

// Three channels a pixel, row-major.
@group(0) @binding(2)
var<storage, read_write> sums: array<f32>;

// srgb_decode_table: the linear light of each byte.
@group(0) @binding(3)
var<storage, read> srgb_decode: array<f32>;

// srgb_encode_table, four entries to a word, lowest byte first.
@group(0) @binding(4)
var<storage, read> srgb_encode: array<u32>;

// The subframe's pixel decoded. The texel reads back as its byte over 255,
// rounded, and times 255 rounds back to the byte whatever that rounding was.
fn decoded(pixel: vec2u) -> vec3f {
    let code = vec3u(round(textureLoad(subframe, pixel, 0).rgb * 255.0));
    return vec3f(srgb_decode[code.r], srgb_decode[code.g], srgb_decode[code.b]);
}

// antialias::encode_sum: a channel's sum through the encode table at `scale`,
// as the unorm value the target stores.
fn encode(sum: f32, scale: f32) -> f32 {
    let i = u32(round(clamp(sum * scale, 0.0, 65535.0)));
    let byte = (srgb_encode[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
    return f32(byte) * (1.0 / 255.0);
}

fn resolve(sum: vec3f, scale: f32) -> vec4f {
    return vec4f(encode(sum.r, scale), encode(sum.g, scale), encode(sum.b, scale), 1.0);
}

fn slot(pixel: vec2u) -> u32 {
    return 3u * (pixel.y * textureDimensions(subframe).x + pixel.x);
}

// The first subframe starts the sums, whatever they held: one sample, scale
// resolve_scale(1).
@fragment
fn fs_first(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2u(position.xy);
    let i = slot(pixel);
    let sum = decoded(pixel);
    sums[i] = sum.r;
    sums[i + 1u] = sum.g;
    sums[i + 2u] = sum.b;
    return resolve(sum, 65535.0);
}

@fragment
fn fs_add(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2u(position.xy);
    let i = slot(pixel);
    let sum = vec3f(sums[i], sums[i + 1u], sums[i + 2u]) + decoded(pixel);
    sums[i] = sum.r;
    sums[i + 1u] = sum.g;
    sums[i + 2u] = sum.b;
    return resolve(sum, params.scale);
}
