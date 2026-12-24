// The anti-aliasing average, in linear light. Must match `antialias::Accumulator` bit for bit.

struct Accumulation {
    // `resolve_scale(samples)`.
    scale: f32,
}

const ENCODE_LAST: f32 = f32(SRGB_ENCODE_SIZE - 1u);

@group(0) @binding(0)
var<uniform> params: Accumulation;

@group(0) @binding(1)
var subframe: texture_2d<f32>;

@group(0) @binding(2)
// Three channels per pixel, row-major.
var<storage, read_write> sums: array<f32>;

@group(0) @binding(3)
var<storage, read> srgb_decode: array<f32>;

@group(0) @binding(4)
// `srgb_encode_table`, four bytes to a word, lowest first.
var<storage, read> srgb_encode: array<u32>;

fn decoded(pixel: vec2u) -> vec3f {
    let code = vec3u(round(textureLoad(subframe, pixel, 0).rgb * 255.0));
    return vec3f(srgb_decode[code.r], srgb_decode[code.g], srgb_decode[code.b]);
}

// As a unorm value.
fn encode(sum: f32, scale: f32) -> f32 {
    let i = u32(round(clamp(sum * scale, 0.0, ENCODE_LAST)));
    let byte = (srgb_encode[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
    return f32(byte) * (1.0 / 255.0);
}

fn resolve(sum: vec3f, scale: f32) -> vec4f {
    return vec4f(encode(sum.r, scale), encode(sum.g, scale), encode(sum.b, scale), 1.0);
}

fn slot(pixel: vec2u) -> u32 {
    return 3u * (pixel.y * textureDimensions(subframe).x + pixel.x);
}

@fragment
fn fs_first(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2u(position.xy);
    let i = slot(pixel);
    let sum = decoded(pixel);
    sums[i] = sum.r;
    sums[i + 1u] = sum.g;
    sums[i + 2u] = sum.b;
    return resolve(sum, ENCODE_LAST);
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
