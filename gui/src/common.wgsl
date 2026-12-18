// Shared by both fractal shaders. Each is compiled as this file followed by its
// own, so these bindings and helpers mean the same thing in both.

const LN2: f32 = 0.6931471805599453;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4f {
    var positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[vertex_index], 0.0, 1.0);
}

@group(0) @binding(1)
var color_texture: texture_2d<f32>;

@group(0) @binding(2)
var color_sampler: sampler;

// An escaped pixel's colour: its fractional iteration count, normalised by the
// cap and shaped by the exponent, looked up in the palette.
fn color_pixel(norm_sq: f32, iterations: u32, max_iterations: u32, exponent: f32) -> vec4f {
    let zn = log(norm_sq) / 2.0;
    let nu = log(zn / LN2) / LN2;
    let smoothed = max(f32(iterations) + 1.0 - nu, 0.0);
    let s = pow(smoothed / f32(max_iterations), exponent);
    return textureSampleLevel(color_texture, color_sampler, vec2f(s, 0.5), 0.0);
}
