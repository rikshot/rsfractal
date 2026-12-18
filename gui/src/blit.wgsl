struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    let p = positions[vertex_index];
    var out: VertexOutput;
    out.position = vec4f(p, 0.0, 1.0);
    out.uv = (p + 1.0) * 0.5;
    out.uv.y = 1.0 - out.uv.y;
    return out;
}

@group(0) @binding(0)
var src_texture: texture_2d<f32>;

@group(0) @binding(1)
var src_sampler: sampler;

// For an sRGB surface, which encodes on the way out by itself.
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    return textureSample(src_texture, src_sampler, in.uv);
}

// For a linear surface, which is what egui draws into: the fractal is sampled
// in linear light from its sRGB texture, so it is encoded here instead.
@fragment
fn fs_encode(in: VertexOutput) -> @location(0) vec4f {
    let c = textureSample(src_texture, src_sampler, in.uv);
    let encoded = select(1.055 * pow(c.rgb, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c.rgb, c.rgb <= vec3f(0.0031308));
    return vec4f(encoded, c.a);
}
