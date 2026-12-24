@group(0) @binding(0)
var src_texture: texture_2d<f32>;

@group(0) @binding(1)
var src_sampler: sampler;

// For sRGB targets, which encode on write.
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    return textureSample(src_texture, src_sampler, in.uv);
}

// For linear targets, such as egui's.
@fragment
fn fs_encode(in: VertexOutput) -> @location(0) vec4f {
    let c = textureSample(src_texture, src_sampler, in.uv);
    let encoded = select(1.055 * pow(c.rgb, vec3f(1.0 / 2.4)) - 0.055, 12.92 * c.rgb, c.rgb <= vec3f(0.0031308));
    return vec4f(encoded, c.a);
}
