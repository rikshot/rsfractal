// The colour pass: each pixel's escape, as an iteration pipeline left it in
// the planes (Planes in common.wgsl), coloured as Mandelbrot::colour_escapes
// colours it -- the palette position, the stripes blended in, the table
// sampled, the shading, the encode -- operation for operation, under the same
// rules as the loops (common.wgsl, and mandelbrot/src/float.rs). Compiled as
// common.wgsl, no_stripes.wgsl and this. Kept apart from the loops so that
// what changes only the colours -- the palette, its mapping, the phase, the
// exponent, the light, the stripes' blend -- redraws the frame from the
// planes without iterating it again.

// How an escape count finds its place along the table: Mandelbrot::palette_map,
// the mapping and the cyclic ones' parameters. The budget's two come in the
// pass's own uniforms. Eight words: the table starts at the next multiple of
// 16 bytes.
struct PaletteMap {
    // Mapping's discriminant: 0 across the budget, 1 cyclic by the octave, 2
    // cyclic by the count, 3 by the rank in the frame's histogram.
    mapping: u32,
    density: f32,
    phase: f32,
    // 1 where the palette's end meets its start: Mandelbrot::wraps.
    wrap: u32,
    // The linear mapping's iterations per cycle, and its reciprocal as the CPU
    // rounds it.
    period: u32,
    inverse_period: f32,
}

struct Palette {
    map: PaletteMap,
    // The palette in linear light, as Mandelbrot::build_smooth_lut makes it.
    table: array<vec4f>,
}

@group(0) @binding(1)
var<storage, read> palette: Palette;

// srgb_encode_table, four entries to a word, lowest byte first.
@group(0) @binding(2)
var<storage, read> srgb_encode: array<u32>;

// Mandelbrot::cycle: a cyclic mapping's position onto the table, round a
// palette whose end meets its start and there and back on any other. For any
// colouring that finds its own place along the palette.
fn cycle(x: f32) -> f32 {
    if palette.map.wrap == 1u {
        return wrap(x);
    }
    return fold(x);
}

// Mandelbrot::palette_position: where an escaped pixel samples the palette, as
// the palette coordinate t. Its fractional iteration count, n + 1 -
// log2(log2 |z|); by the budget, normalised by the cap, shaped by the exponent,
// and the cube root of that, in one pow; cyclic, its octave scaled by the
// density, turned by the phase and cycled; linear, the count modulo the period
// and its fraction apart, over the period, turned and cycled.
fn palette_position(norm_sq: f32, iterations: u32, inverse_max_iterations: f32, exponent: f32) -> f32 {
    let nu = log2_(0.5 * log2_(norm_sq));
    if palette.map.mapping == 2u {
        let along = f32(iterations % palette.map.period + 1u) - nu;
        return cycle(fma(along, palette.map.inverse_period, palette.map.phase));
    }
    let smoothed = max(f32(iterations) + 1.0 - nu, 0.0);
    if palette.map.mapping == 1u {
        return cycle(fma(palette.map.density, log2_(smoothed + 1.0), palette.map.phase));
    }
    if palette.map.mapping == 3u {
        return cycle(fma(palette.map.density, histogram_rank(smoothed), palette.map.phase));
    }
    return pow_(smoothed * inverse_max_iterations, exponent * (1.0 / 3.0));
}

// Quantiles in mandelbrot/src/histogram.rs, as the CPU worked it out from the
// frame's counts: the smoothed count at each rank j / QUANTILES, then the
// reciprocal of each gap. Read by the histogram mapping alone.
@group(0) @binding(5)
var<storage, read> quantiles: array<f32>;

const QUANTILES: u32 = 1024u;

// Quantiles::rank: where mu falls in the table, from 0 to 1, the table
// searched for the last value not above it and the gap to the next
// interpolated. Ten halvings of the table, a bounded loop.
fn histogram_rank(mu: f32) -> f32 {
    if mu <= quantiles[0] {
        return 0.0;
    }
    if mu >= quantiles[QUANTILES] {
        return 1.0;
    }
    var j = 0u;
    for (var step = QUANTILES / 2u; step > 0u; step >>= 1u) {
        if quantiles[j + step] <= mu {
            j += step;
        }
    }
    let along = min((mu - quantiles[j]) * quantiles[QUANTILES + 1u + j], 1.0);
    return fma(along, 1.0 / 1024.0, f32(j) * (1.0 / 1024.0));
}

// linear_to_srgb: a channel through the CPU's table, returned as the unorm
// value the target stores. The target is not sRGB: its hardware encode would
// round differently.
fn encode(linear: f32) -> f32 {
    let i = u32(round(clamp(linear, 0.0, 1.0) * 65535.0));
    let byte = (srgb_encode[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
    return f32(byte) * (1.0 / 255.0);
}

// Mandelbrot::sample_lut: the colour at palette coordinate t, the table
// interpolated, entry i at t = i / (len - 1), in linear light, then encoded.
fn sample_palette(t: f32) -> vec4f {
    return encode_colour(palette_colour(t));
}

// sample_palette's colour before it is encoded, in linear light:
// Mandelbrot::lut_colour.
fn palette_colour(t: f32) -> vec4f {
    let len = arrayLength(&palette.table);
    let pos = clamp(t * f32(len - 1u), 0.0, f32(len - 1u));
    let index = min(u32(pos), len - 2u);
    let along = pos - f32(index);
    let c0 = palette.table[index];
    return fma(vec4f(along), palette.table[index + 1u] - c0, c0);
}

// Mandelbrot::encode: a linear colour as the bytes the target stores.
fn encode_colour(c: vec4f) -> vec4f {
    return vec4f(encode(c.r), encode(c.g), encode(c.b), c.a);
}

// stripes::blend: the stripe average's share of the count's position t, round
// a palette that wraps, along any other.
fn stripe_blend(blend: f32, average: f32, t: f32, wraps: bool) -> f32 {
    if wraps {
        return wrap(fma(blend, average, t));
    }
    return fma(blend, average, fma(-blend, t, t));
}

// ShadingParams: how a frame shades on top of the palette, as its bits lay
// it out. The loops took its scale and bias; here they are zero.
struct Shading {
    // Bit 0 darkens by the distance estimate, bit 1 lights the relief.
    mode: u32,
    scale: i32,
    // The light's direction in the plane, and its height.
    light: vec2f,
    height: f32,
    inverse_height: f32,
    strength: f32,
    specular: f32,
    bias: f32,
}

// shading::distance_shade: 1 - 2^(-2d) for a distance of d pixels.
fn distance_shade(log2_distance: f32) -> f32 {
    return 1.0 - exp2_(-2.0 * exp2_(min(log2_distance, 8.0)));
}

// ShadingParams::lit: the colour's factor and the highlight, from the
// relief's normal (relief_normal in common.wgsl), lit from the light.
fn relief_light(normal: vec2f, shading: Shading) -> vec2f {
    var towards = shading.height;
    if any(normal != vec2f(0.0, 0.0)) {
        towards = fma(normal.x, shading.light.x, fma(normal.y, shading.light.y, shading.height));
    }
    let lit = max(towards * shading.inverse_height, 0.0);
    let lit2 = lit * lit;
    let lit8 = (lit2 * lit2) * (lit2 * lit2);
    let lit32 = (lit8 * lit8) * (lit8 * lit8);
    return vec2f(fma(shading.strength, lit, 1.0 - shading.strength), shading.specular * lit32);
}

// ShadingParams::apply_escape: the palette's colour lit as a relief, then
// darkened by its distance from the set.
fn shade_colour(colour: vec4f, log2_distance: f32, normal: vec2f, shading: Shading) -> vec4f {
    var rgb = colour.rgb;
    if (shading.mode & 2u) != 0u {
        let lit = relief_light(normal, shading);
        rgb = fma(rgb, vec3f(lit.x), vec3f(lit.y));
    }
    if (shading.mode & 1u) != 0u {
        rgb = rgb * distance_shade(log2_distance);
    }
    return vec4f(rgb, colour.a);
}

// ColourUniforms in renderer.rs: what colours a frame beyond the palette.
struct Colour {
    // The budget mapping's exponent and 1 / max_iterations.
    exponent: f32,
    inverse_max_iterations: f32,
    // Nonzero where the extra plane holds a stripe average to blend in, by
    // this much.
    striped: u32,
    blend: f32,
    @align(16) shading: Shading,
}

@group(0) @binding(0)
var<uniform> colour: Colour;

@group(0) @binding(3)
var escapes: texture_2d<u32>;

// The extra plane where the frame stripes or shades; a texel of zeros, never
// read, where it does neither.
@group(0) @binding(4)
var extras: texture_2d<u32>;

// Mandelbrot::colour_escape: a pixel's colour from its planes.
fn colour_at(pixel: vec2u) -> vec4f {
    let escape = textureLoad(escapes, pixel, 0).xy;
    if escape.x == NOT_ESCAPED {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let norm = bitcast<f32>(escape.y);
    var t = palette_position(norm, escape.x, colour.inverse_max_iterations, colour.exponent);
    if colour.striped == 0u && colour.shading.mode == 0u {
        return sample_palette(t);
    }
    let extra = textureLoad(extras, pixel, 0);
    if colour.striped != 0u {
        t = stripe_blend(colour.blend, bitcast<f32>(extra.x), t, palette.map.wrap == 1u);
    }
    if colour.shading.mode != 0u {
        return encode_colour(shade_colour(palette_colour(t), bitcast<f32>(extra.y), bitcast<vec2f>(extra.zw), colour.shading));
    }
    return sample_palette(t);
}

@fragment
fn fs_colour(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return colour_at(vec2u(position.xy));
}
