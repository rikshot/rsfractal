// Colours the escapes that `keep` in pixels.wgsl stored, so changing the palette or light
// doesn't iterate the frame again. Must match `Mandelbrot::colour_escapes` bit for bit.

// `Mandelbrot::palette_map`.
struct PaletteMap {
    // CYCLIC, LINEAR, HISTOGRAM, or else the budget mapping.
    mapping: u32,
    density: f32,
    phase: f32,
    wrap: u32,
    period: u32,
    inverse_period: f32,
}

struct Palette {
    map: PaletteMap,
    // In linear light.
    table: array<vec4f>,
}

@group(0) @binding(1)
var<storage, read> palette: Palette;

@group(0) @binding(2)
// `srgb_encode_table`, four bytes to a word, lowest first.
var<storage, read> srgb_encode: array<u32>;

fn cycle(x: f32) -> f32 {
    if palette.map.wrap == 1u {
        return wrap(x);
    }
    return fold(x);
}

fn palette_position(norm_sq: f32, iterations: u32) -> f32 {
    if palette.map.mapping == LINEAR {
        let along = f32(iterations % palette.map.period + 1u) - escape_fraction(norm_sq);
        return cycle(fma(along, palette.map.inverse_period, palette.map.phase));
    }
    let smoothed = smoothed_count(norm_sq, iterations);
    if palette.map.mapping == CYCLIC {
        return cycle(fma(palette.map.density, log2_(smoothed + 1.0), palette.map.phase));
    }
    if palette.map.mapping == HISTOGRAM {
        return cycle(fma(palette.map.density, histogram_rank(smoothed), palette.map.phase));
    }
    return pow_(smoothed * colour.inverse_max_iterations, colour.exponent * (1.0 / 3.0));
}

// The smoothed count at each rank j / QUANTILES, then the reciprocal of each gap.
@group(0) @binding(5)
var<storage, read> quantiles: array<f32>;

const STEP: f32 = 1.0 / f32(QUANTILES);

// `Quantiles::rank`. QUANTILES must be a power of two.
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
    return fma(along, STEP, f32(j) * STEP);
}

// `linear_to_srgb`, as a unorm value: an sRGB target would round differently.
fn encode(linear: f32) -> f32 {
    let i = u32(round(clamp(linear, 0.0, 1.0) * f32(SRGB_ENCODE_SIZE - 1u)));
    let byte = (srgb_encode[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
    return f32(byte) * (1.0 / 255.0);
}

// `Mandelbrot::sample_lut`.
fn sample_palette(t: f32) -> vec4f {
    return encode_colour(palette_colour(t));
}

// `Mandelbrot::lut_colour`.
fn palette_colour(t: f32) -> vec4f {
    let len = arrayLength(&palette.table);
    let pos = clamp(t * f32(len - 1u), 0.0, f32(len - 1u));
    let index = min(u32(pos), len - 2u);
    let along = pos - f32(index);
    let c0 = palette.table[index];
    return fma(vec4f(along), palette.table[index + 1u] - c0, c0);
}

fn encode_colour(c: vec4f) -> vec4f {
    return vec4f(encode(c.r), encode(c.g), encode(c.b), c.a);
}

// `stripes::blend`.
fn stripe_blend(blend: f32, average: f32, t: f32, wraps: bool) -> f32 {
    if wraps {
        return wrap(fma(blend, average, t));
    }
    return fma(blend, average, fma(-blend, t, t));
}

// `ShadingParams::bits`.
struct Shading {
    mode: u32,
    height: f32,
    light: vec2f,
    inverse_height: f32,
    strength: f32,
    specular: f32,
}

// 1 - 2^(-2d), for d in pixels.
fn distance_shade(log2_distance: f32) -> f32 {
    return 1.0 - exp2_(-2.0 * exp2_(min(log2_distance, 8.0)));
}

// `ShadingParams::lit`: a factor and a highlight to add.
fn relief_light(normal: vec2f) -> vec2f {
    let shading = colour.shading;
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

// `ShadingParams::apply_escape`.
fn shade_colour(plain: vec4f, log2_distance: f32, normal: vec2f) -> vec4f {
    var rgb = plain.rgb;
    if (colour.shading.mode & RELIEF) != 0u {
        let lit = relief_light(normal);
        rgb = fma(rgb, vec3f(lit.x), vec3f(lit.y));
    }
    if (colour.shading.mode & DISTANCE) != 0u {
        rgb = rgb * distance_shade(log2_distance);
    }
    return vec4f(rgb, plain.a);
}

// Must match `ColourUniforms` in renderer.rs.
struct Colour {
    exponent: f32,
    inverse_max_iterations: f32,
    striped: u32,
    blend: f32,
    @align(16) shading: Shading,
}

@group(0) @binding(0)
var<uniform> colour: Colour;

@group(0) @binding(3)
var escapes: texture_2d<u32>;

// Unused if the frame has neither stripes nor shading.
@group(0) @binding(4)
var extras: texture_2d<u32>;

// The column of a lattice nearest to each x, then the row nearest to each y. Starts with
// NO_LATTICE if the planes hold a point per pixel.
@group(0) @binding(6)
var<storage, read> screen: array<u32>;

@fragment
fn fs_colour(@builtin(position) position: vec4f) -> @location(0) vec4f {
    var pixel = vec2u(position.xy);
    if screen[0] != NO_LATTICE {
        pixel = vec2u(screen[pixel.x], screen[textureDimensions(escapes).x + pixel.y]);
    }
    let escape = textureLoad(escapes, pixel, 0).xy;
    if escape.x == NOT_ESCAPED {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let norm = bitcast<f32>(escape.y);
    var t = palette_position(norm, escape.x);
    if colour.striped == 0u && colour.shading.mode == 0u {
        return sample_palette(t);
    }
    let extra = textureLoad(extras, pixel, 0);
    if colour.striped != 0u {
        t = stripe_blend(colour.blend, bitcast<f32>(extra.x), t, palette.map.wrap == 1u);
    }
    if colour.shading.mode != 0u {
        return encode_colour(shade_colour(palette_colour(t), bitcast<f32>(extra.y), bitcast<vec2f>(extra.zw)));
    }
    return sample_palette(t);
}
