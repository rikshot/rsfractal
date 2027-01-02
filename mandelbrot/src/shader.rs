//! The numbers that the shaders share with this crate.

use crate::antialias::SOLID_MARGIN;
use crate::black::{self, Tile};
use crate::cells::UNIT;
use crate::histogram::{BINS, QUANTILES};
use crate::jumps::{
    ESCAPES, JUMP_TERMS, LEAST_SQ, LEAST_START_SQ, PATIENCE, PRECISE, REBASED, RUNGS, S, S_INVERSE, SCALE, STEP_BITS,
    WIDEST_RUNG,
};
use crate::ladder::{MOST_RUNGS, SMALLEST};
use crate::mandelbrot::{Mapping, NOT_ESCAPED};
use crate::perturbation::{
    CONTRACTION_BITS, CONTRACTION_START, DELTA_C_CEILING, NO_PEAK, OUT_OF_RANGE, PIN_BITS, PIN_BITS_ALONE, PINNED,
    PINNED_BAILOUT, PINNED_LEAST, PINNED_LEAST_ALONE, TINY,
};
use crate::returns::{BAILOUT, MOST, RADII, USED};
use crate::series::{TERMS, TILE};
use crate::shading::ShadingParams;
use crate::srgb::SRGB_ENCODE_SIZE;
use crate::stripes::{STRIPE_RUNS, STRIPE_TERMS, TERM_FLOOR};

/// Their declarations in WGSL.
pub fn constants() -> String {
    let unsigned = [
        ("NOT_ESCAPED", NOT_ESCAPED),
        ("SOLID_MARGIN", SOLID_MARGIN as u32),
        ("TERMS", TERMS as u32),
        ("STRIPE_RUNS", STRIPE_RUNS as u32),
        ("STRIPE_TERMS", STRIPE_TERMS as u32),
        ("BINS", BINS as u32),
        ("QUANTILES", QUANTILES as u32),
        ("SRGB_ENCODE_SIZE", SRGB_ENCODE_SIZE as u32),
        ("CONTRACTION_START", CONTRACTION_START as u32),
        ("JUMP_TERMS", JUMP_TERMS as u32),
        ("RUNGS", RUNGS as u32),
        ("STEP_BITS", STEP_BITS),
        ("ESCAPES", ESCAPES),
        ("SCALE", SCALE),
        ("MOST_RUNGS", MOST_RUNGS as u32),
        ("MOST", MOST as u32),
        ("BLACK_TEXELS", size_of::<Tile>() as u32 / 16),
        ("CYCLIC", Mapping::Cyclic as u32),
        ("LINEAR", Mapping::Linear as u32),
        ("HISTOGRAM", Mapping::Histogram as u32),
        ("DISTANCE", ShadingParams::DISTANCE),
        ("RELIEF", ShadingParams::RELIEF),
    ];
    let signed = [
        ("UNIT", UNIT),
        ("CEILING", DELTA_C_CEILING),
        ("PINNED", PINNED),
        ("PIN_BITS", PIN_BITS),
        ("PIN_BITS_ALONE", PIN_BITS_ALONE),
        ("CONTRACTION_BITS", CONTRACTION_BITS),
        ("NO_PEAK", NO_PEAK),
        ("WIDEST_RUNG", WIDEST_RUNG),
        ("SMALLEST", SMALLEST),
        ("REBASED", REBASED),
        ("PATIENCE", PATIENCE),
        ("PRECISE", PRECISE),
    ];
    let real = [
        ("TILE", TILE as f32),
        ("BLACK_TILE", black::TILE as f32),
        ("TINY", TINY),
        ("OUT_OF_RANGE", OUT_OF_RANGE),
        ("PINNED_LEAST", PINNED_LEAST),
        ("PINNED_LEAST_ALONE", PINNED_LEAST_ALONE),
        ("PINNED_BAILOUT", PINNED_BAILOUT),
        ("S", S),
        ("S_INVERSE", S_INVERSE),
        ("S_SQ", S * S),
        ("LEAST_SQ", LEAST_SQ),
        ("LEAST_START_SQ", LEAST_START_SQ),
        ("STRIPE_TERM_FLOOR", TERM_FLOOR),
        ("BAILOUT", BAILOUT),
        ("USED", USED),
    ];
    // As f64, or a shader compiler that reads them as one could round twice.
    let [a, b, c, d] = RADII.map(f64::from);
    unsigned
        .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
        .concat()
        + &signed
            .map(|(name, value)| format!("const {name}: i32 = {value};\n"))
            .concat()
        + &real
            .map(|(name, value)| format!("const {name}: f32 = {:?};\n", f64::from(value)))
            .concat()
        + &format!("const RADII: vec4f = vec4f({a:?}, {b:?}, {c:?}, {d:?});\n")
}
