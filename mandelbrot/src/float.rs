//! The f32 arithmetic the CPU renderers share with the shaders, written so that
//! both sides compute it operation for operation.
//!
//! wgpu compiles shaders under Metal's fast math, which fuses some `a·b + c`
//! into one fma and leaves others, at the compiler's whim, and evaluates `log`,
//! `pow` and division to within a few ulps rather than correctly rounded. Plain
//! arithmetic therefore drifts apart between the two: by an ulp at a time,
//! which near the boundary is enough to tip an escape by hundreds of
//! iterations. What the compiler honours is an explicit `fma`, so every
//! multiply that feeds an add is written as one, here and in the shaders alike,
//! and the transcendentals are built from those rather than taken from either
//! side's library. `common.wgsl` holds the shader half of each function.
//!
//! # The invariant, for anyone editing a loop or a shader
//!
//! The CPU loops (`Mandelbrot::iterate_inner`, `iterate_carrying`, the
//! colouring) and their shader twins (`mandelbrot.wgsl`, `perturbation.wgsl`,
//! `common.wgsl`, `colour.wgsl`) are one computation written twice, and must stay so:
//!
//! - Every multiply whose result is added or subtracted goes into an explicit
//!   [`fma`] / `fma()`, nested the same way on both sides. A plain `a * b + c`
//!   in a shader is fused or not as the compiler likes; `a*b ± c*d` always is.
//! - A plain product may feed a multiply, a comparison, a function argument or
//!   an fma's addend; a plain sum may combine values that are not products.
//! - No plain sum may take another plain sum as an operand: fast math regroups
//!   such a chain as it likes — `(x - e) + bias` came out as `x + (bias - e)`
//!   on the GPU. Fold whole numbers into an exponent ([`log2_offset`]) or an
//!   fma's addend instead.
//! - Nor may a plain product take as an operand a plain product used nowhere
//!   else: `a·(y·f)`, with `y·f` the last step of a Newton reciprocal, came
//!   out as `(a·y)·f`, an ulp apart on a tenth of the inputs. End such a value
//!   with an fma, `y + y·e` rather than `y·(1 + e)`, as the stripes'
//!   reciprocals do ([`crate::stripes`]); a power of two may be multiplied in
//!   anywhere, exactly. Nor take `fma(a, b, -(a·b))`, the rounding error of a
//!   product, for anything but what it is: the compiler may make it zero.
//! - No division, `sqrt`, `log`, `exp` or `pow` from either side's library on
//!   anything that reaches a pixel: the GPU rounds them loosely. Use the
//!   functions here, or hand the shader a value the CPU computed.
//! - Subnormals are zero on the GPU: [`flush`] where the CPU could make one
//!   that matters.
//!
//! `the_gpu_draws_what_the_cpu_draws` in the `gpu` crate's renderer tests holds the two
//! to the bit, and `the_gpu_iterates_what_the_cpu_iterates` the escapes under
//! the colours; `tools/src/bin/accuracy.rs` measures the loops against the
//! truth.

/// `a·b + c`, rounded once, as the shaders' `fma`.
///
/// Fused only where the target has the instruction. wasm32 has no scalar fma,
/// and neither does x86-64 short of the `fma` feature: there `mul_add` is a
/// software routine costing several times the whole iteration, and no GPU
/// renders beside the web build to be matched. Those builds round twice.
#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// `|z|²`, in the one order both renderers evaluate it.
#[inline(always)]
pub fn norm_sq(re: f32, im: f32) -> f32 {
    fma(re, re, im * im)
}

/// A subnormal result as the GPU leaves it: flushed to zero, which Metal does
/// to every subnormal an f32 operation produces.
#[inline(always)]
pub fn flush(v: f32) -> f32 {
    if v.abs() < f32::MIN_POSITIVE { 0.0 } else { v }
}

/// `2^exponent` for `-1022..=1023`. Multiplying by it is exact in f64, so an
/// f32 value rounds once, on the way back — where the shaders' `ldexp` rounds.
#[inline(always)]
pub(crate) fn pow2(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// `v·2^e` for `e` in `-1022..=1023`, as the shaders' `ldexp` gives it: exact,
/// and a subnormal result flushed.
#[inline(always)]
pub(crate) fn ldexp(v: f32, e: i32) -> f32 {
    flush((v as f64 * pow2(e)) as f32)
}

/// `frexp(v).exp`: the `e` with `v = f·2^e`, `f` in `[½, 1)`, for a positive
/// normal `v`; -126 for zero and for a subnormal, which the GPU holds as zero.
/// Read from the bits, as the shaders read it, rather than through a `log2`
/// the GPU does not round the same way.
#[inline(always)]
pub(crate) fn frexp_exponent(v: f32) -> i32 {
    ((v.to_bits() >> 23) & 0xFF) as i32 - 126
}

/// The larger magnitude of the two parts, for deciding a scale: exact, on
/// both sides, where `|w|²` rounds.
#[inline(always)]
pub(crate) fn chebyshev(re: f32, im: f32) -> f32 {
    re.abs().max(im.abs())
}

/// `a·b` for complex f32, nested as the shaders nest it, with every result
/// flushed as the GPU would.
#[inline(always)]
pub(crate) fn cmul_flushed(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [
        flush(fma(a[0], b[0], -flush(a[1] * b[1]))),
        flush(fma(a[0], b[1], flush(a[1] * b[0]))),
    ]
}

/// `log2(x)` for positive `x`, within an ulp or two: the exponent from the
/// bits, and the mantissa, brought into `[√½, √2)`, through Cephes' `logf`
/// polynomial. Anything below the smallest normal counts as it, and so does
/// zero, so the result is always finite.
pub fn log2(x: f32) -> f32 {
    log2_offset(x, 0)
}

/// `log2(x) + offset`, the whole number added to the exponent before its one
/// rounding: a sum the shader compiler cannot regroup, where a plain `+`
/// after the logarithm it can.
pub fn log2_offset(x: f32, offset: i32) -> f32 {
    let bits = x.max(f32::MIN_POSITIVE).to_bits();
    let mut exponent = (bits >> 23) as i32 - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5;
        exponent += 1;
    }
    let t = m - 1.0;
    let mut p = 7.037_683_6e-2;
    for c in LOG_POLYNOMIAL {
        p = fma(p, t, c);
    }
    let t2 = t * t;
    // ln(1 + t) = t - t²/2 + t³·p(t)
    let ln = fma(t2 * t, p, fma(-0.5, t2, t));
    fma(ln, std::f32::consts::LOG2_E, (exponent + offset) as f32)
}

/// Cephes `logf`'s coefficients after the leading one, highest first.
const LOG_POLYNOMIAL: [f32; 8] = [
    -1.151_461e-1,
    1.167_699_9e-1,
    -1.242_014_1e-1,
    1.424_932_3e-1,
    -1.666_805_8e-1,
    2.000_071_5e-1,
    -2.499_999_4e-1,
    3.333_333e-1,
];

/// `2^y`, within an ulp or two, for any `y`: the integer part into the
/// exponent, the fraction through Cephes' `exp2f` polynomial on `[-½, ½]`.
/// Saturates at zero and at `2^127` rather than reaching infinity or the
/// subnormals the GPU would flush.
pub fn exp2(y: f32) -> f32 {
    let y = y.clamp(-126.0, 127.0);
    let whole = y.round_ties_even();
    let f = y - whole;
    let mut p = 1.535_336_9e-4;
    for c in EXP2_POLYNOMIAL {
        p = fma(p, f, c);
    }
    let scale = f32::from_bits(((whole as i32 + 127) as u32) << 23);
    flush(fma(p, f, 1.0) * scale)
}

/// Cephes `exp2f`'s coefficients after the leading one, highest first: `2^f`
/// is `1 + f·p(f)`.
const EXP2_POLYNOMIAL: [f32; 5] = [
    1.339_887_4e-3,
    9.618_437e-3,
    5.550_332_5e-2,
    2.402_264_7e-1,
    6.931_472e-1,
];

/// `x^e` for `x ≥ 0`, as `2^(e·log2 x)`; exactly `x` for `e = 1`, the usual
/// case, and zero for a zero `x`.
pub fn pow(x: f32, e: f32) -> f32 {
    if e == 1.0 {
        x
    } else if x <= 0.0 {
        0.0
    } else {
        exp2(e * log2(x))
    }
}

/// `log2(log2 |z|)` of an escape at `|z|² = norm_sq`: what a smoothed count
/// takes off `n + 1`.
pub(crate) fn escape_fraction(norm_sq: f32) -> f32 {
    log2(0.5 * log2(norm_sq))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;

    /// Distance in ulps of `got` from the exact `want`.
    fn ulps(got: f32, want: f64) -> f64 {
        let rounded = want as f32;
        let ulp = (f32::from_bits(rounded.abs().to_bits() + 1) - rounded.abs()) as f64;
        (got as f64 - want).abs() / ulp
    }

    fn samples() -> impl Iterator<Item = f32> {
        let mut random = Random::new();
        std::iter::repeat_with(move || random.any_f32())
            .filter(|x| x.is_normal())
            .take(200_000)
    }

    #[test]
    fn log2_is_within_two_ulps_across_the_range() {
        let worst = samples()
            .filter(|x| (*x - 1.0).abs() > 1e-3)
            .map(|x| ulps(log2(x), (x as f64).log2()))
            .fold(0.0, f64::max);
        assert!(worst < 2.0, "{worst} ulps");
        // Near 1 the answer is tiny, and the error is measured against it.
        for x in [1.0f32, 1.0 + f32::EPSILON, 1.0 - f32::EPSILON / 2.0, 1.0001, 0.9999] {
            assert!((log2(x) as f64 - (x as f64).log2()).abs() < 1e-7, "{x}");
        }
        assert_eq!(log2(1.0), 0.0);
        assert_eq!(log2(8.0), 3.0);
        // Below the normals, and at zero, it holds at the smallest normal.
        assert_eq!(log2(0.0), -126.0);
        assert_eq!(log2(1e-40), -126.0);
    }

    #[test]
    fn exp2_is_within_two_ulps_and_saturates() {
        let worst = samples()
            .map(|x| (x % 250.0) - 125.0)
            .map(|y| ulps(exp2(y), (y as f64).exp2()))
            .fold(0.0, f64::max);
        assert!(worst < 2.0, "{worst} ulps");
        assert_eq!(exp2(0.0), 1.0);
        assert_eq!(exp2(-3.0), 0.125);
        assert_eq!(exp2(-1000.0), 2f32.powi(-126));
        assert_eq!(exp2(1000.0), 2f32.powi(127));
    }

    #[test]
    fn pow_matches_the_library_closely() {
        for x in [1e-6f32, 0.01, 0.3, 0.5, 0.99, 1.0] {
            for e in [0.5f32, 0.7, 1.3, 2.0] {
                let want = (x as f64).powf(e as f64);
                assert!(((pow(x, e) as f64 - want) / want).abs() < 1e-6, "{x}^{e}");
            }
        }
        assert_eq!(pow(0.37, 1.0), 0.37);
        assert_eq!(pow(0.0, 0.7), 0.0);
    }

    #[test]
    fn flush_zeroes_subnormals_only() {
        assert_eq!(flush(1e-40), 0.0);
        assert_eq!(flush(-1e-40), 0.0);
        assert_eq!(flush(0.0), 0.0);
        assert_eq!(flush(f32::MIN_POSITIVE), f32::MIN_POSITIVE);
        assert_eq!(flush(-2.5), -2.5);
    }
}
