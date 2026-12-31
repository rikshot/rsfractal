//! f32 arithmetic that must match the shaders (`common.wgsl`) bit for bit.
//!
//! Metal's fast math fuses and regroups plain expressions and flushes subnormals.
//! So in the loops and the colouring, on both sides: put every product that is
//! added to something in an explicit [`fma`], don't chain plain sums or products,
//! use the functions here instead of division, `sqrt`, `log`, `exp` or `pow`, and
//! [`flush`] results that may be subnormal.

/// Rounds twice on targets without an fma instruction, wasm32 included, where
/// `mul_add` is a slow software routine. Those don't match the GPU exactly.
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

#[inline(always)]
pub(crate) fn norm_sq(re: f32, im: f32) -> f32 {
    fma(re, re, im * im)
}

/// Zeroes subnormals, as Metal does.
#[inline(always)]
pub(crate) fn flush(v: f32) -> f32 {
    if v.abs() < f32::MIN_POSITIVE { 0.0 } else { v }
}

/// `2^exponent`, for `-1022..=1023`.
#[inline(always)]
pub(crate) fn pow2(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

/// `2^exponent`, for `-126..=127`. Zero for `-127`.
#[inline(always)]
pub(crate) fn pow2_f32(exponent: i32) -> f32 {
    f32::from_bits(((exponent + 127) as u32) << 23)
}

/// `floor(log2 |v|)`; -1023 for zero and subnormals.
#[inline(always)]
pub(crate) fn exponent_f64(v: f64) -> i32 {
    ((v.to_bits() >> 52) & 0x7FF) as i32 - 1023
}

/// `v·2^e` for `e ≤ 127`, with a subnormal result flushed. Zero for `e < -126`, like `pow2` in `common.wgsl`.
#[inline(always)]
pub(crate) fn ldexp(v: f32, e: i32) -> f32 {
    flush(v * pow2_f32(e.max(-127)))
}

/// The `e` in `v = f·2^e`, `f` in `[½, 1)`, for positive `v`; -126 for zero and subnormals.
#[inline(always)]
pub(crate) fn frexp_exponent(v: f32) -> i32 {
    ((v.to_bits() >> 23) & 0xFF) as i32 - 126
}

#[inline(always)]
pub(crate) fn chebyshev(re: f32, im: f32) -> f32 {
    re.abs().max(im.abs())
}

/// The [`frexp_exponent`] of the larger part of `v·2^e`; `None` for zero.
#[inline(always)]
pub(crate) fn scale_of(v: [f32; 2], e: i32) -> Option<i32> {
    let largest = chebyshev(v[0], v[1]);
    (largest > 0.0).then(|| frexp_exponent(largest) + e)
}

#[inline(always)]
pub(crate) fn cmul(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [fma(a[0], b[0], -(a[1] * b[1])), fma(a[0], b[1], a[1] * b[0])]
}

#[inline(always)]
pub(crate) fn cmul_flushed(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [
        flush(fma(a[0], b[0], -flush(a[1] * b[1]))),
        flush(fma(a[0], b[1], flush(a[1] * b[0]))),
    ]
}

/// `c0 + u·c1`
#[inline(always)]
pub(crate) fn along(u: [f32; 2], c1: [f32; 2], c0: [f32; 2]) -> [f32; 2] {
    [
        flush(fma(u[0], c1[0], fma(-u[1], c1[1], c0[0]))),
        flush(fma(u[0], c1[1], fma(u[1], c1[0], c0[1]))),
    ]
}

/// `Σ termsⱼ·u^j`, from `j = 0`.
#[inline(always)]
pub(crate) fn horner<const N: usize>(terms: &[[f32; 2]; N], u: [f32; 2]) -> [f32; 2] {
    let mut sum = terms[N - 1];
    // Not a `fold`, which gives slower code.
    for term in terms[..N - 1].iter().rev() {
        sum = along(u, sum, *term);
    }
    sum
}

/// `1/x` for a positive normal `x`, to about 1e-7, by Newton's method. Ends in an
/// fma so that the shader compiler can't regroup it with a product the caller
/// takes. `stripe_recip` in `common.wgsl`.
pub(crate) fn recip(x: f32) -> f32 {
    let mut y = f32::from_bits(0x7EF3_11C7 - x.to_bits());
    for _ in 0..3 {
        y = fma(y, fma(-x, y, 1.0), y);
    }
    y
}

/// From Cephes' `logf`. Zero and subnormals give -126.
pub fn log2(x: f32) -> f32 {
    log2_offset(x, 0)
}

/// `log2(x) + offset`, with the offset added to the exponent so that the shader
/// compiler can't regroup the sum.
pub(crate) fn log2_offset(x: f32, offset: i32) -> f32 {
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

/// Cephes `logf`, highest first, without the leading coefficient.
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

/// From Cephes' `exp2f`. Clamps `y` to `-126..=127`.
pub(crate) fn exp2(y: f32) -> f32 {
    let y = y.clamp(-126.0, 127.0);
    let whole = y.round_ties_even();
    let f = y - whole;
    let mut p = 1.535_336_9e-4;
    for c in EXP2_POLYNOMIAL {
        p = fma(p, f, c);
    }
    flush(fma(p, f, 1.0) * pow2_f32(whole as i32))
}

/// Cephes `exp2f`, highest first, without the leading coefficient: `2^f = 1 + f·p(f)`.
const EXP2_POLYNOMIAL: [f32; 5] = [
    1.339_887_4e-3,
    9.618_437e-3,
    5.550_332_5e-2,
    2.402_264_7e-1,
    6.931_472e-1,
];

/// `x^e` for `x ≥ 0`.
pub(crate) fn pow(x: f32, e: f32) -> f32 {
    if e == 1.0 {
        x
    } else if x <= 0.0 {
        0.0
    } else {
        exp2(e * log2(x))
    }
}

/// `log2(log2 |z|)`, from `|z|²`.
pub(crate) fn escape_fraction(norm_sq: f32) -> f32 {
    log2(0.5 * log2(norm_sq))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;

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
        // Near 1 the result is tiny, so check the absolute error.
        for x in [1.0f32, 1.0 + f32::EPSILON, 1.0 - f32::EPSILON / 2.0, 1.0001, 0.9999] {
            assert!((log2(x) as f64 - (x as f64).log2()).abs() < 1e-7, "{x}");
        }
        assert_eq!(log2(1.0), 0.0);
        assert_eq!(log2(8.0), 3.0);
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
    fn recip_is_close_across_its_range() {
        let worst = samples()
            .filter(|x| (1e-33..1e36).contains(x))
            .map(|x| (recip(x) as f64 * x as f64 - 1.0).abs())
            .fold(0.0, f64::max);
        assert!(worst < 5e-7, "{worst}");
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
