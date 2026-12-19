//! Real and complex numbers in f64's precision with an exponent of their own,
//! for what passes f64's range at depth: the derivatives and steps that find a
//! nucleus ([`crate::nucleus`]), and the coefficients and bounds of the LA
//! table ([`crate::la`]), where at a zoom of 1e-300 a bound is near 1e-307 and
//! a coefficient past 1e150.

use std::ops::{Add, Div, Mul};

use dashu::complex::CBig;
use dashu::float::FBig;
use dashu::integer::IBig;

use crate::float::pow2;
use crate::perturbation::OrbitValue;

/// `x·2^e` for any `e`: in two steps where `2^e` itself is past f64's range,
/// saturating to zero or infinity where the result is.
fn ldexp(x: f64, e: i32) -> f64 {
    if (-1022..=1023).contains(&e) {
        x * pow2(e)
    } else {
        let e = e.clamp(-2200, 2200);
        let half = e / 2;
        x * pow2(half.clamp(-1022, 1023)) * pow2((e - half).clamp(-1022, 1023))
    }
}

/// `(m, e)` with `x = m·2^e` and `|m|` in `[1, 2)`, for a finite nonzero `x`,
/// read from the bits.
fn frexp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let field = ((bits >> 52) & 0x7ff) as i32;
    if field == 0 {
        // Subnormal: lift it into the normal range first.
        let (m, e) = frexp(x * pow2(64));
        return (m, e - 64);
    }
    (f64::from_bits((bits & !(0x7ff << 52)) | (1023 << 52)), field - 1023)
}

/// `x` rounded to f32's 24 significant bits, to nearest with ties to even, at
/// f64's exponent range: f32 arithmetic as the scaled loops get it, whose
/// exponents ride alongside.
pub fn round24(x: f64) -> f64 {
    let bits = x.to_bits();
    let field = (bits >> 52) & 0x7ff;
    if field == 0 || field == 0x7ff {
        return x;
    }
    const DROP: u32 = 52 - 23;
    let lsb = (bits >> DROP) & 1;
    f64::from_bits((bits + (1 << (DROP - 1)) - 1 + lsb) & !((1 << DROP) - 1))
}

/// A non-negative real `m·2^e` with `m` in `[1, 2)`, or zero: the range the
/// thresholds need. [`Fx::INFINITY`] is a bound that never binds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fx {
    pub m: f64,
    pub e: i32,
}

/// The exponent [`Fx::INFINITY`] carries: past any product of real bounds, and
/// far enough from `i32`'s limits that adding two never overflows.
const INFINITE_EXPONENT: i32 = 1 << 28;

impl Fx {
    pub const ZERO: Self = Self { m: 0.0, e: 0 };
    pub const ONE: Self = Self { m: 1.0, e: 0 };
    pub const INFINITY: Self = Self {
        m: 1.0,
        e: INFINITE_EXPONENT,
    };

    pub fn new(v: f64) -> Self {
        Self::normal(v.abs(), 0)
    }

    pub(crate) fn normal(m: f64, e: i32) -> Self {
        if m == 0.0 {
            return Self::ZERO;
        }
        if !m.is_finite() {
            return Self::INFINITY;
        }
        let (m, shift) = frexp(m);
        Self {
            m,
            e: (e + shift).min(INFINITE_EXPONENT),
        }
    }

    pub fn is_zero(self) -> bool {
        self.m == 0.0
    }

    /// `self·2^k`.
    pub fn scale(self, k: i32) -> Self {
        if self.is_zero() || self.e >= INFINITE_EXPONENT {
            self
        } else {
            Self { e: self.e + k, ..self }
        }
    }

    pub fn lt(self, o: Self) -> bool {
        match (self.is_zero(), o.is_zero()) {
            (_, true) => false,
            (true, false) => true,
            _ => self.e < o.e || (self.e == o.e && self.m < o.m),
        }
    }

    pub fn min(self, o: Self) -> Self {
        if o.lt(self) { o } else { self }
    }

    /// As f64, saturating.
    pub fn to_f64(self) -> f64 {
        ldexp(self.m, self.e)
    }

    /// `log2` of the value; `-∞` for zero.
    pub fn log2(self) -> f64 {
        if self.is_zero() {
            f64::NEG_INFINITY
        } else {
            self.m.log2() + self.e as f64
        }
    }
}

/// A complex number `(re, im)·2^e` with `max(|re|, |im|)` in `[1, 2)`, or zero:
/// one exponent for both parts, as the shaders would carry it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cx {
    pub re: f64,
    pub im: f64,
    pub e: i32,
}

impl Cx {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0, e: 0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0, e: 0 };

    pub fn new(re: f64, im: f64) -> Self {
        Self::normal(re, im, 0)
    }

    pub(crate) fn normal(re: f64, im: f64, e: i32) -> Self {
        let m = re.abs().max(im.abs());
        if m == 0.0 || !m.is_finite() {
            return Self::ZERO;
        }
        let (_, shift) = frexp(m);
        Self {
            re: ldexp(re, -shift),
            im: ldexp(im, -shift),
            e: e + shift,
        }
    }

    /// A stored orbit value, exactly: each part's f32 mantissa and exponent.
    pub fn from_orbit(v: &OrbitValue) -> Self {
        let part = |m: f32, e: f32| if m == 0.0 { None } else { Some((m as f64, e as i32)) };
        match (part(v[0], v[1]), part(v[2], v[3])) {
            (None, None) => Self::ZERO,
            (Some((re, e)), None) => Self::normal(re, 0.0, e),
            (None, Some((im, e))) => Self::normal(0.0, im, e),
            (Some((re, er)), Some((im, ei))) => {
                let e = er.max(ei);
                Self::normal(ldexp(re, er - e), ldexp(im, ei - e), e)
            }
        }
    }

    pub fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    /// `self·2^k`.
    pub fn scale(self, k: i32) -> Self {
        if self.is_zero() {
            self
        } else {
            Self { e: self.e + k, ..self }
        }
    }

    /// The product with each operation rounded by `r`: an fma's single
    /// rounding of the first product and the sum, the shaders' complex product.
    pub(crate) fn mul_rounded(self, o: Self, r: fn(f64) -> f64) -> Self {
        Self::normal(
            r(self.re * o.re - r(self.im * o.im)),
            r(self.re * o.im + r(self.im * o.re)),
            self.e + o.e,
        )
    }

    pub(crate) fn add_rounded(self, o: Self, r: fn(f64) -> f64) -> Self {
        if self.is_zero() {
            return o;
        }
        if o.is_zero() {
            return self;
        }
        let e = self.e.max(o.e);
        let (a, b) = (self.e - e, o.e - e);
        Self::normal(
            r(ldexp(self.re, a) + ldexp(o.re, b)),
            r(ldexp(self.im, a) + ldexp(o.im, b)),
            e,
        )
    }

    /// `self²`, as the loops square: `(re - im)(re + im)` and `2·re·im`.
    pub(crate) fn square_rounded(self, r: fn(f64) -> f64) -> Self {
        Self::normal(
            r(r(self.re - self.im) * r(self.re + self.im)),
            r(2.0 * self.re * self.im),
            2 * self.e,
        )
    }

    /// `‖self‖∞ = max(|re|, |im|)`.
    pub fn cheb(self) -> Fx {
        Fx::normal(self.re.abs().max(self.im.abs()), self.e)
    }

    /// `|self|²`.
    pub fn norm_sq(self) -> Fx {
        Fx::normal(self.re * self.re + self.im * self.im, 2 * self.e)
    }

    pub fn inv(self) -> Self {
        let n = self.re * self.re + self.im * self.im;
        Self::normal(self.re / n, -self.im / n, -self.e)
    }

    /// Both parts as f64, saturating to zero or infinity past its range.
    pub fn to_f64(self) -> [f64; 2] {
        [ldexp(self.re, self.e), ldexp(self.im, self.e)]
    }

    /// `log2|self|`; `-∞` for zero.
    pub fn log2_abs(self) -> f64 {
        self.re.hypot(self.im).log2() + self.e as f64
    }

    /// From the parts and exponent of [`HpComplex::to_scaled`].
    ///
    /// [`HpComplex::to_scaled`]: crate::fixed::HpComplex::to_scaled
    pub(crate) fn from_scaled(([re, im], e): ([f64; 2], i64)) -> Self {
        Self::normal(re, im, e as i32)
    }

    /// As a high-precision value at `precision` bits. Exact before the
    /// rounding to `precision`: each part is a 53-bit integer times a power of
    /// two.
    pub(crate) fn to_big(self, precision: usize) -> CBig {
        let part = |v: f64| {
            if v == 0.0 {
                return FBig::ZERO.with_precision(precision).value();
            }
            // v = m·2^e with m an integer of at most 53 bits.
            let e = frexp(v).1 - 52;
            let m = ldexp(v, -e) as i64;
            FBig::from_parts(IBig::from(m), (e + self.e) as isize)
                .with_precision(precision)
                .value()
        };
        CBig::from_parts(part(self.re), part(self.im))
    }

    /// With f32 mantissas, as a stored coefficient has them.
    pub(crate) fn rounded(self) -> Self {
        Self::normal(round24(self.re), round24(self.im), self.e)
    }
}

impl Mul for Fx {
    type Output = Self;

    fn mul(self, o: Self) -> Self {
        if self.is_zero() || o.is_zero() {
            return Self::ZERO;
        }
        Self::normal(self.m * o.m, self.e + o.e)
    }
}

impl Div for Fx {
    type Output = Self;

    /// `self / o`, infinite where `o` is zero: a bound divided by a
    /// coefficient that vanished — the step through an exact zero of the
    /// reference — does not bind.
    fn div(self, o: Self) -> Self {
        if o.is_zero() {
            return Self::INFINITY;
        }
        if self.is_zero() {
            return Self::ZERO;
        }
        Self::normal(self.m / o.m, self.e - o.e)
    }
}

impl Mul for Cx {
    type Output = Self;

    fn mul(self, o: Self) -> Self {
        self.mul_rounded(o, std::convert::identity)
    }
}

impl Add for Cx {
    type Output = Self;

    fn add(self, o: Self) -> Self {
        self.add_rounded(o, std::convert::identity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perturbation::{complex_from_f64, split_pair, to_f64_parts};

    fn close(a: Cx, b: [f64; 2], tolerance: f64) -> bool {
        let a = a.to_f64();
        let scale = b[0].abs().max(b[1].abs()).max(1e-300);
        (a[0] - b[0]).abs() <= tolerance * scale && (a[1] - b[1]).abs() <= tolerance * scale
    }

    #[test]
    fn round24_is_f32_rounding_at_any_exponent() {
        for x in [
            1.0,
            1.0 + 1e-8,
            std::f64::consts::PI,
            -std::f64::consts::E,
            1e30,
            1e-30,
            0.1,
        ] {
            assert_eq!(round24(x), x as f32 as f64, "{x}");
            // The same mantissa far outside f32's range rounds the same way.
            assert_eq!(round24(x * 2f64.powi(600)), round24(x) * 2f64.powi(600), "{x}");
        }
        // Ties go to even.
        let tie = 1.0 + f32::EPSILON as f64 / 2.0;
        assert_eq!(round24(tie), 1.0);
        let tie_odd = 1.0 + 1.5 * f32::EPSILON as f64;
        assert_eq!(round24(tie_odd), 1.0 + 2.0 * f32::EPSILON as f64);
        assert_eq!(round24(0.0), 0.0);
        assert!(round24(f64::INFINITY).is_infinite());
    }

    #[test]
    fn the_extended_reals_keep_their_range_and_order() {
        let tiny = Fx::new(1e-300) * Fx::new(1e-300);
        let huge = Fx::new(1e300) * Fx::new(1e300);
        assert!(tiny.lt(Fx::new(f64::MIN_POSITIVE)));
        assert!(Fx::new(f64::MAX).lt(huge));
        assert!((tiny.log2() - 2.0 * 1e-300f64.log2()).abs() < 1e-9);
        assert!(((huge / tiny).log2() - 1200.0 * 10f64.log2()).abs() < 1e-6);
        assert_eq!(Fx::new(3.0).to_f64(), 3.0);
        assert_eq!(Fx::new(-3.0), Fx::new(3.0));
        assert_eq!(Fx::new(f64::INFINITY), Fx::INFINITY);
        assert_eq!(tiny.to_f64(), 0.0);
        assert!(huge.to_f64().is_infinite());
        assert_eq!(Fx::ZERO.log2(), f64::NEG_INFINITY);
        // Zero is below everything; dividing by it never binds.
        assert!(Fx::ZERO.lt(tiny) && !tiny.lt(Fx::ZERO) && !Fx::ZERO.lt(Fx::ZERO));
        assert_eq!(Fx::ONE / Fx::ZERO, Fx::INFINITY);
        assert_eq!(Fx::ZERO / Fx::ONE, Fx::ZERO);
        assert_eq!(Fx::ZERO * Fx::INFINITY, Fx::ZERO);
        assert_eq!(Fx::INFINITY.scale(-5), Fx::INFINITY);
        assert_eq!(Fx::ZERO.scale(5), Fx::ZERO);
        assert!(huge.lt(Fx::INFINITY));
        assert_eq!(Fx::new(2.0).min(Fx::new(3.0)), Fx::new(2.0));
        assert_eq!(Fx::new(3.0).min(Fx::new(2.0)), Fx::new(2.0));
        // A subnormal f64 is lifted, not lost.
        let sub = Fx::new(f64::MIN_POSITIVE / 8.0);
        assert_eq!(sub.e, -1025);
        assert_eq!(sub.m, 1.0);
    }

    #[test]
    fn the_extended_complex_numbers_are_exact_where_f64_is() {
        let a = Cx::new(3.0, -4.0);
        let b = Cx::new(0.5, 0.25);
        assert_eq!((a * b).to_f64(), [2.5, -1.25]);
        assert_eq!((a + b).to_f64(), [3.5, -3.75]);
        assert_eq!(a + Cx::ZERO, a);
        assert_eq!(Cx::ZERO + a, a);
        assert_eq!(a.cheb().to_f64(), 4.0);
        assert_eq!(a.norm_sq().to_f64(), 25.0);
        assert!(close(a * a.inv(), [1.0, 0.0], 1e-15));
        assert_eq!(Cx::ZERO.scale(9), Cx::ZERO);
        assert_eq!(a.scale(3).to_f64(), [24.0, -32.0]);
        assert_eq!(Cx::new(f64::NAN, 0.0), Cx::ZERO);
        // Far past f64's range in both directions, and back.
        let deep = Cx::new(1e-300, 2e-300) * Cx::new(1e-300, 0.0);
        let back = deep * Cx::new(1e300, 0.0) * Cx::new(1e300, 0.0);
        assert!(close(back, [1.0, 2.0], 1e-14));
        assert_eq!(deep.to_f64(), [0.0, 0.0]);
        // Squared as the loops square.
        assert_eq!(a.square_rounded(std::convert::identity).to_f64(), [-7.0, -24.0]);
    }

    #[test]
    fn a_stored_value_converts_exactly() {
        for z in [[0.5, -0.25], [0.0, 1e-200], [-3.0, 0.0], [1e-40, 1.5], [0.0, 0.0]] {
            let v = split_pair(z);
            assert_eq!(Cx::from_orbit(&v).to_f64(), [round24(z[0]), round24(z[1])], "{z:?}");
        }
        // Parts whose exponents are too far apart to share one drop the smaller.
        let v = [1.0, 0.0, 1.0, -1500.0];
        assert_eq!(Cx::from_orbit(&v).to_f64(), [1.0, 0.0]);
    }

    #[test]
    fn ldexp_and_frexp_reach_past_f64() {
        assert_eq!(ldexp(1.0, 2000), f64::INFINITY);
        assert_eq!(ldexp(1.0, -2000), 0.0);
        assert_eq!(ldexp(1.5, -1050), 1.5 * 2f64.powi(-1000) * 2f64.powi(-50));
        assert_eq!(ldexp(2f64.powi(1000), -1100), 2f64.powi(-100));
        assert_eq!(frexp(-6.0), (-1.5, 2));
        assert_eq!(frexp(f64::MIN_POSITIVE / 4.0), (1.0, -1024));
    }

    #[test]
    fn wide_arithmetic_keeps_its_range() {
        let tiny = Cx::new(3.0, -4.0).scale(-2000);
        let huge = Cx::new(0.5, 0.25).scale(900);
        let product = tiny * huge;
        let expected = Cx::new(3.0 * 0.5 + 4.0 * 0.25, 3.0 * 0.25 - 4.0 * 0.5).scale(-1100);
        assert!((product.log2_abs() - expected.log2_abs()).abs() < 1e-12);
        assert_eq!(product.to_f64(), [0.0, 0.0]);
        let back = (product * Cx::ONE.scale(1100)).to_f64();
        assert!(
            (back[0] - 2.5).abs() < 1e-12 && (back[1] + 1.25).abs() < 1e-12,
            "{back:?}"
        );
        // a·a⁻¹ = 1, past f64's range either way.
        let one = (huge * huge.inv()).to_f64();
        assert!((one[0] - 1.0).abs() < 1e-15 && one[1].abs() < 1e-15);
        // Adding what is below the other's precision leaves it.
        assert_eq!(huge + tiny, huge);
        assert_eq!(Cx::ZERO + tiny, tiny);
        assert_eq!(tiny + Cx::ZERO, tiny);
        assert_eq!(Cx::ZERO.log2_abs(), f64::NEG_INFINITY);
        assert_eq!(Cx::new(0.0, 0.0), Cx::ZERO);
        // The exact value, rounded only to the precision asked for.
        let big = Cx::new(-0.1, 0.3).scale(-700).to_big(200);
        let [re, im] = to_f64_parts(&(big * complex_from_f64(2f64.powi(700), 0.0, 200)));
        assert_eq!((re, im), (-0.1, 0.3));
        assert_eq!(to_f64_parts(&Cx::ZERO.to_big(64)), [0.0, 0.0]);
    }
}
