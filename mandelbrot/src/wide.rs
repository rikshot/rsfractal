//! Real and complex numbers with f64 precision and a separate exponent, for values outside f64's range.

use std::ops::{Add, Div, Mul};

use dashu::complex::CBig;
use dashu::float::FBig;
use dashu::integer::IBig;

use crate::float::{exponent_f64, pow2};
use crate::perturbation::{OrbitValue, orbit_exponent};

/// `x·2^e` for any `e`, saturating to zero or infinity.
pub fn ldexp(x: f64, e: i32) -> f64 {
    if (-1022..=1023).contains(&e) {
        x * pow2(e)
    } else {
        let e = e.clamp(-2200, 2200);
        let half = e / 2;
        x * pow2(half.clamp(-1022, 1023)) * pow2((e - half).clamp(-1022, 1023))
    }
}

/// `(m, e)` with `x = m·2^e` and `|m|` in `[1, 2)`, for a finite nonzero `x`.
pub(crate) fn frexp(x: f64) -> (f64, i32) {
    let e = exponent_f64(x);
    if e == -1023 {
        let (m, e) = frexp(x * pow2(64));
        return (m, e - 64);
    }
    (f64::from_bits((x.to_bits() & !(0x7ff << 52)) | (1023 << 52)), e)
}

/// Rounds to f32's 24 significant bits, ties to even, keeping f64's exponent range.
pub(crate) fn round24(x: f64) -> f64 {
    let bits = x.to_bits();
    let field = (bits >> 52) & 0x7ff;
    if field == 0 || field == 0x7ff {
        return x;
    }
    const DROP: u32 = 52 - 23;
    let lsb = (bits >> DROP) & 1;
    f64::from_bits((bits + (1 << (DROP - 1)) - 1 + lsb) & !((1 << DROP) - 1))
}

/// A non-negative real `m·2^e` with `m` in `[1, 2)`, or zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fx {
    pub m: f64,
    pub e: i32,
}

/// Far enough from `i32`'s limits that adding two never overflows.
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

    /// `self·2^k`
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

    pub fn to_f64(self) -> f64 {
        ldexp(self.m, self.e)
    }

    pub fn log2(self) -> f64 {
        if self.is_zero() {
            f64::NEG_INFINITY
        } else {
            self.m.log2() + self.e as f64
        }
    }
}

/// A complex number `(re, im)·2^e` with `max(|re|, |im|)` in `[1, 2)`, or zero.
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

    pub fn from_orbit(v: &OrbitValue) -> Self {
        let Some(e) = orbit_exponent(v) else {
            return Self::ZERO;
        };
        let part = |mantissa: f32, exponent: f32| ldexp(mantissa as f64, exponent as i32 - e);
        Self::normal(part(v[0], v[1]), part(v[2], v[3]), e)
    }

    pub fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    /// `self·2^k`
    pub fn scale(self, k: i32) -> Self {
        if self.is_zero() {
            self
        } else {
            Self { e: self.e + k, ..self }
        }
    }

    /// Rounds each operation with `r`. The outer sums round once, like an fma.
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

    /// Computed as the loops do.
    pub(crate) fn square_rounded(self, r: fn(f64) -> f64) -> Self {
        Self::normal(
            r(r(self.re - self.im) * r(self.re + self.im)),
            r(2.0 * self.re * self.im),
            2 * self.e,
        )
    }

    /// `max(|re|, |im|)`
    pub fn cheb(self) -> Fx {
        Fx::normal(self.re.abs().max(self.im.abs()), self.e)
    }

    pub fn norm_sq(self) -> Fx {
        Fx::normal(self.re * self.re + self.im * self.im, 2 * self.e)
    }

    pub fn inv(self) -> Self {
        let n = self.re * self.re + self.im * self.im;
        Self::normal(self.re / n, -self.im / n, -self.e)
    }

    pub fn to_f64(self) -> [f64; 2] {
        [ldexp(self.re, self.e), ldexp(self.im, self.e)]
    }

    pub fn log2_abs(self) -> f64 {
        self.re.hypot(self.im).log2() + self.e as f64
    }

    pub(crate) fn from_scaled(([re, im], e): ([f64; 2], i64)) -> Self {
        Self::normal(re, im, e as i32)
    }

    pub(crate) fn to_big(self, precision: usize) -> CBig {
        let part = |v: f64| {
            if v == 0.0 {
                return FBig::ZERO.with_precision(precision).value();
            }
            let e = frexp(v).1 - 52;
            let m = ldexp(v, -e) as i64;
            FBig::from_parts(IBig::from(m), (e + self.e) as isize)
                .with_precision(precision)
                .value()
        };
        CBig::from_parts(part(self.re), part(self.im))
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

    /// Infinite where `o` is zero: a bound divided by a vanished coefficient never binds.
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
    use crate::testing::close;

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
            assert_eq!(round24(x * 2f64.powi(600)), round24(x) * 2f64.powi(600), "{x}");
        }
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
        assert!(Fx::ZERO.lt(tiny) && !tiny.lt(Fx::ZERO) && !Fx::ZERO.lt(Fx::ZERO));
        assert_eq!(Fx::ONE / Fx::ZERO, Fx::INFINITY);
        assert_eq!(Fx::ZERO / Fx::ONE, Fx::ZERO);
        assert_eq!(Fx::ZERO * Fx::INFINITY, Fx::ZERO);
        assert_eq!(Fx::INFINITY.scale(-5), Fx::INFINITY);
        assert_eq!(Fx::ZERO.scale(5), Fx::ZERO);
        assert!(huge.lt(Fx::INFINITY));
        assert_eq!(Fx::new(2.0).min(Fx::new(3.0)), Fx::new(2.0));
        assert_eq!(Fx::new(3.0).min(Fx::new(2.0)), Fx::new(2.0));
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
        let deep = Cx::new(1e-300, 2e-300) * Cx::new(1e-300, 0.0);
        let back = deep * Cx::new(1e300, 0.0) * Cx::new(1e300, 0.0);
        assert!(close(back, [1.0, 2.0], 1e-14));
        assert_eq!(deep.to_f64(), [0.0, 0.0]);
        assert_eq!(a.square_rounded(std::convert::identity).to_f64(), [-7.0, -24.0]);
    }

    #[test]
    fn a_stored_value_converts_exactly() {
        for z in [[0.5, -0.25], [0.0, 1e-200], [-3.0, 0.0], [1e-40, 1.5], [0.0, 0.0]] {
            let v = split_pair(z);
            assert_eq!(Cx::from_orbit(&v).to_f64(), [round24(z[0]), round24(z[1])], "{z:?}");
        }
        let deep = [1.5 * 2f64.powi(-1030), 0.0];
        let v = Cx::from_orbit(&split_pair(deep));
        assert_eq!((v.to_f64(), v.e), (deep, -1030));
        // Parts too far apart to share an exponent.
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
        let one = (huge * huge.inv()).to_f64();
        assert!((one[0] - 1.0).abs() < 1e-15 && one[1].abs() < 1e-15);
        assert_eq!(huge + tiny, huge);
        assert_eq!(Cx::ZERO + tiny, tiny);
        assert_eq!(tiny + Cx::ZERO, tiny);
        assert_eq!(Cx::ZERO.log2_abs(), f64::NEG_INFINITY);
        assert_eq!(Cx::new(0.0, 0.0), Cx::ZERO);
        let big = Cx::new(-0.1, 0.3).scale(-700).to_big(200);
        let [re, im] = to_f64_parts(&(big * complex_from_f64(2f64.powi(700), 0.0, 200)));
        assert_eq!((re, im), (-0.1, 0.3));
        assert_eq!(to_f64_parts(&Cx::ZERO.to_big(64)), [0.0, 0.0]);
    }
}
