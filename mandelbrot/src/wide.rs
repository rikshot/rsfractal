//! Complex numbers with f64 precision and a separate exponent, for values outside f64's range.

use std::ops::{Add, Mul};

use dashu::complex::CBig;

use crate::float::{exponent_f64, pow2};
use crate::perturbation::complex_from_f64;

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

    pub(crate) fn is_zero(self) -> bool {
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

    pub(crate) fn inv(self) -> Self {
        let n = self.re * self.re + self.im * self.im;
        Self::normal(self.re / n, -self.im / n, -self.e)
    }

    pub fn to_f64(self) -> [f64; 2] {
        [ldexp(self.re, self.e), ldexp(self.im, self.e)]
    }

    pub fn log2_abs(self) -> f64 {
        self.re.hypot(self.im).log2() + self.e as f64
    }

    pub(crate) fn to_big(self, precision: usize) -> CBig {
        let (re, im) = complex_from_f64(self.re, self.im, precision).into_parts();
        CBig::from_parts(re << self.e as isize, im << self.e as isize)
    }
}

impl Mul for Cx {
    type Output = Self;

    fn mul(self, o: Self) -> Self {
        Self::normal(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
            self.e + o.e,
        )
    }
}

impl Add for Cx {
    type Output = Self;

    fn add(self, o: Self) -> Self {
        if self.is_zero() {
            return o;
        }
        if o.is_zero() {
            return self;
        }
        let e = self.e.max(o.e);
        let (a, b) = (self.e - e, o.e - e);
        Self::normal(
            ldexp(self.re, a) + ldexp(o.re, b),
            ldexp(self.im, a) + ldexp(o.im, b),
            e,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perturbation::to_f64_parts;

    /// `tolerance` is relative to the larger part of `b`.
    fn close(a: Cx, b: [f64; 2], tolerance: f64) -> bool {
        let a = a.to_f64();
        let scale = b[0].abs().max(b[1].abs());
        (a[0] - b[0]).abs() <= tolerance * scale && (a[1] - b[1]).abs() <= tolerance * scale
    }

    #[test]
    fn the_extended_complex_numbers_are_exact_where_f64_is() {
        let a = Cx::new(3.0, -4.0);
        let b = Cx::new(0.5, 0.25);
        assert_eq!((a * b).to_f64(), [2.5, -1.25]);
        assert_eq!((a + b).to_f64(), [3.5, -3.75]);
        assert_eq!(a + Cx::ZERO, a);
        assert_eq!(Cx::ZERO + a, a);
        assert!(close(a * a.inv(), [1.0, 0.0], 1e-15));
        assert_eq!(Cx::ZERO.scale(9), Cx::ZERO);
        assert_eq!(a.scale(3).to_f64(), [24.0, -32.0]);
        assert_eq!(Cx::new(f64::NAN, 0.0), Cx::ZERO);
        let deep = Cx::new(1e-300, 2e-300) * Cx::new(1e-300, 0.0);
        let back = deep * Cx::new(1e300, 0.0) * Cx::new(1e300, 0.0);
        assert!(close(back, [1.0, 2.0], 1e-14));
        assert_eq!(deep.to_f64(), [0.0, 0.0]);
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
