//! Fixed-point complex arithmetic for the high-precision reference orbit.
//!
//! The orbit only ever squares, adds `c` and reads the result back as f64, on
//! values whose magnitude the bailout bounds, so a general big float is more
//! machinery than it needs: dashu's `CBig` allocates and renormalises on every
//! operation, and a step of the orbit cost 0.3 µs at 130 bits and 0.5 µs at
//! 1060. Here a value is a fixed number of 64-bit limbs on the stack,
//! `z = z² + c` is two truncated limb products and a handful of carries, and
//! the same steps cost 30 and 220 ns.
//!
//! It is also the more accurate of the two: an orbit's stored f32 values
//! match dashu's at 256 bits more precision exactly, where dashu at the
//! precision asked for gets a few dozen of a long orbit's values wrong —
//! enough, once, to pick a different reference (`tools/src/bin/orbit_check.rs`).
//!
//! [`HpComplex`] picks the limb count from the precision, and falls back to
//! dashu where fixed point cannot hold the values: a bailout so large that
//! `|z|²` would overflow the integer limb, or a precision past the largest
//! limb count instantiated here.

use dashu::base::BitTest;
use dashu::complex::CBig;
use dashu::float::Repr;
use dashu::integer::IBig;

use crate::float::pow2;
use crate::perturbation::to_f64_parts;

/// A complex number in two's-complement fixed point: each part is the integer
/// its `N` little-endian limbs spell, over `2^(64·(N-1))`. The top limb is the
/// integer part, so `|re|` and `|im|` stay below `2^63`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fixed<const N: usize> {
    re: [u64; N],
    im: [u64; N],
}

fn is_negative<const N: usize>(v: &[u64; N]) -> bool {
    (v[N - 1] as i64) < 0
}

/// `-v` when `negate`, else `v`. Without a branch: the signs an orbit
/// produces are as good as random, and a mispredicted branch here would cost
/// more than the negation.
fn negate_if<const N: usize>(v: &[u64; N], negate: bool) -> [u64; N] {
    let mask = (negate as u64).wrapping_neg();
    let mut out = [0; N];
    let mut carry = negate as u64;
    for (o, &limb) in out.iter_mut().zip(v) {
        let (sum, overflow) = (limb ^ mask).overflowing_add(carry);
        *o = sum;
        carry = overflow as u64;
    }
    out
}

fn abs<const N: usize>(v: &[u64; N]) -> [u64; N] {
    negate_if(v, is_negative(v))
}

/// `a + b`, or `a - b` with `subtract`, wrapping.
fn add<const N: usize>(a: &[u64; N], b: &[u64; N], subtract: bool) -> [u64; N] {
    let mut out = [0; N];
    // a - b = a + !b + 1.
    let mut carry = subtract;
    for i in 0..N {
        let b = if subtract { !b[i] } else { b[i] };
        let (sum, c1) = a[i].overflowing_add(b);
        let (sum, c2) = sum.overflowing_add(carry as u64);
        out[i] = sum;
        carry = c1 | c2;
    }
    out
}

/// `|a|·|b|` in the same fixed point, by product scanning. The columns below
/// the lowest one kept, bar the one just under it, are never formed: what
/// they would carry in is a few units of the last limb, far below the
/// precision the orbit was asked for.
fn mul_magnitudes<const N: usize>(a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let frac = N - 1;
    let mut out = [0; N];
    // A 192-bit accumulator: `low` plus `high · 2^128`.
    let (mut low, mut high) = (0u128, 0u64);
    for column in frac - 1..frac + N {
        let first = column.saturating_sub(N - 1);
        let last = column.min(N - 1);
        for i in first..=last {
            let (sum, carry) = low.overflowing_add(a[i] as u128 * b[column - i] as u128);
            low = sum;
            high += carry as u64;
        }
        if column >= frac {
            out[column - frac] = low as u64;
        }
        low = (low >> 64) | ((high as u128) << 64);
        high = 0;
    }
    out
}

/// The signed product of `a` and `b`, doubled when `double`.
fn mul<const N: usize>(a: &[u64; N], b: &[u64; N], double: bool) -> [u64; N] {
    let mut product = mul_magnitudes(&abs(a), &abs(b));
    if double {
        product = add(&product, &product, false);
    }
    negate_if(&product, is_negative(a) != is_negative(b))
}

/// The value as f64, rounded to nearest, ties to even — as dashu converts the
/// `Repr` of a `CBig`'s part — so an orbit reads back as the one dashu
/// computes wherever the two agree to f64's precision.
fn to_f64<const N: usize>(v: &[u64; N]) -> f64 {
    let negative = is_negative(v);
    let magnitude = abs(v);
    let Some(top) = (0..N).rev().find(|&i| magnitude[i] != 0) else {
        return 0.0;
    };
    let below = if top > 0 { magnitude[top - 1] } else { 0 };
    // Anything further down only matters as a sticky bit: the window's leading
    // one is in its upper half, so bit 0 sits a dozen bits under where f64
    // rounds, and setting it breaks a tie exactly when the lost bits would.
    let sticky = top > 1 && magnitude[..top - 1].iter().any(|&limb| limb != 0);
    let window = ((magnitude[top] as u128) << 64) | below as u128 | sticky as u128;
    // The window counts units of 2^(64·(top - 1)), over 2^(64·(N - 1)).
    let exponent = 64 * (top as i32 - 1) - 64 * (N as i32 - 1);
    let value = if exponent + 127 - (window.leading_zeros() as i32) < -1022 {
        // A subnormal has fewer than 53 bits, so scaling the window once it is
        // rounded to 53 would round it a second time: it is rounded once,
        // here, to the subnormal's last place, 2^-1074. That is 12 bits or
        // more up the window, so the sticky bit still stands in for the rest.
        let drop = (-1074 - exponent) as u32;
        let kept = window.checked_shr(drop).unwrap_or(0);
        let rest = window & 1u128.checked_shl(drop).map_or(u128::MAX, |unit| unit - 1);
        let half = 1u128.checked_shl(drop - 1).unwrap_or(u128::MAX);
        let up = rest > half || (rest == half && kept & 1 == 1);
        (kept + up as u128) as f64 * f64::from_bits(1)
    } else {
        // Scaled in two steps, each inside f64's exponent range: N is at most
        // a couple of dozen limbs, so the exponent is at most a couple of
        // thousand.
        let half = exponent / 2;
        window as f64 * pow2(half) * pow2(exponent - half)
    };
    if negative { -value } else { value }
}

/// `v` in fixed point with `N - 1` fraction limbs, truncated toward minus
/// infinity below the last; `None` if its integer part does not fit.
fn from_repr<const N: usize>(repr: &Repr<2>) -> Option<[u64; N]> {
    let shift = repr.exponent().checked_add(64 * (N as isize - 1))?;
    let significand: &IBig = repr.significand();
    let scaled = if shift >= 0 {
        significand << shift as usize
    } else {
        significand >> shift.unsigned_abs()
    };
    let bytes = scaled.to_le_bytes();
    if bytes.len() > 8 * N {
        return None;
    }
    // Sign-extend the minimal two's-complement bytes to the full width.
    let fill = if scaled < IBig::ZERO { 0xff } else { 0 };
    let mut limbs = [0u64; N];
    for (i, limb) in limbs.iter_mut().enumerate() {
        let mut word = [fill; 8];
        for (j, byte) in word.iter_mut().enumerate() {
            if let Some(&b) = bytes.get(8 * i + j) {
                *byte = b;
            }
        }
        *limb = u64::from_le_bytes(word);
    }
    // A value past 2^62 leaves no headroom for the orbit's sums.
    ((limbs[N - 1] as i64).unsigned_abs() < 1 << 62).then_some(limbs)
}

impl<const N: usize> Fixed<N> {
    fn new(c: &CBig) -> Option<Self> {
        Some(Self {
            re: from_repr(c.re())?,
            im: from_repr(c.im())?,
        })
    }

    /// `z ← z² + c`, the real part as `(x + y)(x − y)` so the step takes two
    /// products rather than three.
    #[inline]
    fn square_add(&mut self, c: &Self) {
        let (x, y) = (&self.re, &self.im);
        let re = mul(&add(x, y, false), &add(x, y, true), false);
        let im = mul(x, y, true);
        self.re = add(&re, &c.re, false);
        self.im = add(&im, &c.im, false);
    }

    fn to_f64_parts(self) -> [f64; 2] {
        [to_f64(&self.re), to_f64(&self.im)]
    }

    /// Both parts as `(re, im)·2^exponent`, read from the larger part's two
    /// leading limbs: f64's precision but not its range, which a value near
    /// zero — an orbit's near-return at depth — passes.
    fn to_scaled(self) -> ([f64; 2], i64) {
        let (re, im) = (abs(&self.re), abs(&self.im));
        let Some(top) = (0..N).rev().find(|&i| re[i] != 0 || im[i] != 0) else {
            return ([0.0, 0.0], 0);
        };
        let window = |v: &[u64; N], negative: bool| {
            let below = if top > 0 { v[top - 1] } else { 0 };
            let magnitude = (((v[top] as u128) << 64) | below as u128) as f64;
            if negative { -magnitude } else { magnitude }
        };
        let exponent = 64 * (top as i64 - 1) - 64 * (N as i64 - 1);
        (
            [window(&re, is_negative(&self.re)), window(&im, is_negative(&self.im))],
            exponent,
        )
    }
}

/// [`Fixed::to_scaled`] for a dashu value: each part's leading 64 bits, on
/// the larger part's exponent.
fn big_to_scaled(z: &CBig) -> ([f64; 2], i64) {
    let part = |repr: &Repr<2>| -> (f64, i64) {
        let significand: &IBig = repr.significand();
        let shift = significand.bit_len().saturating_sub(62);
        let lead: i64 = (significand >> shift).try_into().expect("62 bits fit");
        (lead as f64, repr.exponent() as i64 + shift as i64)
    };
    let ((re, re_exp), (im, im_exp)) = (part(z.re()), part(z.im()));
    let exponent = match (re == 0.0, im == 0.0) {
        (true, true) => return ([0.0, 0.0], 0),
        (true, false) => im_exp,
        (false, true) => re_exp,
        (false, false) => re_exp.max(im_exp),
    };
    // The smaller part is dropped once it falls past f64's range below the
    // larger, which it is then far under the precision of.
    let align = |v: f64, e: i64| {
        if e - exponent < -1022 {
            0.0
        } else {
            v * pow2((e - exponent) as i32)
        }
    };
    ([align(re, re_exp), align(im, im_exp)], exponent)
}

/// The largest bailout the fixed-point variants take. A step is only taken
/// from a `z` with `|z|²` under the bailout, so `(x + y)(x − y)` and `2xy`
/// stay under it too, and with `|c|` under the `2^62` [`from_repr`] allows,
/// every value and intermediate stays clear of the integer limb's `2^63`.
const MAX_FIXED_BAILOUT: f32 = (1u64 << 60) as f32;

macro_rules! hp_complex {
    ($($variant:ident = $limbs:literal),*) => {
        /// A value of the high-precision orbit `z ← z² + c`, held in whichever
        /// representation [`HpComplex::new`] picked for `c`. Every `z` of an
        /// orbit shares its `c`'s representation.
        #[derive(Clone, Debug, PartialEq)]
        pub(crate) enum HpComplex {
            $($variant(Fixed<$limbs>),)*
            Big(CBig),
        }

        impl HpComplex {
            /// `c` in the narrowest fixed point whose fraction limbs hold its
            /// precision — up to 63 bits more, from rounding up to a whole
            /// limb — over one integer limb; dashu itself where fixed point
            /// cannot hold the orbit under `bailout`.
            pub(crate) fn new(c: &CBig, bailout: f32) -> Self {
                let limbs = c.precision().div_ceil(64) + 1;
                // NaN fails this too, as it should: such an orbit never
                // escapes and grows past any fixed width.
                if bailout <= MAX_FIXED_BAILOUT {
                    $(
                        if limbs <= $limbs && let Some(fixed) = Fixed::<$limbs>::new(c) {
                            return Self::$variant(fixed);
                        }
                    )*
                }
                Self::Big(c.clone())
            }

            /// The orbit's start, `z = 0`, in `self`'s representation.
            pub(crate) fn zero(&self) -> Self {
                match self {
                    $(Self::$variant(_) => Self::$variant(Fixed { re: [0; $limbs], im: [0; $limbs] }),)*
                    Self::Big(c) => Self::Big(crate::perturbation::complex_from_f64(0.0, 0.0, c.precision())),
                }
            }

            /// `self ← self² + c`, for the `c` this orbit was started from.
            #[inline]
            pub(crate) fn square_add(&mut self, c: &Self) {
                match (self, c) {
                    $((Self::$variant(z), Self::$variant(c)) => z.square_add(c),)*
                    (Self::Big(z), Self::Big(c)) => *z = z.sqr() + c,
                    _ => unreachable!("an orbit keeps its c's representation"),
                }
            }

            pub(crate) fn to_f64_parts(&self) -> [f64; 2] {
                match self {
                    $(Self::$variant(z) => z.to_f64_parts(),)*
                    Self::Big(z) => to_f64_parts(z),
                }
            }

            /// The value as `(re, im)·2^exponent`, whatever its size: see
            /// [`Fixed::to_scaled`].
            pub(crate) fn to_scaled(&self) -> ([f64; 2], i64) {
                match self {
                    $(Self::$variant(z) => z.to_scaled(),)*
                    Self::Big(z) => big_to_scaled(z),
                }
            }
        }
    };
}

// Every limb count to 10, then coarser: past that a step is dominated by its
// ~N² products, and an extra limb costs less than another copy of the loop.
// 18 limbs carry 1088 bits, past the 1060 the deepest zoom asks for.
hp_complex!(
    L2 = 2,
    L3 = 3,
    L4 = 4,
    L5 = 5,
    L6 = 6,
    L7 = 7,
    L8 = 8,
    L9 = 9,
    L10 = 10,
    L12 = 12,
    L14 = 14,
    L16 = 16,
    L18 = 18
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perturbation::complex_from_f64;

    #[test]
    fn fixed_point_round_trips_through_f64() {
        for v in [
            0.0,
            1.0,
            -1.0,
            0.75,
            -0.743_643_887_037_151,
            3.0e-20,
            -2.5e-60,
            255.5,
            -65536.25,
        ] {
            let c = complex_from_f64(v, -v, 200);
            let z = Fixed::<5>::new(&c).unwrap();
            let [re, im] = z.to_f64_parts();
            // 256 fraction bits hold every one of these exactly.
            assert_eq!((re, im), (v, -v), "{v}");
        }
        // Past 2^-256 a value truncates toward minus infinity: to zero, or to
        // one unit of the last place below it.
        let tiny = Fixed::<5>::new(&complex_from_f64(1e-90, -1e-90, 400)).unwrap();
        assert_eq!(tiny.re, [0; 5]);
        assert_eq!(tiny.im, [u64::MAX; 5]);
    }

    #[test]
    fn an_integer_part_past_the_headroom_does_not_fit() {
        assert!(Fixed::<3>::new(&complex_from_f64(2f64.powi(61), 0.0, 128)).is_some());
        assert!(Fixed::<3>::new(&complex_from_f64(2f64.powi(62), 0.0, 128)).is_none());
        assert!(Fixed::<3>::new(&complex_from_f64(0.0, -2f64.powi(70), 128)).is_none());
    }

    #[test]
    fn to_f64_rounds_to_nearest_even() {
        let one_and = |fraction: u64, sticky: u64| [sticky, fraction, 1u64];
        // 1 + 2^-60 is under half an f64 ulp past 1, and rounds back down ...
        assert_eq!(to_f64(&one_and(1 << 4, 0)), 1.0);
        assert_eq!(to_f64(&negate_if(&one_and(1 << 4, 0), true)), -1.0);
        // ... 1 + 2^-53, exactly half, ties to the even 1 ...
        assert_eq!(to_f64(&one_and(1 << 11, 0)), 1.0);
        // ... unless anything at all lies below, in a limb the window misses.
        assert_eq!(to_f64(&one_and(1 << 11, 1)), 1.0 + f64::EPSILON);
        assert_eq!(to_f64(&[0u64; 3]), 0.0);
        // The smallest unit there is.
        assert_eq!(to_f64(&[1u64, 0, 0]), 2f64.powi(-128));
    }

    /// The same orbit as dashu computes it at the same precision, step for
    /// step, until the two drift apart in bits f64 does not hold.
    #[test]
    fn steps_match_dashu() {
        for (c, precision) in [
            ((-0.75, 0.1), 128),
            ((0.3, 0.5), 200),
            ((-1.25, -0.02), 300),
            ((0.0, 1.0), 600),
        ] {
            let big = complex_from_f64(c.0, c.1, precision);
            let fixed_c = HpComplex::new(&big, 65536.0);
            assert!(!matches!(fixed_c, HpComplex::Big(_)));
            let (mut z, mut reference) = (fixed_c.zero(), complex_from_f64(0.0, 0.0, precision));
            for step in 0..60 {
                z.square_add(&fixed_c);
                reference = reference.sqr() + &big;
                let [re, im] = to_f64_parts(&reference);
                if re * re + im * im > 65536.0 {
                    break;
                }
                assert_eq!(z.to_f64_parts(), [re, im], "c {c:?} at step {step}");
            }
        }
    }

    /// A long orbit on the boundary, where rounding errors grow fastest, read
    /// back as the renderers store it, in f32: the fixed-point orbit at the
    /// precision asked for matches dashu's at 256 bits more, every step.
    #[test]
    fn a_long_orbit_matches_one_at_much_higher_precision() {
        let (c, precision) = ((-0.743_643_887_037_151, 0.131_825_904_205_330), 97);
        let fixed_c = HpComplex::new(&complex_from_f64(c.0, c.1, precision), 65536.0);
        let truth_c = complex_from_f64(c.0, c.1, precision + 256);
        let (mut z, mut truth) = (fixed_c.zero(), complex_from_f64(0.0, 0.0, precision + 256));
        let narrow = |[re, im]: [f64; 2]| [re as f32, im as f32];
        for step in 0.. {
            z.square_add(&fixed_c);
            truth = truth.sqr() + &truth_c;
            let parts = to_f64_parts(&truth);
            assert_eq!(narrow(z.to_f64_parts()), narrow(parts), "step {step}");
            if parts[0] * parts[0] + parts[1] * parts[1] > 65536.0 {
                // This point escapes at 3088.
                assert_eq!(step + 1, 3088);
                break;
            }
        }
    }

    /// A value below f64's range reads back whole, mantissa and exponent,
    /// from fixed point — whose 1088 fraction bits hold it — and from dashu.
    #[test]
    fn to_scaled_reads_values_past_f64s_range() {
        use dashu::float::FBig;
        let part = |m: i64, e: isize| FBig::from_parts(IBig::from(m), e).with_precision(1050).value();
        let c = CBig::from_parts(part(3, -1082), part(-5, -1085));
        for (z, fixed) in [(HpComplex::new(&c, 4.0), true), (HpComplex::new(&c, f32::MAX), false)] {
            assert_eq!(matches!(z, HpComplex::Big(_)), !fixed);
            let ([re, im], e) = z.to_scaled();
            assert_eq!(re * 2f64.powi((e + 1082) as i32), 3.0, "fixed {fixed}");
            assert_eq!(im * 2f64.powi((e + 1082) as i32), -5.0 / 8.0, "fixed {fixed}");
            assert_eq!(z.to_f64_parts(), [0.0, 0.0]);
        }
        let zero = HpComplex::new(&c, 4.0).zero();
        assert_eq!(zero.to_scaled(), ([0.0, 0.0], 0));
        let big_zero = HpComplex::new(&c, f32::MAX).zero();
        assert_eq!(big_zero.to_scaled(), ([0.0, 0.0], 0));
        // One part zero takes the other's exponent.
        let half = CBig::from_parts(part(0, 0), part(7, -2000));
        let ([re, im], e) = HpComplex::new(&half, f32::MAX).to_scaled();
        assert_eq!((re, im * 2f64.powi((e + 2000) as i32)), (0.0, 7.0));
    }

    #[test]
    fn dashu_takes_what_fixed_point_cannot_hold() {
        let c = complex_from_f64(-0.75, 0.1, 128);
        for bailout in [f32::MAX, f32::INFINITY, f32::NAN] {
            assert!(matches!(HpComplex::new(&c, bailout), HpComplex::Big(_)), "{bailout}");
        }
        // Past the widest instantiated limb count.
        let deep = complex_from_f64(-0.75, 0.1, 64 * 18);
        assert!(matches!(HpComplex::new(&deep, 4.0), HpComplex::Big(_)));
        // A centre too far out for the integer limb.
        let far = complex_from_f64(1e30, 0.0, 128);
        assert!(matches!(HpComplex::new(&far, 4.0), HpComplex::Big(_)));

        // And dashu then iterates as it always did.
        let big = HpComplex::new(&c, f32::MAX);
        let mut z = big.zero();
        z.square_add(&big);
        z.square_add(&big);
        let [re, im] = z.to_f64_parts();
        assert!((re - (0.5625 - 0.01 - 0.75)).abs() < 1e-15 && (im - (2.0 * -0.75 * 0.1 + 0.1)).abs() < 1e-15);
    }

    /// SplitMix64, so a failing case replays.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        /// A limb that is mostly zeros or mostly ones as often as random, so
        /// carries and borrows run the whole width.
        fn limb(&mut self) -> u64 {
            match self.below(6) {
                0 => 0,
                1 => u64::MAX,
                2 => 1 << self.below(64),
                3 => !(1 << self.below(64)),
                _ => self.next(),
            }
        }

        /// A value whose magnitude is under `2^bits`, for a `bits` below
        /// `limit` and at most 62.
        fn fixed<const N: usize>(&mut self, limit: u64) -> [u64; N] {
            let bits = self.below(limit) as u32;
            let mut v = [0u64; N];
            for limb in &mut v[..N - 1] {
                *limb = self.limb();
            }
            v[N - 1] = self.limb().checked_shr(64 - bits).unwrap_or(0);
            negate_if(&v, self.next() & 1 == 1)
        }
    }

    /// The value `v` spells, times `2^(64·(N-1))`.
    fn exact<const N: usize>(v: &[u64; N]) -> IBig {
        let bytes: Vec<u8> = v.iter().flat_map(|limb| limb.to_le_bytes()).collect();
        IBig::from_le_bytes(&bytes)
    }

    fn unit<const N: usize>() -> IBig {
        IBig::ONE << (64 * (N - 1))
    }

    /// `⌊a / b⌋` for `b > 0`: dashu's `/` truncates toward zero.
    fn floor_div(a: &IBig, b: &IBig) -> IBig {
        let q = a / b;
        if *a < IBig::ZERO && &q * b != *a {
            q - IBig::ONE
        } else {
            q
        }
    }

    /// One limb count's differential test against exact integer arithmetic:
    /// a step's error, a conversion's rounding, and reading a value in.
    fn differential<const N: usize>(seed: u64) {
        let rng = &mut Rng(seed);
        let unit = unit::<N>();
        let within = |error: &IBig, ulps: usize| {
            let bound = IBig::from(ulps) * &unit;
            *error < bound && *error > -bound
        };
        for case in 0..4000 {
            // A step: from a `z` with parts under 2^30, so `|z|²` reaches past
            // 2^60, the largest bailout fixed point takes, and a `c` anywhere
            // `from_repr` lets it be.
            let mut z = Fixed::<N> {
                re: rng.fixed(31),
                im: rng.fixed(31),
            };
            let c = Fixed::<N> {
                re: rng.fixed(63),
                im: rng.fixed(63),
            };
            let (x, y) = (exact(&z.re), exact(&z.im));
            let square = [&x * &x - &y * &y, IBig::from(2) * &x * &y];
            z.square_add(&c);
            // The products are truncated toward zero: by under a unit of the
            // last place per limb, doubled for `2xy`.
            for (part, (product, (got, c))) in square.iter().zip([(&z.re, &c.re), (&z.im, &c.im)]).enumerate() {
                let error = product - (exact(got) - exact(c)) * &unit;
                let toward_zero = error == IBig::ZERO || (error < IBig::ZERO) == (*product < IBig::ZERO);
                assert!(
                    toward_zero && within(&error, (part + 1) * N),
                    "N {N}, case {case}, part {part}: off by {error} / 2^{}",
                    128 * (N - 1)
                );
            }

            // A conversion: correctly rounded, as dashu rounds the same value.
            let v: [u64; N] = match rng.below(3) {
                0 => rng.fixed(63),
                // Tiny: only the lowest limbs set.
                1 => {
                    let mut v = [0; N];
                    v[rng.below(N as u64) as usize] = rng.limb();
                    negate_if(&v, rng.next() & 1 == 1)
                }
                // Halfway between two f64s, or a hair past it.
                _ => {
                    let mut v = [0u64; N];
                    let top = rng.below(64 * N as u64 - 2) as usize + 54;
                    let set = |v: &mut [u64; N], bit: usize| v[bit / 64] |= 1 << (bit % 64);
                    set(&mut v, top.min(64 * N - 3));
                    set(&mut v, top.min(64 * N - 3) - 53);
                    if rng.next() & 1 == 1 {
                        set(&mut v, top.min(64 * N - 3) - 52);
                    }
                    if rng.next() & 1 == 1 {
                        set(&mut v, rng.below((top.min(64 * N - 3) - 53) as u64) as usize);
                    }
                    negate_if(&v, rng.next() & 1 == 1)
                }
            };
            let expected = Repr::<2>::new(exact(&v), -64 * (N as isize - 1)).to_f64().value();
            assert_eq!(
                to_f64(&v).to_bits(),
                expected.to_bits(),
                "N {N}, case {case}: {v:x?} is {expected:e}"
            );

            // Reading a value in: floored to the last place, refused past the
            // integer limb's headroom.
            let significand = {
                let bytes: Vec<u8> = (0..rng.below(160)).map(|_| rng.next() as u8).collect();
                IBig::from_le_bytes(&bytes)
            };
            let exponent = rng.below(1400) as isize - 1300;
            let repr = Repr::<2>::new(significand.clone(), exponent);
            let shift = exponent + 64 * (N as isize - 1);
            let scaled = if shift >= 0 {
                significand << shift as usize
            } else {
                floor_div(&significand, &(IBig::ONE << shift.unsigned_abs()))
            };
            let integer = floor_div(&scaled, &unit);
            let headroom = IBig::ONE << 62;
            let fits = integer < headroom && integer > -headroom;
            match from_repr::<N>(&repr) {
                Some(limbs) => assert!(fits && exact(&limbs) == scaled, "N {N}, case {case}: {repr:?}"),
                None => assert!(!fits, "N {N}, case {case}: {repr:?} refused"),
            }
        }
    }

    #[test]
    fn every_limb_count_matches_exact_arithmetic() {
        differential::<2>(2);
        differential::<3>(3);
        differential::<4>(4);
        differential::<5>(5);
        differential::<6>(6);
        differential::<7>(7);
        differential::<8>(8);
        differential::<9>(9);
        differential::<10>(10);
        differential::<12>(12);
        differential::<14>(14);
        differential::<16>(16);
        differential::<17>(17);
        differential::<18>(18);
    }

    #[test]
    fn every_limb_count_is_picked_for_its_precision() {
        let c = (-0.743_643_887_037_151, 0.131_825_904_205_330);
        let mut seen = Vec::new();
        for precision in (64..=64 * 17).step_by(64) {
            let z = HpComplex::new(&complex_from_f64(c.0, c.1, precision), 65536.0);
            let mut orbit = z.zero();
            for _ in 0..3 {
                orbit.square_add(&z);
            }
            let [re, _] = orbit.to_f64_parts();
            assert!(re.is_finite());
            seen.push(std::mem::discriminant(&z));
        }
        seen.dedup();
        assert_eq!(seen.len(), 13, "one variant per limb count");
    }
}
