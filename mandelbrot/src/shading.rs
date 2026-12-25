//! Shading from an escaped pixel's `u = ∂z/∂c`: darkening by the exterior distance estimate, and a relief lit along
//! the slope of the escape-time potential. The shaders must compute the same values bit for bit.

use serde::{Deserialize, Serialize};

use crate::float::{self, chebyshev, cmul, cmul_flushed, flush, fma, frexp_exponent, ldexp, norm_sq, scale_of};
use crate::mandelbrot::{held, turned};

/// [`Dzdc`]'s mantissa is renormalised outside `[2^-30, 2^30]`. A step multiplies it by at most `2^31` and a BLA
/// run by at most `2^40`, so it can't overflow between checks.
const SPAN: f32 = (1u64 << 30) as f32;

/// `u = ∂z/∂c` as `v·2^e` with `e ≥ 0`, since `|u|` outgrows f32.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dzdc {
    v: [f32; 2],
    e: i32,
    /// `2^-e`, the `+1` of a step on `v`'s scale.
    one: f32,
    /// Over `2^twice_e`.
    twice_z: [f32; 2],
    twice_e: i32,
}

impl Default for Dzdc {
    fn default() -> Self {
        Self {
            v: [0.0; 2],
            e: 0,
            one: 1.0,
            twice_z: [0.0; 2],
            twice_e: 0,
        }
    }
}

impl Dzdc {
    /// `u`, as a number and a power of two.
    pub(crate) fn parts(&self) -> ([f32; 2], i32) {
        (self.v, self.e)
    }

    /// The last `z` recorded.
    pub fn z(&self) -> [f32; 2] {
        [0.5 * self.twice_z[0], 0.5 * self.twice_z[1]]
    }

    /// Multiplies `u` by `2^exponent`.
    #[inline(never)]
    fn rescale_by(&mut self, exponent: i32) {
        let e = self.e + exponent;
        if e >= 0 {
            self.e = e;
            self.one = ldexp(1.0, -e);
        } else {
            self.v = [ldexp(self.v[0], e), ldexp(self.v[1], e)];
            self.e = 0;
            self.one = 1.0;
        }
    }

    #[inline(always)]
    fn normalise(&mut self) {
        let size = chebyshev(self.v[0], self.v[1]);
        if size > SPAN || (size < 1.0 / SPAN && self.e > 0) {
            self.rescale(size);
        }
    }

    #[inline(never)]
    fn rescale(&mut self, size: f32) {
        let shift = frexp_exponent(size).clamp(-60, 60).max(-self.e);
        self.v = [ldexp(flush(self.v[0]), -shift), ldexp(flush(self.v[1]), -shift)];
        self.e += shift;
        self.one = ldexp(1.0, -self.e);
    }

    /// `log2` of the distance estimate `2·|z|·ln|z| / |u|`, in pixels.
    ///
    /// `e` goes into the logarithm's exponent, not the sum, because Metal's fast math regroups chained additions.
    pub fn log2_distance(&self, norm_sq_z: f32, params: &ShadingParams) -> f32 {
        let l = float::log2(norm_sq_z);
        let nu = float::log2(0.5 * l);
        let shift = 2 * (self.e - params.scale);
        let lv = float::log2_offset(norm_sq(self.v[0], self.v[1]), shift);
        fma(0.5, l - lv, nu + params.bias)
    }

    /// The unit vector along `z·conj(v)`, the potential's slope, or zero. Must match `relief_normal` in `common.wgsl`.
    pub fn normal(&self) -> [f32; 2] {
        let (z, v) = (self.z(), self.v);
        let p = [
            flush(fma(z[0], v[0], z[1] * v[1])),
            flush(fma(z[1], v[0], -(z[0] * v[1]))),
        ];
        let size = chebyshev(p[0], p[1]);
        if size > 0.0 {
            // Scaled so that the square can't overflow.
            let e = -frexp_exponent(size);
            let q = [ldexp(p[0], e), ldexp(p[1], e)];
            let r = rsqrt(norm_sq(q[0], q[1]));
            [q[0] * r, q[1] * r]
        } else {
            [0.0; 2]
        }
    }

    #[cfg(test)]
    pub(crate) fn value(&self) -> [f64; 2] {
        let scale = 2f64.powi(self.e);
        [self.v[0] as f64 * scale, self.v[1] as f64 * scale]
    }

    #[cfg(test)]
    pub(crate) fn log2_magnitude(&self) -> f64 {
        0.5 * (norm_sq(self.v[0], self.v[1]) as f64).log2() + self.e as f64
    }
}

/// `∂z/∂c` as a loop carries it, or `()` in a frame without shading, so that its loops compile to plain code.
pub(crate) trait Track: Copy + Default {
    const ON: bool;
    fn of(dz: Dzdc) -> Self;
    fn start(&mut self, v: [f32; 2], e: i32);
    fn at(&mut self, z: [f32; 2]);
    fn at_scaled(&mut self, twice_z: [f32; 2], exponent: i32);
    fn step(&mut self);
    fn run(&mut self, a: [f32; 2], b: [f32; 2], exponent: i32);
    fn row(&mut self, a: [f32; 2], a_exp: i32, b: [f32; 2], b_exp: i32);
    fn jump(&mut self, slope: [f32; 2], across: [f32; 2], by_c: [f32; 2]);
    fn dzdc(&self) -> Option<&Dzdc>;
}

impl Track for () {
    const ON: bool = false;
    fn of(_: Dzdc) -> Self {}
    fn start(&mut self, _: [f32; 2], _: i32) {}
    fn at(&mut self, _: [f32; 2]) {}
    fn at_scaled(&mut self, _: [f32; 2], _: i32) {}
    fn step(&mut self) {}
    fn run(&mut self, _: [f32; 2], _: [f32; 2], _: i32) {}
    fn row(&mut self, _: [f32; 2], _: i32, _: [f32; 2], _: i32) {}
    fn jump(&mut self, _: [f32; 2], _: [f32; 2], _: [f32; 2]) {}
    fn dzdc(&self) -> Option<&Dzdc> {
        None
    }
}

impl Track for Dzdc {
    const ON: bool = true;

    fn of(dz: Dzdc) -> Self {
        dz
    }

    #[inline(always)]
    fn start(&mut self, v: [f32; 2], e: i32) {
        (self.v, self.e, self.one) = (v, e, ldexp(1.0, -e));
        self.normalise();
    }

    #[inline(always)]
    fn at(&mut self, z: [f32; 2]) {
        self.twice_z = [2.0 * z[0], 2.0 * z[1]];
        self.twice_e = 0;
    }

    /// Records `2·z` as `twice_z·2^exponent`, for a `z` outside f32's range.
    #[inline(always)]
    fn at_scaled(&mut self, twice_z: [f32; 2], exponent: i32) {
        self.twice_z = twice_z;
        self.twice_e = exponent;
    }

    /// `u ← 2·z·u + 1`
    #[inline(always)]
    fn step(&mut self) {
        if self.twice_e == 0 {
            let ([t0, t1], [v0, v1]) = (self.twice_z, self.v);
            self.v = [fma(t0, v0, fma(-t1, v1, self.one)), fma(t0, v1, t1 * v0)];
        } else {
            // Add the 1 on the larger scale, so that `e` stays non-negative.
            let p = cmul(self.twice_z, self.v);
            let e = self.twice_e + self.e;
            if e >= 0 {
                self.one = ldexp(1.0, -e);
                self.v = [p[0] + self.one, p[1]];
                self.e = e;
            } else {
                self.v = [ldexp(p[0], e) + 1.0, ldexp(p[1], e)];
                self.e = 0;
                self.one = 1.0;
            }
        }
        self.normalise();
    }

    /// `u ← 2^exponent·(a·u + b)`
    #[inline(always)]
    fn run(&mut self, a: [f32; 2], b: [f32; 2], exponent: i32) {
        let [v0, v1] = self.v;
        // The GPU flushes subnormals.
        let (b0, b1) = (flush(b[0] * self.one), flush(b[1] * self.one));
        self.v = [fma(a[0], v0, fma(-a[1], v1, b0)), fma(a[0], v1, fma(a[1], v0, b1))];
        if exponent != 0 {
            self.rescale_by(exponent);
        }
        self.normalise();
    }

    /// `u ← A·2·z·u + B`, summed on the larger term's scale: `A` and `B` can be hundreds of orders of magnitude apart.
    #[inline(never)]
    fn row(&mut self, a: [f32; 2], a_exp: i32, b: [f32; 2], b_exp: i32) {
        let term = cmul_flushed(cmul_flushed(a, self.twice_z), self.v);
        let term_exp = a_exp + self.twice_e + self.e;
        let Some(top) = scale_of(term, term_exp).max(scale_of(b, b_exp)) else {
            (self.v, self.e, self.one) = ([0.0; 2], 0, 1.0);
            return;
        };
        self.v = [
            ldexp(term[0], term_exp - top) + ldexp(b[0], b_exp - top),
            ldexp(term[1], term_exp - top) + ldexp(b[1], b_exp - top),
        ];
        self.e = 0;
        self.rescale_by(top);
        self.normalise();
    }

    /// `u ← slope·(across·u + by_c)`
    #[inline(always)]
    fn jump(&mut self, slope: [f32; 2], across: [f32; 2], by_c: [f32; 2]) {
        let v = cmul_flushed(across, self.v);
        self.v = cmul_flushed(slope, [0, 1].map(|part| flush(fma(by_c[part], self.one, v[part]))));
        self.normalise();
    }

    fn dzdc(&self) -> Option<&Dzdc> {
        Some(self)
    }
}

/// `1 - 2^(-2·d)` at `d` pixels from the set.
pub fn distance_shade(log2_distance: f32) -> f32 {
    1.0 - float::exp2(-2.0 * float::exp2(log2_distance.min(8.0)))
}

/// `1/√x` for `x` in `[¼, 2)`, to a few ulps. Must match `rsqrt_` in `common.wgsl`.
fn rsqrt(x: f32) -> f32 {
    let mut y = f32::from_bits(0x5F37_5A86 - (x.to_bits() >> 1));
    let half = 0.5 * x;
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    y
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Shading {
    pub distance: bool,
    pub relief: bool,
    /// Degrees counter-clockwise from the screen's right, regardless of the view's rotation.
    pub light_angle: f32,
    pub light_height: f32,
    pub relief_strength: f32,
    pub specular: f32,
}

impl Default for Shading {
    fn default() -> Self {
        Self {
            distance: false,
            relief: false,
            light_angle: 45.0,
            light_height: 1.5,
            relief_strength: 0.8,
            specular: 0.25,
        }
    }
}

pub const LIGHT_HEIGHT_RANGE: std::ops::RangeInclusive<f32> = 0.0..=8.0;
pub const SPECULAR_RANGE: std::ops::RangeInclusive<f32> = 0.0..=2.0;

impl Shading {
    pub fn active(&self) -> bool {
        self.distance || self.relief
    }

    pub(crate) fn sanitize(&mut self) {
        let defaults = Self::default();
        self.light_angle = if self.light_angle.is_finite() {
            turned(self.light_angle, 360.0)
        } else {
            defaults.light_angle
        };
        self.light_height = held(self.light_height, LIGHT_HEIGHT_RANGE, defaults.light_height);
        self.relief_strength = held(self.relief_strength, 0.0..=1.0, defaults.relief_strength);
        self.specular = held(self.specular, SPECULAR_RANGE, defaults.specular);
    }

    /// `rotation` is in radians, and `pixel_spacing` in the complex plane.
    pub fn params(&self, rotation: f64, pixel_spacing: f64) -> ShadingParams {
        // Screen y runs down, so before the rotation the light is at `(cos, -sin)`.
        let angle = (self.light_angle as f64).to_radians();
        let (sin, cos) = (rotation - angle).sin_cos();
        let height = self.light_height;
        // Turns `|z|·log2|z| / |u|` into a distance in pixels.
        let bias = (1.0 + std::f64::consts::LN_2.log2() - pixel_spacing.log2()).clamp(-4096.0, 4096.0);
        let scale = bias.floor();
        ShadingParams {
            mode: (self.distance as u32) * ShadingParams::DISTANCE + (self.relief as u32) * ShadingParams::RELIEF,
            scale: scale as i32,
            bias: (bias - scale) as f32,
            light: [cos as f32, sin as f32],
            height,
            inverse_height: (1.0 / (1.0 + height as f64)) as f32,
            strength: self.relief_strength,
            specular: self.specular,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadingParams {
    pub mode: u32,
    /// Whole part of `log2(2·ln 2 / pixel_spacing)`; `bias` is the rest.
    pub scale: i32,
    pub bias: f32,
    pub light: [f32; 2],
    pub height: f32,
    pub inverse_height: f32,
    pub strength: f32,
    pub specular: f32,
}

impl ShadingParams {
    pub const DISTANCE: u32 = 1;
    pub const RELIEF: u32 = 2;

    /// The colour pass's `Shading` uniform, padded to `vec2f`'s alignment.
    pub fn bits(&self) -> [u32; 8] {
        [
            self.mode,
            self.height.to_bits(),
            self.light[0].to_bits(),
            self.light[1].to_bits(),
            self.inverse_height.to_bits(),
            self.strength.to_bits(),
            self.specular.to_bits(),
            0,
        ]
    }

    /// The relief's factor on the colour, and the highlight to add.
    fn lit(&self, normal: [f32; 2]) -> (f32, f32) {
        let towards = if normal != [0.0; 2] {
            fma(normal[0], self.light[0], fma(normal[1], self.light[1], self.height))
        } else {
            self.height
        };
        let lit = (towards * self.inverse_height).max(0.0);
        let lit2 = lit * lit;
        let lit8 = (lit2 * lit2) * (lit2 * lit2);
        let lit32 = (lit8 * lit8) * (lit8 * lit8);
        (fma(self.strength, lit, 1.0 - self.strength), self.specular * lit32)
    }

    /// Shades a palette colour in linear light. Must match `shade_colour` in `colour.wgsl`.
    pub fn apply(&self, colour: [f32; 4], norm_sq: f32, dz: &Dzdc) -> [f32; 4] {
        self.shade(colour, || dz.log2_distance(norm_sq, self), || dz.normal())
    }

    /// [`Self::apply`] from a stored [`Dzdc::log2_distance`] and [`Dzdc::normal`].
    pub fn apply_escape(&self, colour: [f32; 4], log2_distance: f32, normal: [f32; 2]) -> [f32; 4] {
        self.shade(colour, || log2_distance, || normal)
    }

    #[inline]
    fn shade(
        &self,
        [mut r, mut g, mut b, a]: [f32; 4],
        log2_distance: impl FnOnce() -> f32,
        normal: impl FnOnce() -> [f32; 2],
    ) -> [f32; 4] {
        if self.mode & Self::RELIEF != 0 {
            let (factor, highlight) = self.lit(normal());
            (r, g, b) = (
                fma(r, factor, highlight),
                fma(g, factor, highlight),
                fma(b, factor, highlight),
            );
        }
        if self.mode & Self::DISTANCE != 0 {
            let shade = distance_shade(log2_distance());
            (r, g, b) = (r * shade, g * shade, b * shade);
        }
        [r, g, b, a]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny negative angle must wrap to 0, not 360.
    #[test]
    fn sanitizing_a_tiny_negative_angle_is_idempotent() {
        let mut shading = Shading {
            light_angle: -1e-7,
            ..Shading::default()
        };
        shading.sanitize();
        let once = shading.light_angle;
        shading.sanitize();
        assert_eq!(once, shading.light_angle);
        assert!((0.0..360.0).contains(&once));
    }

    #[test]
    fn the_derivative_follows_the_orbit_past_f32s_range() {
        let c = [-0.743_64f32, 0.131_82];
        let (mut z, mut dz, mut want) = ([0.0f32; 2], Dzdc::default(), [0.0f64; 2]);
        for _ in 0..1000 {
            dz.at(z);
            dz.step();
            let (z0, z1) = (z[0] as f64, z[1] as f64);
            want = [
                2.0 * (z0 * want[0] - z1 * want[1]) + 1.0,
                2.0 * (z0 * want[1] + z1 * want[0]),
            ];
            z = [fma(z[0] - z[1], z[0] + z[1], c[0]), fma(2.0 * z[0], z[1], c[1])];
            if z[0].hypot(z[1]) > 2.0 {
                break;
            }
        }
        assert!(want[0].hypot(want[1]) > 2f64.powi(32), "{want:?}");
        let got = dz.value();
        let error = (got[0] - want[0]).hypot(got[1] - want[1]) / want[0].hypot(want[1]);
        assert!(error < 1e-3, "{error:e}: {got:?} against {want:?}");
        assert!(dz.e > 0, "renormalised");
        assert!((dz.log2_magnitude() - want[0].hypot(want[1]).log2()).abs() < 1e-3);
    }

    #[test]
    fn nothing_carried_is_nothing() {
        let mut nothing = ();
        nothing.at([1.0, 2.0]);
        nothing.at_scaled([1.0, 2.0], -500);
        nothing.step();
        nothing.run([1.0, 0.0], [1.0, 0.0], 3);
        assert!(!<() as Track>::ON && nothing.dzdc().is_none());
        let mut dz = Dzdc::default();
        Track::at(&mut dz, [1.0, 0.0]);
        Track::step(&mut dz);
        assert!(<Dzdc as Track>::ON && dz.dzdc() == Some(&dz));
    }

    #[test]
    fn a_scaled_step_adds_the_one_on_the_larger_scale() {
        // The product is `2^-10`, so the 1 dominates.
        let mut dz = Dzdc {
            v: [1.0, 0.0],
            e: 90,
            one: ldexp(1.0, -90),
            ..Default::default()
        };
        dz.at_scaled([1.0, 0.0], -100);
        dz.step();
        assert_eq!((dz.v, dz.e, dz.one), ([1.0 + 2f32.powi(-10), 0.0], 0, 1.0));
        // The product dominates.
        let mut dz = Dzdc {
            v: [1.0, 1.0],
            e: 20,
            one: ldexp(1.0, -20),
            ..Default::default()
        };
        dz.at_scaled([0.75, 0.0], -10);
        dz.step();
        assert_eq!((dz.value(), dz.e), ([769.0, 768.0], 10));
        let mut dz = Dzdc::default();
        dz.run([0.0, 0.0], [3.0, -2.0], 0);
        assert_eq!(dz.value(), [3.0, -2.0]);
        dz.run([2.0, 1.0], [1.0, 0.0], 0);
        assert_eq!(dz.value(), [9.0, -1.0]);
        dz.run([1.0, 0.0], [0.5, 0.0], 40);
        assert_eq!((dz.value(), dz.e), ([9.5 * 2f64.powi(40), -2f64.powi(40)], 40));
        dz.run([1.0, 0.0], [0.0, 0.0], -42);
        assert_eq!((dz.value(), dz.e), ([9.5 / 4.0, -0.25], 0));
    }

    #[test]
    fn a_rows_terms_can_be_any_distance_apart() {
        let row = |a_exp: i32, b_exp: i32| {
            let mut dz = Dzdc {
                v: [1.0, 0.0],
                twice_z: [1.0, 0.0],
                ..Default::default()
            };
            dz.row([1.0, 0.0], a_exp, [0.0, 1.0], b_exp);
            dz
        };
        for apart in [140, 149, 150, 1000, 1022, 1023, 1024, 1100, 2000] {
            let (large, small) = (row(apart, 0), row(0, apart));
            assert_eq!((large.v[0], large.e), (0.5, apart + 1), "{apart}");
            assert_eq!((small.v[1], small.e), (0.5, apart + 1), "{apart}");
            assert!(large.v[1].abs() < 1e-37 && small.v[0].abs() < 1e-37, "{apart}");
        }
    }

    #[test]
    fn the_scale_never_drops_below_zero_and_recovers_from_a_zero() {
        let mut dz = Dzdc {
            v: [0.0, 0.0],
            e: 100,
            one: ldexp(1.0, -100),
            ..Default::default()
        };
        dz.normalise();
        assert!(dz.e >= 0 && dz.e < 100);
        while dz.e > 0 {
            dz.normalise();
        }
        assert_eq!((dz.v, dz.one), ([0.0, 0.0], 1.0));
        assert_eq!(frexp_exponent(1e-40), frexp_exponent(0.0));
        assert_eq!(ldexp(1.0, -127), 0.0);
        assert_eq!(ldexp(1.0, -126), 2f32.powi(-126));
    }

    #[test]
    fn rsqrt_is_within_a_few_ulps_where_it_is_used() {
        let mut x = 0.25f32;
        while x < 2.0 {
            let want = 1.0 / (x as f64).sqrt();
            assert!((rsqrt(x) as f64 - want).abs() / want < 4.0 * f32::EPSILON as f64, "{x}");
            x = f32::from_bits(x.to_bits() + 997);
        }
    }

    #[test]
    fn the_distance_shade_runs_from_black_to_the_palette() {
        assert_eq!(distance_shade(-200.0), 0.0);
        assert_eq!(distance_shade(1e30), 1.0);
        assert!((distance_shade(-1.0) - 0.5).abs() < 1e-6);
        assert!((distance_shade(0.0) - 0.75).abs() < 1e-6);
    }

    #[test]
    fn the_distance_matches_its_definition() {
        let dz = Dzdc {
            v: [3.0, 4.0],
            e: 10,
            ..Default::default()
        };
        let (norm_sq, spacing) = (1e6f32, 1e-3);
        let params = Shading {
            distance: true,
            ..Default::default()
        }
        .params(0.0, spacing);
        let z = (norm_sq as f64).sqrt();
        let want = 2.0 * z * z.ln() / (5.0 * 1024.0) / spacing;
        assert!((dz.log2_distance(norm_sq, &params) as f64 - want.log2()).abs() < 1e-4);
        assert!((0.0..1.0).contains(&params.bias));
    }

    #[test]
    fn the_relief_is_brightest_facing_the_light() {
        let shading = Shading {
            relief: true,
            light_angle: 0.0,
            light_height: 1.0,
            relief_strength: 1.0,
            specular: 1.0,
            ..Default::default()
        };
        let params = shading.params(0.0, 1.0);
        assert_eq!(params.mode, ShadingParams::RELIEF);
        let lit = |z: [f32; 2], v: [f32; 2]| {
            let mut dz = Dzdc {
                v,
                ..Default::default()
            };
            dz.at(z);
            params.lit(dz.normal())
        };
        // Toward the light.
        let (factor, highlight) = lit([3.0, 0.0], [2.0, 0.0]);
        assert!((factor - 1.0).abs() < 1e-6 && (highlight - 1.0).abs() < 1e-5);
        // Away from the light.
        let (factor, highlight) = lit([-3.0, 0.0], [2.0, 0.0]);
        assert!(factor < 1e-6 && highlight < 1e-30);
        // Across it, and without a slope.
        let (across, _) = lit([0.0, 1.0], [1.0, 0.0]);
        assert!((across - 0.5).abs() < 1e-6);
        assert_eq!(lit([0.0, 0.0], [1.0, 0.0]).0, 0.5);
        // Only the direction matters.
        assert_eq!(lit([3e18, 0.0], [1e9, 0.0]), lit([3.0, 0.0], [2.0, 0.0]));
        // Up on the screen is `-im` before the rotation.
        let turned = Shading {
            light_angle: 90.0,
            ..shading
        }
        .params(0.5, 1.0);
        let (sin, cos) = (0.5f64 - 90f64.to_radians()).sin_cos();
        assert!((turned.light[0] as f64 - cos).abs() < 1e-7 && (turned.light[1] as f64 - sin).abs() < 1e-7);
        let up = Shading {
            light_angle: 90.0,
            ..shading
        }
        .params(0.0, 1.0);
        assert!(up.light[0].abs() < 1e-7 && up.light[1] == -1.0);
    }

    #[test]
    fn shading_applies_its_stages_in_order() {
        let mut dz = Dzdc {
            v: [1.0, 0.0],
            ..Default::default()
        };
        dz.at([100.0, 0.0]);
        let colour = [0.5, 0.25, 1.0, 1.0];
        let off = Shading::default().params(0.0, 1.0);
        assert_eq!(off.mode, 0);
        assert_eq!(off.apply(colour, 1e4, &dz), colour);
        let both = Shading {
            distance: true,
            relief: true,
            ..Default::default()
        }
        .params(0.0, 1e-3);
        let (factor, highlight) = both.lit(dz.normal());
        let shade = distance_shade(dz.log2_distance(1e4, &both));
        let shaded = both.apply(colour, 1e4, &dz);
        for channel in 0..3 {
            assert_eq!(shaded[channel], fma(colour[channel], factor, highlight) * shade);
        }
        assert_eq!(shaded[3], 1.0);
        assert_eq!(both.mode, ShadingParams::DISTANCE | ShadingParams::RELIEF);
    }

    #[test]
    fn a_hostile_shading_loads_into_range() {
        let mut shading = Shading {
            light_angle: -90.0,
            light_height: f32::NAN,
            relief_strength: 7.0,
            specular: -1.0,
            ..Default::default()
        };
        shading.sanitize();
        assert_eq!(
            (
                shading.light_angle,
                shading.light_height,
                shading.relief_strength,
                shading.specular
            ),
            (270.0, Shading::default().light_height, 1.0, 0.0)
        );
        shading.light_angle = f32::INFINITY;
        shading.sanitize();
        assert_eq!(shading.light_angle, Shading::default().light_angle);
    }
}
