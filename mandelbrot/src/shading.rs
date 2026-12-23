//! Shading from each escaped pixel's derivative `u = ∂z/∂c`, on top of the
//! palette: the exterior distance estimate, which darkens the colour toward the
//! boundary and draws the filaments a pixel can't resolve, and the normal of
//! the escape-time landscape, which lights it as a relief.
//!
//! Both loops carry `u` beside `z` when shading is on: `u ← 2·z·u + 1` a step,
//! with the whole `z = Z + δ`, and `u ← a·u + b` across a BLA run, whose `a` and
//! `b` are the run's own coefficients — `δ` after it is `a·δ + b·δc`, and `Z`
//! does not depend on `c`. A rebase leaves `u` alone, since it leaves `z`
//! alone. Near the boundary `|u|` outgrows f32 within a few hundred
//! iterations, and at depth it runs to `1/pixel`, past 1e300: so [`Dzdc`]
//! carries it as an f32 mantissa and an exponent of its own.
//!
//! Like the loops, this is one computation written twice: `common.wgsl` holds
//! its shader half, fused the same way, under the rules at the top of
//! [`crate::float`]. Each loop runs it only when a frame shades, chosen once
//! per frame: the GPU through entry points of their own, the CPU through a
//! copy of each loop generic over what it carries, [`Track`].

use serde::{Deserialize, Serialize};

use crate::float::{self, cmul_flushed, flush, fma, frexp_exponent, ldexp, norm_sq};
use crate::mandelbrot::{held, turned};

/// [`Dzdc`]'s mantissa is brought back to an exponent of zero once its larger
/// part leaves `[2^-30, 2^30]`. A step multiplies it by `2·z`, at most `2^31`
/// under the largest bailout, and a run by `a`, at most `2^40` (`PLAIN` in
/// `perturbation.rs`), so it never leaves f32's range between two checks, and
/// its square, which the distance takes, stays finite.
const SPAN: f32 = (1u64 << 30) as f32;

/// `2^-e` for `e ≥ 0`, zero once it would be subnormal.
#[inline(always)]
fn unit(e: i32) -> f32 {
    if e > 126 { 0.0 } else { ldexp(1.0, -e) }
}

/// A pixel's `u = ∂z/∂c` as `v·2^e`, kept with `e ≥ 0` so that the `+1` of a
/// step is `2^-e` on the mantissa's scale — `one`, worked out only when `e`
/// changes. Also holds the `2·z` the next step multiplies by, as a value and an
/// exponent of its own: `z` itself where it is in f32's range, `z/S` where the
/// perturbation loop's `z` is too small for that.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dzdc {
    v: [f32; 2],
    e: i32,
    one: f32,
    twice_z: [f32; 2],
    twice_e: i32,
}

impl Default for Dzdc {
    /// `u₀ = 0` at `z₀ = 0`.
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
    /// The `z` last recorded: the escaped value, once a loop has returned.
    pub fn z(&self) -> [f32; 2] {
        [0.5 * self.twice_z[0], 0.5 * self.twice_z[1]]
    }

    /// `u·2^exponent`, kept with `e ≥ 0`: what `e` cannot take below zero
    /// goes into the mantissa. Out of line, as only runs over an exponent
    /// reach it.
    #[inline(never)]
    fn rescale_by(&mut self, exponent: i32) {
        let e = self.e + exponent;
        if e >= 0 {
            self.e = e;
            self.one = unit(e);
        } else {
            let e = e.max(-149);
            self.v = [ldexp(self.v[0], e), ldexp(self.v[1], e)];
            self.e = 0;
            self.one = 1.0;
        }
    }

    #[inline(always)]
    fn normalise(&mut self) {
        let size = self.v[0].abs().max(self.v[1].abs());
        if size > SPAN || (size < 1.0 / SPAN && self.e > 0) {
            self.rescale(size);
        }
    }

    /// Out of line: the loops reach it once in tens of iterations.
    #[inline(never)]
    fn rescale(&mut self, size: f32) {
        let shift = frexp_exponent(size).clamp(-60, 60).max(-self.e);
        self.v = [ldexp(flush(self.v[0]), -shift), ldexp(flush(self.v[1]), -shift)];
        self.e += shift;
        self.one = unit(self.e);
    }

    /// `log2` of the distance estimate `2·|z|·ln|z| / |u|` in pixels, for the
    /// escaped `|z|² = norm_sq_z` and a frame's [`ShadingParams`]:
    /// `½·(log2|z|² - log2|v|²) + log2 log2|z| - e`, plus the constant terms.
    ///
    /// Summed so that no plain addition has another as an operand: Metal's
    /// fast math regroups such chains as it likes — `(x - e) + bias` came out
    /// as `x + (bias - e)` — so the whole part of the bias, less `e`, goes
    /// into the logarithm's exponent, exactly, and only the fraction is added.
    pub fn log2_distance(&self, norm_sq_z: f32, params: &ShadingParams) -> f32 {
        let l = float::log2(norm_sq_z);
        let nu = float::log2(0.5 * l);
        let shift = 2 * (self.e - params.scale);
        let lv = float::log2_offset(norm_sq(self.v[0], self.v[1]), shift);
        fma(0.5, l - lv, nu + params.bias)
    }

    /// The unit vector along `z·conj(v)`, the escape-time potential's slope,
    /// which the relief lights: exactly onto `[½, 1)` by its larger part, so
    /// its square cannot overflow, then normalised. Zero where the product
    /// is. `relief_normal` in `common.wgsl`.
    pub fn normal(&self) -> [f32; 2] {
        let (z, v) = (self.z(), self.v);
        let p = [
            flush(fma(z[0], v[0], z[1] * v[1])),
            flush(fma(z[1], v[0], -(z[0] * v[1]))),
        ];
        let size = p[0].abs().max(p[1].abs());
        if size > 0.0 {
            let e = -frexp_exponent(size);
            let q = [ldexp(p[0], e), ldexp(p[1], e)];
            let r = rsqrt(norm_sq(q[0], q[1]));
            [q[0] * r, q[1] * r]
        } else {
            [0.0; 2]
        }
    }

    /// `u` itself, in f64: for checking it against a high-precision one. Zero
    /// or infinite where `2^e` is past f64's range.
    pub fn value(&self) -> [f64; 2] {
        let scale = 2f64.powi(self.e);
        [self.v[0] as f64 * scale, self.v[1] as f64 * scale]
    }

    /// `log2|u|`, which stays finite at any depth.
    pub fn log2_magnitude(&self) -> f64 {
        0.5 * (norm_sq(self.v[0], self.v[1]) as f64).log2() + self.e as f64
    }
}

/// What a loop carries beside `z`, chosen by type once a frame: `()`, nothing,
/// for a frame without shading — zero-sized, so that copy of each loop is the
/// plain one and returns what it always did — or [`Dzdc`].
pub(crate) trait Track: Copy + Default {
    /// Whether this carries anything: the loops skip what would feed it.
    const ON: bool;
    /// Starts it at `v·2^e`, `e` not below zero: where a frame's
    /// [`crate::series::Series`] lands.
    fn start(&mut self, v: [f32; 2], e: i32);
    fn at(&mut self, z: [f32; 2]);
    fn at_scaled(&mut self, twice_z: [f32; 2], exponent: i32);
    fn step(&mut self);
    fn run(&mut self, a: [f32; 2], b: [f32; 2], exponent: i32);
    /// Across a row of the LA table ([`crate::la`]): `A` over `2^a_exp`,
    /// `B` over `2^b_exp`.
    fn row(&mut self, a: [f32; 2], a_exp: i32, b: [f32; 2], b_exp: i32);
    /// `∂z/∂c`, where it is carried.
    fn dzdc(&self) -> Option<&Dzdc>;
}

impl Track for () {
    const ON: bool = false;
    fn start(&mut self, _: [f32; 2], _: i32) {}
    fn at(&mut self, _: [f32; 2]) {}
    fn at_scaled(&mut self, _: [f32; 2], _: i32) {}
    fn step(&mut self) {}
    fn run(&mut self, _: [f32; 2], _: [f32; 2], _: i32) {}
    fn row(&mut self, _: [f32; 2], _: i32, _: [f32; 2], _: i32) {}
    fn dzdc(&self) -> Option<&Dzdc> {
        None
    }
}

impl Track for Dzdc {
    const ON: bool = true;

    #[inline(always)]
    fn start(&mut self, v: [f32; 2], e: i32) {
        (self.v, self.e, self.one) = (v, e, unit(e));
        self.normalise();
    }

    /// Records `z` for the next step.
    #[inline(always)]
    fn at(&mut self, z: [f32; 2]) {
        self.twice_z = [2.0 * z[0], 2.0 * z[1]];
        self.twice_e = 0;
    }

    /// Records `2·z` as `twice_z·2^exponent`, for a `z` past f32's range.
    #[inline(always)]
    fn at_scaled(&mut self, twice_z: [f32; 2], exponent: i32) {
        self.twice_z = twice_z;
        self.twice_e = exponent;
    }

    /// `u ← 2·z·u + 1`, with the `z` last recorded.
    #[inline(always)]
    fn step(&mut self) {
        let ([t0, t1], [v0, v1]) = (self.twice_z, self.v);
        if self.twice_e == 0 {
            self.v = [fma(t0, v0, fma(-t1, v1, self.one)), fma(t0, v1, t1 * v0)];
        } else {
            // The product on a scale of its own, and the 1 added on whichever
            // of the two scales is the larger, so `e` stays non-negative.
            let p = [fma(t0, v0, -(t1 * v1)), fma(t0, v1, t1 * v0)];
            let e = self.twice_e + self.e;
            if e >= 0 {
                self.one = unit(e);
                self.v = [p[0] + self.one, p[1]];
                self.e = e;
            } else {
                let e = e.max(-149);
                self.v = [ldexp(p[0], e) + 1.0, ldexp(p[1], e)];
                self.e = 0;
                self.one = 1.0;
            }
        }
        self.normalise();
    }

    /// `u ← a·u + b` across a BLA run whose coefficients are stored as `a` and
    /// `b` over `2^exponent`: `2^exponent·(a·u + b)`, the power of two moved
    /// onto `u`'s own, as the loops move it onto the correction's scale.
    #[inline(always)]
    fn run(&mut self, a: [f32; 2], b: [f32; 2], exponent: i32) {
        let [v0, v1] = self.v;
        // `one` is a power of two, so the products are exact but where they
        // fall below the normals, which the GPU flushes.
        let (b0, b1) = (flush(b[0] * self.one), flush(b[1] * self.one));
        self.v = [fma(a[0], v0, fma(-a[1], v1, b0)), fma(a[0], v1, fma(a[1], v0, b1))];
        if exponent != 0 {
            self.rescale_by(exponent);
        }
        self.normalise();
    }

    /// `u ← A·2·z·u + B` across an LA row ([`crate::la`]), with the `2·z`
    /// last recorded: the row's map is `δ ↦ A·δ·(2·Z + δ) + B·δc`, whose
    /// derivative in `δ` is `A·2·z`. `A` is over `2^a_exp` and `B` over
    /// `2^b_exp`, which beside a return differ by hundreds of orders, so the
    /// two terms are summed on the larger one's scale, as `rescaled_step`
    /// sums its own. Out of line: a row covers dozens of iterations.
    #[inline(never)]
    fn row(&mut self, a: [f32; 2], a_exp: i32, b: [f32; 2], b_exp: i32) {
        let term = cmul_flushed(cmul_flushed(a, self.twice_z), self.v);
        let term_exp = a_exp + self.twice_e + self.e;
        let size = |v: [f32; 2], e: i32| {
            let largest = v[0].abs().max(v[1].abs());
            (largest > 0.0).then(|| frexp_exponent(largest) + e)
        };
        let Some(top) = size(term, term_exp).max(size(b, b_exp)) else {
            (self.v, self.e, self.one) = ([0.0; 2], 0, 1.0);
            return;
        };
        let v = [
            ldexp(term[0], term_exp - top) + ldexp(b[0], b_exp - top),
            ldexp(term[1], term_exp - top) + ldexp(b[1], b_exp - top),
        ];
        if top >= 0 {
            self.v = v;
            self.e = top;
            self.one = unit(top);
        } else {
            self.v = [ldexp(v[0], top.max(-149)), ldexp(v[1], top.max(-149))];
            self.e = 0;
            self.one = 1.0;
        }
        self.normalise();
    }

    fn dzdc(&self) -> Option<&Dzdc> {
        Some(self)
    }
}

/// The distance shading's factor on the colour, from [`Dzdc::log2_distance`]:
/// `1 - 2^(-2·d)` for a distance of `d` pixels, which is about `tanh d` — black
/// on the boundary, half a pixel out halfway, and two pixels out within a
/// twentieth of the plain palette.
pub fn distance_shade(log2_distance: f32) -> f32 {
    1.0 - float::exp2(-2.0 * float::exp2(log2_distance.min(8.0)))
}

/// `1/√x` for `x` in `[¼, 2)`: a first guess from the bits, within 3.5%, and
/// three Newton steps, each fused as `rsqrt_` in `common.wgsl` fuses it. Within a few ulps,
/// which is all a normal needs, and the same bits on both sides.
fn rsqrt(x: f32) -> f32 {
    let mut y = f32::from_bits(0x5F37_5A86 - (x.to_bits() >> 1));
    let half = 0.5 * x;
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    y *= fma(-half * y, y, 1.5);
    y
}

/// How a frame shades on top of the palette, in the panel and in a dump. Both
/// are off unless asked for, and a dump from before shading existed loads with
/// both off.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Shading {
    /// Darken toward the boundary by the exterior distance estimate, so the
    /// set's filaments show as dark lines however much finer than a pixel
    /// they are.
    pub distance: bool,
    /// Light the escape-time landscape as a relief, from the direction of
    /// `z/u`, its downhill slope.
    pub relief: bool,
    /// Where the light comes from, in degrees counter-clockwise from the
    /// screen's right: it stays put on the screen as the view turns.
    pub light_angle: f32,
    /// The light's height above the plane: low rakes across the relief and
    /// darkens its far side, high lights it nearly flat.
    pub light_height: f32,
    /// How much of the palette's colour the relief's light and shadow replace,
    /// from 0 to 1.
    pub relief_strength: f32,
    /// The highlight's brightness where a slope faces the light, 0 for none.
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

/// The ranges the panel and a loaded state hold the shading to.
pub const LIGHT_HEIGHT_RANGE: std::ops::RangeInclusive<f32> = 0.0..=8.0;
pub const SPECULAR_RANGE: std::ops::RangeInclusive<f32> = 0.0..=2.0;

impl Shading {
    /// Whether a frame shades at all, and so needs `u` from the loops.
    pub fn active(&self) -> bool {
        self.distance || self.relief
    }

    /// Into range, NaN to the default's.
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

    /// What both renderers shade a frame with, for a view turned by
    /// `rotation` with pixels `pixel_spacing` apart.
    pub fn params(&self, rotation: f64, pixel_spacing: f64) -> ShadingParams {
        // On the screen y runs down, so the light's (cos, -sin) there, turned
        // by the view into the plane, is at `rotation - angle`.
        let angle = (self.light_angle as f64).to_radians();
        let (sin, cos) = (rotation - angle).sin_cos();
        let height = self.light_height;
        // log2 of 2·ln 2 over the pixel spacing: what turns |z|·log2|z| / |u|
        // into the distance in pixels. Split into its whole part and the rest.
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

/// [`Shading`] worked out for one frame: what the shaders' `Shading` uniform
/// holds, field for field, and what the CPU shades with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadingParams {
    /// [`Self::DISTANCE`] and [`Self::RELIEF`], or neither.
    pub mode: u32,
    /// `log2(2·ln 2 / pixel spacing)`: its whole part, and the rest in
    /// `[0, 1)`.
    pub scale: i32,
    pub bias: f32,
    /// The light's direction in the plane, a unit vector.
    pub light: [f32; 2],
    pub height: f32,
    /// `1 / (1 + height)`, so the lighting is at most one.
    pub inverse_height: f32,
    pub strength: f32,
    pub specular: f32,
}

impl ShadingParams {
    pub const DISTANCE: u32 = 1;
    pub const RELIEF: u32 = 2;

    /// The uniform's bytes, as WGSL lays the struct out: its size is a
    /// multiple of its `vec2f`'s alignment, so a word of padding ends it.
    pub fn bits(&self) -> [u32; 10] {
        [
            self.mode,
            self.scale as u32,
            self.light[0].to_bits(),
            self.light[1].to_bits(),
            self.height.to_bits(),
            self.inverse_height.to_bits(),
            self.strength.to_bits(),
            self.specular.to_bits(),
            self.bias.to_bits(),
            0,
        ]
    }

    /// The relief's factor on the colour and the highlight it adds, from the
    /// slope's unit vector, [`Dzdc::normal`]. The landscape is the escape-time
    /// potential, whose slope runs along `z/u`, here `z·conj(v)`: the same
    /// direction, without the division or the scale. Lit from [`Self::light`]
    /// at [`Self::height`], it is the classic normal-map shading, `(n·l + h) /
    /// (1 + h)`; the highlight is that to the 32nd.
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

    /// An escaped pixel's palette colour, in linear light, shaded: lit as a
    /// relief, then darkened by its distance from the set. `shade_colour` in
    /// `colour.wgsl`, whose loops worked out the distance and the normal.
    pub fn apply(&self, colour: [f32; 4], norm_sq: f32, dz: &Dzdc) -> [f32; 4] {
        self.shade(colour, || dz.log2_distance(norm_sq, self), || dz.normal())
    }

    /// [`Self::apply`] from what the loops leave of `∂z/∂c`:
    /// [`Dzdc::log2_distance`] and [`Dzdc::normal`], as a frame's planes hold
    /// them.
    pub fn apply_escape(&self, colour: [f32; 4], log2_distance: f32, normal: [f32; 2]) -> [f32; 4] {
        self.shade(colour, || log2_distance, || normal)
    }

    /// Asks for the distance and the normal only where the frame shades by
    /// them.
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

    /// A light angle a hair below zero wraps to 0, not to 360, so a second
    /// sanitize leaves it where the first put it.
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

    /// Along an orbit beside the boundary, where `|u|` passes the `2^30` at
    /// which it is renormalised, the f32 mantissa and its exponent keep `u` to
    /// f32's precision: against the same recurrence in f64, driven by the same
    /// `z`, to its escape two hundred iterations on.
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

    /// A frame without shading carries `()`, which takes every update and
    /// holds nothing.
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
        // 2z = 2^-100 against u = 2^90: their product is 2^-10, and the one
        // dominates.
        let mut dz = Dzdc {
            v: [1.0, 0.0],
            e: 90,
            one: unit(90),
            ..Default::default()
        };
        dz.at_scaled([1.0, 0.0], -100);
        dz.step();
        assert_eq!((dz.v, dz.e, dz.one), ([1.0 + 2f32.powi(-10), 0.0], 0, 1.0));
        // 2z = 0.75·2^-10 against u = 2^20: the product, 0.75·2^10, is u's
        // new scale, and the one is added on it.
        let mut dz = Dzdc {
            v: [1.0, 1.0],
            e: 20,
            one: unit(20),
            ..Default::default()
        };
        dz.at_scaled([0.75, 0.0], -10);
        dz.step();
        assert_eq!((dz.value(), dz.e), ([769.0, 768.0], 10));
        // A run: u ← a·u + b, b on u's scale.
        let mut dz = Dzdc::default();
        dz.run([0.0, 0.0], [3.0, -2.0], 0);
        assert_eq!(dz.value(), [3.0, -2.0]);
        dz.run([2.0, 1.0], [1.0, 0.0], 0);
        assert_eq!(dz.value(), [9.0, -1.0]);
        // Over 2^exponent: the power moves onto u's scale, and below zero into
        // its mantissa.
        dz.run([1.0, 0.0], [0.5, 0.0], 40);
        assert_eq!((dz.value(), dz.e), ([9.5 * 2f64.powi(40), -2f64.powi(40)], 40));
        dz.run([1.0, 0.0], [0.0, 0.0], -42);
        assert_eq!((dz.value(), dz.e), ([9.5 / 4.0, -0.25], 0));
    }

    #[test]
    fn the_scale_never_drops_below_zero_and_recovers_from_a_zero() {
        let mut dz = Dzdc {
            v: [0.0, 0.0],
            e: 100,
            one: unit(100),
            ..Default::default()
        };
        dz.normalise();
        assert!(dz.e >= 0 && dz.e < 100);
        while dz.e > 0 {
            dz.normalise();
        }
        assert_eq!((dz.v, dz.one), ([0.0, 0.0], 1.0));
        // A subnormal is the GPU's zero.
        assert_eq!(frexp_exponent(1e-40), frexp_exponent(0.0));
        assert_eq!(unit(127), 0.0);
        assert_eq!(unit(126), 2f32.powi(-126));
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
        // z/u along +re, toward the light: fully lit, with the highlight.
        let (factor, highlight) = lit([3.0, 0.0], [2.0, 0.0]);
        assert!((factor - 1.0).abs() < 1e-6 && (highlight - 1.0).abs() < 1e-5);
        // Away from it: in shadow, no highlight.
        let (factor, highlight) = lit([-3.0, 0.0], [2.0, 0.0]);
        assert!(factor < 1e-6 && highlight < 1e-30);
        // Across it, and with no slope at all: halfway.
        let (across, _) = lit([0.0, 1.0], [1.0, 0.0]);
        assert!((across - 0.5).abs() < 1e-6);
        assert_eq!(lit([0.0, 0.0], [1.0, 0.0]).0, 0.5);
        // Huge and tiny values give the same direction.
        assert_eq!(lit([3e18, 0.0], [1e9, 0.0]), lit([3.0, 0.0], [2.0, 0.0]));
        // A turned view turns the light with it: up on the screen is -im
        // before the turn.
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
        assert_eq!(
            [both.bits()[0], both.bits()[1], both.bits()[8]],
            [
                ShadingParams::DISTANCE | ShadingParams::RELIEF,
                both.scale as u32,
                both.bias.to_bits()
            ]
        );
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
