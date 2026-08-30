use std::sync::Arc;

use colorgrad::{CatmullRomGradient, Color, Gradient, GradientBuilder};
use num::complex::Complex32;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strum::{Display, EnumIter, EnumString};

use crate::boundary_scanner::BoundaryScanner;
use dashu::complex::CBig;
use dashu::float::FBig;

use crate::perturbation::{
    BlaTable, ReferenceOrbit, complex_from_f64, compute_reference_orbit, iterate_perturbation, needs_perturbation,
    required_precision_bits, test_orbit_f64, test_orbit_hp, to_f64_parts,
};

/// The sRGB transfer function the hardware applies when sampling an
/// `Rgba8UnormSrgb` texture.
fn srgb_to_linear(encoded: u8) -> f32 {
    let c = encoded as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Its inverse, which an sRGB render target applies on the way out. Tabulated
/// because it runs on every channel of every pixel; at this size the table is
/// within a hundredth of a code value of the exact curve.
const SRGB_ENCODE_SIZE: usize = 1 << 16;

fn srgb_encode_table() -> &'static [u8; SRGB_ENCODE_SIZE] {
    static TABLE: std::sync::OnceLock<Box<[u8; SRGB_ENCODE_SIZE]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([0u8; SRGB_ENCODE_SIZE]);
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f32 / (SRGB_ENCODE_SIZE - 1) as f32;
            let encoded = if c <= 0.0031308 {
                12.92 * c
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            };
            *slot = (encoded * 255.0 + 0.5) as u8;
        }
        table
    })
}

fn linear_to_srgb(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    srgb_encode_table()[(c * (SRGB_ENCODE_SIZE - 1) as f32 + 0.5) as usize]
}

use super::range::Range;
use super::rectangle::Rectangle;
use super::vector::Vector;

/// The scaled `δc` basis the perturbation paths read, from
/// [`Mandelbrot::perturbation_basis`].
#[derive(Clone, Copy, Debug)]
pub struct PerturbationBasis {
    pub d_step: [f32; 2],
    pub d_origin: [f32; 2],
    pub scale_exponent: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mandelbrot {
    pub width: usize,
    pub height: usize,
    pub position: Vector,
    pub zoom: Vector<f64>,
    pub rendering: Rendering,
    pub bailout: f32,
    pub max_iterations: usize,
    pub chunk_size: usize,
    pub period_length: usize,
    pub coloring: Coloring,
    pub exponent: f32,
    #[serde(skip)]
    pub(crate) palettes: Vec<(String, CatmullRomGradient)>,
    pub selected_palette: usize,
    pub high_precision_position: Option<CBig>,
    /// Derived from the position, the iteration cap and the view size, so it is
    /// rebuilt on load rather than carried in a dump it would dominate.
    #[serde(skip)]
    pub reference_orbit: Option<Arc<ReferenceOrbit>>,
    pub perturbation_active: bool,
    pub reference_offset: (f64, f64),
    pub reference_point: Option<CBig>,
    pub perturbation_dirty: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, EnumIter, Serialize, Deserialize)]
pub enum Rendering {
    Smooth,
    Fast,
}

#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, EnumIter, Serialize, Deserialize)]
pub enum Coloring {
    Palette,
    LCH,
}

pub fn rect_from_position(position: &Vector, zoom: &Vector<f64>) -> Rectangle {
    Rectangle::new(
        Vector::new(position.x - zoom.x as f32, position.y - zoom.y as f32),
        Vector::new(position.x + zoom.x as f32, position.y + zoom.y as f32),
    )
}

impl Mandelbrot {
    pub fn set_resolution(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
    }

    pub fn palettes(&self) -> &[(String, CatmullRomGradient)] {
        &self.palettes
    }

    pub fn ranges(&self) -> [Range; 4] {
        let width_range = Range::new(0.0, self.width as f32);
        let height_range = Range::new(0.0, self.height as f32);

        let rect = rect_from_position(&self.position, &self.zoom);
        let real_range = Range::new(rect.start.x, rect.end.x);
        let imaginary_range = Range::new(rect.start.y, rect.end.y);

        [width_range, height_range, real_range, imaginary_range]
    }

    pub fn render(&self, pixels: &mut [u8]) {
        if self.perturbation_active
            && let Some(orbit) = &self.reference_orbit
        {
            self.render_smooth_perturbation(pixels, orbit);
            return;
        }

        match self.rendering {
            Rendering::Smooth => self.render_smooth(pixels),
            Rendering::Fast => self.render_fast(pixels),
        }
    }

    const SMOOTH_LUT_SIZE: usize = 4096;

    /// The palette in linear light, one entry per texel of the shader's
    /// `Rgba8UnormSrgb` colour texture. Stored decoded because that is where
    /// the hardware blends — blending the encoded bytes instead, as an 8-bit LUT
    /// would, lands elsewhere wherever the palette turns sharply.
    fn build_smooth_lut(&self) -> Vec<[f32; 4]> {
        (0..Self::SMOOTH_LUT_SIZE)
            .map(|i| {
                let s = i as f32 / (Self::SMOOTH_LUT_SIZE - 1) as f32;
                let c = self.color_at(s).to_rgba8();
                [
                    srgb_to_linear(c[0]),
                    srgb_to_linear(c[1]),
                    srgb_to_linear(c[2]),
                    c[3] as f32 / 255.0,
                ]
            })
            .collect()
    }

    /// Samples the way the shader's linear-filtered 1D texture does: texel
    /// centres sit at `(i + 0.5) / len`, so `s` lands at `s * len - 0.5`, not at
    /// `s * (len - 1)`. Blending is in linear light and the result re-encoded,
    /// as an sRGB render target would. All three have to match for a CPU frame
    /// and a GPU frame of the same view to be the same image.
    fn sample_lut(lut: &[[f32; 4]], s: f32) -> [u8; 4] {
        let max_index = (lut.len() - 1) as f32;
        let pos = (s * lut.len() as f32 - 0.5).clamp(0.0, max_index);
        let index = (pos as usize).min(lut.len() - 2);
        let t = pos - index as f32;
        let (c0, c1) = (lut[index], lut[index + 1]);
        let blend = |channel: usize| c0[channel] + t * (c1[channel] - c0[channel]);
        [
            linear_to_srgb(blend(0)),
            linear_to_srgb(blend(1)),
            linear_to_srgb(blend(2)),
            (blend(3) * 255.0 + 0.5) as u8,
        ]
    }

    fn build_fast_lut(&self) -> Vec<[u8; 4]> {
        (0..self.max_iterations)
            .map(|i| self.color_at(self.exponential(i as f32)).to_rgba8())
            .collect()
    }

    fn render_smooth(&self, pixels: &mut [u8]) {
        let [width_range, height_range, real_range, imaginary_range] = self.ranges();
        let lut = self.build_smooth_lut();

        pixels
            .par_chunks_exact_mut(4)
            .enumerate()
            .by_uniform_blocks(self.chunk_size)
            .for_each(|(index, pixel)| {
                // Pixel centres, matching the shaders' @builtin(position).
                let x = (index % self.width) as f32 + 0.5;
                let y = (index / self.width) as f32 + 0.5;

                let c = Complex32::new(
                    Range::scale(&width_range, x, &real_range),
                    Range::scale(&height_range, y, &imaginary_range),
                );

                let (z, iterations) = self.iterate(&c);
                pixel.copy_from_slice(&self.shade(&lut, z.norm_sqr(), iterations));
            })
    }

    fn render_fast(&self, pixels: &mut [u8]) {
        let lut = self.build_fast_lut();
        let rows = self.height / rayon::current_num_threads();
        let chunk_size = self.width * rows * 4;
        pixels
            .par_chunks_exact_mut(chunk_size)
            .enumerate()
            .for_each(|(index, pixels)| {
                let start = index * rows;
                let mut boundary_scanner = BoundaryScanner::new(self, start, start + rows);
                let data = boundary_scanner.run();
                pixels
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .enumerate()
                    .for_each(|(index, pixel)| {
                        let iterations = data[index] as usize;
                        if iterations < self.max_iterations {
                            pixel.copy_from_slice(&lut[iterations]);
                        } else {
                            pixel.copy_from_slice(&[0, 0, 0, 0xFF]);
                        }
                    });
            });
    }

    #[inline]
    fn is_interior(c: &Complex32) -> bool {
        let im2 = c.im * c.im;
        let mut q = c.re - 0.25;
        q *= q;
        q += im2;
        let p2 = c.re + 1.0;
        q * (q + (c.re - 0.25)) < 0.25 * im2 || p2 * p2 + im2 < 0.0625
    }

    pub(crate) fn iterate(&self, c: &Complex32) -> (Complex32, usize) {
        if Self::is_interior(c) {
            (Complex32::ZERO, self.max_iterations)
        } else {
            self.iterate_inner(c)
        }
    }

    #[cfg(all(not(target_arch = "aarch64"), not(target_family = "wasm")))]
    pub(crate) fn iterate_inner(&self, c: &Complex32) -> (Complex32, usize) {
        use num::traits::MulAddAssign;
        let mut z: Complex32 = Complex32::ZERO;
        let mut iterations = 0;
        let mut old: Complex32 = Complex32::ZERO;
        let mut period = 0;
        while z.norm_sqr() < self.bailout && iterations < self.max_iterations {
            z.mul_add_assign(z, *c);
            if z == old {
                return (z, self.max_iterations);
            }
            iterations += 1;
            period += 1;
            if period > self.period_length {
                period = 0;
                old = z;
            }
        }
        (z, iterations)
    }

    #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
    pub(crate) fn iterate_inner(&self, c: &Complex32) -> (Complex32, usize) {
        use core::arch::wasm32::*;
        // Pack complex into lower 2 lanes of v128: [re, im, 0, 0]
        let c = f32x4(c.re, c.im, 0.0, 0.0);
        let mut z = f32x4_splat(0.0);
        let mut iterations = 0;
        let mut old = f32x4_splat(0.0);
        let mut period = 0;
        loop {
            // z*z: (re*re - im*im, 2*re*im)
            let re = f32x4_extract_lane::<0>(z);
            let im = f32x4_extract_lane::<1>(z);
            let re2 = re * re;
            let im2 = im * im;
            z = f32x4(
                re2 - im2 + f32x4_extract_lane::<0>(c),
                2.0 * re * im + f32x4_extract_lane::<1>(c),
                0.0,
                0.0,
            );

            if f32x4_extract_lane::<0>(z) == f32x4_extract_lane::<0>(old)
                && f32x4_extract_lane::<1>(z) == f32x4_extract_lane::<1>(old)
            {
                let result = Complex32::new(f32x4_extract_lane::<0>(z), f32x4_extract_lane::<1>(z));
                break (result, self.max_iterations);
            }

            iterations += 1;
            period += 1;
            if period > self.period_length {
                period = 0;
                old = z;
            }

            if re2 + im2 >= self.bailout || iterations >= self.max_iterations {
                let result = Complex32::new(f32x4_extract_lane::<0>(z), f32x4_extract_lane::<1>(z));
                break (result, iterations);
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "fcma"))]
    pub(crate) fn iterate_inner(&self, c: &Complex32) -> (Complex32, usize) {
        use core::arch::aarch64::*;
        use core::mem::transmute;
        unsafe {
            let c: float32x2_t = transmute(*c);
            let mut z = vmov_n_f32(0.0);
            let mut iterations = 0;
            let mut old = vmov_n_f32(0.0);
            let mut period = 0;
            loop {
                z = vcmla_rot90_f32(vcmla_f32(c, z, z), z, z);

                if u64::MAX == transmute::<uint32x2_t, u64>(vceq_f32(z, old)) {
                    break (transmute::<float32x2_t, Complex32>(z), self.max_iterations);
                }

                iterations += 1;
                period += 1;
                if period > self.period_length {
                    period = 0;
                    old = z;
                }

                if vaddv_f32(vmul_f32(z, z)) >= self.bailout || iterations >= self.max_iterations {
                    break (transmute::<float32x2_t, Complex32>(z), iterations);
                }
            }
        }
    }

    pub fn zoom(&mut self, x: f32, y: f32, zoom_factor: f32) {
        if let Some(hp) = &mut self.high_precision_position {
            let cursor_frac_x = x as f64 / self.width as f64;
            let cursor_frac_y = y as f64 / self.height as f64;
            let offset_re = (cursor_frac_x * 2.0 - 1.0) * self.zoom.x;
            let offset_im = (cursor_frac_y * 2.0 - 1.0) * self.zoom.y;

            let precision = hp.precision();
            *hp += complex_from_f64(offset_re, offset_im, precision);
        }

        let width_range = Range::new(0.0, self.width as f32);
        let height_range = Range::new(0.0, self.height as f32);
        let selection = rect_from_position(&self.position, &self.zoom);
        let real_range = Range::new(selection.start.x, selection.end.x);
        let imaginary_range = Range::new(selection.start.y, selection.end.y);
        self.position = Vector {
            x: Range::scale(&width_range, x, &real_range),
            y: Range::scale(&height_range, y, &imaginary_range),
        };
        self.zoom.x *= zoom_factor as f64;
        self.zoom.y *= zoom_factor as f64;
        self.perturbation_dirty = true;
    }

    pub fn pan(&mut self, screen_dx: f64, screen_dy: f64) {
        let width_f64 = 2.0 * self.zoom.x;
        let height_f64 = 2.0 * self.zoom.y;
        let dx = (screen_dx * width_f64 / 1000.0) as f32;
        let dy = (screen_dy * height_f64 / 1000.0) as f32;
        self.position.x -= dx;
        self.position.y -= dy;

        if let Some(hp) = &mut self.high_precision_position {
            let precision = hp.precision();
            *hp -= complex_from_f64(
                screen_dx * width_f64 / 1000.0,
                screen_dy * height_f64 / 1000.0,
                precision,
            );
            // Sync f32 position from HP — at deep zoom the f32 update above
            // has no effect because dx/dy underflow relative to position.
            let [x, y] = to_f64_parts(hp);
            (self.position.x, self.position.y) = (x as f32, y as f32);
            self.perturbation_dirty = true;
        }
    }

    /// Fractional iteration count from the escape magnitude. Both render paths
    /// already hold |z|², so this takes the squared norm rather than z itself.
    fn smooth(&self, norm_sq: f32, iterations: usize) -> f32 {
        let zn = f32::ln(norm_sq) / 2.0;
        let nu = f32::ln(zn / std::f32::consts::LN_2) / std::f32::consts::LN_2;
        // Clamped like the shaders: a negative count would reach `powf` as a
        // negative base with a fractional exponent, giving NaN.
        f32::max((iterations + 1) as f32 - nu, 0.0)
    }

    /// Colour for one pixel: interior points are opaque black, escaped points
    /// are sampled from the palette LUT at their smoothed iteration count.
    fn shade(&self, lut: &[[f32; 4]], norm_sq: f32, iterations: usize) -> [u8; 4] {
        if iterations < self.max_iterations {
            Self::sample_lut(lut, self.exponential(self.smooth(norm_sq, iterations)))
        } else {
            [0, 0, 0, 0xFF]
        }
    }

    fn exponential(&self, iterations: f32) -> f32 {
        f32::powf(iterations / self.max_iterations as f32, self.exponent)
    }

    pub fn color_at(&self, s: f32) -> Color {
        match self.coloring {
            Coloring::Palette => {
                let (_, palette) = &self.palettes[self.selected_palette];
                palette.at(f32::powf(s, 1.0 / 3.0))
            }
            Coloring::LCH => {
                let t = f32::powf(s, 1.0 / 3.0);
                let l = 65.0 - 25.0 * t;
                let c = 55.0;
                let h = (t * 360.0 * 15.0).to_radians();
                Color::from_lcha(l, c, h, 1.0)
            }
        }
    }
}

impl Mandelbrot {
    /// Update HP position for zoom toward cursor. Call before modifying zoom.
    /// `cursor_frac_x/y` are cursor position as fraction of window size (0..1).
    pub fn zoom_hp(&mut self, cursor_frac_x: f64, cursor_frac_y: f64, zoom_factor: f64) {
        if let Some(hp) = &mut self.high_precision_position {
            let offset_re = self.zoom.x * (2.0 * cursor_frac_x - 1.0) * (1.0 - zoom_factor);
            let offset_im = self.zoom.y * (2.0 * cursor_frac_y - 1.0) * (1.0 - zoom_factor);
            let precision = hp.precision();
            *hp += complex_from_f64(offset_re, offset_im, precision);
        }
        self.perturbation_dirty = true;
    }

    pub fn update_perturbation_state(&mut self) {
        if needs_perturbation(self.zoom.x, self.width) {
            if self.perturbation_active && !self.perturbation_dirty {
                return;
            }

            let needed = required_precision_bits(self.zoom.x);
            let position = &self.position;
            let hp = self
                .high_precision_position
                .get_or_insert_with(|| complex_from_f64(position.x as f64, position.y as f64, needed));
            if hp.precision() < needed {
                // Widening is exact, so raising the cap as we zoom keeps the value.
                let (re, im) = hp.clone().into_parts();
                *hp = CBig::from_parts(re.with_precision(needed).value(), im.with_precision(needed).value());
            }
            let hp = &*hp;
            let [center_re, center_im] = to_f64_parts(hp);
            let precision = hp.precision();

            // Try to reuse existing reference point — just update the offset
            let need_new_ref = if let Some(ref rp) = self.reference_point {
                // Compute offset in HIGH PRECISION first, then convert to f64.
                // Converting rp and hp to f64 separately and subtracting loses precision
                // when both are near the same value (e.g., -0.67) and the difference is
                // tiny (e.g., 1e-33) — f64 subtraction gives 0 due to catastrophic cancellation.
                let [off_re, off_im] = to_f64_parts(&(rp - hp));

                let in_viewport = off_re.abs() < 2.0 * self.zoom.x && off_im.abs() < 2.0 * self.zoom.y;

                // Check if orbit was computed with at least current max_iterations.
                // An orbit that escapes early is fine — pixels past that point use fallback.
                // Recomputing won't produce a longer orbit at the same reference point.
                let orbit_ok = self
                    .reference_orbit
                    .as_ref()
                    .is_some_and(|o| o.computed_max_iterations >= self.max_iterations);

                if in_viewport && orbit_ok {
                    self.reference_offset = (off_re, off_im);
                    // Every radius is pulled back through `|δc| ≤ max_delta`, so
                    // a view that has grown past what the table was built for
                    // needs it rebuilt. A shrunken one is still covered, just
                    // more conservatively than it has to be.
                    let max_delta = (self.zoom.x + self.reference_offset.0.abs())
                        .hypot(self.zoom.y + self.reference_offset.1.abs());
                    if let Some(orbit) = &self.reference_orbit
                        && max_delta > orbit.bla.max_delta
                    {
                        let mut updated = (**orbit).clone();
                        updated.bla = BlaTable::build(&updated.values, max_delta);
                        self.reference_orbit = Some(Arc::new(updated));
                    }
                    false
                } else {
                    true
                }
            } else {
                true
            };

            if need_new_ref {
                self.find_and_compute_reference(center_re, center_im, precision);
            }

            self.perturbation_active = true;
            self.perturbation_dirty = false;
        } else {
            self.perturbation_active = false;
            // Keep HP position to avoid precision loss if we zoom back in
        }
    }

    /// The scaled `δc` basis both perturbation paths read: `d = pixel·step +
    /// origin`, pre-divided by `2^scale_exponent`. Derived here rather than in
    /// the renderer so the CPU and the shader cannot drift apart.
    pub fn perturbation_basis(&self, viewport_width: f64, viewport_height: f64) -> PerturbationBasis {
        // The shaders sample pixel centres, so for a fragment coordinate p,
        //   dc = (p / viewport * 2 - 1) * zoom - reference_offset
        //      = p * (2 * zoom / viewport) + (-zoom - reference_offset)
        let step_re = 2.0 * self.zoom.x / viewport_width.max(1.0);
        let step_im = 2.0 * self.zoom.y / viewport_height.max(1.0);
        let origin_re = -self.zoom.x - self.reference_offset.0;
        let origin_im = -self.zoom.y - self.reference_offset.1;

        // The correction is iterated scaled, as δ = S·w with S = 2^k. Taking k
        // from the view size hands the loop a δc/S of order one, clear of f32's
        // exponent floor — δc itself is subnormal below ~1e-38, zero below
        // ~1e-45.
        let extent = self.zoom.x.abs().max(self.zoom.y.abs());
        let scale_exponent = if extent > 0.0 { extent.log2().floor() as i32 } else { 0 };
        let unscale = (2.0f64).powi(-scale_exponent.clamp(-1020, 1020));

        PerturbationBasis {
            d_step: [(step_re * unscale) as f32, (step_im * unscale) as f32],
            d_origin: [(origin_re * unscale) as f32, (origin_im * unscale) as f32],
            scale_exponent,
        }
    }

    fn set_reference(&mut self, orbit: ReferenceOrbit, offset: (f64, f64), point: CBig) {
        self.reference_orbit = Some(Arc::new(orbit));
        self.reference_offset = offset;
        self.reference_point = Some(point);
    }

    fn find_and_compute_reference(&mut self, center_re: f64, center_im: f64, precision: usize) {
        let mut center_length = test_orbit_f64(center_re, center_im, self.max_iterations, self.bailout as f64);

        if center_length >= self.max_iterations {
            // f64 says center is interior — compute HP orbit to verify
            let hp = self.high_precision_position.as_ref().unwrap();
            let ref_center = hp.clone();
            let max_delta = self.zoom.x.hypot(self.zoom.y);
            let orbit = compute_reference_orbit(&ref_center, self.max_iterations, self.bailout, max_delta);
            if orbit.escape_iteration >= self.max_iterations {
                // Confirmed interior in HP — use directly
                self.set_reference(orbit, (0.0, 0.0), ref_center);
                return;
            }
            // f64 was wrong — HP orbit escapes. Update best_length to HP reality
            // and continue searching for a truly non-escaping reference.
            center_length = orbit.escape_iteration;
            self.set_reference(orbit, (0.0, 0.0), ref_center);
        }

        let mut best_offset = (0.0, 0.0);
        let mut best_length = center_length;

        let steps = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4];

        // f64 search: fast but can't distinguish points at deep zoom
        let f64_useful = self.zoom.x > 1e-10; // f64 has ~15 digits
        if f64_useful {
            'search_f64: for &fx in &steps {
                for &fy in &steps {
                    if fx == 0.0 && fy == 0.0 {
                        continue;
                    }
                    let off_re = fx * 2.0 * self.zoom.x;
                    let off_im = fy * 2.0 * self.zoom.y;
                    let length = test_orbit_f64(
                        center_re + off_re,
                        center_im + off_im,
                        self.max_iterations,
                        self.bailout as f64,
                    );
                    if length > best_length {
                        best_length = length;
                        best_offset = (off_re, off_im);
                        if length >= self.max_iterations {
                            break 'search_f64;
                        }
                    }
                }
            }
        }

        // HP search: test candidates with arbitrary precision when f64 is unreliable.
        // More expensive but correctly identifies interior points at any zoom depth.
        if best_length < self.max_iterations {
            let hp = self.high_precision_position.as_ref().unwrap();
            let zoom_re_hp = FBig::try_from(self.zoom.x).unwrap().with_precision(precision).value();
            let zoom_im_hp = FBig::try_from(self.zoom.y).unwrap().with_precision(precision).value();
            let hp_steps = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8];
            'search_hp: for &fx in &hp_steps {
                for &fy in &hp_steps {
                    if fx == 0.0 && fy == 0.0 {
                        continue;
                    }
                    let fx_hp = FBig::try_from(fx).unwrap().with_precision(precision).value();
                    let fy_hp = FBig::try_from(fy).unwrap().with_precision(precision).value();
                    let candidate = hp + CBig::from_parts(&fx_hp * &zoom_re_hp, &fy_hp * &zoom_im_hp);
                    let length = test_orbit_hp(&candidate, self.max_iterations, self.bailout);
                    if length > best_length {
                        best_length = length;
                        best_offset = (fx * self.zoom.x, fy * self.zoom.y);
                        if length >= self.max_iterations {
                            break 'search_hp;
                        }
                    }
                }
            }
        }

        let off_re_hp = FBig::try_from(best_offset.0).unwrap().with_precision(precision).value();
        let off_im_hp = FBig::try_from(best_offset.1).unwrap().with_precision(precision).value();
        let hp = self.high_precision_position.as_ref().unwrap();
        let ref_center = hp + CBig::from_parts(off_re_hp, off_im_hp);
        let max_delta = (self.zoom.x + best_offset.0.abs()).hypot(self.zoom.y + best_offset.1.abs());
        let orbit = compute_reference_orbit(&ref_center, self.max_iterations, self.bailout, max_delta);
        self.set_reference(orbit, best_offset, ref_center);
    }

    fn render_smooth_perturbation(&self, pixels: &mut [u8], orbit: &ReferenceOrbit) {
        let lut = self.build_smooth_lut();
        let width = self.width;
        let max_iterations = self.max_iterations;

        // The same inputs the shader gets, so either path draws the same view.
        let basis = self.perturbation_basis(width as f64, self.height as f64);

        pixels
            .par_chunks_exact_mut(4)
            .enumerate()
            .by_uniform_blocks(self.chunk_size)
            .for_each(|(index, pixel)| {
                // Pixel centres, matching the shaders' @builtin(position).
                let px = (index % width) as f32 + 0.5;
                let py = (index / width) as f32 + 0.5;

                let (norm_sq, iterations) = iterate_perturbation(
                    orbit,
                    [
                        px * basis.d_step[0] + basis.d_origin[0],
                        py * basis.d_step[1] + basis.d_origin[1],
                    ],
                    basis.scale_exponent,
                    max_iterations,
                    self.bailout,
                );
                pixel.copy_from_slice(&self.shade(&lut, norm_sq, iterations));
            });
    }
}

impl Mandelbrot {
    /// Load state from a debug dump JSON, re-initializing non-serialized fields.
    pub fn load_state(json: &str) -> Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
        let defaults = Self::default();
        m.palettes = defaults.palettes;
        // The orbit is not in the dump, so the state is dirty however it saved.
        m.perturbation_active = false;
        m.perturbation_dirty = true;
        // A stale or hand-edited state file can name a palette that no longer exists.
        if m.selected_palette >= m.palettes.len() {
            m.selected_palette = 0;
        }
        Ok(m)
    }
}

impl Default for Mandelbrot {
    fn default() -> Self {
        let palettes = [
            ("Rust", vec!["#3e0000", "#6b1d09", "#9a542e", "#bf935c", "#d0c8a8"]),
            ("Cold Teal", vec!["#1B3A4B", "#3D6B7E", "#71C9CE", "#A6E3E9", "#E3FDFD"]),
            ("Sunset", vec!["#F9ED69", "#F08A5D", "#B83B5E", "#6A2C70"]),
        ];
        let palettes: Vec<(String, CatmullRomGradient)> = palettes
            .into_iter()
            .map(|(name, hex_list)| {
                (
                    name.to_string(),
                    GradientBuilder::new()
                        .html_colors(&hex_list)
                        .mode(colorgrad::BlendMode::Oklab)
                        .build::<CatmullRomGradient>()
                        .unwrap(),
                )
            })
            .collect();

        Self {
            width: 1280,
            height: 720,
            position: Vector { x: -0.5, y: 0.0 },
            zoom: Vector { x: 2.0, y: 1.125 },
            rendering: Rendering::Fast,
            bailout: f32::powf(2.0, 16.0),
            max_iterations: 1000,
            chunk_size: usize::pow(2, 8),
            period_length: 20,
            coloring: Coloring::LCH,
            exponent: 1.0,
            palettes,
            selected_palette: 0,
            high_precision_position: None,
            reference_orbit: None,
            perturbation_active: false,
            reference_offset: (0.0, 0.0),
            reference_point: None,
            perturbation_dirty: true,
        }
    }
}
