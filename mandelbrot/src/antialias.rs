//! Anti-aliasing: averages jittered subframes in linear light.
//!
//! A subframe is an ordinary sRGB frame with its sampling grid shifted by
//! [`subframe_offset`], and without the pixels that are [`Solid`] black.
//! [`Accumulator`] must match `accumulate.wgsl` bit for bit.

use rayon::prelude::*;

use crate::cancel::{Cancel, Cancelled};
use crate::mandelbrot::{INSIDE, Mandelbrot, Mapping, Pass};
use crate::srgb::{SRGB_ENCODE_SIZE, encode_sum, srgb_decode_table};

/// More samples change the mean by less than a rounding step.
pub const MAX_SAMPLES: usize = 256;

pub(crate) const DEFAULT_SAMPLES: usize = 16;

/// Subframe `index`'s offset from the pixel centre, in pixels, within [-½, ½).
/// The R2 sequence (Roberts, 2018), which covers the pixel evenly at any count.
/// Subframe 0 is at the centre.
pub fn subframe_offset(index: usize) -> (f64, f64) {
    const PLASTIC: f64 = 1.324_717_957_244_746;
    let along = |alpha: f64| (0.5 + index as f64 * alpha).fract() - 0.5;
    (along(1.0 / PLASTIC), along(1.0 / (PLASTIC * PLASTIC)))
}

/// Scales a sum to an index into [`crate::srgb::srgb_encode_table`]. The GPU takes it as a
/// uniform because its own division isn't exact.
pub fn resolve_scale(samples: usize) -> f32 {
    (SRGB_ENCODE_SIZE - 1) as f32 / samples.max(1) as f32
}

/// How far around a pixel the plain frame must be black for its subframes to leave it black. With less, more of the threads
/// that are thinner than a pixel get lost.
pub const SOLID_MARGIN: usize = 2;

/// The pixels in the black areas of a plain frame, which its subframes needn't iterate: most of them are inside the set, and
/// those take longest. Must match `solid.wgsl`.
pub(crate) struct Solid(Vec<bool>);

impl Solid {
    /// `plain` is RGBA. `None` if the frame is coloured by rank, as every pixel that escapes counts there, black or not.
    fn of(mandelbrot: &Mandelbrot, plain: &[u8]) -> Option<Self> {
        if mandelbrot.mapping == Mapping::Histogram {
            return None;
        }
        let width = mandelbrot.width.max(1);
        let near = |at: usize, end: usize| at.saturating_sub(SOLID_MARGIN)..(at + SOLID_MARGIN + 1).min(end);
        let pixels = plain.as_chunks::<4>().0;
        let height = pixels.len() / width;
        // As far as the margin reaches along a row, then along a column.
        let mut along = vec![false; pixels.len()];
        along
            .par_chunks_mut(width)
            .zip(pixels.par_chunks(width))
            .for_each(|(along, row)| {
                for (x, along) in along.iter_mut().enumerate() {
                    *along = row[near(x, width)].iter().all(|pixel| *pixel == INSIDE);
                }
            });
        let mut solid = vec![false; pixels.len()];
        solid.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            for (x, solid) in row.iter_mut().enumerate() {
                *solid = near(y, height).all(|y| along[y * width + x]);
            }
        });
        Some(Self(solid))
    }

    #[inline]
    pub(crate) fn covers(&self, index: usize) -> bool {
        self.0[index]
    }
}

/// Sums subframes in linear light. Alpha is always opaque, so it isn't summed.
#[derive(Default)]
pub struct Accumulator {
    sums: Vec<[f32; 3]>,
    samples: usize,
}

impl Accumulator {
    /// Keeps the allocation.
    pub fn clear(&mut self) {
        self.samples = 0;
    }

    pub fn samples(&self) -> usize {
        self.samples
    }

    /// Takes RGBA bytes. The first subframe sets the image size.
    pub fn add(&mut self, subframe: &[u8]) {
        let decode = srgb_decode_table();
        let pixels = subframe.len() / 4;
        if self.samples == 0 {
            self.sums.clear();
            self.sums.resize(pixels, [0.0; 3]);
        }
        assert_eq!(self.sums.len(), pixels, "a subframe of another size");
        self.sums
            .par_iter_mut()
            .zip(subframe.par_chunks_exact(4))
            .with_min_len(1 << 12)
            .for_each(|(sum, pixel)| {
                for (channel, &code) in sum.iter_mut().zip(pixel) {
                    *channel += decode[code as usize];
                }
            });
        self.samples += 1;
    }

    pub fn resolve(&self, pixels: &mut [u8]) {
        let scale = resolve_scale(self.samples);
        pixels
            .par_chunks_exact_mut(4)
            .zip(self.sums.par_iter())
            .with_min_len(1 << 12)
            .for_each(|(pixel, sum)| {
                for (code, &channel) in pixel.iter_mut().zip(sum) {
                    *code = encode_sum(channel, scale);
                }
                pixel[3] = 0xFF;
            });
    }
}

/// Progressive anti-aliasing of a still view.
#[derive(Default)]
pub struct Refinement {
    accumulator: Accumulator,
    subframe: Vec<u8>,
    solid: Option<Solid>,
}

impl Refinement {
    /// Draws subframe `index`, from 1 on, and writes the mean so far to `pixels`,
    /// which must hold the plain frame when `index` is 1. If cancelled, `pixels` is
    /// unchanged and the subframe isn't summed.
    pub fn refine(
        &mut self,
        mandelbrot: &Mandelbrot,
        index: usize,
        pixels: &mut [u8],
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        self.sum(mandelbrot, index, pixels, cancel)?;
        self.accumulator.resolve(pixels);
        Ok(())
    }

    fn sum(
        &mut self,
        mandelbrot: &Mandelbrot,
        index: usize,
        plain: &[u8],
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        if index <= 1 {
            self.accumulator.clear();
            self.accumulator.add(plain);
            self.solid = Solid::of(mandelbrot, plain);
        }
        debug_assert_eq!(index, self.accumulator.samples(), "subframes are drawn in order");
        self.subframe.resize(plain.len(), 0);
        let pass = Pass {
            jitter: subframe_offset(index),
            solid: self.solid.as_ref(),
        };
        mandelbrot.render_pass(&mut self.subframe, pass, cancel)?;
        self.accumulator.add(&self.subframe);
        Ok(())
    }
}

impl Mandelbrot {
    pub fn render_antialiased(&self, pixels: &mut [u8], samples: usize) {
        self.render(pixels);
        if samples <= 1 {
            return;
        }
        let mut refinement = Refinement::default();
        for index in 1..samples {
            refinement.sum(self, index, pixels, None).expect("nothing cancels it");
        }
        refinement.accumulator.resolve(pixels);
    }

    /// RGBA, row-major.
    pub fn image(&self, samples: usize) -> Vec<u8> {
        let mut pixels = vec![0; self.width * self.height * 4];
        self.render_antialiased(&mut pixels, samples);
        pixels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mandelbrot::{PIXEL_CENTRE, Rendering};
    use crate::testing::ready;
    use crate::vector::Vector;

    #[test]
    fn the_first_subframe_is_the_centre_and_the_rest_fill_the_pixel() {
        assert_eq!(subframe_offset(0), PIXEL_CENTRE);
        let offsets: Vec<(f64, f64)> = (0..64).map(subframe_offset).collect();
        for &(x, y) in &offsets {
            assert!((-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y), "({x}, {y})");
        }
        // The first eight cover every quadrant.
        for (sx, sy) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            assert!(offsets[..8].iter().any(|&(x, y)| x * sx > 0.0 && y * sy > 0.0));
        }
        let mean = offsets
            .iter()
            .fold((0.0, 0.0), |(a, b), &(x, y)| (a + x / 64.0, b + y / 64.0));
        assert!(mean.0.abs() < 0.02 && mean.1.abs() < 0.02, "{mean:?}");
    }

    #[test]
    fn every_code_decodes_and_encodes_back_to_itself() {
        let decode = srgb_decode_table();
        assert_eq!((decode[0], decode[255]), (0.0, 1.0));
        for code in 0..=255u8 {
            for samples in [1, 2, 3, 16, 255, MAX_SAMPLES] {
                let sum = (0..samples).fold(0.0f32, |sum, _| sum + decode[code as usize]);
                assert_eq!(encode_sum(sum, resolve_scale(samples)), code, "{code} x{samples}");
            }
        }
        assert!(decode.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn subframes_average_in_linear_light() {
        let mut accumulator = Accumulator::default();
        accumulator.add(&[0, 0, 0, 255, 255, 255, 255, 255]);
        accumulator.add(&[255, 255, 255, 255, 255, 255, 255, 255]);
        assert_eq!(accumulator.samples(), 2);
        let mut pixels = [0u8; 8];
        accumulator.resolve(&mut pixels);
        // Half of white in linear light is 188 in sRGB, not 128.
        assert_eq!(pixels, [188, 188, 188, 255, 255, 255, 255, 255]);

        accumulator.clear();
        accumulator.add(&[10, 20, 30, 255]);
        let mut pixel = [0u8; 4];
        accumulator.resolve(&mut pixel);
        assert_eq!(pixel, [10, 20, 30, 255]);
    }

    #[test]
    #[should_panic(expected = "another size")]
    fn a_subframe_of_another_size_is_refused() {
        let mut accumulator = Accumulator::default();
        accumulator.add(&[0; 8]);
        accumulator.add(&[0; 4]);
    }

    fn view(rendering: Rendering) -> Mandelbrot {
        let mut m = Mandelbrot::default();
        m.rendering = rendering;
        m.set_resolution(48, 32);
        m.position = Vector::new(-0.743_643_9, 0.131_825_9);
        m.set_zoom(2e-3);
        m.max_iterations = 500;
        m.update_perturbation_state();
        m
    }

    #[test]
    fn antialiasing_smooths_the_frame_and_one_sample_is_the_frame() {
        let m = view(Rendering::Smooth);
        let mut plain = vec![0u8; m.width * m.height * 4];
        m.render(&mut plain);
        assert!(m.image(1) == plain);
        let smoothed = m.image(8);
        assert!(smoothed != plain);
        assert!(smoothed.chunks(4).all(|p| p[3] == 0xFF));
        let mean = |p: &[u8]| p.iter().map(|&c| c as f64).sum::<f64>() / p.len() as f64;
        assert!((mean(&smoothed) - mean(&plain)).abs() < 8.0);
    }

    #[test]
    fn fast_and_smooth_average_alike() {
        assert!(view(Rendering::Fast).image(4) == view(Rendering::Smooth).image(4));
    }

    #[test]
    fn a_frame_is_refined_into_its_antialiased_image() {
        for rendering in [Rendering::Fast, Rendering::Smooth] {
            let m = view(rendering);
            let cancel = Cancel::new();
            let mut refinement = Refinement::default();
            let mut pixels = m.image(1);
            for index in 1..=3 {
                assert_eq!(refinement.refine(&m, index, &mut pixels, Some(&cancel)), Ok(()));
                assert!(pixels == m.image(index + 1));
            }
            cancel.cancel();
            let before = pixels.clone();
            assert_eq!(refinement.refine(&m, 4, &mut pixels, Some(&cancel)), Err(Cancelled));
            assert!(pixels == before);
            refinement.refine(&m, 4, &mut pixels, None).unwrap();
            assert!(pixels == m.image(5));
            let mut pixels = m.image(1);
            refinement.refine(&m, 1, &mut pixels, None).unwrap();
            assert!(pixels == m.image(2));
        }
    }

    #[test]
    fn solid_black_reaches_past_the_margin() {
        let mut m = Mandelbrot::default();
        for (width, height) in [(1, 1), (3, 9), (40, 23)] {
            m.set_resolution(width, height);
            let mut plain = vec![INSIDE; width * height];
            // Almost black, here and there.
            for at in (0..width * height).skip(7).step_by(61) {
                plain[at] = [0, 0, 1, 0xFF];
            }
            let solid = Solid::of(&m, plain.as_flattened()).unwrap();
            for index in 0..width * height {
                let (x, y) = (index % width, index / width);
                let black = (0..width * height)
                    .filter(|at| (at % width).abs_diff(x) <= SOLID_MARGIN && (at / width).abs_diff(y) <= SOLID_MARGIN)
                    .all(|at| plain[at] == INSIDE);
                assert_eq!(solid.covers(index), black, "({x}, {y}) of {width}x{height}");
            }
        }
        m.mapping = Mapping::Histogram;
        assert!(Solid::of(&m, &m.image(1)).is_none());
    }

    #[test]
    fn a_subframe_is_the_same_but_for_solid_black() {
        let jitter = subframe_offset(3);
        let mut home = Mandelbrot::default();
        home.max_iterations = 300;
        for (rendering, shaded, base) in [
            (Rendering::Smooth, false, &home),
            (Rendering::Smooth, true, &home),
            (Rendering::Fast, false, &home),
            (Rendering::Fast, true, &home),
            (Rendering::Smooth, false, &ready("minibrot60", 90, 51)),
            (Rendering::Fast, false, &ready("minibrot60", 90, 51)),
        ] {
            let mut m = base.clone();
            m.rendering = rendering;
            m.shading.relief = shaded;
            m.set_resolution(90, 51);
            m.update_perturbation_state();
            let plain = m.image(1);
            let solid = Solid::of(&m, &plain).unwrap();
            let (mut all, mut left) = (vec![0; plain.len()], vec![1; plain.len()]);
            m.render_jittered(&mut all, jitter);
            let pass = Pass {
                jitter,
                solid: Some(&solid),
            };
            m.render_pass(&mut left, pass, None).unwrap();
            let covered = (0..90 * 51).filter(|&at| solid.covers(at)).count();
            assert!(covered > 300, "{covered} pixels");
            for (at, (all, left)) in all.chunks(4).zip(left.chunks(4)).enumerate() {
                let expected = if solid.covers(at) { &INSIDE[..] } else { all };
                assert_eq!(left, expected, "pixel {at}, {rendering}, shaded {shaded}");
            }
        }
    }

    #[test]
    fn a_jittered_basis_samples_off_the_centre() {
        for zoom in [2e-3, 1e-9] {
            let mut m = view(Rendering::Smooth);
            m.set_zoom(zoom);
            m.rotation = 0.7;
            m.update_perturbation_state();
            let jitter = subframe_offset(5);
            let (x, y) = (10.5f32, 7.5f32);
            let shifted = (x + jitter.0 as f32, y + jitter.1 as f32);
            let spacing = m.pixel_spacing();
            let (moved, expected, scale) = if m.perturbation_active() {
                let (plain, jittered) = (m.perturbation_basis(), m.jittered_perturbation_basis(jitter));
                let scale = 2f64.powi(plain.scale_exponent);
                (jittered.at(x, y), plain.at(shifted.0, shifted.1), scale)
            } else {
                let (plain, jittered) = (m.view_basis(), m.jittered_view_basis(jitter));
                (jittered.at(x, y), plain.at(shifted.0, shifted.1), 1.0)
            };
            let error = ((moved[0] - expected[0]) as f64).hypot((moved[1] - expected[1]) as f64) * scale;
            assert!(error < 1e-2 * spacing, "{zoom:e}: off by {} pixels", error / spacing);
        }
    }
}
