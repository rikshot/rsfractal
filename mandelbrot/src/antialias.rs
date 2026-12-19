//! Anti-aliasing by jittered subframes: the view drawn again with every pixel
//! sampled off its centre, and the subframes averaged in linear light.
//!
//! One sample at each pixel's centre aliases wherever the image has detail
//! finer than a pixel, which beside the boundary is everywhere: neighbouring
//! pixels land on unrelated escape counts, and the frame speckles. The mean of
//! samples spread over each pixel converges on the pixel's average colour, a
//! box filter, which is what the speckle is an error against.
//!
//! A subframe is an ordinary frame whose sampling grid is shifted, by
//! [`subframe_offset`], in the pixel → `c` map itself: the corner of
//! [`Mandelbrot::jittered_view_basis`] and
//! [`Mandelbrot::jittered_perturbation_basis`] moves, in f64, before either is
//! narrowed to f32, and the loops are untouched. So the CPU and the GPU draw a
//! subframe alike to the bit, as they draw a frame. They average alike too:
//! both decode the sRGB bytes each subframe is drawn as through
//! [`srgb_decode_table`], sum them in f32 in subframe order, and encode the
//! mean through the shared [`srgb_encode_table`] — `accumulate.wgsl` on the GPU
//! is [`Accumulator`] operation for operation. Averaging the bytes rather than
//! the colours before they are encoded costs a subframe at most half a code
//! value, which the average shrinks; in return the fractal shaders stay as they
//! are and an accumulated image is checked as a frame is, byte for byte.

use rayon::prelude::*;

use crate::cancel::{Cancel, Cancelled};
use crate::mandelbrot::{Mandelbrot, SRGB_ENCODE_SIZE, srgb_encode_table};

/// The most samples per pixel a view may ask for. Past a few hundred the mean
/// moves by less than the encode's own rounding.
pub const MAX_SAMPLES: usize = 256;

/// Samples per pixel a new view averages. Sixteen take the speckle on flight
/// frames to about a quarter of its single-sample size; twice as many would
/// take twice as long for another factor of √2.
pub const DEFAULT_SAMPLES: usize = 16;

/// Subframe `index`'s jitter: where it samples each pixel, as an offset from the
/// pixel's centre in pixels along the view's own axes, each within [-½, ½).
///
/// The R2 sequence (Roberts, 2018): `frac(½ + n·α)` for α the reciprocals of the
/// plastic number and its square, shifted to be centred. Its points fill the
/// pixel evenly at every count rather than only at squares, so a progressive
/// image converges smoothly and can stop anywhere; and subframe 0 lands on the
/// centre itself, so the first subframe is the plain frame. In f64, exactly, so
/// every renderer and every platform jitters subframe `n` the same way.
pub fn subframe_offset(index: usize) -> (f64, f64) {
    const PLASTIC: f64 = 1.324_717_957_244_746;
    let along = |alpha: f64| (0.5 + index as f64 * alpha).fract() - 0.5;
    (along(1.0 / PLASTIC), along(1.0 / (PLASTIC * PLASTIC)))
}

/// The linear light each sRGB byte stands for: [`srgb_encode_table`]'s inverse
/// on its 256 codes, from the sRGB curve in f64 and rounded once. Every code
/// encodes back to itself, so one subframe resolves to itself.
pub fn srgb_decode_table() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|code| {
            let c = code as f64 / 255.0;
            let linear = if c <= 0.040_45 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            linear as f32
        })
    })
}

/// What a sum of `samples` subframes is multiplied by to land on the encode
/// table: its last index over the count, correctly rounded here, so the GPU
/// takes it as a uniform rather than dividing loosely itself.
pub fn resolve_scale(samples: usize) -> f32 {
    (SRGB_ENCODE_SIZE - 1) as f32 / samples.max(1) as f32
}

/// A channel's sum through the encode table at `scale`: one product, clamped and
/// rounded ties to even, as `accumulate.wgsl`'s `encode` does. Nothing for a
/// compiler to fuse.
#[inline]
pub fn encode_sum(sum: f32, scale: f32) -> u8 {
    srgb_encode_table()[(sum * scale)
        .clamp(0.0, (SRGB_ENCODE_SIZE - 1) as f32)
        .round_ties_even() as usize]
}

/// Subframes of one view summed in linear light, per pixel and channel: what
/// [`Mandelbrot::render_antialiased`] averages, and the GUI's progressive
/// refinement on the CPU. A fractal pixel is always opaque, so alpha is not
/// summed: the mean is opaque too.
#[derive(Default)]
pub struct Accumulator {
    sums: Vec<[f32; 3]>,
    samples: usize,
}

impl Accumulator {
    /// Forgets every subframe, keeping the allocation for the next view's.
    pub fn clear(&mut self) {
        self.samples = 0;
    }

    /// How many subframes are summed.
    pub fn samples(&self) -> usize {
        self.samples
    }

    /// Adds a subframe, RGBA bytes as the renderers draw them. The first after
    /// a [`Self::clear`] sets the image's size; every later one has to match.
    pub fn add(&mut self, subframe: &[u8]) {
        let decode = srgb_decode_table();
        let pixels = subframe.len() / 4;
        if self.samples == 0 {
            self.sums.clear();
            self.sums.resize(pixels, [0.0; 3]);
        }
        assert_eq!(self.sums.len(), pixels, "a subframe of another size");
        // Zero plus the first subframe is that subframe exactly, which is what
        // the GPU's first pass stores.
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

    /// The mean of the subframes, encoded into `pixels` as RGBA bytes.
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

/// A still view's progressive anti-aliasing on the CPU: its subframes summed
/// so far, and the buffer the next is drawn into.
#[derive(Default)]
pub struct Refinement {
    accumulator: Accumulator,
    subframe: Vec<u8>,
}

impl Refinement {
    /// Forgets every subframe, for a new view, keeping the buffers.
    pub fn restart(&mut self) {
        self.accumulator.clear();
    }

    /// How many subframes are averaged: none until the first
    /// [`Self::refine`], which counts the frame on show as one.
    pub fn samples(&self) -> usize {
        self.accumulator.samples()
    }

    /// Draws the view's next subframe and leaves the mean of all of them in
    /// `pixels`, which holds the frame on show: as the first subframe, the
    /// plain frame, when nothing is summed yet. Cancelled, `pixels` is left
    /// as it was, and the subframe is not summed.
    pub fn refine(
        &mut self,
        mandelbrot: &Mandelbrot,
        pixels: &mut [u8],
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        if self.samples() == 0 {
            self.accumulator.add(pixels);
        }
        self.subframe.resize(pixels.len(), 0);
        let jitter = subframe_offset(self.samples());
        mandelbrot.render_cancellable(&mut self.subframe, jitter, cancel)?;
        self.accumulator.add(&self.subframe);
        self.accumulator.resolve(pixels);
        Ok(())
    }
}

impl Mandelbrot {
    /// The view anti-aliased: the mean of `samples` subframes jittered by
    /// [`subframe_offset`], in linear light — what the GUI shows once its
    /// progressive refinement has drawn that many, on either renderer. One
    /// sample is [`Self::render`] itself. Each subframe costs a frame, and the
    /// sums take twelve bytes a pixel besides.
    pub fn render_antialiased(&self, pixels: &mut [u8], samples: usize) {
        self.render(pixels);
        if samples <= 1 {
            return;
        }
        let mut accumulator = Accumulator::default();
        accumulator.add(pixels);
        let mut subframe = vec![0u8; pixels.len()];
        for index in 1..samples {
            self.render_jittered(&mut subframe, subframe_offset(index));
            accumulator.add(&subframe);
        }
        accumulator.resolve(pixels);
    }

    /// [`Self::render_antialiased`] into a buffer of its own: RGBA, row-major.
    pub fn image(&self, samples: usize) -> Vec<u8> {
        let mut pixels = vec![0; self.width * self.height * 4];
        self.render_antialiased(&mut pixels, samples);
        pixels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mandelbrot::{PIXEL_CENTRE, Rendering, linear_to_srgb};
    use crate::vector::Vector;

    #[test]
    fn the_first_subframe_is_the_centre_and_the_rest_fill_the_pixel() {
        assert_eq!(subframe_offset(0), PIXEL_CENTRE);
        let offsets: Vec<(f64, f64)> = (0..64).map(subframe_offset).collect();
        for &(x, y) in &offsets {
            assert!((-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y), "({x}, {y})");
        }
        // Every quarter of the pixel is sampled within the first eight, and the
        // samples balance about the centre.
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
            assert_eq!(linear_to_srgb(decode[code as usize]), code);
            for samples in [1, 2, 3, 16, 255, MAX_SAMPLES] {
                // The same value summed in order, as the accumulator sums it.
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

        // Cleared, it starts again, at a new size.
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
        let mut m = Mandelbrot {
            rendering,
            ..Default::default()
        };
        m.set_resolution(48, 32);
        m.position = Vector::new(-0.743_643_9, 0.131_825_9);
        m.zoom_toward_offset((0.0, 0.0), 2e-3 / m.zoom.x);
        m.max_iterations = 500;
        m.update_perturbation_state();
        m
    }

    fn render(m: &Mandelbrot, samples: usize) -> Vec<u8> {
        let mut pixels = vec![0u8; m.width * m.height * 4];
        m.render_antialiased(&mut pixels, samples);
        pixels
    }

    /// One sample is the plain frame; more change the speckled pixels and leave
    /// most of the frame within a few codes of where it was.
    #[test]
    fn antialiasing_smooths_the_frame_and_one_sample_is_the_frame() {
        let m = view(Rendering::Smooth);
        let mut plain = vec![0u8; m.width * m.height * 4];
        m.render(&mut plain);
        assert!(render(&m, 1) == plain);
        let smoothed = render(&m, 8);
        assert!(smoothed != plain);
        assert!(smoothed.chunks(4).all(|p| p[3] == 0xFF));
        // The mean over the frame is about where it was: the samples spread
        // about each centre.
        let mean = |p: &[u8]| p.iter().map(|&c| c as f64).sum::<f64>() / p.len() as f64;
        assert!((mean(&smoothed) - mean(&plain)).abs() < 8.0);
    }

    /// Each subframe holds Fast to Smooth's image, so their means agree too.
    #[test]
    fn fast_and_smooth_average_alike() {
        assert!(render(&view(Rendering::Fast), 4) == render(&view(Rendering::Smooth), 4));
    }

    /// Refined a subframe at a time, the frame on show becomes the image the
    /// one call draws. Given up, the frame and its sums stay as they were; and
    /// a new view starts over.
    #[test]
    fn a_frame_is_refined_into_its_antialiased_image() {
        for rendering in [Rendering::Fast, Rendering::Smooth] {
            let m = view(rendering);
            let cancel = Cancel::new();
            let mut refinement = Refinement::default();
            let mut pixels = render(&m, 1);
            for samples in 2..=4 {
                assert_eq!(refinement.refine(&m, &mut pixels, Some(&cancel)), Ok(()));
                assert_eq!(refinement.samples(), samples);
                assert!(pixels == render(&m, samples));
            }
            cancel.cancel();
            let before = pixels.clone();
            assert_eq!(refinement.refine(&m, &mut pixels, Some(&cancel)), Err(Cancelled));
            assert!(refinement.samples() == 4 && pixels == before);
            refinement.restart();
            let mut pixels = render(&m, 1);
            refinement.refine(&m, &mut pixels, None).unwrap();
            assert!(pixels == render(&m, 2));
        }
    }

    /// A jittered basis is the plain one shifted by the jitter, to within f32's
    /// rounding of the pixel's position, directly and perturbed alike.
    #[test]
    fn a_jittered_basis_samples_off_the_centre() {
        for zoom in [2e-3, 1e-9] {
            let mut m = view(Rendering::Smooth);
            m.zoom_toward_offset((0.0, 0.0), zoom / m.zoom.x);
            m.rotation = 0.7;
            m.update_perturbation_state();
            let (w, h) = (m.width as f64, m.height as f64);
            let jitter = subframe_offset(5);
            let (x, y) = (10.5f32, 7.5f32);
            let shifted = (x + jitter.0 as f32, y + jitter.1 as f32);
            let spacing = 2.0 * m.zoom.x / w;
            let (moved, expected) = if m.perturbation_active {
                let (plain, jittered) = (m.perturbation_basis(w, h), m.jittered_perturbation_basis(w, h, jitter));
                let scale = 2f64.powi(plain.scale_exponent);
                let (a, b) = (jittered.at(x, y), plain.at(shifted.0, shifted.1));
                (
                    [a[0] as f64 * scale, a[1] as f64 * scale],
                    [b[0] as f64 * scale, b[1] as f64 * scale],
                )
            } else {
                let (a, b) = (
                    m.jittered_view_basis(w, h, jitter).at(x, y),
                    m.view_basis(w, h).at(shifted.0, shifted.1),
                );
                ([a.re as f64, a.im as f64], [b.re as f64, b.im as f64])
            };
            let error = (moved[0] - expected[0]).hypot(moved[1] - expected[1]);
            assert!(error < 1e-2 * spacing, "{zoom:e}: off by {} pixels", error / spacing);
        }
    }
}
