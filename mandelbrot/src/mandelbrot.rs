use std::sync::Arc;

use colorgrad::{CatmullRomGradient, Color, Gradient, GradientBuilder};
use num::complex::Complex32;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strum::{Display, EnumIter, EnumString};

use crate::boundary_scanner::BoundaryScanner;
use dashu::complex::CBig;

use crate::perturbation::{
    BlaTable, DetailIterations, DetailTracker, ReferenceOrbit, complex_from_f64, compute_reference_orbit,
    iterate_perturbation, needs_perturbation, required_precision_bits, test_orbit_f64, test_orbit_hp, to_f64_parts,
};

/// Sub-pixel headroom the iteration budget is sized for. An eighth of a pixel
/// keeps the escape-time bands from crawling under a supersampled edge.
const DETAIL: f64 = 8.0;

/// Factor on the criterion's answer, covering the frame it cannot see — it
/// follows the reference's orbit alone. Two rather than the four that clears
/// every last capped pixel: the difference is a fraction of a percent of the
/// frame left unresolved, against half the iterations spent on every frame.
const DETAIL_MARGIN: usize = 2;

/// How far the criterion has to climb above the standing budget before the
/// budget follows it up.
///
/// The criterion is re-derived every frame and creeps up by an iteration or two
/// as the pixels shrink, and following that exactly means changing the budget
/// almost every frame — each change costing a reference orbit rebuild. An eighth
/// is fine enough that waiting for it never costs visible detail, given that
/// [`DETAIL_MARGIN`] has already doubled the answer, and coarse enough that the
/// creep alone crosses it about once a second.
const BUDGET_DEADBAND: usize = 8;

/// Half-size of the square patch [`Mandelbrot::probe`] samples, in units of
/// `zoom.x`.
///
/// Square, and sized from `zoom.x` alone, so that nothing the steering sees
/// depends on the window: a benchmark that steers by whatever happens to be on
/// screen is a different benchmark on every monitor. 0.4 stays inside the frame
/// for anything up to a 2.5:1 window, and bounding the aim to the middle of the
/// frame also bounds how far sideways a single step can shove the camera.
const PROBE_EXTENT: f64 = 0.4;

/// Power the score field is raised to before its centroid is taken.
///
/// The centroid of the raw field sits near the middle of the patch whatever is
/// in it; raising it first concentrates the weight on the strongest structure,
/// and four is enough to pick that out while still moving continuously as the
/// field does. Going further approaches a maximum, and a maximum is exactly the
/// discontinuity this exists to avoid.
const PROBE_SHARPNESS: f64 = 4.0;

/// Width of the Gaussian that pulls the target towards where the camera is
/// already pointed, in units of `zoom.x`.
///
/// Not a leash — at the far corner of the patch it is still worth a third of its
/// value at the aim, so genuinely better structure anywhere in frame wins. It
/// settles the case the steering has no other answer to: two patches of equal
/// promise on opposite sides, which without it trade the camera back and forth.
const PROBE_PROXIMITY: f64 = 0.4;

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

use super::vector::Vector;

/// A pixel → complex affine map, `c = x·step_x + y·step_y + origin`, taken at
/// the pixel centres a shader's `@builtin(position)` reports. The view rotation
/// is folded into the two step vectors, so no consumer ever handles an angle.
#[derive(Clone, Copy, Debug)]
pub struct ViewBasis {
    pub step_x: [f32; 2],
    pub step_y: [f32; 2],
    pub origin: [f32; 2],
}

impl ViewBasis {
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> Complex32 {
        Complex32::new(
            x * self.step_x[0] + y * self.step_y[0] + self.origin[0],
            x * self.step_x[1] + y * self.step_y[1] + self.origin[1],
        )
    }
}

/// What a coarse sample of the view found, from [`Mandelbrot::probe`].
#[derive(Clone, Copy, Debug)]
pub struct ViewProbe {
    /// Where the escape count varies fastest — the filaments, and so where a
    /// zoom should be pointed. An offset from the view centre along the view's
    /// own axes, in units of `zoom.x`, which [`Mandelbrot::zoom_toward_offset`]
    /// takes directly once scaled by `zoom.x`.
    pub focus: (f64, f64),
    /// Escape iteration near the top of the escaping samples. A percentile and
    /// not the maximum, so one freak sample beside the boundary cannot set the
    /// iteration budget for the whole frame.
    pub deep: usize,
    /// Share of samples that reached the cap without escaping.
    pub capped: f64,
}

/// The same map for the perturbation paths, carrying a `δc` scaled by
/// `2^scale_exponent` where [`ViewBasis`] carries an absolute `c`. From
/// [`Mandelbrot::perturbation_basis`].
#[derive(Clone, Copy, Debug)]
pub struct PerturbationBasis {
    pub d_step_x: [f32; 2],
    pub d_step_y: [f32; 2],
    pub d_origin: [f32; 2],
    pub scale_exponent: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mandelbrot {
    pub width: usize,
    pub height: usize,
    pub position: Vector,
    pub zoom: Vector<f64>,
    /// View rotation in radians, counter-clockwise in the complex plane. Older
    /// dumps predate it and were all axis-aligned, so it defaults to none.
    #[serde(default)]
    pub rotation: f64,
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

impl Mandelbrot {
    pub fn set_resolution(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
    }

    pub fn palettes(&self) -> &[(String, CatmullRomGradient)] {
        &self.palettes
    }

    /// `(cos θ, sin θ)` for the view rotation, kept in f64 so the basis vectors
    /// built from it only narrow to f32 once, at the end.
    fn rotor(&self) -> (f64, f64) {
        let (sin, cos) = self.rotation.sin_cos();
        (cos, sin)
    }

    /// Turns an offset given along the view's own axes into the complex plane.
    fn view_to_plane(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let (cos, sin) = self.rotor();
        (cos * x - sin * y, sin * x + cos * y)
    }

    /// The inverse: a complex-plane offset, measured along the view's axes.
    fn plane_to_view(&self, (re, im): (f64, f64)) -> (f64, f64) {
        let (cos, sin) = self.rotor();
        (cos * re + sin * im, -sin * re + cos * im)
    }

    /// The pixel → `c` map for a `viewport`-sized grid laid over a rectangle of
    /// half-size `half` about the view centre. The view itself is one such
    /// rectangle; the steering probe asks for a smaller, square one.
    fn basis_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64) -> ViewBasis {
        let (cos, sin) = self.rotor();
        // Unrotated, a pixel step is `2·half / viewport` along its own axis and
        // pixel (0, 0) sits at `-half` from the centre. Rotating a step by θ
        // turns `(a, b)` into `(a·cos - b·sin, a·sin + b·cos)`.
        let step = (
            2.0 * half.0 / viewport_width.max(1.0),
            2.0 * half.1 / viewport_height.max(1.0),
        );
        let corner = (-half.0, -half.1);

        ViewBasis {
            step_x: [(cos * step.0) as f32, (sin * step.0) as f32],
            step_y: [(-sin * step.1) as f32, (cos * step.1) as f32],
            origin: [
                self.position.x + (cos * corner.0 - sin * corner.1) as f32,
                self.position.y + (sin * corner.0 + cos * corner.1) as f32,
            ],
        }
    }

    /// The pixel → `c` map the direct paths read. Derived here rather than in the
    /// renderer so the two CPU paths and the shader cannot drift apart.
    pub fn view_basis(&self, viewport_width: f64, viewport_height: f64) -> ViewBasis {
        self.basis_for((self.zoom.x, self.zoom.y), viewport_width, viewport_height)
    }

    /// Samples a square patch of the view on a `grid × grid` lattice and reports
    /// where its structure is.
    ///
    /// The aim point straddles the set rather than sitting on either side of it,
    /// and both sides matter. Steering at the longest-lived sample walks the
    /// centre into the interior, where the frame goes black and escape counts run
    /// away without the view gaining any depth; steering at the centre of mass of
    /// the escape-time gradient drifts the other way, out into smooth exterior
    /// where there is nothing left to resolve. What works is escape-time
    /// variation measured *relative to the local count*, which is high wherever
    /// bands are packed together and low across a smooth deep edge.
    ///
    /// `aim` and the returned `focus` are offsets from the view centre along the
    /// view's own axes, in units of `zoom.x` — the units the whole flight is
    /// flown in, chosen because they are the only ones a window cannot change.
    /// Handing the current aim back in is what keeps the answer steady: see
    /// [`PROBE_PROXIMITY`].
    ///
    /// `None` for a view with nothing escaping in it at all.
    pub fn probe(&self, grid: usize, aim: (f64, f64)) -> Option<ViewProbe> {
        let grid = grid.max(4);
        let half = (PROBE_EXTENT * self.zoom.x, PROBE_EXTENT * self.zoom.x);
        // Hoisted: this runs every frame of a steered zoom, and rebuilding the
        // basis per sample would cost more than the iteration it guards.
        let perturbed = self
            .perturbation_active
            .then_some(self.reference_orbit.as_ref())
            .flatten()
            .map(|orbit| (orbit, self.perturbation_basis_for(half, grid as f64, grid as f64)));
        let direct = perturbed
            .is_none()
            .then(|| self.basis_for(half, grid as f64, grid as f64));

        let counts: Vec<usize> = (0..grid * grid)
            .into_par_iter()
            .map(|index| {
                let (x, y) = ((index % grid) as f32 + 0.5, (index / grid) as f32 + 0.5);
                match (&perturbed, &direct) {
                    (Some((orbit, basis)), _) => {
                        let d = [
                            x * basis.d_step_x[0] + y * basis.d_step_y[0] + basis.d_origin[0],
                            x * basis.d_step_x[1] + y * basis.d_step_y[1] + basis.d_origin[1],
                        ];
                        iterate_perturbation(orbit, d, basis.scale_exponent, self.max_iterations, self.bailout).1
                    }
                    (_, Some(basis)) => self.iterate(&basis.at(x, y)).1,
                    _ => self.max_iterations,
                }
            })
            .collect();

        let capped = counts.iter().filter(|n| **n >= self.max_iterations).count();

        let mut escaping: Vec<usize> = counts.iter().copied().filter(|n| *n < self.max_iterations).collect();
        if escaping.is_empty() {
            return None;
        }
        escaping.sort_unstable();
        let deep = escaping[(escaping.len() - 1) * 99 / 100];

        // Score every cell by how fast the escape count varies *relative to its
        // own size*.
        //
        // Absolute variation picks the largest structure in frame, and the
        // largest structure near the default view is the valley between the
        // cardioid and the period-2 bulb — which runs into the parabolic point at
        // -0.75, where the dynamics is neutral, escape times explode, and a frame
        // at a zoom of only 1e-5 needs fifty thousand iterations to show anything
        // but black. Dividing by the local count instead prefers filigree, whose
        // bands are close together wherever they sit, over a smooth deep edge,
        // whose counts are large but locally flat.
        let at =
            |i: i64, j: i64| counts[j.clamp(0, grid as i64 - 1) as usize * grid + i.clamp(0, grid as i64 - 1) as usize];
        let scores: Vec<f64> = (0..grid * grid)
            .map(|index| {
                let (i, j) = ((index % grid) as i64, (index / grid) as i64);
                let here = counts[index] as f64;
                let spread: f64 = [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)]
                    .iter()
                    .map(|(di, dj)| (at(i + di, j + dj) as f64 - here).abs())
                    .sum();
                spread / (1.0 + here)
            })
            .collect();

        // Smooth the field before anything is read off it. The counts underneath
        // are chaotic from cell to cell — neighbouring samples of a boundary
        // region land on unrelated iteration counts — so an unsmoothed field has
        // its strongest cell change places for reasons that have nothing to do
        // with where the structure is.
        let blurred: Vec<f64> = (0..grid * grid)
            .map(|index| {
                let (i, j) = ((index % grid) as i64, (index / grid) as i64);
                let sum: f64 = (-1i64..=1)
                    .flat_map(|dj| (-1i64..=1).map(move |di| (di, dj)))
                    .map(|(di, dj)| {
                        let (ni, nj) = ((i + di).clamp(0, grid as i64 - 1), (j + dj).clamp(0, grid as i64 - 1));
                        scores[nj as usize * grid + ni as usize]
                    })
                    .sum();
                sum / 9.0
            })
            .collect();

        // Cell centres, as offsets from the view centre in units of `zoom.x`.
        let offset = |i: usize| (2.0 * (i as f64 + 0.5) / grid as f64 - 1.0) * PROBE_EXTENT;

        // Aim at the field's centroid rather than at its strongest cell.
        //
        // A maximum is a discontinuous function of the counts: two cells trade
        // places by a percent and the aim jumps a third of the frame, which is
        // what the shake was. A centroid moves as far as the field moved and no
        // further, and it lands between cells, so the lattice's own coarseness
        // stops being something the camera can feel.
        let peak = blurred.iter().copied().fold(0.0, f64::max);
        let focus = if peak > 0.0 {
            let (mut weight, mut centroid) = (0.0, (0.0, 0.0));
            for (index, score) in blurred.iter().enumerate() {
                let (x, y) = (offset(index % grid), offset(index / grid));
                let reach = (x - aim.0).hypot(y - aim.1) / PROBE_PROXIMITY;
                let w = (score / peak).powf(PROBE_SHARPNESS) * (-0.5 * reach * reach).exp();
                weight += w;
                centroid.0 += w * x;
                centroid.1 += w * y;
            }
            if weight > 0.0 {
                (centroid.0 / weight, centroid.1 / weight)
            } else {
                aim
            }
        } else {
            // A field with no variation anywhere has nothing to say about where
            // to go; carry on as we were rather than lurching to the centre.
            aim
        };

        Some(ViewProbe {
            focus,
            deep,
            capped: capped as f64 / counts.len() as f64,
        })
    }

    /// Zooms by `factor` about the point `offset` from the view centre, given
    /// along the view's own axes and before the rotation is applied. That point
    /// keeps its place on screen. Moves the f32 position and the high-precision
    /// one together, so the two cannot drift apart.
    pub fn zoom_toward_offset(&mut self, offset: (f64, f64), factor: f64) {
        let (cos, sin) = self.rotor();
        let target = (
            self.position.x as f64 + cos * offset.0 - sin * offset.1,
            self.position.y as f64 + sin * offset.0 + cos * offset.1,
        );

        // Before the zoom is applied: this reads the view size it is shrinking.
        self.zoom_hp_offset(offset, factor);
        self.zoom.x *= factor;
        self.zoom.y *= factor;
        self.position.x = (target.0 + (self.position.x as f64 - target.0) * factor) as f32;
        self.position.y = (target.1 + (self.position.y as f64 - target.1) * factor) as f32;

        // At depth the f32 update above is a no-op, the step having underflowed
        // relative to the position, so the high-precision value is the truth.
        if let Some(hp) = &self.high_precision_position {
            let [x, y] = to_f64_parts(hp);
            (self.position.x, self.position.y) = (x as f32, y as f32);
        }
    }

    /// The same, naming the point as a viewport fraction: `(0.5, 0.5)` is the
    /// view centre and `(0, 0)` its top-left corner. This is the one the pointer
    /// uses; the flight uses the offset form, which no window can influence.
    pub fn zoom_toward(&mut self, frac_x: f64, frac_y: f64, factor: f64) {
        let offset = ((2.0 * frac_x - 1.0) * self.zoom.x, (2.0 * frac_y - 1.0) * self.zoom.y);
        self.zoom_toward_offset(offset, factor);
    }

    /// The same question as [`ReferenceOrbit::iterations_for_detail`] for a view
    /// too shallow for perturbation, where there is no stored reference to read:
    /// iterate the centre's own orbit in f64 instead.
    fn detail_iterations_direct(&self, pixel_spacing: f64) -> DetailIterations {
        let Some(mut tracker) = DetailTracker::new(pixel_spacing, self.bailout, DETAIL) else {
            return DetailIterations::Bounded;
        };
        let (cre, cim) = (self.position.x as f64, self.position.y as f64);
        let (mut zre, mut zim) = (0.0f64, 0.0f64);
        for n in 0..self.max_iterations {
            if tracker.step([zre, zim]) {
                return DetailIterations::Sufficient(n + 1);
            }
            let next = zre * zre - zim * zim + cre;
            zim = 2.0 * zre * zim + cim;
            zre = next;
            if zre * zre + zim * zim > self.bailout as f64 {
                return tracker.verdict(Some(n + 1), n + 1);
            }
        }
        tracker.verdict(None, self.max_iterations)
    }

    /// The iteration cap for the current view.
    ///
    /// The three answers [`DetailTracker`] can give are exactly the three cases:
    /// enough, not enough, and no amount would help.
    ///
    /// The result is held inside a deadband rather than tracked exactly. It is
    /// re-derived every frame from a criterion that moves a few percent as the
    /// view drifts, and every change to it costs a reference orbit rebuild — so
    /// following it exactly means a budget that flickers and a renderer that
    /// spends its time rebuilding. Quantising to octaves is worse still: it turns
    /// a three percent change in the requirement into a doubling, which is what
    /// made this oscillate between 65536 and 131072 eleven times in one descent.
    pub fn suggested_max_iterations(&self, viewport_width: f64) -> usize {
        let spacing = 2.0 * self.zoom.x / viewport_width.max(1.0);
        let verdict = match self.reference_orbit.as_ref().filter(|_| self.perturbation_active) {
            Some(orbit) => orbit.iterations_for_detail(spacing, self.bailout, DETAIL),
            None => self.detail_iterations_direct(spacing),
        };

        let needed = match verdict {
            // The margin covers what the criterion cannot see: it follows one
            // orbit, and a frame has boundary running through all of it rather
            // than only beside the reference, so its answer lands short.
            DetailIterations::Sufficient(n) | DetailIterations::Truncated(n) => n * DETAIL_MARGIN + 64,
            // More iterations would only confirm that a black region is black, so
            // hold — and let the steering move the view off it.
            DetailIterations::Bounded => return self.max_iterations,
        }
        .clamp(64, 1 << 22);

        let current = self.max_iterations;
        if needed > current + current / BUDGET_DEADBAND {
            // Rate-limited: the estimate for a truncated orbit is an extrapolation
            // and one bad frame should not be able to run the budget away.
            needed.min(current.saturating_mul(4))
        } else if needed * 4 < current {
            // Well clear of what the view needs, so give the rest back. Two
            // octaves rather than one: the criterion follows a single orbit, and
            // a reference that lands on a orbit running closer to the boundary
            // than the last one answers five times higher for the same view.
            // Shedding on anything tighter chases those spikes back down one
            // frame after following them up.
            needed
        } else {
            current
        }
    }

    /// An upper bound on `|δc|` anywhere in the view, for a reference sitting
    /// `offset` from its centre. Rotation turns the corners but not their
    /// distance from the centre, so the half-diagonal bounds every angle.
    fn max_delta(&self, offset: (f64, f64)) -> f64 {
        offset.0.hypot(offset.1) + self.zoom.x.hypot(self.zoom.y)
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
        let basis = self.view_basis(self.width as f64, self.height as f64);
        let lut = self.build_smooth_lut();

        pixels
            .par_chunks_exact_mut(4)
            .enumerate()
            .by_uniform_blocks(self.chunk_size)
            .for_each(|(index, pixel)| {
                // Pixel centres, matching the shaders' @builtin(position).
                let x = (index % self.width) as f32 + 0.5;
                let y = (index / self.width) as f32 + 0.5;

                let (z, iterations) = self.iterate(&basis.at(x, y));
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

    fn iterate_inner(&self, c: &Complex32) -> (Complex32, usize) {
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

    pub fn zoom(&mut self, x: f32, y: f32, zoom_factor: f32) {
        let basis = self.view_basis(self.width as f64, self.height as f64);
        let (cos, sin) = self.rotor();
        let offset = (
            (x as f64 / self.width as f64 * 2.0 - 1.0) * self.zoom.x,
            (y as f64 / self.height as f64 * 2.0 - 1.0) * self.zoom.y,
        );

        if let Some(hp) = &mut self.high_precision_position {
            let precision = hp.precision();
            *hp += complex_from_f64(
                cos * offset.0 - sin * offset.1,
                sin * offset.0 + cos * offset.1,
                precision,
            );
        }

        let center = basis.at(x, y);
        self.position = Vector::new(center.re, center.im);
        self.zoom.x *= zoom_factor as f64;
        self.zoom.y *= zoom_factor as f64;
        self.perturbation_dirty = true;
    }

    pub fn pan(&mut self, screen_dx: f64, screen_dy: f64) {
        let (cos, sin) = self.rotor();
        // A drag is given in the rotated frame the viewer sees, so turn it before
        // it moves a position that is not rotated.
        let screen = (
            screen_dx * 2.0 * self.zoom.x / 1000.0,
            screen_dy * 2.0 * self.zoom.y / 1000.0,
        );
        let delta = (cos * screen.0 - sin * screen.1, sin * screen.0 + cos * screen.1);
        self.position.x -= delta.0 as f32;
        self.position.y -= delta.1 as f32;

        if let Some(hp) = &mut self.high_precision_position {
            let precision = hp.precision();
            *hp -= complex_from_f64(delta.0, delta.1, precision);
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
    /// Carries the high-precision centre through a zoom, `offset` being the
    /// fixed point in the view's own axes as [`Self::zoom_toward_offset`] takes
    /// it. The centre travels `(1 - factor)` of the way to it. Call before
    /// modifying zoom.
    fn zoom_hp_offset(&mut self, offset: (f64, f64), zoom_factor: f64) {
        let (cos, sin) = self.rotor();
        if let Some(hp) = &mut self.high_precision_position {
            let step = (offset.0 * (1.0 - zoom_factor), offset.1 * (1.0 - zoom_factor));
            let precision = hp.precision();
            *hp += complex_from_f64(cos * step.0 - sin * step.1, sin * step.0 + cos * step.1, precision);
        }
        self.perturbation_dirty = true;
    }

    /// Makes the next [`Self::update_perturbation_state`] search for a reference
    /// from scratch instead of keeping the current one.
    ///
    /// For changes that leave the reference valid but badly placed. A rotation
    /// turns the view's frame about a fixed centre: the old reference still
    /// renders correctly, but it was picked from candidates along the old axes
    /// and may now sit outside the frame. The reuse check alone would keep it,
    /// because it accepts anything within twice the view's extents. Cleared
    /// rather than rebuilt here, so a run of calls costs only the one search.
    pub fn replace_reference(&mut self) {
        self.reference_point = None;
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

                // Measured along the view's own axes: a rotated view's extents are
                // not the complex plane's.
                let (along_x, along_y) = self.plane_to_view((off_re, off_im));
                let in_viewport = along_x.abs() < 2.0 * self.zoom.x && along_y.abs() < 2.0 * self.zoom.y;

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
                    let max_delta = self.max_delta(self.reference_offset);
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
    /// origin`, pre-divided by `2^scale_exponent`, over a rectangle of half-size
    /// `half` about the view centre — [`Self::basis_for`]'s counterpart.
    fn perturbation_basis_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64) -> PerturbationBasis {
        // The shaders sample pixel centres, so for a fragment coordinate p,
        //   dc = R(θ) * ((p / viewport * 2 - 1) * half) - reference_offset
        // and the rotation folds into the per-pixel steps exactly as it does in
        // `basis_for`, leaving the same affine map with one term per axis.
        let (cos, sin) = self.rotor();
        let step = (
            2.0 * half.0 / viewport_width.max(1.0),
            2.0 * half.1 / viewport_height.max(1.0),
        );
        let corner = (-half.0, -half.1);
        let origin_re = cos * corner.0 - sin * corner.1 - self.reference_offset.0;
        let origin_im = sin * corner.0 + cos * corner.1 - self.reference_offset.1;

        // The correction is iterated scaled, as δ = S·w with S = 2^k. Taking k
        // from the rectangle's size hands the loop a δc/S of order one, clear of
        // f32's exponent floor — δc itself is subnormal below ~1e-38, zero below
        // ~1e-45.
        let extent = half.0.abs().max(half.1.abs());
        let scale_exponent = if extent > 0.0 { extent.log2().floor() as i32 } else { 0 };
        let unscale = (2.0f64).powi(-scale_exponent.clamp(-1020, 1020));

        PerturbationBasis {
            d_step_x: [(cos * step.0 * unscale) as f32, (sin * step.0 * unscale) as f32],
            d_step_y: [(-sin * step.1 * unscale) as f32, (cos * step.1 * unscale) as f32],
            d_origin: [(origin_re * unscale) as f32, (origin_im * unscale) as f32],
            scale_exponent,
        }
    }

    /// The basis for the view itself, which is what both renderers draw.
    pub fn perturbation_basis(&self, viewport_width: f64, viewport_height: f64) -> PerturbationBasis {
        self.perturbation_basis_for((self.zoom.x, self.zoom.y), viewport_width, viewport_height)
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
            let max_delta = self.max_delta((0.0, 0.0));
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

        // Both searches lay their candidate grids along the view's own axes and
        // turn each candidate into the complex plane, so a rotated view searches
        // the frame it shows rather than an axis-aligned box that pokes out past
        // its sides. `best_offset` stays in the plane, which is what
        // `reference_offset` and `max_delta` take.
        let steps = [-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4];

        // f64 search: fast but can't distinguish points at deep zoom
        let f64_useful = self.zoom.x > 1e-10; // f64 has ~15 digits
        if f64_useful {
            'search_f64: for &fx in &steps {
                for &fy in &steps {
                    if fx == 0.0 && fy == 0.0 {
                        continue;
                    }
                    let (off_re, off_im) = self.view_to_plane((fx * 2.0 * self.zoom.x, fy * 2.0 * self.zoom.y));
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
            let hp_steps = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8];
            'search_hp: for &fx in &hp_steps {
                for &fy in &hp_steps {
                    if fx == 0.0 && fy == 0.0 {
                        continue;
                    }
                    // The offset is only a candidate position, so f64 carries it
                    // fine; what needs the precision is the centre it is added to.
                    // Building the candidate from the same f64 offset that
                    // `best_offset` records also means the point tested here is
                    // exactly the point the reference is built at below.
                    let offset = self.view_to_plane((fx * self.zoom.x, fy * self.zoom.y));
                    let candidate = hp + complex_from_f64(offset.0, offset.1, precision);
                    let length = test_orbit_hp(&candidate, self.max_iterations, self.bailout);
                    if length > best_length {
                        best_length = length;
                        best_offset = offset;
                        if length >= self.max_iterations {
                            break 'search_hp;
                        }
                    }
                }
            }
        }

        let hp = self.high_precision_position.as_ref().unwrap();
        let ref_center = hp + complex_from_f64(best_offset.0, best_offset.1, precision);
        let max_delta = self.max_delta(best_offset);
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
                        px * basis.d_step_x[0] + py * basis.d_step_y[0] + basis.d_origin[0],
                        px * basis.d_step_x[1] + py * basis.d_step_y[1] + basis.d_origin[1],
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
            rotation: 0.0,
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
