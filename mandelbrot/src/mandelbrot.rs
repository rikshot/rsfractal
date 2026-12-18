use std::sync::Arc;

use colorgrad::{CatmullRomGradient, Color, Gradient, GradientBuilder};
use num::complex::Complex32;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strum::{Display, EnumIter, EnumString};

use crate::boundary_scanner::BoundaryScanner;
use dashu::complex::CBig;

use crate::perturbation::{
    DetailIterations, ReferenceOrbit, complex_from_f64, compute_reference_orbit, detail_iterations_f64,
    iterate_perturbation, needs_perturbation, required_precision_bits, scale_exponent_for, test_orbit_f64,
    test_orbit_hp, to_f64_parts,
};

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

/// The deepest zoom there is. `zoom` and the δc basis derived from it are f64,
/// whose smallest normal is ~2.2e-308, and the scale exponent the perturbation
/// loops start from has to stay inside f64's exponent range too.
pub const MIN_ZOOM: f64 = 1e-300;

/// Bits a reference orbit may fall behind the precision the zoom asks for
/// before it is replaced. Measured on four views from 1e-10 to 1e-100: an orbit
/// computed this far short renders every pixel as one at full precision does,
/// and eight bits further the shallowest starts to change.
const PRECISION_SLACK: usize = 24;

/// Entries in the palette table both renderers sample: texels of the shader's
/// `Rgba8UnormSrgb` colour texture, and the CPU's decoded copy of the same.
pub const COLORING_LUT_SIZE: usize = 4096;

/// The sRGB encoding an sRGB render target applies on the way out. Tabulated
/// because it runs on every channel of every pixel; at this size the table is
/// within a hundredth of a code value of the exact curve.
const SRGB_ENCODE_SIZE: usize = 1 << 16;

fn srgb_encode_table() -> &'static [u8; SRGB_ENCODE_SIZE] {
    static TABLE: std::sync::OnceLock<Box<[u8; SRGB_ENCODE_SIZE]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([0u8; SRGB_ENCODE_SIZE]);
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f32 / (SRGB_ENCODE_SIZE - 1) as f32;
            *slot = Color::from_linear_rgba(c, c, c, 1.0).to_rgba8()[0];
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
    /// Escape iteration near the top of the escaping samples, for the steered
    /// zoom's readout. A percentile and not the maximum, so one freak sample
    /// beside the boundary does not make the number jump about.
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

impl PerturbationBasis {
    /// `δc/S` at pixel `(x, y)`: what [`iterate_perturbation`] takes.
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> [f32; 2] {
        [
            x * self.d_step_x[0] + y * self.d_step_y[0] + self.d_origin[0],
            x * self.d_step_x[1] + y * self.d_step_y[1] + self.d_origin[1],
        ]
    }
}

/// Where a pixel's escape count comes from: the direct loop for a shallow view,
/// or the perturbation loop around the active reference for a deep one. Built
/// once per frame, so the per-pixel loops neither re-derive a basis nor decide
/// again which path they are on.
enum Sampler<'a> {
    Direct(ViewBasis),
    Perturbed(&'a ReferenceOrbit, PerturbationBasis),
}

/// The centre of pixel `index` in a row-major grid `width` wide: the coordinate
/// a shader's `@builtin(position)` reports for it.
#[inline]
pub(crate) fn pixel_centre(index: usize, width: usize) -> (f32, f32) {
    ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5)
}

/// Fields a dump lacks take their defaults, so a dump from before a field
/// existed still loads — and the derived state skipped below is rebuilt.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Mandelbrot {
    pub width: usize,
    pub height: usize,
    pub position: Vector,
    /// Half the view's extent along each axis. Only `x` is free: `y` follows it
    /// and the aspect ratio, through [`Self::set_zoom`] and
    /// [`Self::set_resolution`], so the pixels stay square.
    pub zoom: Vector<f64>,
    /// View rotation in radians, counter-clockwise in the complex plane. Older
    /// dumps predate it and were all axis-aligned, so it defaults to none.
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
    /// rebuilt on load rather than carried in a dump it would dominate. Read it
    /// through [`Self::active_orbit`].
    #[serde(skip)]
    pub(crate) reference_orbit: Option<Arc<ReferenceOrbit>>,
    #[serde(skip)]
    pub perturbation_active: bool,
    /// Where the reference sits relative to the view centre, in the complex
    /// plane. Re-measured on every [`Self::update_perturbation_state`].
    #[serde(skip)]
    pub reference_offset: (f64, f64),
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
        self.set_zoom(self.zoom.x);
    }

    /// Sets the view's half-width, no deeper than [`MIN_ZOOM`], and the
    /// half-height to match the aspect ratio. Every change of zoom goes through
    /// here.
    fn set_zoom(&mut self, half_width: f64) {
        let half_width = half_width.max(MIN_ZOOM);
        let aspect = self.height as f64 / self.width.max(1) as f64;
        self.zoom = Vector::new(half_width, half_width * aspect);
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

    /// A `viewport`-sized grid laid over a rectangle of half-size `half` about
    /// the view centre, in f64 and turned into the complex plane: the step one
    /// pixel takes along x, the step along y, and pixel (0, 0)'s corner as an
    /// offset from the centre. Unrotated, a step is `2·half / viewport` along its
    /// own axis and the corner sits at `-half`. Both bases are this, narrowed to
    /// f32 their own way.
    fn frame_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64) -> [(f64, f64); 3] {
        let step = (
            2.0 * half.0 / viewport_width.max(1.0),
            2.0 * half.1 / viewport_height.max(1.0),
        );
        [
            self.view_to_plane((step.0, 0.0)),
            self.view_to_plane((0.0, step.1)),
            self.view_to_plane((-half.0, -half.1)),
        ]
    }

    /// The pixel → `c` map for a `viewport`-sized grid over a rectangle of
    /// half-size `half` about the view centre. The view itself is one such
    /// rectangle; the steering probe asks for a smaller, square one.
    fn basis_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64) -> ViewBasis {
        let [step_x, step_y, corner] = self.frame_for(half, viewport_width, viewport_height);
        ViewBasis {
            step_x: [step_x.0 as f32, step_x.1 as f32],
            step_y: [step_y.0 as f32, step_y.1 as f32],
            origin: [self.position.x + corner.0 as f32, self.position.y + corner.1 as f32],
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
        let sampler = self.sampler_for(half, grid as f64, grid as f64);

        let counts: Vec<usize> = (0..grid * grid)
            .into_par_iter()
            .map(|index| {
                let (x, y) = pixel_centre(index, grid);
                self.sample(&sampler, x, y).1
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
        // Cell (i, j) of a `grid × grid` field, with the edge cells repeated past
        // the border.
        let clamped =
            |i: i64, j: i64| j.clamp(0, grid as i64 - 1) as usize * grid + i.clamp(0, grid as i64 - 1) as usize;
        let scores: Vec<f64> = (0..grid * grid)
            .map(|index| {
                let (i, j) = ((index % grid) as i64, (index / grid) as i64);
                let here = counts[index] as f64;
                let spread: f64 = [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)]
                    .iter()
                    .map(|(di, dj)| (counts[clamped(i + di, j + dj)] as f64 - here).abs())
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
                    .map(|(di, dj)| scores[clamped(i + di, j + dj)])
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

    /// Moves the view centre by `delta`, given in the complex plane — the only
    /// writer of the centre. Once there is a high-precision centre it is the
    /// truth and the f32 position is re-derived from it: at depth a step is far
    /// below f32's resolution, and adding it to the f32 value would do nothing.
    fn translate(&mut self, (re, im): (f64, f64)) {
        match &mut self.high_precision_position {
            Some(hp) => {
                *hp += complex_from_f64(re, im, hp.precision());
                let [x, y] = to_f64_parts(hp);
                self.position = Vector::new(x as f32, y as f32);
            }
            None => {
                self.position = Vector::new(
                    (self.position.x as f64 + re) as f32,
                    (self.position.y as f64 + im) as f32,
                );
            }
        }
    }

    /// Zooms by `factor` about the point `offset` from the view centre, given
    /// along the view's own axes and before the rotation is applied. That point
    /// keeps its place on screen, so the centre travels `1 - factor` of the way
    /// to it.
    pub fn zoom_toward_offset(&mut self, offset: (f64, f64), factor: f64) {
        // At the floor the zoom stops, and the drift towards the point with it.
        let factor = if self.zoom.x * factor < MIN_ZOOM {
            MIN_ZOOM / self.zoom.x
        } else {
            factor
        };
        self.translate(self.view_to_plane((offset.0 * (1.0 - factor), offset.1 * (1.0 - factor))));
        self.set_zoom(self.zoom.x * factor);
    }

    /// The same, naming the point as a viewport fraction: `(0.5, 0.5)` is the
    /// view centre and `(0, 0)` its top-left corner. This is the one the pointer
    /// uses; the flight uses the offset form, which no window can influence.
    pub fn zoom_toward(&mut self, frac_x: f64, frac_y: f64, factor: f64) {
        let offset = ((2.0 * frac_x - 1.0) * self.zoom.x, (2.0 * frac_y - 1.0) * self.zoom.y);
        self.zoom_toward_offset(offset, factor);
    }

    /// The iteration cap for the current view.
    ///
    /// The three answers [`DetailIterations`] can give are exactly the three
    /// cases: enough, not enough, and no amount would help. A deep view reads
    /// them off the reference orbit; a shallow one, which has none, off the
    /// centre's own orbit in f64.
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
        let verdict = match self.active_orbit() {
            Some(orbit) => orbit.iterations_for_detail(spacing, self.bailout),
            None => detail_iterations_f64(
                [self.position.x as f64, self.position.y as f64],
                self.max_iterations,
                spacing,
                self.bailout,
            ),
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

    /// The reference both renderers iterate around, when the view is deep enough
    /// to be drawn by perturbation.
    pub fn active_orbit(&self) -> Option<&Arc<ReferenceOrbit>> {
        self.reference_orbit.as_ref().filter(|_| self.perturbation_active)
    }

    /// The [`Sampler`] for a `viewport`-sized grid over a rectangle of
    /// half-size `half` about the view centre.
    fn sampler_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64) -> Sampler<'_> {
        match self.active_orbit() {
            Some(orbit) => Sampler::Perturbed(
                orbit,
                self.perturbation_basis_for(half, viewport_width, viewport_height),
            ),
            None => Sampler::Direct(self.basis_for(half, viewport_width, viewport_height)),
        }
    }

    /// `(|z|², iterations)` at pixel `(x, y)` of the sampler's grid.
    #[inline]
    fn sample(&self, sampler: &Sampler, x: f32, y: f32) -> (f32, usize) {
        match sampler {
            Sampler::Direct(basis) => {
                let (z, iterations) = self.iterate(&basis.at(x, y));
                (z.norm_sqr(), iterations)
            }
            Sampler::Perturbed(orbit, basis) => iterate_perturbation(
                orbit,
                basis.at(x, y),
                basis.scale_exponent,
                self.max_iterations,
                self.bailout,
            ),
        }
    }

    /// Fast quality traces boundaries with the direct loop, so a deep view —
    /// which only perturbation can draw — renders smooth whatever is selected.
    pub fn render(&self, pixels: &mut [u8]) {
        if self.active_orbit().is_none() && self.rendering == Rendering::Fast {
            self.render_fast(pixels);
        } else {
            self.render_smooth(pixels);
        }
    }

    /// The palette at [`COLORING_LUT_SIZE`] evenly spaced points from 0 to 1,
    /// as the sRGB bytes of the shader's colour texture. The CPU decodes the
    /// same bytes, so the two renderers sample one table.
    pub fn coloring_lut(&self) -> Vec<[u8; 4]> {
        (0..COLORING_LUT_SIZE)
            .map(|i| self.color_at(i as f32 / (COLORING_LUT_SIZE - 1) as f32).to_rgba8())
            .collect()
    }

    /// [`Self::coloring_lut`] in linear light, decoded as the hardware decodes
    /// an `Rgba8UnormSrgb` texel. Stored decoded because that is where the
    /// hardware blends — blending the encoded bytes instead, as an 8-bit LUT
    /// would, lands elsewhere wherever the palette turns sharply.
    fn build_smooth_lut(&self) -> Vec<[f32; 4]> {
        self.coloring_lut()
            .into_iter()
            .map(|[r, g, b, a]| Color::from_rgba8(r, g, b, a).to_linear_rgba())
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

    /// One colour per iteration count. Built in parallel: it is as long as the
    /// iteration cap, which reaches millions, and is rebuilt on every render.
    fn build_fast_lut(&self) -> Vec<[u8; 4]> {
        (0..self.max_iterations)
            .into_par_iter()
            .map(|i| self.color_at(self.exponential(i as f32)).to_rgba8())
            .collect()
    }

    /// Every pixel through the [`Sampler`], shaded from the smooth palette —
    /// what the shaders draw, direct and perturbed alike.
    fn render_smooth(&self, pixels: &mut [u8]) {
        let sampler = self.sampler_for((self.zoom.x, self.zoom.y), self.width as f64, self.height as f64);
        let lut = self.build_smooth_lut();

        pixels
            .par_chunks_exact_mut(4)
            .enumerate()
            .by_uniform_blocks(self.chunk_size)
            .for_each(|(index, pixel)| {
                let (x, y) = pixel_centre(index, self.width);
                let (norm_sq, iterations) = self.sample(&sampler, x, y);
                pixel.copy_from_slice(&self.shade(&lut, norm_sq, iterations));
            })
    }

    fn render_fast(&self, pixels: &mut [u8]) {
        let lut = self.build_fast_lut();
        // A band of rows per thread, rounded up so every row lands in one: the
        // last band comes out short rather than the remainder going unrendered.
        let rows = self.height.div_ceil(rayon::current_num_threads()).max(1);
        pixels
            .par_chunks_mut(self.width.max(1) * rows * 4)
            .enumerate()
            .for_each(|(index, pixels)| {
                let start = index * rows;
                let end = (start + rows).min(self.height);
                let mut boundary_scanner = BoundaryScanner::new(self, start, end);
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
        let mut z: Complex32 = Complex32::ZERO;
        let mut iterations = 0;
        let mut old: Complex32 = Complex32::ZERO;
        let mut period = 0;
        while z.norm_sqr() < self.bailout && iterations < self.max_iterations {
            // Plain multiplies and adds, in the shader's order. `mul_add` is one
            // instruction natively but a software routine on wasm32, which has
            // no scalar fma, and cost the web build several times over.
            z = Complex32::new(z.re * z.re - z.im * z.im + c.re, 2.0 * z.re * z.im + c.im);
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

    /// Re-centres on pixel `(x, y)` and zooms by `zoom_factor` about the new
    /// centre.
    pub fn zoom(&mut self, x: f32, y: f32, zoom_factor: f32) {
        let offset = (
            (x as f64 / self.width as f64 * 2.0 - 1.0) * self.zoom.x,
            (y as f64 / self.height as f64 * 2.0 - 1.0) * self.zoom.y,
        );
        self.translate(self.view_to_plane(offset));
        self.set_zoom(self.zoom.x * zoom_factor as f64);
    }

    /// Moves the view with a drag of `(screen_dx, screen_dy)` pixels, so the
    /// point under the cursor stays under it.
    pub fn pan(&mut self, screen_dx: f64, screen_dy: f64) {
        // A drag is given in the rotated frame the viewer sees, so turn it before
        // it moves a position that is not rotated.
        let (re, im) = self.view_to_plane((
            screen_dx * 2.0 * self.zoom.x / self.width.max(1) as f64,
            screen_dy * 2.0 * self.zoom.y / self.height.max(1) as f64,
        ));
        self.translate((-re, -im));
    }

    /// Back to the default view — centre, zoom and rotation — dropping the
    /// high-precision centre and the reference built for the old one. The
    /// iteration cap and the colouring are left as they are.
    pub fn reset_view(&mut self) {
        let defaults = Self::default();
        self.position = defaults.position;
        self.rotation = defaults.rotation;
        self.set_zoom(defaults.zoom.x);
        self.high_precision_position = None;
        self.reference_orbit = None;
        self.perturbation_active = false;
    }

    /// Shows `leader`'s view at this state's own size: its centre, half-width,
    /// rotation and iteration cap, with the half-height still following this
    /// state's aspect. Everything else — when perturbation switches on, which
    /// reference is used — stays this state's own, decided for its own frame.
    pub fn follow(&mut self, leader: &Mandelbrot) {
        self.position = leader.position;
        self.high_precision_position = leader.high_precision_position.clone();
        self.rotation = leader.rotation;
        self.max_iterations = leader.max_iterations;
        self.set_zoom(leader.zoom.x);
    }

    /// Hands this state a reference to use in place of its own. The next
    /// [`Self::update_perturbation_state`] checks it against this view like
    /// any other: kept if it serves the frame, replaced by a search if not.
    /// So a state following another can share the leader's reference — and
    /// skip the search — whenever the two frames agree.
    pub fn offer_reference(&mut self, orbit: &Arc<ReferenceOrbit>) {
        self.reference_orbit = Some(orbit.clone());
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
        self.reference_orbit = None;
    }

    /// Brings the perturbation state up to date with the view: switches it on or
    /// off with the depth, widens the high-precision centre as the zoom needs,
    /// and keeps or replaces the reference. Cheap to call every frame — when
    /// nothing moved, it re-measures the reference's offset and finds it the same.
    pub fn update_perturbation_state(&mut self) {
        let center = [self.position.x as f64, self.position.y as f64];
        if !needs_perturbation(self.zoom.x, self.width, center) {
            // Keep HP position to avoid precision loss if we zoom back in
            self.perturbation_active = false;
            return;
        }

        let needed = required_precision_bits(self.zoom.x);
        let position = self.position;
        let hp = self
            .high_precision_position
            .get_or_insert_with(|| complex_from_f64(position.x as f64, position.y as f64, needed));
        if hp.precision() < needed {
            // Widening is exact, so raising the cap as we zoom keeps the value.
            let (re, im) = hp.clone().into_parts();
            *hp = CBig::from_parts(re.with_precision(needed).value(), im.with_precision(needed).value());
        }

        if !self.reuse_reference() {
            self.find_and_compute_reference();
        }
        self.perturbation_active = true;
    }

    /// Keeps the current reference if it still serves the view, re-measuring
    /// where it sits; false when there is none, when it has fallen more than
    /// twice the view's extents from the centre, when it was computed with
    /// fewer iterations than the view now asks for, or when the zoom has gone
    /// [`PRECISION_SLACK`] bits deeper than the precision it was computed at.
    fn reuse_reference(&mut self) -> bool {
        let (Some(orbit), Some(hp)) = (self.reference_orbit.clone(), &self.high_precision_position) else {
            return false;
        };
        // Compute offset in HIGH PRECISION first, then convert to f64.
        // Converting rp and hp to f64 separately and subtracting loses precision
        // when both are near the same value (e.g., -0.67) and the difference is
        // tiny (e.g., 1e-33) — f64 subtraction gives 0 due to catastrophic cancellation.
        let offset = to_f64_parts(&(&orbit.center - hp));
        let offset = (offset[0], offset[1]);

        // Measured along the view's own axes: a rotated view's extents are
        // not the complex plane's.
        let (along_x, along_y) = self.plane_to_view(offset);
        let in_viewport = along_x.abs() < 2.0 * self.zoom.x && along_y.abs() < 2.0 * self.zoom.y;

        // Check if orbit was computed with at least current max_iterations.
        // An orbit that escapes early is fine — pixels past that point use fallback.
        // Recomputing won't produce a longer orbit at the same reference point.
        let orbit_ok = orbit.computed_max_iterations >= self.max_iterations;
        // Zooming straight in leaves a reference in place indefinitely, and the
        // orbit's rounding, fixed when it was computed, grows against an ever
        // smaller δ until it passes f32's resolution of it.
        let precise_enough = orbit.center.precision() + PRECISION_SLACK >= required_precision_bits(self.zoom.x);
        if !(in_viewport && orbit_ok && precise_enough) {
            return false;
        }

        self.reference_offset = offset;
        // Every radius is pulled back through `|δc| ≤ max_delta`, so a view
        // that has grown past what the table was built for needs it rebuilt.
        // A shrunken one is still covered, just more conservatively than it
        // has to be.
        let max_delta = self.max_delta(offset);
        if max_delta > orbit.bla.max_delta {
            self.reference_orbit = Some(Arc::new(orbit.with_bla(max_delta)));
        }
        true
    }

    /// The scaled `δc` basis both perturbation paths read: `d = pixel·step +
    /// origin`, pre-divided by `2^scale_exponent`, over a rectangle of half-size
    /// `half` about the view centre — [`Self::basis_for`]'s counterpart.
    fn perturbation_basis_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64) -> PerturbationBasis {
        // The shaders sample pixel centres, so for a fragment coordinate p,
        //   dc = R(θ) * ((p / viewport * 2 - 1) * half) - reference_offset
        // and the rotation folds into the per-pixel steps exactly as it does in
        // `basis_for`, leaving the same affine map with one term per axis.
        let [step_x, step_y, corner] = self.frame_for(half, viewport_width, viewport_height);
        let origin = (corner.0 - self.reference_offset.0, corner.1 - self.reference_offset.1);

        // The correction is iterated scaled, as δ = S·w with S = 2^k, k taken
        // from the rectangle's size. Clamped where it is chosen, so the loops
        // start from the same k this unscales by.
        let scale_exponent = scale_exponent_for(half.0.abs().max(half.1.abs())).clamp(-1020, 1020);
        let unscale = (2.0f64).powi(-scale_exponent);
        let narrow = |(re, im): (f64, f64)| [(re * unscale) as f32, (im * unscale) as f32];

        PerturbationBasis {
            d_step_x: narrow(step_x),
            d_step_y: narrow(step_y),
            d_origin: narrow(origin),
            scale_exponent,
        }
    }

    /// The basis for the view itself, which is what both renderers draw.
    pub fn perturbation_basis(&self, viewport_width: f64, viewport_height: f64) -> PerturbationBasis {
        self.perturbation_basis_for((self.zoom.x, self.zoom.y), viewport_width, viewport_height)
    }

    fn set_reference(&mut self, orbit: ReferenceOrbit, offset: (f64, f64)) {
        self.reference_orbit = Some(Arc::new(orbit));
        self.reference_offset = offset;
    }

    /// Picks a reference for the view and computes its orbit. Starts from the
    /// centre, then tests a grid of candidates across the frame — in f64 while
    /// the view is shallow enough for f64 to tell them apart, then in high
    /// precision — keeping the longest-lived and stopping at the first that
    /// never escapes.
    fn find_and_compute_reference(&mut self) {
        let hp = self
            .high_precision_position
            .clone()
            .expect("update_perturbation_state sets the centre first");
        let precision = hp.precision();
        let [center_re, center_im] = to_f64_parts(&hp);
        let (max_iterations, bailout) = (self.max_iterations, self.bailout);

        let mut center_length = test_orbit_f64(center_re, center_im, max_iterations, bailout as f64);
        // f64 says the centre never escapes: confirm in HP. The orbit is kept, as
        // the answer if it holds and as the one to beat if it does not.
        let mut center_orbit = None;
        if center_length >= max_iterations {
            let orbit = compute_reference_orbit(&hp, max_iterations, bailout, self.max_delta((0.0, 0.0)));
            if orbit.escape_iteration >= max_iterations {
                self.set_reference(orbit, (0.0, 0.0));
                return;
            }
            center_length = orbit.escape_iteration;
            center_orbit = Some(orbit);
        }

        // Both searches lay their candidate grids along the view's own axes and
        // turn each candidate into the complex plane, so a rotated view searches
        // the frame it shows rather than an axis-aligned box that pokes out past
        // its sides. Offsets stay in the plane, which is what `reference_offset`
        // and `max_delta` take.
        let grid = |steps: &[f64], scale: (f64, f64)| -> Vec<(f64, f64)> {
            steps
                .iter()
                .flat_map(|&fx| steps.iter().map(move |&fy| (fx, fy)))
                .filter(|&(fx, fy)| fx != 0.0 || fy != 0.0)
                .map(|(fx, fy)| self.view_to_plane((fx * scale.0, fy * scale.1)))
                .collect()
        };
        let mut best = (center_length, (0.0, 0.0));

        // f64 search: fast but can't distinguish points at deep zoom
        let f64_useful = self.zoom.x > 1e-10; // f64 has ~15 digits
        if f64_useful {
            let candidates = grid(
                &[-0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4],
                (2.0 * self.zoom.x, 2.0 * self.zoom.y),
            );
            best = longest_lived(&candidates, best, max_iterations, |(re, im)| {
                test_orbit_f64(center_re + re, center_im + im, max_iterations, bailout as f64)
            });
        }

        // HP search: test candidates with arbitrary precision when f64 is unreliable.
        // More expensive but correctly identifies interior points at any zoom depth.
        if best.0 < max_iterations {
            let candidates = grid(
                &[-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8],
                (self.zoom.x, self.zoom.y),
            );
            // The offset is only a candidate position, so f64 carries it fine;
            // what needs the precision is the centre it is added to. Building
            // the candidate from the f64 offset the search reports also means
            // the point tested here is exactly the point the reference is built
            // at below.
            best = longest_lived(&candidates, best, max_iterations, |(re, im)| {
                test_orbit_hp(&(&hp + complex_from_f64(re, im, precision)), max_iterations, bailout)
            });
        }

        let (_, offset) = best;
        let orbit = match center_orbit {
            // Nothing beat the centre, whose orbit is already in hand.
            Some(orbit) if offset == (0.0, 0.0) => orbit,
            _ => compute_reference_orbit(
                &(&hp + complex_from_f64(offset.0, offset.1, precision)),
                max_iterations,
                bailout,
                self.max_delta(offset),
            ),
        };
        self.set_reference(orbit, offset);
    }
}

/// The longest-lived of `candidates` under `test`, if it outlives `best`, as
/// `(length, offset)`. Decides exactly as a scan in order would — the earlier
/// candidate wins a tie, and the first to reach `cap` ends the search — but
/// tests the candidates a batch at a time across the thread pool, each test
/// being up to a full-budget orbit and the whole search running on the frame.
/// A batch is one candidate per thread, so stopping early still stops early.
fn longest_lived(
    candidates: &[(f64, f64)],
    mut best: (usize, (f64, f64)),
    cap: usize,
    test: impl Fn((f64, f64)) -> usize + Sync,
) -> (usize, (f64, f64)) {
    for batch in candidates.chunks(rayon::current_num_threads().max(1)) {
        let lengths: Vec<usize> = batch.par_iter().map(|&candidate| test(candidate)).collect();
        for (&offset, length) in batch.iter().zip(lengths) {
            if length > best.0 {
                best = (length, offset);
                if length >= cap {
                    return best;
                }
            }
        }
    }
    best
}

impl Mandelbrot {
    /// Load state from a debug dump JSON. Everything the dump skips comes from
    /// [`Default`], palettes included; the perturbation state rebuilds on the
    /// first [`Self::update_perturbation_state`].
    pub fn load_state(json: &str) -> Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fast renders by bands of rows, one per thread; every row has to land in
    /// one, whatever the height.
    #[test]
    fn fast_render_fills_every_row() {
        for height in [1, 37, 2 * rayon::current_num_threads() + 1] {
            let mut m = Mandelbrot {
                rendering: Rendering::Fast,
                ..Default::default()
            };
            m.set_resolution(64, height);
            let mut pixels = vec![0u8; 64 * height * 4];
            m.render(&mut pixels);
            assert!(
                pixels.chunks(4).all(|p| p[3] == 0xFF),
                "rows left unrendered at height {height}"
            );
        }
    }

    #[test]
    fn zoom_stops_at_the_floor() {
        let mut m = Mandelbrot::default();
        m.zoom_toward_offset((0.5, 0.25), 1e-200);
        m.zoom_toward_offset((0.5, 0.25), 1e-200);
        assert_eq!(m.zoom.x, MIN_ZOOM);
        let centre = m.position;
        // At the floor neither the zoom nor the centre moves any further.
        m.zoom_toward_offset((0.5, 0.25), 0.5);
        assert_eq!((m.zoom.x, m.position.x, m.position.y), (MIN_ZOOM, centre.x, centre.y));
        assert!(required_precision_bits(m.zoom.x) < 2048);
        assert_eq!(required_precision_bits(0.0), usize::MAX);
    }

    /// A drag moves the view by its own length, on both axes alike.
    #[test]
    fn pan_follows_the_cursor() {
        let mut m = Mandelbrot::default();
        let (x, y) = (m.position.x as f64, m.position.y as f64);
        let spacing = 2.0 * m.zoom.x / m.width as f64;
        m.pan(100.0, 100.0);
        assert!((x - m.position.x as f64 - 100.0 * spacing).abs() < 1e-6);
        assert!((y - m.position.y as f64 - 100.0 * spacing).abs() < 1e-6);
    }

    /// A reference computed for a much shallower zoom is replaced rather than
    /// kept just because it is still in view.
    #[test]
    fn reuse_rejects_an_orbit_too_imprecise_for_the_zoom() {
        let mut m = Mandelbrot::default();
        m.set_resolution(320, 180);
        m.set_zoom(1e-30);
        m.high_precision_position = Some(complex_from_f64(0.0, 1.0, required_precision_bits(m.zoom.x)));
        m.max_iterations = 500;
        let needed = required_precision_bits(m.zoom.x);

        let short = needed - PRECISION_SLACK - 8;
        let stale = compute_reference_orbit(&complex_from_f64(0.0, 1.0, short), 500, m.bailout, 1.0);
        m.offer_reference(&Arc::new(stale));
        m.update_perturbation_state();
        assert!(m.active_orbit().unwrap().center.precision() >= needed - PRECISION_SLACK);

        // One within the slack is kept.
        let close = needed - PRECISION_SLACK;
        let fresh = Arc::new(compute_reference_orbit(
            &complex_from_f64(0.0, 1.0, close),
            500,
            m.bailout,
            1.0,
        ));
        m.offer_reference(&fresh);
        m.update_perturbation_state();
        assert!(Arc::ptr_eq(&m.active_orbit().unwrap().values, &fresh.values));
    }
}
