use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use colorgrad::Color;
use dashu::complex::CBig;
use dashu::float::FBig;
use num_complex::Complex32;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strum::{Display, EnumIter, EnumString};

use crate::boundary_scanner::{BoundaryScanner, CAPPED, ESCAPED, Shaded, Tile, UNSET, opaque};
use crate::cancel::{Cancel, Cancelled, check};
use crate::float::{self, fma, norm_sq};
use crate::gamut;
use crate::histogram::{Bins, HistogramMode, Quantiles, plane_bits};
use crate::la::LaTable;
use crate::nucleus::{ball_period, nucleus};
use crate::palette::{self, Palette};
use crate::perturbation::{
    DetailIterations, LoopTally, ReferenceOrbit, complex_from_f64, compute_orbit, compute_periodic_orbit,
    detail_iterations_f64, fixed_scale, iterate_carrying, iterate_tallied, needs_perturbation, required_precision_bits,
    scale_exponent_for, tally_perturbation, tally_perturbation_linear, test_orbit_f64, to_f64_parts,
};
use crate::series::Series;
use crate::shading::{Dzdc, Shading, ShadingParams, Track};
use crate::stripes::{self, Stripe, StripeFrame, StripeTable, Stripes};
use crate::vector::Vector;

/// Factor on the criterion's answer, covering the frame it cannot see — it
/// follows the reference's orbit alone. Two rather than the four that clears
/// every last capped pixel: the difference is a fraction of a percent of the
/// frame left unresolved, against half the iterations spent on every frame.
const DETAIL_MARGIN: usize = 2;

/// Share of a view's samples that may escape in the top half of the budget:
/// past it [`Mandelbrot::suggested_max_iterations`] doubles the budget, and it
/// never gives back so much that more would. About the share of the frame
/// drawn black that more iterations would show escaping, see [`ViewProbe::tail`].
const CROWDING: f64 = 0.01;

/// How far above the criterion's own answer the view's samples may push the
/// budget ([`ViewProbe::tail`]). The criterion follows one orbit and lands
/// short of a frame with boundary all through it, but by a bounded factor:
/// unbounded, the tail followed the budget into a minibrot's neighbourhood,
/// nine tenths of it capped and its escapes reaching every budget, to 600000
/// by frame 330.
const PROBE_REACH: usize = 8;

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

/// The widest zoom there is, and the farthest the centre may stray from the
/// origin along either axis. The whole set lies within `|c| ≤ 2`, so at this
/// half-width it is a few pixels across in any window and nothing further out
/// shows more. The cap is what keeps a long zoom out, or a drag across a view
/// that wide, from carrying the zoom or the centre to infinity — where the
/// high-precision centre cannot follow.
pub const MAX_ZOOM: f64 = 1e3;

/// The largest iteration cap: the panel's slider and the steered zoom's
/// budget both stop here, and so does a loaded state. Its reference orbit and
/// BLA table, 16 bytes an iteration each, fit the GPU's default 128 MiB
/// storage-buffer binding.
pub const MAX_ITERATIONS: usize = 1 << 22;

/// The largest width or height a loaded state may ask for: the largest texture
/// side wgpu offers on any adapter, and a gigabyte of RGBA at both.
pub const MAX_DIMENSION: usize = 1 << 14;

/// The bailout range a loaded state is held to, on `|z|²`. Below 4 — an escape
/// radius of 2 — an orbit that has not escaped can test as escaped, and the
/// smoothing takes the logarithm of a logarithm below one, which is NaN. Above
/// the ceiling the square of the first escaped `|z|²` overflows f32, and the
/// pixel's colour with it.
pub const BAILOUT_RANGE: RangeInclusive<f32> = 4.0..=1e18;

/// The exponents [`Mapping::Budget`] is offered with. A loaded state may hold
/// any positive one.
pub const EXPONENT_RANGE: RangeInclusive<f32> = 0.1..=5.0;

/// What a pixel of a mouse wheel's travel multiplies the zoom by.
pub const WHEEL_ZOOM: f64 = 0.997;

/// `v` held to `range`, or `default` where it is not a number: how a setting
/// from outside is brought into range.
pub(crate) fn held(v: f32, range: RangeInclusive<f32>, default: f32) -> f32 {
    if v.is_nan() {
        default
    } else {
        v.clamp(*range.start(), *range.end())
    }
}

/// `v` wrapped into `0..period`, and zero where it is not finite. Never the
/// period itself, which `rem_euclid` rounds a tiny negative `v` up to, so
/// wrapping again changes nothing.
pub fn turned(v: f32, period: f32) -> f32 {
    let turned = v.rem_euclid(period);
    if turned < period { turned } else { 0.0 }
}

/// `v` held within [`MAX_ZOOM`] of the origin, as each part of a centre is.
fn fence(v: f64) -> f64 {
    v.clamp(-MAX_ZOOM, MAX_ZOOM)
}

/// Bits a reference orbit may fall behind the precision the zoom asks for
/// before it is replaced. Measured on four views from 1e-10 to 1e-100: an orbit
/// computed this far short renders every pixel as one at full precision does,
/// and eight bits further the shallowest starts to change.
const PRECISION_SLACK: usize = 24;

/// Side of the square tiles Fast quality traces independently, in pixels
/// between one tile's shared edge and the next.
const FAST_TILE: usize = 64;

/// Entries in the palette table both renderers sample, evenly spaced in the
/// palette coordinate `t` from 0 to 1: see [`Mandelbrot::palette_color`].
pub const COLORING_LUT_SIZE: usize = 4096;

/// The sRGB encoding, tabulated because it runs on every channel of every
/// pixel; at this size the table is within a hundredth of a code value of the
/// exact curve. The shaders encode through the same table rather than leave it
/// to an sRGB render target, whose hardware encode is off by a code value for
/// one input in seventy against this table's one in nine hundred.
pub const SRGB_ENCODE_SIZE: usize = 1 << 16;

pub fn srgb_encode_table() -> &'static [u8; SRGB_ENCODE_SIZE] {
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

/// One product and a round, ties to even as the shaders' `round` does: no
/// add for a compiler to fuse, so both sides pick the same entry.
pub fn linear_to_srgb(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    srgb_encode_table()[(c * (SRGB_ENCODE_SIZE - 1) as f32).round_ties_even() as usize]
}

/// `x ≥ 0` folded onto the palette ramp there and back: up from 0 to 1 over
/// the first half of each unit, down again over the second. Continuous, so a
/// cycle needs no ramp that wraps. Exact throughout — a fraction of a
/// non-negative float, a doubling, and a difference within a factor of two —
/// so the shaders' `fold` gives the same bits whatever their compiler fuses.
#[inline]
pub fn fold(x: f32) -> f32 {
    let along = 2.0 * (x - x.floor());
    if along > 1.0 { 2.0 - along } else { along }
}

/// `x` wrapped onto the palette ramp round and round: its fraction, for a
/// palette whose end meets its start. Exact, as [`fold`] is, for `x ≥ 0`; a
/// negative `x` rounds the same on both sides, and to 1 at worst, which on
/// such a palette is the colour at 0.
#[inline]
pub fn wrap(x: f32) -> f32 {
    x - x.floor()
}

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
    /// The two steps summed first, fused, and the origin added last: the one
    /// rounding at the scale of `c` itself is the final one. As the shader
    /// computes it.
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> Complex32 {
        Complex32::new(
            fma(x, self.step_x[0], y * self.step_y[0]) + self.origin[0],
            fma(x, self.step_x[1], y * self.step_y[1]) + self.origin[1],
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
    /// The escape count beyond which [`CROWDING`] of all the samples escaped,
    /// or zero if fewer escaped at all. Beside the boundary escape counts have
    /// a long tail — a pixel's chance of escaping after `n` falls about as
    /// `1/n` — so the samples escaping in the top half of a budget are about as
    /// many as those still capped that twice the budget would let escape, and
    /// a budget of twice this leaves about that share of the frame black that
    /// escapes. Unlike [`Self::deep`], a share of the escaping samples, it
    /// does not climb with the budget.
    pub tail: usize,
    /// Whether every sample escaped at about the same count: smooth exterior,
    /// any structure outside the patch, and a zoom that would never find the
    /// boundary again. `focus` then points up the slope of the counts, towards
    /// the set.
    pub flat: bool,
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
    /// The iterations all its pixels make alike, made: where both loops start.
    /// `None` with stripes on, whose sums take every iteration.
    pub start: Option<Series>,
}

impl PerturbationBasis {
    /// `δc/S` at pixel `(x, y)`: what [`iterate_carrying`] takes.
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> [f32; 2] {
        [
            fma(x, self.d_step_x[0], y * self.d_step_y[0]) + self.d_origin[0],
            fma(x, self.d_step_x[1], y * self.d_step_y[1]) + self.d_origin[1],
        ]
    }
}

/// Where a pixel's escape count comes from: the direct loop for a shallow view,
/// or the perturbation loop around the active reference for a deep one. Built
/// once per frame, so the per-pixel loops neither re-derive a basis nor decide
/// again which path they are on.
pub(crate) enum Sampler<'a> {
    Direct(ViewBasis),
    Perturbed(&'a ReferenceOrbit, PerturbationBasis),
}

/// [`iterate_carrying`] with LA rows, kept out of line. Inlined into
/// [`Mandelbrot::sample_carrying`] beside the plain loop, its copy shared the
/// function with that loop's, and LLVM paired `w` into vector lanes across
/// both: the plain loop, which runs whenever the flag is off, lost what
/// `unpaired` wins it (`tools/loop_lanes.sh` read 20 lane shuffles, not 5).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn iterate_linear<D: Track, S: Stripe>(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
    carried: (&mut D, &mut S),
    table: &LaTable,
    start: Option<&Series>,
) -> (f32, usize) {
    iterate_carrying(
        orbit,
        d,
        scale_exponent,
        max_iterations,
        bailout,
        &mut (),
        carried,
        table,
        start,
    )
}

/// The centre of pixel `index` in a row-major grid `width` wide: the coordinate
/// a shader's `@builtin(position)` reports for it.
#[inline]
pub fn pixel_centre(index: usize, width: usize) -> (f32, f32) {
    ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5)
}

/// The jitter that samples every pixel at its centre, as a plain frame does:
/// see [`Mandelbrot::render_jittered`].
pub const PIXEL_CENTRE: (f64, f64) = (0.0, 0.0);

/// The share of a sample's iterations a reference's table has to cover with
/// runs to be kept, in a view whose scale has to follow the correction: see
/// [`Mandelbrot::weigh_tables`].
const TABLE_PAYS: f64 = 0.4;

/// How many exact steps a pass over the table costs, in a view drawn on one
/// scale.
const TABLE_COST: u64 = 3;

/// How many times fewer passes the LA rows have to make of a sample to be
/// taken.
const ROWS_PAY: u64 = 2;

/// The side of the grid of pixels [`Mandelbrot::weigh_tables`] samples.
const TABLE_SAMPLE: usize = 4;

/// What [`Mandelbrot::escape_frame`] holds for a pixel drawn black: one that
/// reached the cap, or settled, or escaped only on the last iteration.
pub const NOT_ESCAPED: u32 = u32::MAX;

/// A frame's escapes, a pixel to an entry in rows, in the texel layout of the
/// GPU's planes (`Planes` in `common.wgsl`), so the two compare with `==`.
#[derive(Clone, Debug, PartialEq)]
pub struct EscapeFrame {
    pub width: usize,
    pub height: usize,
    /// The escape count, or [`NOT_ESCAPED`], and `|z|²`'s bits.
    pub escape: Vec<[u32; 2]>,
    /// Where the frame stripes or shades: the stripe average, the log2 of the
    /// distance estimate and the relief's normal, as bits; zeros where the
    /// frame does not carry them, or the pixel did not escape.
    pub extra: Option<Vec<[u32; 4]>>,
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
    #[serde(default = "Mapping::budget")]
    pub mapping: Mapping,
    /// [`Mapping::Cyclic`]'s cycles per doubling of the smoothed count, in
    /// [`DENSITY_RANGE`].
    pub density: f32,
    /// The cyclic mappings' phase: how far into a cycle a count of zero
    /// lands, from 0 to 1.
    pub phase: f32,
    /// [`Mapping::Linear`]'s iterations per cycle, in [`PERIOD_RANGE`].
    pub period: u32,
    /// How [`Mapping::Histogram`]'s table follows the frames in the GUI: a
    /// render of its own is always its own table.
    pub histogram: HistogramMode,
    /// The colouring run backwards, its end where its start was. A dump from
    /// before it ran forwards.
    pub reverse: bool,
    /// Distance and relief shading on top of the palette, both off by
    /// default: see [`crate::shading`].
    pub shading: Shading,
    /// Stripe-average colouring, off unless asked for: see [`stripes`]. With
    /// the shading too, the stripes choose the colour it shades.
    pub stripes: Stripes,
    /// Whether the perturbation loops take rows of the reference's LA table
    /// ([`crate::la`]) where those pay: beside a deep minibrot a row covers a
    /// period, which the BLA's runs take a few dozen passes over. On by
    /// default, and out of a dump while on. Never with stripes on. See
    /// [`Self::linear_table`].
    #[serde(skip_serializing_if = "Clone::clone")]
    pub linear_approximation: bool,
    /// Whether a still view is anti-aliased: drawn again as [`Self::samples`]
    /// jittered subframes and averaged, see [`crate::antialias`]. On by
    /// default, and so for a dump from before it, because in the GUI it costs
    /// nothing while the view moves: the first subframe is the plain frame,
    /// drawn as soon as ever, and the rest follow only while the view stays
    /// still. The headless re-render and the tools draw one sample at each
    /// centre unless told otherwise: they check the arithmetic pixel by pixel.
    pub antialiasing: bool,
    /// Samples per pixel an anti-aliased view averages, from one to
    /// [`crate::antialias::MAX_SAMPLES`].
    pub samples: usize,
    /// An index into [`palette::all`].
    pub selected_palette: usize,
    pub high_precision_position: Option<CBig>,
    /// Derived from the position, the iteration cap and the view size, so it is
    /// rebuilt on load rather than carried in a dump it would dominate. Read it
    /// through [`Self::active_orbit`].
    #[serde(skip)]
    pub(crate) reference: Option<Reference>,
    /// Whether the view is drawn by perturbation, around `reference`: a view
    /// zoomed out far enough to be drawn directly keeps it for the way back.
    #[serde(skip)]
    pub(crate) perturbation_active: bool,
}

/// The reference a view is drawn around, and what goes with it.
#[derive(Clone, Debug)]
pub(crate) struct Reference {
    pub(crate) orbit: Arc<ReferenceOrbit>,
    /// Where it sits relative to the view centre, in the complex plane.
    /// Re-measured on every [`Mandelbrot::update_perturbation_state`].
    offset: (f64, f64),
    /// What the search behind it saw and decided, if a search here made it:
    /// see [`Mandelbrot::extend_reference`].
    pub(crate) search: Option<Search>,
    /// Set by [`Mandelbrot::replace_reference`]: it still draws the view, but
    /// the next update replaces it rather than keeping it.
    stale: bool,
}

/// How the CPU arrives at the image. Both qualities draw the same one, which
/// is also what the GPU draws; the GPU iterates every pixel and has no use for
/// this.
#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, EnumIter, Serialize, Deserialize)]
pub enum Rendering {
    /// Every pixel iterated.
    Smooth,
    /// The regions that reach the iteration cap traced round and filled rather
    /// than iterated, which only a sub-pixel channel through one can tell apart.
    Fast,
}

#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, EnumIter, Serialize, Deserialize)]
pub enum Coloring {
    Palette,
    LCH,
}

/// How an escaped pixel's smoothed count `μ` picks its place `t` along the
/// colouring's ramp, [`Mandelbrot::palette_color`]. The shaders know each by
/// its discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, EnumIter, Serialize, Deserialize)]
#[repr(u32)]
pub enum Mapping {
    /// `t = (μ / max_iterations)^(exponent / 3)`: the ramp spans the budget
    /// once. So every change of budget recolours the whole frame — a step of
    /// an eighth turns a mid-frame pixel's hue by about 165° — and the flight
    /// changes it as it goes.
    Budget = 0,
    /// Through the ramp and back again, [`Mandelbrot::density`] times per
    /// doubling of `μ + 1`, starting [`Mandelbrot::phase`] of the way into
    /// that cycle: a pixel's colour follows its own count and nothing else, so
    /// a new budget recolours only the pixels it lets escape.
    Cyclic = 1,
    /// Through the ramp once every [`Mandelbrot::period`] iterations of `μ`,
    /// from [`Mandelbrot::phase`] of the way in: evenly spaced bands where
    /// [`Mapping::Cyclic`] spaces them by the octave, and like it, blind to
    /// the budget. Its colour comes from the count modulo the period, in
    /// integers, and the fraction apart: `μ` itself, at f32, holds a count in
    /// the millions only to a quarter of an iteration, which a period of a few
    /// iterations would show as steps.
    Linear = 2,
    /// Through the ramp [`Mandelbrot::density`] times, from
    /// [`Mandelbrot::phase`] of the way in, by each pixel's rank among the
    /// frame's escapes: the palette spread evenly over the pixels, however
    /// their counts spread. See [`crate::histogram`].
    Histogram = 3,
}

impl Mapping {
    /// What a dump from before the mapping could be chosen was drawn with.
    fn budget() -> Self {
        Mapping::Budget
    }
}

/// [`Mapping::Cyclic`]'s densities, in cycles per doubling of the count. Past
/// the top the cycle position, at f32, starts to lose the bits the 30 hue turns
/// of LCH's there-and-back need; well before it, the frame is noise.
pub const DENSITY_RANGE: RangeInclusive<f32> = (1.0 / 1024.0)..=64.0;

/// [`Mapping::Cyclic`]'s density in a new view: once round the palette per
/// doubling of the count. Two bands of Ultra round the default view, and as
/// many per doubling at any depth. LCH, fifteen hue turns there and back, is
/// at its best nearer 1/24: about as fast through hue as [`Mapping::Budget`]
/// turns it on the default view's filaments.
const DEFAULT_DENSITY: f32 = 1.0;

/// [`Mapping::Linear`]'s periods, in iterations per cycle. Below one a cycle
/// is shorter than an iteration's band and the frame is noise; the top is the
/// iteration cap's, past which no count completes a cycle.
pub const PERIOD_RANGE: RangeInclusive<u32> = 1..=(MAX_ITERATIONS as u32);

/// [`Mapping::Linear`]'s period in a new view.
const DEFAULT_PERIOD: u32 = 64;

impl Mandelbrot {
    pub fn set_resolution(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
        self.set_zoom(self.zoom.x);
    }

    /// Sets the view's half-width, between [`MIN_ZOOM`] and [`MAX_ZOOM`], and
    /// the half-height to match the aspect ratio. Every change of zoom goes
    /// through here. Zooms about the centre, which stays where it is:
    /// [`Self::zoom_toward_offset`] moves it too.
    pub fn set_zoom(&mut self, half_width: f64) {
        let half_width = half_width.clamp(MIN_ZOOM, MAX_ZOOM);
        // A view no rows high is taken as one, as one no columns wide is: a
        // half-height of zero would fail every test of a reference against it,
        // and every update would search again.
        let aspect = self.height.max(1) as f64 / self.width.max(1) as f64;
        self.zoom = Vector::new(half_width, half_width * aspect);
    }

    pub fn palettes(&self) -> &'static [Palette] {
        palette::all()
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
    ///
    /// `jitter` moves the whole grid by that many pixels along each axis, for an
    /// anti-aliased subframe (see [`crate::antialias`]): the corner moves and
    /// nothing else, in f64, before either basis narrows it. At zero it is
    /// `-half` exactly, so the centre's frame is what it always was.
    fn frame_for(
        &self,
        half: (f64, f64),
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> [(f64, f64); 3] {
        let step = (
            2.0 * half.0 / viewport_width.max(1.0),
            2.0 * half.1 / viewport_height.max(1.0),
        );
        [
            self.view_to_plane((step.0, 0.0)),
            self.view_to_plane((0.0, step.1)),
            self.view_to_plane((jitter.0 * step.0 - half.0, jitter.1 * step.1 - half.1)),
        ]
    }

    /// The pixel → `c` map for a `viewport`-sized grid over a rectangle of
    /// half-size `half` about the view centre. The view itself is one such
    /// rectangle; the steering probe asks for a smaller, square one.
    fn basis_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64, jitter: (f64, f64)) -> ViewBasis {
        let [step_x, step_y, corner] = self.frame_for(half, viewport_width, viewport_height, jitter);
        ViewBasis {
            step_x: [step_x.0 as f32, step_x.1 as f32],
            step_y: [step_y.0 as f32, step_y.1 as f32],
            origin: [self.position.x + corner.0 as f32, self.position.y + corner.1 as f32],
        }
    }

    /// The pixel → `c` map the direct paths read. Derived here rather than in the
    /// renderer so the two CPU paths and the shader cannot drift apart.
    pub fn view_basis(&self, viewport_width: f64, viewport_height: f64) -> ViewBasis {
        self.jittered_view_basis(viewport_width, viewport_height, PIXEL_CENTRE)
    }

    /// [`Self::view_basis`] with every pixel sampled `jitter` pixels from its
    /// centre: an anti-aliased subframe's.
    pub fn jittered_view_basis(&self, viewport_width: f64, viewport_height: f64, jitter: (f64, f64)) -> ViewBasis {
        self.basis_for((self.zoom.x, self.zoom.y), viewport_width, viewport_height, jitter)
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
        let sampler = self.sampler_for(half, grid as f64, grid as f64, PIXEL_CENTRE);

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
        let shallow = escaping[(escaping.len() - 1) / 100];
        let flat = capped == 0 && deep - shallow <= 2 + deep / 64;
        let beyond = ((counts.len() as f64 * CROWDING).ceil() as usize).max(1);
        let tail = escaping.len().checked_sub(beyond).map_or(0, |i| escaping[i]);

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
        let focus = if flat {
            // Out in smooth exterior every cell's variation is a band edge,
            // and following them leads nowhere. The counts still climb towards
            // the set, though, so aim up the slope.
            let (mut weight, mut centroid) = (0.0, (0.0, 0.0));
            for (index, &count) in counts.iter().enumerate() {
                let w = (count.saturating_sub(shallow) as f64).powf(PROBE_SHARPNESS);
                weight += w;
                centroid.0 += w * offset(index % grid);
                centroid.1 += w * offset(index / grid);
            }
            if weight > 0.0 {
                (centroid.0 / weight, centroid.1 / weight)
            } else {
                aim
            }
        } else if peak > 0.0 {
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
            tail,
            flat,
        })
    }

    /// Moves the view centre by `delta`, given in the complex plane — the only
    /// writer of the centre. Once there is a high-precision centre it is the
    /// truth and the f32 position is re-derived from it: at depth a step is far
    /// below f32's resolution, and adding it to the f32 value would do nothing.
    ///
    /// A move that is not finite — a zoom about a point at infinity, a drag
    /// across a view of no size — is ignored: there is no high-precision centre
    /// to move to. And the centre stops at [`MAX_ZOOM`] from the origin, where
    /// the set is long out of sight, before a run of moves can carry it there.
    fn translate(&mut self, (re, im): (f64, f64)) {
        if !(re.is_finite() && im.is_finite()) {
            return;
        }
        match &mut self.high_precision_position {
            Some(hp) => {
                *hp += complex_from_f64(re, im, hp.precision());
                let [x, y] = to_f64_parts(hp);
                if fence(x) != x || fence(y) != y {
                    *hp = complex_from_f64(fence(x), fence(y), hp.precision());
                }
                let [x, y] = to_f64_parts(hp);
                self.position = Vector::new(x as f32, y as f32);
            }
            None => {
                self.position = Vector::new(
                    fence(self.position.x as f64 + re) as f32,
                    fence(self.position.y as f64 + im) as f32,
                );
            }
        }
    }

    /// Zooms by `factor` about the point `offset` from the view centre, given
    /// along the view's own axes and before the rotation is applied. That point
    /// keeps its place on screen, so the centre travels `1 - factor` of the way
    /// to it.
    ///
    /// A factor that is not positive is no zoom at all — it would turn the view
    /// inside out — and leaves the view where it is.
    pub fn zoom_toward_offset(&mut self, offset: (f64, f64), factor: f64) {
        if factor.is_nan() || factor <= 0.0 {
            return;
        }
        // At the floor and the ceiling the zoom stops, and the drift with it.
        let factor = if self.zoom.x * factor < MIN_ZOOM {
            MIN_ZOOM / self.zoom.x
        } else if self.zoom.x * factor > MAX_ZOOM {
            MAX_ZOOM / self.zoom.x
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
    ///
    /// `probe` is what the caller saw of the view, if it looked
    /// ([`Self::probe`]). The criterion follows a single orbit, and one whose
    /// bands are fine early — a centre out in smooth exterior — says nothing of
    /// the boundary elsewhere in the frame: the flight sat on budgets of 230 to
    /// 900 for a hundred frames, a quarter of one frame drawn black that
    /// escapes with more. So while more than [`CROWDING`] of the samples escape
    /// in the top half of the budget — [`ViewProbe::tail`] past half of it —
    /// the budget doubles a frame whatever the criterion says, and it is never
    /// given back below twice the tail. Escape counts beside the boundary have
    /// a long tail, and a floor at the view's latest escape instead, the 99th
    /// percentile of what escaped, ratcheted with it: the budget made later
    /// escapes visible, which raised the floor, past 60000 on a route this
    /// keeps around 10000.
    pub fn suggested_max_iterations(&self, viewport_width: f64, probe: Option<&ViewProbe>) -> usize {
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

        let current = self.max_iterations;
        let with_margin = |n: usize| n.saturating_mul(DETAIL_MARGIN).saturating_add(64);
        // What the view's own escapes ask for, with the same margin.
        let shown = probe.map(|p| with_margin(p.deep));
        let needed = match verdict {
            // The margin covers what the criterion cannot see: it follows one
            // orbit, and a frame has boundary running through all of it rather
            // than only beside the reference, so its answer lands short.
            DetailIterations::Sufficient(n) | DetailIterations::Escaped(n) => with_margin(n),
            // An extrapolation, and beside a parabolic point an open-ended one:
            // a centre settling too slowly to be told from one that escapes
            // asked for four times more every frame, to 64000 over a frame
            // whose samples all escaped below 5000. Where the caller says what
            // escapes, it rises no faster than that does.
            DetailIterations::Truncated(n) => {
                let estimate = with_margin(n);
                match shown {
                    Some(shown) => estimate.min(shown.saturating_mul(DETAIL_MARGIN).max(current)),
                    None => estimate,
                }
            }
            // More iterations would only confirm that a black region is black, so
            // hold — and let the steering move the view off it.
            DetailIterations::Bounded => return current,
        };
        // Twice the tail, the least budget the view's own escapes allow — but
        // no more than PROBE_REACH times what the criterion says.
        let kept = probe
            .map_or(0, |p| p.tail.saturating_mul(2))
            .min(needed.saturating_mul(PROBE_REACH));
        // It raises the budget only while samples sit at the cap: where every
        // one escaped, nothing drawn black waits for more, and raising kept
        // deep frames at twice the budget for under a third of a percent of
        // the frame.
        let floor = if probe.is_some_and(|p| p.capped > 0.0) { kept } else { 0 };
        let needed = if floor > current {
            needed.max(current.saturating_mul(2).min(floor))
        } else {
            needed
        }
        .clamp(64, MAX_ITERATIONS);

        if needed > current.saturating_add(current / BUDGET_DEADBAND) {
            // Rate-limited: the estimate for a truncated orbit is an extrapolation
            // and one bad frame should not be able to run the budget away. Not
            // below the least budget, though, which a budget of zero would
            // never leave.
            needed.min(current.saturating_mul(4).max(64))
        } else if needed * 4 < current {
            // Well clear of what the view needs, so give the rest back. Two
            // octaves rather than one: the criterion follows a single orbit, and
            // a reference that lands on a orbit running closer to the boundary
            // than the last one answers five times higher for the same view.
            // Shedding on anything tighter chases those spikes back down one
            // frame after following them up. Nor below the view's floor:
            // shedding to the criterion alone swung the flight between 300 and
            // 6000 frame to frame, the crowding that doubled the budget gone
            // at the top and back at the bottom. Whether or not anything sits
            // at the cap: once nothing did, the flight shed to the criterion
            // and climbed back, 2000 to 12000 and down again every five frames
            // past frame 360, a tenth of the samples black at the bottom.
            needed.max(kept).min(current)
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
        self.reference
            .as_ref()
            .filter(|_| self.perturbation_active)
            .map(|reference| &reference.orbit)
    }

    /// The LA table whose rows both renderers take in this view, if they do:
    /// where [`Self::weigh_tables`] found them to pay, and no stripes are
    /// summed, which have constants only for the BLA's runs.
    pub fn linear_table(&self) -> Option<&LaTable> {
        self.active_orbit()
            .filter(|orbit| self.linear_approximation && !self.stripes.enabled && orbit.rows_pay)
            .map(|orbit| orbit.la_table())
    }

    /// Whether the view is drawn by perturbation.
    pub fn perturbation_active(&self) -> bool {
        self.perturbation_active
    }

    /// Where the reference sits relative to the view centre, in the complex
    /// plane, as the last [`Self::update_perturbation_state`] measured it.
    pub fn reference_offset(&self) -> (f64, f64) {
        self.reference.as_ref().map_or((0.0, 0.0), |reference| reference.offset)
    }

    /// The [`Sampler`] for a `viewport`-sized grid over a rectangle of
    /// half-size `half` about the view centre.
    fn sampler_for(
        &self,
        half: (f64, f64),
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> Sampler<'_> {
        match self.active_orbit() {
            Some(orbit) => Sampler::Perturbed(
                orbit,
                self.perturbation_basis_for(half, viewport_width, viewport_height, jitter),
            ),
            None => Sampler::Direct(self.basis_for(half, viewport_width, viewport_height, jitter)),
        }
    }

    /// The [`Sampler`] for the view's own pixels, each sampled `jitter` pixels
    /// from its centre.
    fn frame_sampler(&self, jitter: (f64, f64)) -> Sampler<'_> {
        let (width, height) = (self.width as f64, self.height as f64);
        self.sampler_for((self.zoom.x, self.zoom.y), width, height, jitter)
    }

    /// `(|z|², iterations)` at pixel `(x, y)` of the sampler's grid.
    #[inline]
    pub(crate) fn sample(&self, sampler: &Sampler, x: f32, y: f32) -> (f32, usize) {
        let (norm_sq, iterations, ()) = self.sample_with::<()>(sampler, x, y);
        (norm_sq, iterations)
    }

    /// [`Self::sample`], and with a [`Dzdc`] for `D` the pixel's `∂z/∂c` and
    /// escaped `z`, for the shading.
    #[inline]
    pub(crate) fn sample_with<D: Track>(&self, sampler: &Sampler, x: f32, y: f32) -> (f32, usize, D) {
        self.sample_carrying::<D, ()>(sampler, x, y, &mut ())
    }

    /// [`Self::sample_with`], summing the pixel's stripes into `stripes` on
    /// the way where it sums anything.
    #[inline]
    pub(crate) fn sample_carrying<D: Track, S: Stripe>(
        &self,
        sampler: &Sampler,
        x: f32,
        y: f32,
        stripes: &mut S,
    ) -> (f32, usize, D) {
        match sampler {
            Sampler::Direct(basis) => {
                let (z, iterations, dz) = self.iterate_with::<D, S>(&basis.at(x, y), stripes);
                (norm_sq(z.re, z.im), iterations, dz)
            }
            Sampler::Perturbed(orbit, basis) => {
                let mut dz = D::default();
                let (d, k, start) = (basis.at(x, y), basis.scale_exponent, basis.start.as_ref());
                let table = self.linear_table().filter(|_| !S::ON);
                let (norm_sq, iterations) = if let Some(table) = table {
                    iterate_linear(
                        orbit,
                        d,
                        k,
                        self.max_iterations,
                        self.bailout,
                        (&mut dz, stripes),
                        table,
                        start,
                    )
                } else {
                    let carried = (&mut dz, stripes);
                    iterate_carrying(
                        orbit,
                        d,
                        k,
                        self.max_iterations,
                        self.bailout,
                        &mut (),
                        carried,
                        (),
                        start,
                    )
                };
                (norm_sq, iterations, dz)
            }
        }
    }

    /// What a frame's stripes are worked out from, or `None` while they are
    /// off: chosen once a frame, as the shading is.
    pub(crate) fn stripe_frame(&self) -> Option<StripeFrame> {
        let setup = self.stripes.setup(self.bailout)?;
        Some(StripeFrame {
            setup,
            table: self.stripe_table(),
        })
    }

    /// The table a striped perturbation frame carries its sums through runs
    /// with, which the GPU binds too: `None` while the stripes are off or the
    /// view is drawn directly.
    pub fn stripe_table(&self) -> Option<Arc<StripeTable>> {
        let setup = self.stripes.setup(self.bailout)?;
        self.active_orbit().map(|orbit| orbit.stripe_table(&setup))
    }

    /// Where an escaped pixel samples the palette, its stripes and all:
    /// [`Self::palette_position`], moved by the stripes where `stripes` sums
    /// any.
    #[inline]
    pub(crate) fn position<S: Stripe>(&self, norm_sq: f32, iterations: usize, stripes: &S) -> f32 {
        let t = self.palette_position(norm_sq, iterations);
        if S::ON {
            stripes.position(norm_sq, t, self.wraps())
        } else {
            t
        }
    }

    /// Every pixel's palette position and escape count, row-major: where
    /// Smooth looks the palette up, stripes and all. A pixel that never
    /// escaped has `iterations == max_iterations`, and its position means
    /// nothing. For the tools that measure the stripes against the truth.
    pub fn colour_data(&self) -> Vec<(f32, usize)> {
        let sampler = self.frame_sampler(PIXEL_CENTRE);
        let frame = self.stripe_frame();
        (0..self.width * self.height)
            .into_par_iter()
            .map(|index| {
                let (x, y) = pixel_centre(index, self.width);
                let (norm_sq, iterations, t) = match &frame {
                    Some(frame) => {
                        let mut sum = frame.start();
                        let (norm_sq, iterations, ()) = self.sample_carrying(&sampler, x, y, &mut sum);
                        (norm_sq, iterations, self.position(norm_sq, iterations, &sum))
                    }
                    None => {
                        let (norm_sq, iterations) = self.sample(&sampler, x, y);
                        (norm_sq, iterations, self.position(norm_sq, iterations, &()))
                    }
                };
                (if iterations < self.max_iterations { t } else { norm_sq }, iterations)
            })
            .collect()
    }

    /// The shading worked out for a `viewport_width`-wide frame of the view.
    pub fn shading_params(&self, viewport_width: f64) -> ShadingParams {
        self.shading
            .params(self.rotation, 2.0 * self.zoom.x / viewport_width.max(1.0))
    }

    /// Every pixel's exterior distance estimate, in pixels, row-major: how
    /// far it lies from the set, to within a factor of four (Koebe), from its
    /// own `∂z/∂c`. Zero for a pixel that reached the cap, which as far as the
    /// budget can tell is in the set. The distance shading's input, at f32 and
    /// to the bit; for tools, and for spending samples where they are needed.
    pub fn distance_data(&self) -> Vec<f32> {
        let sampler = self.frame_sampler(PIXEL_CENTRE);
        let params = self.shading_params(self.width as f64);
        (0..self.width * self.height)
            .into_par_iter()
            .map(|index| {
                let (x, y) = pixel_centre(index, self.width);
                match self.sample_with::<Dzdc>(&sampler, x, y) {
                    (norm_sq, iterations, dz) if iterations < self.max_iterations => {
                        float::exp2(dz.log2_distance(norm_sq, &params))
                    }
                    _ => 0.0,
                }
            })
            .collect()
    }

    /// `(|z|², iterations)` at every pixel of the frame, row-major: what Smooth
    /// mode shades, for checking the arithmetic apart from the colours. A pixel
    /// that never escaped has `iterations == max_iterations`.
    pub fn escape_data(&self) -> Vec<(f32, usize)> {
        let sampler = self.frame_sampler(PIXEL_CENTRE);
        (0..self.width * self.height)
            .into_par_iter()
            .map(|index| {
                let (x, y) = pixel_centre(index, self.width);
                self.sample(&sampler, x, y)
            })
            .collect()
    }

    /// The frame's escapes, as the GPU's iteration pipelines leave them for its
    /// colour pass: every pixel iterated, as Smooth iterates it, and nothing
    /// coloured. [`Self::colour_escapes`] colours them into what
    /// [`Self::render`] draws, to the bit, and a change of colours alone
    /// recolours them without iterating again.
    pub fn escape_frame(&self) -> EscapeFrame {
        self.escape_frame_cancellable(PIXEL_CENTRE, None)
            .expect("nothing cancels it")
    }

    /// [`Self::escape_frame`] with every pixel sampled `jitter` pixels from
    /// its centre, given up once `cancel` is set: before the next run of
    /// pixels, as [`Self::render_cancellable`] gives up a Smooth frame.
    fn escape_frame_cancellable(&self, jitter: (f64, f64), cancel: Option<&Cancel>) -> Result<EscapeFrame, Cancelled> {
        match self.stripe_frame() {
            None => self.escapes_carrying(jitter, &|| (), cancel),
            Some(frame) => self.escapes_carrying(jitter, &|| frame.start(), cancel),
        }
    }

    fn escapes_carrying<S: Stripe, F: Fn() -> S + Sync>(
        &self,
        jitter: (f64, f64),
        start: &F,
        cancel: Option<&Cancel>,
    ) -> Result<EscapeFrame, Cancelled> {
        if self.shading.active() {
            self.escapes::<Dzdc, S, F>(jitter, start, cancel)
        } else {
            self.escapes::<(), S, F>(jitter, start, cancel)
        }
    }

    fn escapes<D: Track, S: Stripe, F: Fn() -> S + Sync>(
        &self,
        jitter: (f64, f64),
        start: &F,
        cancel: Option<&Cancel>,
    ) -> Result<EscapeFrame, Cancelled> {
        let sampler = self.frame_sampler(jitter);
        let shading = self.shading_params(self.width as f64);
        let pixel = |index: usize| {
            let (x, y) = pixel_centre(index, self.width);
            let mut stripes = start();
            let (norm_sq, iterations, dz) = self.sample_carrying::<D, S>(&sampler, x, y, &mut stripes);
            if iterations >= self.max_iterations {
                return ([NOT_ESCAPED, 0], [0; 4]);
            }
            let mut extra = [plane_bits(stripes.average(norm_sq)), 0, 0, 0];
            if let Some(dz) = dz.dzdc() {
                extra[1] = plane_bits(dz.log2_distance(norm_sq, &shading));
                extra[2..].copy_from_slice(&dz.normal().map(plane_bits));
            }
            ([iterations as u32, norm_sq.to_bits()], extra)
        };
        // Work-stolen runs, as render_smooth hands them out, each of which
        // looks at `cancel` first.
        let chunk = self.chunk_size.max(1);
        let pixels = self.width * self.height;
        let carries = D::ON || S::ON;
        let mut escape = vec![[0; 2]; pixels];
        // Empty where the frame carries nothing beside its escapes: sixteen
        // bytes a pixel no one would read.
        let mut extra = vec![[0; 4]; if carries { pixels } else { 0 }];
        let mut extras: Vec<&mut [[u32; 4]]> = extra.chunks_mut(chunk).collect();
        extras.resize_with(pixels.div_ceil(chunk), Default::default);
        escape
            .par_chunks_mut(chunk)
            .zip(extras)
            .enumerate()
            .try_for_each(|(block, (escape, extra))| {
                check(cancel)?;
                for (offset, escape) in escape.iter_mut().enumerate() {
                    let beside;
                    (*escape, beside) = pixel(block * chunk + offset);
                    if let Some(extra) = extra.get_mut(offset) {
                        *extra = beside;
                    }
                }
                Ok(())
            })?;
        Ok(EscapeFrame {
            width: self.width,
            height: self.height,
            escape,
            extra: carries.then_some(extra),
        })
    }

    /// `frame`'s escapes coloured into `pixels`, RGBA in rows, as the GPU's
    /// colour pass colours its planes: by this view's palette, mapping,
    /// stripes' blend and shading. Of this view's own escapes, what
    /// [`Self::render`] draws.
    /// [`Mapping::Histogram`] ranks the escapes by `frame`'s own table.
    pub fn colour_escapes(&self, frame: &EscapeFrame, pixels: &mut [u8]) {
        let table = (self.mapping == Mapping::Histogram)
            .then(|| Self::histogram_of(frame))
            .flatten();
        self.colour_escapes_with(frame, table.as_ref(), pixels)
    }

    /// [`Self::colour_escapes`] with [`Mapping::Histogram`]'s `table` given,
    /// as the GUI keeps one from frame to frame.
    pub fn colour_escapes_with(&self, frame: &EscapeFrame, table: Option<&Quantiles>, pixels: &mut [u8]) {
        assert_eq!(pixels.len(), frame.escape.len() * 4, "four bytes a pixel");
        let lut = self.smooth_lut();
        let shading = self.shading_params(frame.width as f64);
        let blend = self.stripes.setup(self.bailout).map(|setup| setup.blend);
        let wraps = self.wraps();
        let chunk = frame.width.max(1);
        pixels.par_chunks_mut(chunk * 4).enumerate().for_each(|(row, pixels)| {
            for (offset, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let index = row * chunk + offset;
                let extra = frame.extra.as_ref().map_or([0; 4], |extra| extra[index]);
                *pixel = self.colour_escape(&lut, (&shading, blend, wraps, table), frame.escape[index], extra);
            }
        })
    }

    /// One pixel of [`Self::colour_escapes`]: `fs_colour` in `colour.wgsl`.
    fn colour_escape(
        &self,
        lut: &[[f32; 4]],
        (shading, blend, wraps, table): (&ShadingParams, Option<f32>, bool, Option<&Quantiles>),
        [iterations, norm_sq]: [u32; 2],
        extra: [u32; 4],
    ) -> [u8; 4] {
        if iterations == NOT_ESCAPED {
            return [0, 0, 0, 0xFF];
        }
        let norm_sq = f32::from_bits(norm_sq);
        let mut t = self.palette_position_in(norm_sq, iterations as usize, table);
        if let Some(blend) = blend {
            t = stripes::blend(blend, f32::from_bits(extra[0]), t, wraps);
        }
        if shading.mode != 0 {
            let colour = Self::lut_colour(lut, t);
            let normal = [f32::from_bits(extra[2]), f32::from_bits(extra[3])];
            Self::encode(shading.apply_escape(colour, f32::from_bits(extra[1]), normal))
        } else {
            Self::sample_lut(lut, t)
        }
    }

    /// Both qualities draw the image the shaders draw. Fast differs only in
    /// cost: it fills the regions that reach the cap rather than iterating
    /// each of their pixels, see [`Self::trace`]. The shaders iterate every
    /// pixel, so they have no quality setting.
    ///
    /// `pixels` is the frame, RGBA in rows: exactly `width × height × 4` bytes.
    pub fn render(&self, pixels: &mut [u8]) {
        self.render_jittered(pixels, PIXEL_CENTRE)
    }

    /// [`Self::render`] with every pixel sampled `jitter` pixels from its
    /// centre: one subframe of an anti-aliased image, see [`crate::antialias`].
    pub fn render_jittered(&self, pixels: &mut [u8], jitter: (f64, f64)) {
        self.render_cancellable(pixels, jitter, None)
            .expect("nothing cancels it")
    }

    /// [`Self::render_jittered`], given up once `cancel` is set, for a caller
    /// rendering off its UI thread whose view can change meanwhile: before
    /// the next run of pixels on Smooth or with the histogram mapping, the
    /// next tile on Fast, and before any if it is set already. Cancelled, `pixels` holds anything.
    /// Uncancelled, it draws exactly what [`Self::render_jittered`] draws, as
    /// fast.
    pub fn render_cancellable(
        &self,
        pixels: &mut [u8],
        jitter: (f64, f64),
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        assert_eq!(
            Some(pixels.len()),
            self.width.checked_mul(self.height).and_then(|n| n.checked_mul(4)),
            "a {}x{} render takes four bytes a pixel",
            self.width,
            self.height,
        );
        check(cancel)?;
        // Ranked against the whole frame, so iterated whole before any pixel
        // is coloured: as Smooth iterates it, in either quality, since a
        // region Fast fills could hide escapes that move every rank.
        if self.mapping == Mapping::Histogram {
            self.colour_escapes(&self.escape_frame_cancellable(jitter, cancel)?, pixels);
            return Ok(());
        }
        // Chosen here, once a frame: the loops that carry `∂z/∂c` or a stripe
        // sum are copies of their own, and a frame without never runs them.
        match self.stripe_frame() {
            None => self.render_carrying(pixels, jitter, &|| (), cancel),
            Some(frame) => self.render_carrying(pixels, jitter, &|| frame.start(), cancel),
        }
    }

    /// [`Self::render_cancellable`], each pixel's stripe sum begun by `start`.
    fn render_carrying<S: Stripe, F: Fn() -> S + Sync>(
        &self,
        pixels: &mut [u8],
        jitter: (f64, f64),
        start: &F,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        match (self.rendering, self.shading.active()) {
            (Rendering::Fast, false) => self.render_fast::<(), S, F>(pixels, jitter, start, cancel),
            (Rendering::Fast, true) => self.render_fast::<Dzdc, S, F>(pixels, jitter, start, cancel),
            (Rendering::Smooth, false) => self.render_smooth::<(), S, F>(pixels, jitter, start, cancel),
            (Rendering::Smooth, true) => self.render_smooth::<Dzdc, S, F>(pixels, jitter, start, cancel),
        }
    }

    /// The table both renderers interpolate, and both qualities: the palette at
    /// [`COLORING_LUT_SIZE`] evenly spaced points of `t` from 0 to 1, in linear
    /// light, where blending belongs, and at full precision rather than through
    /// bytes. The shaders read this very table from a buffer. Built in
    /// parallel: on one thread it takes about as long as a shallow frame.
    ///
    /// Reversed, it is the same table back to front, entry for entry: the
    /// mirror image of the forward one, which `t = 1 - i / (len - 1)`, rounded,
    /// need not quite be.
    pub fn build_smooth_lut(&self) -> Vec<[f32; 4]> {
        let mut lut: Vec<_> = (0..COLORING_LUT_SIZE)
            .into_par_iter()
            .map(|i| {
                self.palette_color(i as f32 / (COLORING_LUT_SIZE - 1) as f32)
                    .clamp()
                    .to_linear_rgba()
            })
            .collect();
        if self.reverse {
            lut.reverse();
        }
        lut
    }

    /// What the table is built from: two states with the same key build the
    /// same table.
    pub fn lut_key(&self) -> (Coloring, usize, bool) {
        (self.coloring, self.selected_palette, self.reverse)
    }

    /// [`Self::build_smooth_lut`], kept: the table is a function of the
    /// colouring alone, and a CPU frame asks for it every time. With the gamut
    /// mapping, building it takes most of a millisecond of CPU, which would
    /// cost a shallow frame several percent. Only the last table is kept; the
    /// lock is not held while one is built, which runs on the thread pool the
    /// asking render may itself be running on.
    pub fn smooth_lut(&self) -> Arc<[[f32; 4]]> {
        type Kept = Option<((Coloring, usize, bool), Arc<[[f32; 4]]>)>;
        static LAST: std::sync::Mutex<Kept> = std::sync::Mutex::new(None);
        let key = self.lut_key();
        let last = || LAST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((kept, lut)) = &*last()
            && *kept == key
        {
            return lut.clone();
        }
        let lut: Arc<[[f32; 4]]> = self.build_smooth_lut().into();
        *last() = Some((key, lut.clone()));
        lut
    }

    /// The colour at palette coordinate `t`: entry `i` of the table is the
    /// palette at `t = i / (len - 1)`, so `t` lands at `t * (len - 1)`. Blended
    /// in linear light, then encoded; `sample_palette` in `colour.wgsl`
    /// computes exactly this. Position to colour, for any colouring that finds
    /// its own `t`: [`Self::cycle`] brings an unbounded one onto the table.
    pub fn sample_lut(lut: &[[f32; 4]], t: f32) -> [u8; 4] {
        Self::encode(Self::lut_colour(lut, t))
    }

    /// [`Self::sample_lut`]'s colour before it is encoded, in linear light:
    /// where the shading works on it. `palette_colour` in `colour.wgsl`.
    pub fn lut_colour(lut: &[[f32; 4]], t: f32) -> [f32; 4] {
        let max_index = (lut.len() - 1) as f32;
        // `max` and `min` rather than `clamp`, which passes a NaN through to be
        // read as entry zero blended by NaN: a transparent pixel.
        let pos = (t * max_index).max(0.0).min(max_index);
        let index = (pos as usize).min(lut.len() - 2);
        let along = pos - index as f32;
        let (c0, c1) = (lut[index], lut[index + 1]);
        let blend = |channel: usize| fma(along, c1[channel] - c0[channel], c0[channel]);
        [blend(0), blend(1), blend(2), blend(3)]
    }

    /// A linear colour as the pixel's sRGB bytes, as `encode_colour` in
    /// `colour.wgsl` stores it.
    pub fn encode(colour: [f32; 4]) -> [u8; 4] {
        [
            linear_to_srgb(colour[0]),
            linear_to_srgb(colour[1]),
            linear_to_srgb(colour[2]),
            (colour[3] * 255.0 + 0.5) as u8,
        ]
    }

    /// Every pixel through the [`Sampler`], shaded from the smooth palette —
    /// what the shaders draw, direct and perturbed alike.
    fn render_smooth<D: Track, S: Stripe, F: Fn() -> S + Sync>(
        &self,
        pixels: &mut [u8],
        jitter: (f64, f64),
        start: &F,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        let sampler = self.frame_sampler(jitter);
        let lut = self.smooth_lut();
        let shading = self.shading_params(self.width as f64);

        // Runs of `chunk_size` pixels, handed out by work stealing. Not
        // `by_uniform_blocks`, which runs its blocks one after another and
        // waits for each to finish: every block then lasts as long as its
        // slowest pixel, and at depth one pixel near the boundary can cost a
        // thousand of its neighbours, so most threads sat idle.
        let chunk = self.chunk_size.max(1);
        pixels
            .par_chunks_mut(chunk * 4)
            .enumerate()
            .try_for_each(|(block, pixels)| {
                check(cancel)?;
                for (offset, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let (x, y) = pixel_centre(block * chunk + offset, self.width);
                    let mut stripes = start();
                    let (norm_sq, iterations, dz) = self.sample_carrying::<D, S>(&sampler, x, y, &mut stripes);
                    *pixel = match dz.dzdc() {
                        Some(dz) => self.shade_with(&lut, &shading, norm_sq, iterations, dz, &stripes),
                        None => self.shade(&lut, norm_sq, iterations, &stripes),
                    };
                }
                Ok(())
            })
    }

    /// [`Self::render_smooth`]'s image, with each region that reaches the cap
    /// traced round and filled rather than iterated: see [`Self::trace`].
    fn render_fast<D: Track, S: Stripe, F: Fn() -> S + Sync>(
        &self,
        pixels: &mut [u8],
        jitter: (f64, f64),
        start: &F,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        match bytemuck::try_cast_slice_mut(pixels) {
            Ok(frame) => self.draw_fast::<D, S, F>(frame, jitter, start, cancel),
            // A buffer that does not start on a four-byte boundary, which no
            // allocator hands out but a slice of one can be: drawn in one that
            // does, and copied.
            Err(_) => {
                let mut frame = vec![UNSET; pixels.len() / 4];
                self.draw_fast::<D, S, F>(&mut frame, jitter, start, cancel)?;
                pixels.copy_from_slice(bytemuck::cast_slice(&frame));
                Ok(())
            }
        }
    }

    /// Fast's image in `frame`, a pixel's RGBA to a word: traced, then coloured
    /// from the palette in a pass of its own, as Smooth colours them, row by
    /// row with the tables in cache. What `frame` held is never read. Cancelled, the tracing's
    /// markers are left uncoloured.
    ///
    /// Where `D` carries `∂z/∂c`, which exists only while a pixel is iterated,
    /// the tracing shades each escaped pixel there and then, and leaves this
    /// pass only to make it opaque.
    fn draw_fast<D: Track, S: Stripe, F: Fn() -> S + Sync>(
        &self,
        frame: &mut [u32],
        jitter: (f64, f64),
        start: &F,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        let lut = self.smooth_lut();
        let shaded = Shaded {
            lut: &lut,
            params: self.shading_params(self.width as f64),
        };
        self.trace::<D, S, F>(frame, jitter, (&shaded, start), cancel)?;
        let black = u32::from_ne_bytes([0, 0, 0, 0xFF]);
        frame.par_chunks_mut(self.width.max(1)).for_each(|row| {
            for pixel in row {
                debug_assert!(
                    *pixel != UNSET && *pixel != ESCAPED,
                    "the tracing left a pixel unplaced"
                );
                *pixel = match *pixel {
                    CAPPED => black,
                    colour if D::ON => opaque(colour),
                    position => u32::from_ne_bytes(Self::sample_lut(&lut, f32::from_bits(position))),
                };
            }
        });
        Ok(())
    }

    /// Every pixel's palette position into `frame`, or [`CAPPED`], as
    /// [`BoundaryScanner`] leaves it, and how many pixels were iterated to get
    /// them. The frame is cut into tiles that are traced independently, for the
    /// threads to share out as they finish, and that share their edges, so an
    /// edge running through a capped region is iterated once, or by a race
    /// twice. Where `D` carries `∂z/∂c`, an escaped pixel is left shaded, by
    /// `shaded`, rather than placed. Given up before the next tile once
    /// `cancel` is set.
    fn trace<D: Track, S: Stripe, F: Fn() -> S + Sync>(
        &self,
        frame: &mut [u32],
        jitter: (f64, f64),
        (shaded, start): (&Shaded, &F),
        cancel: Option<&Cancel>,
    ) -> Result<usize, Cancelled> {
        let (width, height) = (self.width, self.height);
        let sampler = self.frame_sampler(jitter);

        // The last pixel of one tile is the first of the next, so a tile spans
        // FAST_TILE + 1 pixels, and the last in a row or column ends at the edge.
        let starts = |extent: usize| (0..extent.saturating_sub(1).max(1)).step_by(FAST_TILE);
        let tiles: Vec<Tile> = starts(height)
            .flat_map(|y0| {
                starts(width).map(move |x0| Tile {
                    x0,
                    x1: (x0 + FAST_TILE + 1).min(width),
                    y0,
                    y1: (y0 + FAST_TILE + 1).min(height),
                })
            })
            .filter(|tile| tile.x0 < tile.x1 && tile.y0 < tile.y1)
            .collect();
        let frame = AtomicU32::from_mut_slice(frame);
        // Every tile reads its edges from its first step, so they are cleared
        // for all of them before any starts; each clears its own interior.
        tiles.par_iter().for_each(|tile| {
            tile.edge(width)
                .for_each(|index| frame[index].store(UNSET, Ordering::Relaxed))
        });
        tiles
            .par_iter()
            .map(|&tile| {
                check(cancel)?;
                Ok(BoundaryScanner::<D, S, F>::new(self, &sampler, frame, (shaded, start), tile).run())
            })
            .try_reduce(|| 0, |a, b| Ok(a + b))
    }

    /// Inside the main cardioid or the period-2 disc: `mandelbrot.wgsl`'s
    /// test, fused the same way.
    #[inline]
    fn is_interior(c: &Complex32) -> bool {
        let im2 = c.im * c.im;
        let x = c.re - 0.25;
        let q = fma(x, x, im2);
        let p2 = c.re + 1.0;
        q * (q + x) < 0.25 * im2 || fma(p2, p2, im2) < 0.0625
    }

    #[cfg(test)]
    pub(crate) fn iterate(&self, c: &Complex32) -> (Complex32, usize) {
        let (z, iterations, ()) = self.iterate_with::<(), ()>(c, &mut ());
        (z, iterations)
    }

    /// [`Self::iterate_inner`] behind the cardioid and bulb test, with
    /// `∂z/∂c` beside it where `D` carries it, and the stripes of each value
    /// the loop makes summed into `stripes` where it sums any.
    #[inline]
    pub(crate) fn iterate_with<D: Track, S: Stripe>(&self, c: &Complex32, stripes: &mut S) -> (Complex32, usize, D) {
        if Self::is_interior(c) {
            (Complex32::ZERO, self.max_iterations, D::default())
        } else {
            self.iterate_inner::<D, S>(c, stripes)
        }
    }

    /// The loop `mandelbrot.wgsl` runs, operation for operation, through
    /// [`fma`]. Escapes once `|z|²` passes the bailout, as every loop does.
    ///
    /// The real part is `(re - im)(re + im) + c`, which rounds relative to the
    /// result where `re² - im²` loses it to cancellation. Against escape counts
    /// iterated in high precision, it gets 1-6% fewer of a view's chaotic
    /// pixels wrong than plain arithmetic, where fusing `re² - im² + c` as
    /// written got up to 2% more wrong: that adds `c` before the cancellation,
    /// rounding at the scale of `c` while the orbit passes near zero.
    fn iterate_inner<D: Track, S: Stripe>(&self, c: &Complex32, stripes: &mut S) -> (Complex32, usize, D) {
        let mut z: Complex32 = Complex32::ZERO;
        let mut iterations = 0;
        let mut old: Complex32 = Complex32::ZERO;
        let mut period = 0;
        let mut dz = D::default();
        while norm_sq(z.re, z.im) <= self.bailout && iterations < self.max_iterations {
            // ∂z/∂c ← 2·z·∂z/∂c + 1, from the z before the step.
            if D::ON {
                dz.at([z.re, z.im]);
                dz.step();
            }
            z = Complex32::new(fma(z.re - z.im, z.re + z.im, c.re), fma(2.0 * z.re, z.im, c.im));
            if S::ON {
                stripes.pass(0, 1, || [z.re, z.im]);
            }
            if z == old {
                return (z, self.max_iterations, dz);
            }
            iterations += 1;
            period += 1;
            if period > self.period_length {
                period = 0;
                old = z;
            }
        }
        if D::ON {
            dz.at([z.re, z.im]);
        }
        (z, iterations, dz)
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
        self.reference = None;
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
        self.take_up(orbit.clone(), None);
    }

    fn take_up(&mut self, orbit: Arc<ReferenceOrbit>, search: Option<Search>) {
        self.reference = Some(Reference {
            offset: self.offset_of(&orbit.center),
            orbit,
            search,
            stale: false,
        });
    }

    /// Where `point` sits from the view's centre; zero while the centre is not
    /// held in high precision, which the next update sees to before it
    /// measures.
    fn offset_of(&self, point: &CBig) -> (f64, f64) {
        self.high_precision_position
            .as_ref()
            .map_or((0.0, 0.0), |hp| offset_from(hp, point))
    }

    /// Draws the view by perturbation around a reference at its own centre,
    /// however shallow it is, until the next
    /// [`Self::update_perturbation_state`]: for the tools that set the two
    /// paths side by side.
    pub fn perturb_about_centre(&mut self) {
        let (zoom, position) = (self.zoom.x, self.position);
        let centre = self
            .high_precision_position
            .get_or_insert_with(|| {
                complex_from_f64(position.x as f64, position.y as f64, required_precision_bits(zoom))
            })
            .clone();
        let orbit = compute_orbit(&centre, self.max_iterations, self.bailout, None).expect("nothing cancels it");
        self.take_up(Arc::new(orbit.with_bla(self.max_delta((0.0, 0.0)))), None);
        self.perturbation_active = true;
    }

    /// The reference this view draws with, and what the search behind it
    /// found out, for a view of the same frame to [`Self::adopt_reference`]:
    /// the way back for a copy brought up to date on another thread.
    pub fn reference_update(&self) -> Option<ReferenceUpdate> {
        Some(ReferenceUpdate {
            orbit: self.active_orbit()?.clone(),
            search: self.reference.as_ref()?.search.clone(),
        })
    }

    /// Takes up what a [`ReferenceJob`] started from this view settled on:
    /// [`Self::offer_reference`], keeping what its search found out, so that
    /// a budget raised later over the same view can still carry the orbit on
    /// rather than search again.
    pub fn adopt_reference(&mut self, update: ReferenceUpdate) {
        self.take_up(update.orbit, update.search);
    }

    /// Where an escaped pixel samples the palette, as the coordinate `t` of
    /// [`Self::palette_color`], by the [`Mapping`]. By the budget: its smoothed
    /// iteration count, normalised by the cap and shaped by the exponent, and
    /// the cube root of that, both folded into one [`float::pow`]. Cyclic: the
    /// count's octave, `log2(μ + 1)`, scaled by the density and turned by the
    /// phase, onto the ramp by [`Self::cycle`]. Linear: the count itself, a
    /// cycle every period, its whole iterations taken modulo the period apart
    /// from its fraction.
    ///
    /// By the octave, which also suits f32: at a count in the millions f32
    /// holds `μ` only to a quarter or half of an iteration, which a period of
    /// a few iterations taken linearly would show as steps, but which moves
    /// the octave by less than a table entry even at the top density. Linear
    /// never forms `μ` whole for that reason.
    pub fn palette_position(&self, norm_sq: f32, iterations: usize) -> f32 {
        self.palette_position_in(norm_sq, iterations, None)
    }

    /// [`Self::palette_position`], with [`Mapping::Histogram`]'s table: by the
    /// pixel's rank in it, `density` times through the ramp and turned by
    /// the phase. Without a table every rank is zero.
    pub fn palette_position_in(&self, norm_sq: f32, iterations: usize, table: Option<&Quantiles>) -> f32 {
        match self.mapping {
            Mapping::Budget => float::pow(
                Self::smoothed(norm_sq, iterations) * self.inverse_max_iterations(),
                self.exponent * (1.0 / 3.0),
            ),
            Mapping::Cyclic => self.cycle(fma(
                self.density,
                float::log2(Self::smoothed(norm_sq, iterations) + 1.0),
                self.phase,
            )),
            Mapping::Linear => {
                let along = (iterations as u32 % self.period + 1) as f32 - float::escape_fraction(norm_sq);
                self.cycle(fma(along, self.inverse_period(), self.phase))
            }
            Mapping::Histogram => {
                let rank = table.map_or(0.0, |table| table.rank(Self::smoothed(norm_sq, iterations)));
                self.cycle(fma(self.density, rank, self.phase))
            }
        }
    }

    /// The smoothed count `μ` of an escape at `|z|² = norm_sq`, as every
    /// mapping takes it: `n + 1 - log2(log2 |z|)`. Both render paths already
    /// hold `|z|²`, so this takes it rather than `z` itself. Through
    /// [`float::log2`], as `smoothed_count` in `common.wgsl` computes it: the
    /// GPU's own `log` is off by up to 3.5 ulps.
    pub(crate) fn smoothed(norm_sq: f32, iterations: usize) -> f32 {
        // Clamped like the shaders: a negative count would reach `pow` as a
        // negative base.
        f32::max((iterations + 1) as f32 - float::escape_fraction(norm_sq), 0.0)
    }

    /// The [`Mapping::Histogram`] table of `frame`'s escapes, or `None` where
    /// nothing escaped.
    pub fn histogram_of(frame: &EscapeFrame) -> Option<Quantiles> {
        Quantiles::of(&Bins::of(frame))
    }

    /// A cyclic mapping's position, any real number, onto the table as `t`:
    /// [`wrap`]ped round a palette whose end meets its start, [`fold`]ed there
    /// and back on any other. Where a colouring that finds its own place
    /// along the palette brings it onto the table, as `cycle` in
    /// `colour.wgsl` does.
    pub fn cycle(&self, x: f32) -> f32 {
        if self.wraps() { wrap(x) } else { fold(x) }
    }

    /// Whether the colouring's end meets its start: a cyclic palette's does.
    pub fn wraps(&self) -> bool {
        self.coloring == Coloring::Palette && palette::all()[self.selected_palette].cyclic
    }

    /// `1 / period`, correctly rounded, for the shaders, whose division is not.
    pub fn inverse_period(&self) -> f32 {
        1.0 / self.period as f32
    }

    /// What the shaders read ahead of the palette table, as bits: the
    /// [`Mapping`], the cyclic one's density, both cyclic mappings' phase,
    /// whether the colouring [`Self::wraps`], and the linear one's period and
    /// its reciprocal, padded to the table's 16-byte alignment. The budget's two
    /// parameters travel with the view.
    pub fn palette_map(&self) -> [u32; 8] {
        [
            self.mapping as u32,
            self.density.to_bits(),
            self.phase.to_bits(),
            self.wraps() as u32,
            self.period,
            self.inverse_period().to_bits(),
            0,
            0,
        ]
    }

    /// Colour for one pixel: interior points are opaque black, escaped points
    /// are sampled from the palette LUT at their smoothed iteration count.
    fn shade<S: Stripe>(&self, lut: &[[f32; 4]], norm_sq: f32, iterations: usize, stripes: &S) -> [u8; 4] {
        if iterations < self.max_iterations {
            Self::sample_lut(lut, self.position(norm_sq, iterations, stripes))
        } else {
            [0, 0, 0, 0xFF]
        }
    }

    /// [`Self::shade`], shaded by `shading` from the pixel's `∂z/∂c`.
    pub(crate) fn shade_with<S: Stripe>(
        &self,
        lut: &[[f32; 4]],
        shading: &ShadingParams,
        norm_sq: f32,
        iterations: usize,
        dz: &Dzdc,
        stripes: &S,
    ) -> [u8; 4] {
        if iterations < self.max_iterations {
            let colour = Self::lut_colour(lut, self.position(norm_sq, iterations, stripes));
            Self::encode(shading.apply(colour, norm_sq, dz))
        } else {
            [0, 0, 0, 0xFF]
        }
    }

    /// `1 / max_iterations`, correctly rounded: what both renderers normalise
    /// the smoothed count by, since the shaders' division is not correctly
    /// rounded.
    pub fn inverse_max_iterations(&self) -> f32 {
        1.0 / self.max_iterations as f32
    }

    /// The colouring at `t`, the coordinate both colourings are smooth in.
    ///
    /// The table is laid out in `t` rather than in `s`: `s^(1/3)` is vertical
    /// at zero, so a table over `s` puts its first few entries tens of degrees
    /// of hue apart and blends straight across them, and most of a frame
    /// escapes early enough to land there.
    ///
    /// Always a colour sRGB can show: the [`Self::ramp_color`] there, and if
    /// sRGB cannot show that, its gamut-mapped stand-in, as CSS Color 4 maps
    /// it — see [`gamut`].
    pub fn palette_color(&self, t: f32) -> Color {
        gamut::into_srgb(self.ramp_color(t))
    }

    /// The colouring from start to end as drawn, reversed if it is, at
    /// [`palette::PREVIEW_SIZE`] evenly spaced points: for a swatch.
    pub fn preview(&self) -> Vec<[u8; 4]> {
        static LCH: std::sync::OnceLock<Vec<[u8; 4]>> = std::sync::OnceLock::new();
        let mut preview = match self.coloring {
            Coloring::Palette => palette::all()[self.selected_palette].preview().to_vec(),
            Coloring::LCH => LCH
                .get_or_init(|| {
                    (0..palette::PREVIEW_SIZE)
                        .map(|i| {
                            self.palette_color(i as f32 / (palette::PREVIEW_SIZE - 1) as f32)
                                .to_rgba8()
                        })
                        .collect()
                })
                .clone(),
        };
        if self.reverse {
            preview.reverse();
        }
        preview
    }

    /// Turns the cyclic mappings' phase on by `cycles`, kept in [0, 1): what
    /// animates the colours round.
    pub fn advance_phase(&mut self, cycles: f32) {
        self.phase = turned(self.phase + cycles, 1.0);
    }

    /// The colouring's own colour at `t`, which sRGB need not be able to show:
    /// a third of the LCH ramp lies outside it, at its chroma of 55.
    pub fn ramp_color(&self, t: f32) -> Color {
        match self.coloring {
            Coloring::Palette => palette::all()[self.selected_palette].at(t),
            Coloring::LCH => {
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
    /// because it accepts anything within twice the view's extents. Marked
    /// rather than rebuilt here, so a run of calls costs only the one search;
    /// and kept until then, so a view that defers the search
    /// ([`Self::update_perturbation_state_deferred`]) still draws with it.
    pub fn replace_reference(&mut self) {
        if let Some(reference) = &mut self.reference {
            reference.stale = true;
        }
    }

    /// Brings the perturbation state up to date with the view: switches it on or
    /// off with the depth, widens the high-precision centre as the zoom needs,
    /// and keeps or replaces the reference. Cheap to call every frame — when
    /// nothing moved, it re-measures the reference's offset and finds it the same.
    pub fn update_perturbation_state(&mut self) {
        self.update_perturbation_state_cancellable(None)
            .expect("nothing cancels it")
    }

    /// [`Self::update_perturbation_state`], given up once `cancel` is set:
    /// before it starts, at the next batch of a search's candidates, or
    /// within a few thousand steps of an orbit. Cancelled, the view is left
    /// part way, with the reference it had, and is to be brought up to date
    /// again before anything is drawn from it.
    pub fn update_perturbation_state_cancellable(&mut self, cancel: Option<&Cancel>) -> Result<(), Cancelled> {
        check(cancel)?;
        if !self.update_high_precision_position() {
            // Keep HP position to avoid precision loss if we zoom back in
            self.perturbation_active = false;
            return Ok(());
        }

        if !self.reuse_reference() && !self.extend_reference(cancel)? {
            self.find_and_compute_reference(cancel)?;
        }
        self.perturbation_active = true;
        Ok(())
    }

    /// [`Self::update_perturbation_state`] for a caller that cannot wait for a
    /// reference: it does everything but the reference work — a search, an
    /// orbit, a table — and says whether that is outstanding, for
    /// [`Self::reference_job`] to do on another thread and
    /// [`Self::adopt_reference`] to hand back.
    ///
    /// Until it is, the view draws with the reference it has, re-measured
    /// against the view as it is now. That is an approximation only where the
    /// view has outgrown the reference's table, whose radii were pulled back
    /// through a smaller `|δc|` than the frame now reaches: a run is then
    /// trusted slightly past where its dropped `δ²` term stays under f32's
    /// rounding. Every other reason to replace a reference — a budget it falls
    /// short of, which rebasing covers, or a frame it has drifted out of —
    /// leaves the drawing exact. A view with no reference at all is drawn on
    /// the direct path until one arrives.
    pub fn update_perturbation_state_deferred(&mut self) -> bool {
        if !self.update_high_precision_position() {
            self.perturbation_active = false;
            return false;
        }
        match self.reference_upkeep() {
            Some((offset, upkeep)) => {
                self.reference_mut().offset = offset;
                self.perturbation_active = true;
                !matches!(upkeep, Upkeep::None)
            }
            None => {
                self.perturbation_active = false;
                true
            }
        }
    }

    /// The work [`Self::update_perturbation_state_deferred`] found outstanding,
    /// as a job that owns everything it needs: a copy of the view, reference
    /// and all, which [`ReferenceJob::run`] brings up to date exactly as
    /// [`Self::update_perturbation_state`] would have.
    pub fn reference_job(&self) -> ReferenceJob {
        ReferenceJob {
            view: Box::new(self.clone()),
            cancel: Cancel::new(),
        }
    }

    /// The part of [`Self::update_perturbation_state`] that moving the view
    /// depends on: once the view is deep enough for perturbation, holds the
    /// centre in high precision, at least as wide as the zoom asks for, so that
    /// every later move lands exactly. True when the view needs perturbation.
    ///
    /// Computes no orbit, so it is cheap: for a caller that moves the view on
    /// one thread and has its reference found on another, as the viewer does
    /// with a view from a link or a file, and a web page with a flight's step.
    pub fn update_high_precision_position(&mut self) -> bool {
        let center = [self.position.x as f64, self.position.y as f64];
        if !needs_perturbation((self.zoom.x, self.zoom.y), self.width, center) {
            return false;
        }

        let needed = required_precision_bits(self.zoom.x);
        let position = self.position;
        let hp = self
            .high_precision_position
            .get_or_insert_with(|| complex_from_f64(position.x as f64, position.y as f64, needed));
        if hp.precision() < needed {
            // Widening is exact, so raising the cap as we zoom keeps the value.
            *hp = with_precision(hp.clone(), needed);
        }
        true
    }

    /// Keeps the current reference if it still serves the view, re-measuring
    /// where it sits and rebuilding its table if the view has outgrown it;
    /// false when it has to be replaced. See [`Self::reference_upkeep`].
    fn reuse_reference(&mut self) -> bool {
        let Some((offset, upkeep)) = self.reference_upkeep() else {
            return false;
        };
        if matches!(upkeep, Upkeep::Replace) {
            return false;
        }
        let reference = self.reference_mut();
        reference.offset = offset;
        if let Upkeep::Table(max_delta) = upkeep {
            reference.orbit = Arc::new(reference.orbit.with_bla(max_delta));
            self.weigh_tables();
        }
        true
    }

    /// The reference, where [`Self::reference_upkeep`] has found one.
    fn reference_mut(&mut self) -> &mut Reference {
        self.reference.as_mut().expect("an upkeep is of a reference")
    }

    /// Where the current reference sits relative to the view centre, and what
    /// keeping it would take: replacing when it has fallen more than twice the
    /// view's extents from the centre, when it was computed with fewer
    /// iterations than the view now asks for, or to another bailout, when the
    /// zoom has gone [`PRECISION_SLACK`] bits deeper than the precision it was
    /// computed at, or when [`Self::replace_reference`] said so. `None` when there is no
    /// reference to measure.
    fn reference_upkeep(&self) -> Option<((f64, f64), Upkeep)> {
        let (Some(Reference { orbit, stale, .. }), Some(hp)) = (&self.reference, &self.high_precision_position) else {
            return None;
        };
        let offset = offset_from(hp, &orbit.center);

        // Measured along the view's own axes: a rotated view's extents are
        // not the complex plane's.
        let (along_x, along_y) = self.plane_to_view(offset);
        let in_viewport = along_x.abs() < 2.0 * self.zoom.x && along_y.abs() < 2.0 * self.zoom.y;

        // Check if orbit was computed with at least current max_iterations.
        // An orbit that escapes early is fine — pixels past that point use fallback.
        // Recomputing won't produce a longer orbit at the same reference point.
        let orbit_ok = orbit.serves(self.max_iterations) && orbit.bailout == self.bailout;
        // Zooming straight in leaves a reference in place indefinitely, and the
        // orbit's rounding, fixed when it was computed, grows against an ever
        // smaller δ until it passes f32's resolution of it.
        let precise_enough = orbit.center.precision() + PRECISION_SLACK >= required_precision_bits(self.zoom.x);
        if !(in_viewport && orbit_ok && precise_enough) || *stale {
            return Some((offset, Upkeep::Replace));
        }

        // Every radius is pulled back through `|δc| ≤ max_delta`, so a view
        // that has grown past what the table was built for needs it rebuilt.
        // A shrunken one is still covered, just more conservatively than it
        // has to be.
        let max_delta = self.max_delta(offset);
        if max_delta > orbit.bla.max_delta {
            return Some((offset, Upkeep::Table(max_delta)));
        }
        Some((offset, Upkeep::None))
    }

    /// The scaled `δc` basis both perturbation paths read: `d = pixel·step +
    /// origin`, pre-divided by `2^scale_exponent`, over a rectangle of half-size
    /// `half` about the view centre — [`Self::basis_for`]'s counterpart.
    fn perturbation_basis_for(
        &self,
        half: (f64, f64),
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> PerturbationBasis {
        // The shaders sample pixel centres, so for a fragment coordinate p,
        //   dc = R(θ) * ((p / viewport * 2 - 1) * half) - reference_offset
        // and the rotation folds into the per-pixel steps exactly as it does in
        // `basis_for`, leaving the same affine map with one term per axis.
        let [step_x, step_y, corner] = self.frame_for(half, viewport_width, viewport_height, jitter);
        let offset = self.reference_offset();
        let origin = (corner.0 - offset.0, corner.1 - offset.1);

        // The correction is iterated scaled, as δ = S·w with S = 2^k, k taken
        // from the rectangle's size. Clamped where it is chosen, so the loops
        // start from the same k this unscales by.
        let scale_exponent = scale_exponent_for(half.0.abs().max(half.1.abs())).clamp(-1020, 1020);
        let unscale = (2.0f64).powi(-scale_exponent);
        let narrow = |(re, im): (f64, f64)| [(re * unscale) as f32, (im * unscale) as f32];

        // The furthest pixel's `|d|`, a corner's, and a pixel more: a subframe's
        // jitter moves them by half of one.
        let (across, down) = (viewport_width + 1.0, viewport_height + 1.0);
        let reach = [(-1.0, -1.0), (across, -1.0), (-1.0, down), (across, down)]
            .map(|(x, y)| {
                let at = |origin: f64, step_x: f64, step_y: f64| origin + x * step_x + y * step_y;
                at(origin.0, step_x.0, step_y.0).hypot(at(origin.1, step_x.1, step_y.1)) * unscale
            })
            .into_iter()
            .fold(0.0, f64::max);
        let start = self
            .reference
            .as_ref()
            .filter(|_| !self.stripes.enabled)
            .and_then(|reference| reference.orbit.series(scale_exponent, reach, self.max_iterations));

        PerturbationBasis {
            d_step_x: narrow(step_x),
            d_step_y: narrow(step_y),
            d_origin: narrow(origin),
            scale_exponent,
            start,
        }
    }

    /// The basis for the view itself, which is what both renderers draw.
    pub fn perturbation_basis(&self, viewport_width: f64, viewport_height: f64) -> PerturbationBasis {
        self.jittered_perturbation_basis(viewport_width, viewport_height, PIXEL_CENTRE)
    }

    /// [`Self::perturbation_basis`] with every pixel sampled `jitter` pixels
    /// from its centre: an anti-aliased subframe's.
    pub fn jittered_perturbation_basis(
        &self,
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> PerturbationBasis {
        self.perturbation_basis_for((self.zoom.x, self.zoom.y), viewport_width, viewport_height, jitter)
    }

    /// Installs `orbit` as the view's reference, with its table, unless
    /// `cancel` is set before that is built: the answer of a search that `won`
    /// as it did, or placed without one. The table is sized here, from the
    /// offset [`Self::reference_upkeep`] will measure, so that the next update
    /// finds it wide enough. Not from a candidate's own offset in f64: where
    /// the centre holds more bits than the zoom needs, its orbits are computed
    /// from it cut to the zoom's precision, and the reference lands a little
    /// off the candidate.
    fn set_reference(
        &mut self,
        orbit: ReferenceOrbit,
        won: Option<Won>,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        check(cancel)?;
        let search = won.and_then(|won| {
            Some(Search {
                view: self.searched_view()?,
                budget: self.max_iterations,
                won,
            })
        });
        self.take_up(Arc::new(orbit), search);
        let max_delta = self.max_delta(self.reference_offset());
        let reference = self.reference_mut();
        // An escaped orbit carried on over the same view brings its own.
        if reference.orbit.bla.max_delta != max_delta {
            reference.orbit = Arc::new(reference.orbit.with_bla(max_delta));
        }
        self.weigh_tables();
        Ok(())
    }

    /// Decides what the loops skip iterations with around the reference, from a
    /// sample of the view's pixels: its table, or none, and the rows of its LA
    /// table besides.
    ///
    /// A pass over the table costs the GPU several exact steps: it looks a run
    /// up, its scale may move, and neighbours it would draw together take runs
    /// of different lengths. In a view drawn on one scale
    /// ([`fixed_scale`](crate::perturbation::fixed_scale)) a step alone is so
    /// cheap that the table has to save [`TABLE_COST`] of them a pass: `deep10`,
    /// where its runs cover 53% of the iterations, draws in half the time
    /// without it. Not around a reference inside the set, though: some pixels are
    /// then inside too, and the few by the edge of their component, which no
    /// sample need hold, run for tens of thousands of iterations before they
    /// settle. The frame lasts as long as they do, and the table takes them
    /// there in a fifth of the passes. Past that depth it is looked up only until a correction
    /// outgrows it, and there it pays from [`TABLE_PAYS`] of the iterations on.
    /// A shallower view's runs cover a few percent, and are dropped.
    ///
    /// The LA rows cost about what a run does, and are taken where they make
    /// [`ROWS_PAY`] times fewer passes of the sample, as beside a minibrot.
    ///
    /// Decided here, once a reference, so both loops skip alike, and stay exact
    /// with each other. Without a table every step is exact, which is no less
    /// accurate.
    fn weigh_tables(&mut self) {
        let basis = self.perturbation_basis(TABLE_SAMPLE as f64, TABLE_SAMPLE as f64);
        let orbit = self.reference_mut().orbit.clone();
        if orbit.bla.levels() == 0 {
            return;
        }
        let (k, budget, bailout) = (basis.scale_exponent, self.max_iterations, self.bailout);
        let sample = |tally: &(dyn Fn([f32; 2]) -> LoopTally + Sync)| {
            (0..TABLE_SAMPLE * TABLE_SAMPLE)
                .into_par_iter()
                .map(|index| {
                    let (x, y) = pixel_centre(index, TABLE_SAMPLE);
                    tally(basis.at(x, y))
                })
                .reduce(LoopTally::default, |a, b| a.merge(&b))
        };
        let runs = sample(&|d| tally_perturbation(&orbit, d, k, budget, bailout, basis.start.as_ref()));
        let rows_pay = !orbit.la_table().rows.is_empty() && {
            let rows = sample(&|d| tally_perturbation_linear(&orbit, d, k, budget, bailout, basis.start.as_ref()).2);
            ROWS_PAY * rows.passes <= runs.passes
        };
        let covered = runs.made() - (runs.passes - runs.runs.iter().sum::<u64>());
        let table_pays = if orbit.never_escapes() {
            true
        } else if fixed_scale(k, bailout) {
            TABLE_COST * runs.passes <= runs.made()
        } else {
            covered as f64 >= TABLE_PAYS * runs.made() as f64
        };
        if !(table_pays || rows_pay) {
            self.reference_mut().orbit = Arc::new(orbit.without_bla());
        } else if rows_pay {
            self.reference_mut().orbit = Arc::new(orbit.with_rows());
        }
    }

    /// What a search of the view as it is now would depend on, bar the budget.
    fn searched_view(&self) -> Option<SearchedView> {
        let centre = self.high_precision_position.clone()?;
        Some(SearchedView {
            precision: centre.precision(),
            centre,
            zoom: (self.zoom.x, self.zoom.y),
            rotation: self.rotation,
            bailout: self.bailout,
        })
    }

    /// Answers a budget raised over the view the current reference was
    /// searched for by carrying its orbit on to the new budget
    /// ([`ReferenceOrbit::extended`]) — when searching again would pick the
    /// same winner. True when it did.
    ///
    /// The candidates are the same points, and every test is a function of
    /// its point and the budget: a length below the old budget is the same
    /// under the new one, and a test that reached the old budget either
    /// reaches the new one too or stops somewhere between. A search stops at
    /// the first candidate to reach its budget, so the winner wins again when
    /// the test it won by reaches the new budget too, and when it won by
    /// living longest, it does so again unless a length that reached the old
    /// budget now stops between the two. The one such length a search that
    /// found nothing at the budget had is the centre's in f64, which is
    /// consulted again; the high-precision test that confirms or overrules it
    /// stops where it did. Anything else — a different view, a winner whose
    /// test now stops short — searches again, and so does a reference
    /// [`Self::replace_reference`] gave up.
    ///
    /// A step of the budget slider from 2^21 to 2^22 beside a minibrot at
    /// 1e-298 searched for 4.9 s; carried on, it takes 0.07 s.
    fn extend_reference(&mut self, cancel: Option<&Cancel>) -> Result<bool, Cancelled> {
        let Some(Reference {
            orbit,
            search: Some(search),
            stale: false,
            ..
        }) = &self.reference
        else {
            return Ok(false);
        };
        let (old, new, won) = (search.budget, self.max_iterations, search.won);
        if new <= old || self.searched_view().as_ref() != Some(&search.view) {
            return Ok(false);
        }
        let bailout = self.bailout as f64;
        let centre = || {
            let [re, im] = to_f64_parts(&self.search_centre());
            test_orbit_f64(re, im, new, bailout)
        };
        let wins_again = match won {
            Won::Longest => !(old..new).contains(&centre()),
            Won::Centre => centre() >= new,
            Won::F64(re, im) => test_orbit_f64(re, im, new, bailout) >= new,
            Won::Hp => true,
        };
        if !wins_again {
            return Ok(false);
        }
        let extended = orbit.extended(new, cancel)?;
        // A high-precision test reached the old budget: it has to reach the
        // new one.
        if matches!(won, Won::Centre | Won::Hp) && !extended.never_escapes() {
            return Ok(false);
        }
        self.set_reference(extended, Some(won), cancel)?;
        Ok(true)
    }

    /// The centre at the precision this zoom asks for, which a reference and
    /// every candidate for one is computed at. The centre itself keeps the
    /// precision of the deepest view it has been in, and a view zoomed back
    /// out from there needs far less: a step's cost grows with the square of
    /// its precision.
    fn search_centre(&self) -> CBig {
        let hp = self
            .high_precision_position
            .clone()
            .expect("a reference is placed once the centre is held");
        let precision = hp.precision().min(required_precision_bits(self.zoom.x));
        with_precision(hp, precision)
    }

    /// Picks a reference for the view and computes its orbit. Starts from the
    /// centre, then tests a grid of candidates across the frame — in f64 while
    /// the view is shallow enough for f64 to tell them apart, then by
    /// perturbation around the centre's own orbit — keeping the longest-lived
    /// and stopping at the first that never escapes.
    fn find_and_compute_reference(&mut self, cancel: Option<&Cancel>) -> Result<(), Cancelled> {
        let hp = self.search_centre();
        let precision = hp.precision();
        let [center_re, center_im] = to_f64_parts(&hp);
        let (max_iterations, bailout) = (self.max_iterations, self.bailout);

        let mut center_length = test_orbit_f64(center_re, center_im, max_iterations, bailout as f64);
        // f64 says the centre never escapes: confirm in HP. The orbit is kept, as
        // the answer if it holds and as the one to beat if it does not.
        let mut center_orbit = None;
        if center_length >= max_iterations {
            let orbit = compute_orbit(&hp, max_iterations, bailout, cancel)?;
            if orbit.never_escapes() {
                return self.set_reference(orbit, Some(Won::Centre), cancel);
            }
            center_length = orbit.escape_iteration();
            center_orbit = Some(orbit);
        }

        // Both searches lay their candidate grids along the view's own axes and
        // turn each candidate into the complex plane, so a rotated view searches
        // the frame it shows rather than an axis-aligned box that pokes out past
        // its sides. Offsets stay in the plane.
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
            best = longest_lived(&candidates, best, max_iterations, cancel, |(re, im)| {
                Ok(test_orbit_f64(
                    center_re + re,
                    center_im + im,
                    max_iterations,
                    bailout as f64,
                ))
            })?;
        }
        let mut won = Won::Longest;
        if best.0 >= max_iterations {
            won = Won::F64(center_re + best.1.0, center_im + best.1.1);
        }

        // Where f64 cannot tell the candidates apart, perturbation can, at any
        // depth: they are pixels of the view, and how long one lives is what the
        // loops work out for every pixel, around the centre's orbit here. That
        // takes one orbit in high precision, and the winner's another, where
        // testing all eighty in it took 300 ms at 1e-240, every second or so of
        // the benchmark flight.
        if best.0 < max_iterations {
            let centre = match center_orbit.take() {
                Some(orbit) => orbit,
                None => compute_orbit(&hp, max_iterations, bailout, cancel)?,
            };
            if centre.never_escapes() {
                return self.set_reference(centre, Some(Won::Centre), cancel);
            }
            if centre.escape_iteration() >= best.0 {
                best = (centre.escape_iteration(), (0.0, 0.0));
            }
            let candidates = grid(
                &[-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8],
                (self.zoom.x, self.zoom.y),
            );
            let k = scale_exponent_for(self.zoom.x.max(self.zoom.y)).clamp(-1020, 1020);
            let unscale = (2.0f64).powi(-k);
            let reach = self.zoom.x.hypot(self.zoom.y) * unscale;
            let start = centre.series(k, reach, max_iterations);
            best = longest_lived(&candidates, best, max_iterations, cancel, |(re, im)| {
                let d = [(re * unscale) as f32, (im * unscale) as f32];
                Ok(iterate_tallied(&centre, d, k, max_iterations, bailout, &mut (), start.as_ref()).1)
            })?;
            if best.0 >= max_iterations {
                won = Won::Hp;
            }
            center_orbit = Some(centre);
        }

        let (_, offset) = best;
        let orbit = match center_orbit {
            // Nothing beat the centre, whose orbit is already in hand.
            Some(orbit) if offset == (0.0, 0.0) => orbit,
            centre => {
                let point = &hp + complex_from_f64(offset.0, offset.1, precision);
                let orbit = compute_orbit(&point, max_iterations, bailout, cancel)?;
                if matches!(won, Won::Hp) && !orbit.never_escapes() {
                    // It only seemed to, to f32's rounding.
                    won = Won::Longest;
                }
                centre
                    .filter(|centre| centre.escape_iteration() > orbit.escape_iteration())
                    .unwrap_or(orbit)
            }
        };
        self.set_reference(orbit, Some(won), cancel)
    }
}

/// What the current reference needs to keep serving the view, as
/// [`Mandelbrot::reference_upkeep`] finds it.
enum Upkeep {
    /// Nothing: it serves the view as it is.
    None,
    /// Its table rebuilt for a view whose `|δc|` reaches this far.
    Table(f64),
    /// Replacing, by a search.
    Replace,
}

/// The reference work a view left outstanding
/// ([`Mandelbrot::update_perturbation_state_deferred`]), to be done anywhere:
/// it owns a copy of the view, and is `Send`.
pub struct ReferenceJob {
    view: Box<Mandelbrot>,
    cancel: Cancel,
}

impl ReferenceJob {
    /// What stops the job, for whoever gives up the view it is for: a search
    /// left running would hold the thread pool for seconds at depth, slowing
    /// every frame rendered on it meanwhile.
    pub fn cancel_token(&self) -> Cancel {
        self.cancel.clone()
    }

    /// Does the work — up to a search, an orbit and its table, so up to
    /// seconds at a deep zoom and a large budget — and returns the reference
    /// it settled on, for the view's [`Mandelbrot::adopt_reference`]. The
    /// view checks it against the frame it has moved on to like any other.
    /// Cancelled, it stops within milliseconds and returns nothing.
    pub fn run(self) -> Option<ReferenceUpdate> {
        let mut view = *self.view;
        view.update_perturbation_state_cancellable(Some(&self.cancel)).ok()?;
        // Kept with the orbit, so that no frame has to walk all of it first.
        view.stripe_table();
        view.reference_update()
    }
}

/// The reference a [`ReferenceJob`] settled on, and what its search found
/// out, for [`Mandelbrot::adopt_reference`].
pub struct ReferenceUpdate {
    orbit: Arc<ReferenceOrbit>,
    pub(crate) search: Option<Search>,
}

impl ReferenceUpdate {
    pub fn orbit(&self) -> &Arc<ReferenceOrbit> {
        &self.orbit
    }
}

/// What a search saw and decided: see [`Mandelbrot::extend_reference`].
#[derive(Clone, Debug)]
pub(crate) struct Search {
    view: SearchedView,
    /// The budget it searched under.
    budget: usize,
    won: Won,
}

/// Everything a search's candidates and their tests depend on, bar the
/// budget: the centre, its precision, the frame's extents and axes, and the
/// bailout.
#[derive(Clone, Debug, PartialEq)]
struct SearchedView {
    centre: CBig,
    precision: usize,
    zoom: (f64, f64),
    rotation: f64,
    bailout: f32,
}

/// How a search's winner won, which says what test it has to pass again for
/// the same search under a larger budget to pick it again.
#[derive(Clone, Copy, Debug)]
enum Won {
    /// Nothing reached the budget, and it lived longest.
    Longest,
    /// The centre reached the budget, in f64 and in high precision.
    Centre,
    /// A candidate of the f64 grid, at this point in f64, reached it there.
    F64(f64, f64),
    /// A candidate of the high-precision grid reached it.
    Hp,
}

impl Mandelbrot {
    /// Places the reference at the nucleus of the lowest-period minibrot in
    /// the frame, if there is one: the period from the frame's disc
    /// ([`ball_period`]), the nucleus by Newton's method from the centre
    /// ([`nucleus`]). With `one_period`, the orbit stored is a single period of
    /// it ([`compute_periodic_orbit`]), which serves any budget; without, the
    /// whole budget of it. False, leaving the reference as it was, when no
    /// nucleus lies within the frame, or the view is too shallow for
    /// perturbation.
    ///
    /// This is how Fraktaler 3, FractalShark and Imagina place theirs, and not
    /// how [`Self::update_perturbation_state`] places this one, which keeps
    /// any reference placed here while it serves the view. Measured against
    /// that search by `tools/src/bin/reference_eval.rs`, a nucleus ties the
    /// search, ties the accuracy and loses the render:
    ///
    /// - The search costs about the same on ten threads: 0.3–23 ms against
    ///   3–27 ms on flight frames from 3e-9 to 5e-49, where the frame held a
    ///   nucleus seven times in ten. Its one clear win is beside a minibrot at
    ///   a budget of 2^20, where the search's interior winner is an orbit of
    ///   the whole budget: 386 ms and a million values, against 0.2 ms and 135.
    /// - Neither is the more accurate: against `ground_truth`, 17.4% against
    ///   17.5% of a flight frame's counts wrong at 3e-9, 22.2% against 21.7%
    ///   at 1e-22, both at the f32 positions' own floor.
    /// - The render is up to a fifth slower where the frame is mostly
    ///   interior: 404 → 481 ms around a whole minibrot at 2e-30, 722 → 871 ms
    ///   at 2e-100, 497 → 577 ms in `deep_interior`. A nucleus is
    ///   superattracting, so every pixel is watched for settling
    ///   ([`ReferenceOrbit::watches_interior`]), though few around it settle
    ///   fast enough to repay the watch; and the return to zero that makes one
    ///   period exact closes every table run across it, so a pixel rebases and
    ///   climbs the table again once a period. At period 3 there is no table.
    pub fn place_reference_at_nucleus(&mut self, one_period: bool) -> bool {
        if !self.update_high_precision_position() {
            return false;
        }
        let hp = self.search_centre();
        let radius = self.zoom.x.hypot(self.zoom.y);
        // Past the frame it is turned down below, so Newton stops following it
        // there rather than converging on a nucleus it would not use.
        let Some(found) = ball_period(&hp, radius, self.max_iterations).and_then(|p| nucleus(&hp, p, 2.0 * radius))
        else {
            return false;
        };
        let (along_x, along_y) = self.plane_to_view(self.offset_of(&found.c));
        if !(along_x.abs() <= self.zoom.x && along_y.abs() <= self.zoom.y) {
            return false;
        }
        let (budget, bailout) = (self.max_iterations, self.bailout);
        let orbit = if one_period {
            compute_periodic_orbit(&found.c, found.period, budget, bailout)
        } else {
            compute_orbit(&found.c, budget, bailout, None).expect("nothing cancels it")
        };
        // Placed, not searched for: there is no search a larger budget could
        // be shown to repeat, so a budget step searches afresh.
        self.set_reference(orbit, None, None).expect("nothing cancels it");
        self.perturbation_active = true;
        true
    }
}

/// `z` with its precision cap set to `precision` bits: exact when widening,
/// rounded toward zero when narrowing.
pub fn with_precision(z: CBig, precision: usize) -> CBig {
    let (re, im) = z.into_parts();
    CBig::from_parts(
        re.with_precision(precision).value(),
        im.with_precision(precision).value(),
    )
}

/// The longest-lived of `candidates` under `test`, if it outlives `best`, as
/// `(length, offset)`. Decides exactly as a scan in order would — the earlier
/// candidate wins a tie, and the first to reach `cap` ends the search — but
/// tests the candidates a batch at a time across the thread pool, each test
/// being up to a full-budget orbit and the whole search running on the frame.
/// A batch is one candidate per thread, so stopping early still stops early.
///
/// Not a queue the threads take candidates from as they come free, though
/// that waits less for a batch's longest test: beside a minibrot, where the
/// first batch holds a candidate that reaches the budget, the threads that
/// ran ahead only took power from the ones still running, and the search at
/// 2^21 took 8 to 16% longer.
///
/// Given up before the next batch once `cancel` is set, or as soon as a test
/// gives up itself.
fn longest_lived(
    candidates: &[(f64, f64)],
    mut best: (usize, (f64, f64)),
    cap: usize,
    cancel: Option<&Cancel>,
    test: impl Fn((f64, f64)) -> Result<usize, Cancelled> + Sync,
) -> Result<(usize, (f64, f64)), Cancelled> {
    for batch in candidates.chunks(rayon::current_num_threads().max(1)) {
        check(cancel)?;
        let lengths: Vec<usize> = batch
            .par_iter()
            .map(|&candidate| test(candidate))
            .collect::<Result<_, _>>()?;
        for (&offset, length) in batch.iter().zip(lengths) {
            if length > best.0 {
                best = (length, offset);
                if length >= cap {
                    return Ok(best);
                }
            }
        }
    }
    Ok(best)
}

/// Where `point` sits from `centre`, as f64: the difference taken in high
/// precision first, then rounded. Rounding the two to f64 first would cancel
/// a difference of 1e-33 between two points near -0.67 to nothing.
fn offset_from(centre: &CBig, point: &CBig) -> (f64, f64) {
    let [re, im] = to_f64_parts(&(point - centre));
    (re, im)
}

impl Mandelbrot {
    /// Load state from a debug dump JSON. Everything the dump skips comes from
    /// [`Default`], palettes included; the perturbation state rebuilds on the
    /// first [`Self::update_perturbation_state`].
    ///
    /// A stale or hand-edited dump can hold anything JSON can, so what it
    /// holds is brought into range by [`Self::sanitize`] before it is drawn.
    pub fn load_state(json: &str) -> Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
        m.sanitize();
        Ok(m)
    }

    /// Brings every setting into the range the renderers are built for, so a
    /// state from outside, such as a dump, can neither crash them, nor
    /// hang them, nor have the CPU and the GPU draw it differently. A value out
    /// of range is clamped into it; one with no reading at all, such as a zero
    /// zoom or a NaN, takes the default's. What follows from other fields is
    /// derived again: the half-height from the half-width and the aspect, and
    /// the f32 centre from the high-precision one, which is the truth.
    pub fn sanitize(&mut self) {
        let defaults = Self::default();
        self.width = self.width.clamp(1, MAX_DIMENSION);
        self.height = self.height.clamp(1, MAX_DIMENSION);
        if self.zoom.x.is_nan() || self.zoom.x <= 0.0 {
            self.zoom.x = defaults.zoom.x;
        }
        self.set_zoom(self.zoom.x);
        if !self.rotation.is_finite() {
            self.rotation = defaults.rotation;
        } else if self.rotation.abs() > std::f64::consts::PI {
            // Into the panel slider's range, which shows the angle it is given.
            self.rotation =
                (self.rotation + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        }
        self.bailout = held(self.bailout, BAILOUT_RANGE, defaults.bailout);
        // No cap at all draws every pixel black, and the budget, which grows a
        // cap by a factor, would hold it there for good.
        self.max_iterations = self.max_iterations.clamp(1, MAX_ITERATIONS);
        // A run of pixels no longer than the largest frame: the renderer takes
        // its bytes, four times as many, which past this could wrap to zero.
        self.chunk_size = self.chunk_size.clamp(1, MAX_DIMENSION * MAX_DIMENSION);
        // Zero would raise a zero count to the zeroth power, which the shaders
        // leave undefined.
        if !(self.exponent.is_finite() && self.exponent > 0.0) {
            self.exponent = defaults.exponent;
        }
        if self.selected_palette >= palette::all().len() {
            self.selected_palette = 0;
        }
        if self.period == 0 {
            self.period = defaults.period;
        }
        self.period = self.period.clamp(*PERIOD_RANGE.start(), *PERIOD_RANGE.end());
        self.samples = self.samples.clamp(1, crate::antialias::MAX_SAMPLES);
        self.density = if self.density.is_nan() || self.density <= 0.0 {
            defaults.density
        } else {
            self.density.clamp(*DENSITY_RANGE.start(), *DENSITY_RANGE.end())
        };
        // A whole cycle on is the same colouring.
        self.phase = turned(self.phase, 1.0);
        self.shading.sanitize();
        self.stripes.sanitize();

        if let Some(hp) = &self.high_precision_position {
            let [x, y] = to_f64_parts(hp);
            self.high_precision_position = (x.is_finite() && y.is_finite()).then(|| {
                let (mut re, mut im) = hp.clone().into_parts();
                if fence(x) != x || fence(y) != y {
                    // At an f64's own precision, so the fence is exact.
                    (re, im) = complex_from_f64(fence(x), fence(y), f64::MANTISSA_DIGITS as usize).into_parts();
                }
                // A part too small for f64 is nothing to any view, whose pixels
                // at the deepest zoom are 2^65 times wider. Kept, it would be
                // written out with a leading zero for every bit of its exponent:
                // a hundred megabytes of them for 2^-1e8.
                if x == 0.0 {
                    re = FBig::ZERO;
                }
                if y == 0.0 {
                    im = FBig::ZERO;
                }
                // The precision a dump's string reloads at is its digit count,
                // leading zeros included: the part of a deep centre beside an
                // axis, 1e-30 say, reloads with a hundred bits more than it was
                // written with, and every reference orbit is computed at the
                // centre's precision. So it is taken from the bits the value
                // actually has — at least what the zoom asks for, as
                // `update_perturbation_state` would widen it, which is exact; and
                // at most what the deepest zoom asks for, as no view can use more.
                let precision = |re: &FBig, im: &FBig| {
                    re.digits()
                        .max(im.digits())
                        .clamp(required_precision_bits(self.zoom.x), required_precision_bits(MIN_ZOOM))
                };
                let at = precision(&re, &im);
                let (re, im) = (re.with_precision(at).value(), im.with_precision(at).value());
                // Rounding can leave fewer bits than it made room for — trailing
                // zeros are no digits — and a second pass would take a lower
                // precision from those. So this one does, and a dump reloads as
                // itself. Exact: it only narrows to bits the value has.
                let at = precision(&re, &im);
                CBig::from_parts(re.with_precision(at).value(), im.with_precision(at).value())
            });
        }
        match &self.high_precision_position {
            Some(hp) => {
                let [x, y] = to_f64_parts(hp);
                self.position = Vector::new(x as f32, y as f32);
            }
            None if !(self.position.x.is_finite() && self.position.y.is_finite()) => {
                self.position = defaults.position;
            }
            None => {
                self.position = Vector::new(
                    fence(self.position.x as f64) as f32,
                    fence(self.position.y as f64) as f32,
                );
            }
        }
    }
}

impl Default for Mandelbrot {
    fn default() -> Self {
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
            // A new view is drawn in Ultra round and round by the octave of the
            // count: vivid at every depth, and blind to the budget, so the
            // flight's budget steps leave its colours in place.
            coloring: Coloring::Palette,
            exponent: 1.0,
            mapping: Mapping::Cyclic,
            density: DEFAULT_DENSITY,
            phase: 0.0,
            period: DEFAULT_PERIOD,
            histogram: HistogramMode::default(),
            reverse: false,
            shading: Shading::default(),
            stripes: Stripes::default(),
            linear_approximation: true,
            antialiasing: true,
            samples: crate::antialias::DEFAULT_SAMPLES,
            selected_palette: palette::DEFAULT,
            high_precision_position: None,
            reference: None,
            perturbation_active: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perturbation::{compute_reference_orbit, test_orbit_hp};
    use crate::testing::{bits, state};

    /// Fast's tracing of a frame without shading, at the pixel centres.
    fn trace(m: &Mandelbrot, frame: &mut [u32]) -> usize {
        let shaded = Shaded {
            lut: &[],
            params: m.shading_params(m.width as f64),
        };
        m.trace::<(), (), _>(frame, PIXEL_CENTRE, (&shaded, &|| ()), None)
            .unwrap()
    }

    /// Fast cuts the frame into tiles that share their edges. Every pixel has
    /// to land in one whatever the frame's size, and come out as Smooth draws
    /// it, down to a cap of nothing at all.
    #[test]
    fn fast_render_fills_every_pixel() {
        for (width, height, max_iterations) in [
            (1, 1, 300),
            (1, 37, 300),
            (37, 1, 300),
            (2, 2, 300),
            (FAST_TILE + 1, FAST_TILE + 2, 300),
            (2 * FAST_TILE + 3, 70, 300),
            (40, 30, 1),
            (40, 30, 0),
        ] {
            for mapping in [Mapping::Budget, Mapping::Cyclic] {
                let mut fast = view((-0.6, 0.0), 1.4, width, height, max_iterations);
                (fast.rendering, fast.mapping) = (Rendering::Fast, mapping);
                let smooth = render(&Mandelbrot {
                    rendering: Rendering::Smooth,
                    ..fast.clone()
                });
                let case = format!("{width}x{height}, cap {max_iterations}, {mapping:?}");
                // The frame is the tracing's state, and a buffer an earlier
                // frame drew holds anything: the markers too.
                for stale in [UNSET, CAPPED, ESCAPED, 0, 0x1234_5678] {
                    let mut frame = vec![stale; width * height];
                    fast.draw_fast::<(), (), _>(&mut frame, PIXEL_CENTRE, &|| (), None)
                        .unwrap();
                    assert_eq!(
                        bytemuck::cast_slice::<u32, u8>(&frame),
                        smooth,
                        "{case}, over {stale:#x}"
                    );
                }
                assert_eq!(render(&fast), smooth, "{case}");
            }
        }
    }

    /// Fast draws through a word per pixel, and a buffer need not start on a
    /// word's boundary. Every offset draws the same image.
    #[test]
    fn fast_draws_into_a_buffer_at_any_alignment() {
        let mut m = view((-0.6, 0.0), 1.4, 70, 40, 300);
        m.rendering = Rendering::Fast;
        let want = render(&m);
        let len = want.len();
        for offset in 0..4 {
            let mut buffer = vec![0xAB; len + 4];
            m.render(&mut buffer[offset..offset + len]);
            assert_eq!(buffer[offset..offset + len], want, "offset {offset}");
        }
    }

    /// A buffer of any other size than the frame's is a caller's mistake, and
    /// says so at either quality. Into a larger one Smooth drew rows below the
    /// view and Fast left the excess as it was, and a band-splitting Fast
    /// before it subtracted past zero.
    #[test]
    fn a_buffer_not_the_frames_size_is_refused() {
        for rendering in [Rendering::Fast, Rendering::Smooth] {
            let mut m = view((-0.6, 0.0), 1.4, 16, 9, 100);
            m.rendering = rendering;
            for len in [16 * 9 * 4 - 4, 16 * 9 * 4 + 4, 16 * 10 * 4, 0] {
                let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.render(&mut vec![0; len])));
                let message = refused.expect_err("refused").downcast::<String>().unwrap();
                assert!(message.contains("16x9 render takes four bytes a pixel"), "{message}");
            }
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

    /// A view of `width × height` at `zoom` about `centre`. A view deep enough
    /// for perturbation carries its centre in high precision, as the GUI's does.
    fn view(centre: (f64, f64), zoom: f64, width: usize, height: usize, max_iterations: usize) -> Mandelbrot {
        let mut m = Mandelbrot {
            max_iterations,
            ..Default::default()
        };
        m.set_resolution(width, height);
        m.set_zoom(zoom);
        m.position = Vector::new(centre.0 as f32, centre.1 as f32);
        if needs_perturbation((m.zoom.x, m.zoom.y), width, [centre.0, centre.1]) {
            m.high_precision_position = Some(complex_from_f64(centre.0, centre.1, required_precision_bits(zoom)));
        }
        m
    }

    /// The point in Seahorse Valley the deep tests zoom into.
    const SEAHORSE: (f64, f64) = (-0.743643887037151, 0.131825904205330);

    fn rgba(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
        pixels[(y * width + x) * 4..][..4].try_into().unwrap()
    }

    #[test]
    fn srgb_encoding_inverts_the_decoding() {
        for byte in 0..=255u8 {
            let linear = Color::from_rgba8(byte, byte, byte, 255).to_linear_rgba()[0];
            assert_eq!(linear_to_srgb(linear), byte, "byte {byte}");
        }
        // Out of range is clamped, not wrapped.
        assert_eq!(linear_to_srgb(-1.0), 0);
        assert_eq!(linear_to_srgb(2.0), 255);
    }

    #[test]
    fn view_basis_maps_pixels_onto_the_view() {
        let mut m = view((-0.5, 0.25), 0.5, 200, 100, 100);
        // zoom.y follows the 2:1 aspect.
        assert_eq!(m.zoom.y, 0.25);
        let basis = m.view_basis(200.0, 100.0);
        let centre = basis.at(100.0, 50.0);
        assert!((centre.re + 0.5).abs() < 1e-6 && (centre.im - 0.25).abs() < 1e-6);
        let corner = basis.at(0.0, 0.0);
        assert!((corner.re + 1.0).abs() < 1e-6 && corner.im.abs() < 1e-6);

        // Turned a quarter, a step right on screen is a step up in the plane.
        m.rotation = std::f64::consts::FRAC_PI_2;
        let basis = m.view_basis(200.0, 100.0);
        let step = basis.at(150.0, 50.0) - basis.at(100.0, 50.0);
        assert!(step.re.abs() < 1e-6 && (step.im - 0.25).abs() < 1e-6);
    }

    /// Whatever the direct path draws, no two neighbouring pixels share a `c`:
    /// down to the switch, for views centred just inside a power of two of |c|
    /// with part of the frame beyond it, where f32 steps twice as wide.
    #[test]
    fn the_direct_path_never_draws_two_pixels_at_one_c() {
        let (width, height) = (64, 48);
        let centres = [(0.0, 0.999_999), (-0.999_999, 0.2), (-1.999_99, 0.0), (0.3, -0.499_999)];
        for (centre, rotation) in centres.into_iter().flat_map(|c| [(c, 0.0), (c, 0.7)]) {
            for spacing in (0..40).map(|i| 1.0e-7 * 1.05f64.powi(i)) {
                let mut m = view(centre, spacing * width as f64 / 2.0, width, height, 100);
                m.rotation = rotation;
                if m.update_high_precision_position() {
                    continue;
                }
                let basis = m.view_basis(width as f64, height as f64);
                let c = |x: usize, y: usize| basis.at(x as f32 + 0.5, y as f32 + 0.5);
                for y in 0..height {
                    for x in 0..width {
                        let neighbours = [
                            (x + 1 < width).then(|| c(x + 1, y)),
                            (y + 1 < height).then(|| c(x, y + 1)),
                        ];
                        assert!(
                            !neighbours.contains(&Some(c(x, y))),
                            "{centre:?} turned {rotation}, spacing {spacing:e}: ({x}, {y}) shares its c"
                        );
                    }
                }
            }
        }
    }

    /// The perturbation basis is the view's map measured from the reference and
    /// scaled down by `2^k`, rotation and all.
    #[test]
    fn perturbation_basis_is_the_view_relative_to_the_reference() {
        let mut m = view(SEAHORSE, 1e-6, 64, 48, 500);
        m.rotation = 0.3;
        m.update_perturbation_state();
        assert!(m.perturbation_active);
        let basis = m.perturbation_basis(64.0, 48.0);
        let scale = 2f64.powi(basis.scale_exponent);
        for (x, y) in [(0.5f32, 0.5f32), (32.0, 24.0), (63.5, 47.5)] {
            let along = (
                (x as f64 / 64.0 * 2.0 - 1.0) * m.zoom.x,
                (y as f64 / 48.0 * 2.0 - 1.0) * m.zoom.y,
            );
            let (re, im) = m.view_to_plane(along);
            let expected = [
                (re - m.reference_offset().0) / scale,
                (im - m.reference_offset().1) / scale,
            ];
            let d = basis.at(x, y);
            for axis in 0..2 {
                assert!(
                    (d[axis] as f64 - expected[axis]).abs() < 1e-5 * expected[axis].abs().max(1.0),
                    "pixel ({x}, {y}) axis {axis}: {} vs {}",
                    d[axis],
                    expected[axis]
                );
            }
        }
    }

    #[test]
    fn probe_finds_structure_and_nothing_inside_the_set() {
        let m = Mandelbrot::default();
        let probe = m.probe(24, (0.0, 0.0)).unwrap();
        assert!(probe.focus.0.abs() <= PROBE_EXTENT && probe.focus.1.abs() <= PROBE_EXTENT);
        assert!(probe.deep > 0 && (0.0..1.0).contains(&probe.capped));

        // Deep inside the main cardioid nothing escapes at all.
        assert!(view((-0.1, 0.1), 1e-3, 64, 64, 200).probe(24, (0.0, 0.0)).is_none());

        // Far outside, everything escapes at once: no variation to steer by,
        // so the probe keeps the aim it was given.
        let flat = view((300.0, 0.0), 1e-3, 64, 64, 200).probe(24, (0.1, -0.2)).unwrap();
        assert!(flat.flat && !probe.flat);
        // Nearer, the counts still climb towards the set, to the left.
        let mut slope = view((0.2501, 0.0), 1e-6, 64, 64, 1000);
        slope.update_perturbation_state();
        let slope = slope.probe(24, (0.0, 0.0)).unwrap();
        assert!(slope.flat && slope.focus.0 < -0.1, "{:?}", slope.focus);
        assert_eq!(flat.focus, (0.1, -0.2));
        assert_eq!(flat.capped, 0.0);

        // A deep view is probed through its reference.
        let mut deep = view(SEAHORSE, 1e-7, 64, 64, 1000);
        deep.update_perturbation_state();
        assert!(deep.perturbation_active);
        assert!(deep.probe(24, (0.0, 0.0)).is_some());
    }

    #[test]
    fn zoom_toward_keeps_the_point_under_the_cursor() {
        for rotation in [0.0, 0.7] {
            let mut m = view((-0.5, 0.1), 0.5, 200, 100, 100);
            m.rotation = rotation;
            let before = m.view_basis(200.0, 100.0).at(150.0, 20.0);
            m.zoom_toward(150.0 / 200.0, 20.0 / 100.0, 0.5);
            let after = m.view_basis(200.0, 100.0).at(150.0, 20.0);
            assert!(
                (before - after).norm() < 1e-5,
                "rotation {rotation}: {before} moved to {after}"
            );
            assert_eq!(m.zoom.x, 0.25);
        }
    }

    /// At depth the high-precision centre moves with the zoom, half way to a
    /// point zoomed in on twofold, which only the difference taken in high
    /// precision can resolve.
    #[test]
    fn zoom_toward_moves_a_deep_centre_exactly() {
        let mut deep = view(SEAHORSE, 1e-12, 100, 100, 100);
        let before = deep.high_precision_position.clone().unwrap();
        deep.zoom_toward(0.75, 0.5, 0.5);
        let [dx, dy] = to_f64_parts(&(deep.high_precision_position.as_ref().unwrap() - &before));
        assert!(
            (dx - 0.25e-12).abs() < 1e-24 && dy.abs() < 1e-24,
            "moved by ({dx}, {dy})"
        );
    }

    #[test]
    fn the_budget_follows_the_detail_the_view_shows() {
        // The centre of the main cardioid is superattracting: its derivative
        // never grows, so no budget would show more, and the budget holds.
        let still = view((0.0, 0.0), 1e-3, 64, 64, 500);
        assert_eq!(still.suggested_max_iterations(64.0, None), 500);
        // But not at a budget too short to show the frame around it: a dump's
        // cap of one climbs to where the hold begins, and holds there.
        let mut whole = Mandelbrot::load_state(r#"{"max_iterations": 0}"#).unwrap();
        for _ in 0..8 {
            whole.max_iterations = whole.suggested_max_iterations(whole.width as f64, None);
        }
        assert_eq!(whole.max_iterations, 256);

        // Outside the set the centre escapes at once: a huge budget is shed.
        let mut outside = view((0.5, 0.5), 1e-3, 64, 64, 1 << 20);
        let shed = outside.suggested_max_iterations(64.0, None);
        assert!(shed < 1000, "{shed}");
        // And at what it asked for, it holds.
        outside.max_iterations = shed;
        assert_eq!(outside.suggested_max_iterations(64.0, None), shed);

        // Deep on the boundary a short budget is raised, four times at most:
        // the reference's derivative was still climbing when it ran out.
        let mut deep = view(SEAHORSE, 1e-12, 64, 64, 1000);
        deep.update_perturbation_state();
        let raised = deep.suggested_max_iterations(64.0, None);
        assert!(raised > 1000 + 1000 / 8 && raised <= 4000, "{raised}");
    }

    /// What a probe saw: samples escaping as late as `deep`, and a hundredth
    /// of all of them later than `tail`.
    fn seen(deep: usize, tail: usize) -> ViewProbe {
        ViewProbe {
            focus: (0.0, 0.0),
            deep,
            capped: 0.1,
            tail,
            flat: false,
        }
    }

    /// The criterion follows one orbit; while the view's own samples crowd the
    /// top of the budget, it doubles whatever that orbit says.
    #[test]
    fn the_budget_doubles_while_the_view_crowds_its_cap() {
        // The centre escapes at once, so on its own it asks for little: 80.
        let outside = view((0.5, 0.5), 1e-3, 64, 64, 300);
        assert_eq!(outside.suggested_max_iterations(64.0, None), 300);
        // A hundredth of the view escaping past half the budget crowds it, and
        // the budget doubles — but no further than eight times the criterion.
        assert_eq!(outside.suggested_max_iterations(64.0, Some(&seen(280, 140))), 300);
        assert_eq!(outside.suggested_max_iterations(64.0, Some(&seen(2000, 1000))), 600);
        let mut far = outside.clone();
        far.max_iterations = 600;
        assert_eq!(far.suggested_max_iterations(64.0, Some(&seen(2000, 1000))), 600);
        // Nor is the budget given back below twice the tail, within the same
        // reach.
        let generous = view((0.5, 0.5), 1e-3, 64, 64, 3000);
        assert_eq!(generous.suggested_max_iterations(64.0, None), 80);
        assert_eq!(generous.suggested_max_iterations(64.0, Some(&seen(200, 100))), 200);
        assert_eq!(generous.suggested_max_iterations(64.0, Some(&seen(2000, 1000))), 640);
        // An interior view holds whatever the samples show.
        let still = view((0.0, 0.0), 1e-3, 64, 64, 500);
        assert_eq!(still.suggested_max_iterations(64.0, Some(&seen(400, 400))), 500);
        // A centre whose bands are finer than a pixel by its 30th iteration
        // holds 300 unless the view crowds the cap.
        let fine = view((0.3, 0.02), 1e-2, 64, 64, 300);
        assert_eq!(fine.suggested_max_iterations(64.0, None), 300);
        assert_eq!(fine.suggested_max_iterations(64.0, Some(&seen(250, 100))), 300);
        assert_eq!(fine.suggested_max_iterations(64.0, Some(&seen(250, 200))), 400);
        assert_eq!(fine.suggested_max_iterations(64.0, Some(&seen(250, 400))), 600);
        // A reference cut short asks for more, but no faster than what the
        // view's own samples show: here they escape at under 100 of 1000.
        let mut deep = view(SEAHORSE, 1e-12, 64, 64, 1000);
        deep.update_perturbation_state();
        assert!(deep.suggested_max_iterations(64.0, None) > 1125);
        assert_eq!(deep.suggested_max_iterations(64.0, Some(&seen(90, 50))), 1000);
        assert_eq!(deep.suggested_max_iterations(64.0, Some(&seen(400, 300))), 1728);
    }

    /// The budget settles where the view's samples put it rather than sawing:
    /// shed to the criterion once no sample sat at the cap, the samples then
    /// capped pushed it back up over the next frames, and down again — the
    /// flight's did, past frame 360, a tenth of its samples black each time.
    #[test]
    fn the_budget_settles_rather_than_saws() {
        // Most escape early; a hundredth or so in each octave above, to 390.
        let mut counts = vec![30; 540];
        counts.extend((0..12).map(|i| 45 + 3 * i));
        counts.extend((0..12).map(|i| 85 + 6 * i));
        counts.extend((0..8).map(|i| 170 + 18 * i));
        counts.extend([330, 350, 370, 390]);
        // What `probe` makes of these samples under a budget.
        let seen_at = |budget: usize| {
            let mut escaping: Vec<usize> = counts.iter().copied().filter(|&n| n < budget).collect();
            escaping.sort_unstable();
            let beyond = (counts.len() as f64 * CROWDING).ceil() as usize;
            ViewProbe {
                focus: (0.0, 0.0),
                deep: escaping[(escaping.len() - 1) * 99 / 100],
                capped: (counts.len() - escaping.len()) as f64 / counts.len() as f64,
                tail: escaping[escaping.len() - beyond],
                flat: false,
            }
        };
        // Its centre escapes at once: the criterion asks for 80.
        let mut m = view((0.5, 0.5), 1e-3, 64, 64, 2000);
        let mut budgets = Vec::new();
        for _ in 0..12 {
            m.max_iterations = m.suggested_max_iterations(64.0, Some(&seen_at(m.max_iterations)));
            budgets.push(m.max_iterations);
        }
        assert!(budgets.iter().all(|&b| b > 390), "{budgets:?}");
        assert!(budgets.windows(2).all(|w| w[0] == w[1]), "{budgets:?}");
    }

    /// A budget of zero, which a dump may hold, or of one still rises to the
    /// least there is.
    #[test]
    fn a_budget_of_zero_or_one_rises() {
        for start in [0, 1] {
            let m = view((0.5, 0.5), 1e-3, 64, 64, start);
            let next = m.suggested_max_iterations(64.0, None);
            assert!((64..=80).contains(&next), "from {start}: {next}");
        }
    }

    /// A low budget on the boundary rises, however slowly the reference's
    /// derivative grows: beside Seahorse Valley's parabolic point it gains 11
    /// bits in 256 iterations, and so small a derivative was taken for an orbit
    /// settled inside the set, holding the budget where it was for good.
    #[test]
    fn a_low_budget_beside_a_parabolic_point_rises() {
        for start in [64, 256, 600] {
            let mut m = view(SEAHORSE, 1e-12, 64, 64, start);
            let mut budgets = Vec::new();
            for _ in 0..8 {
                m.update_perturbation_state();
                m.max_iterations = m.suggested_max_iterations(64.0, None);
                budgets.push(m.max_iterations);
            }
            // Past the centre's own escape at 3088, and settled there.
            assert!(
                budgets[7] > 3088 && budgets[6] == budgets[7],
                "from {start}: {budgets:?}"
            );
        }
    }

    /// Beside a minibrot at 1e-60, from `deep_location`. The reference passes
    /// near zero once a period, and with it every pixel's delta, so a step there
    /// shrinks the delta past f32's range: the scaled loop had nothing left to
    /// add up, every pixel collapsed onto the reference inside the minibrot, and
    /// the frame drew black on the GPU and noise on the CPU. A row across the
    /// frame, from the smooth outside into the minibrot, against each pixel's
    /// own `c` iterated from scratch in high precision.
    #[test]
    fn a_view_beside_a_deep_minibrot_matches_high_precision() {
        let mut m = state("minibrot60");
        m.set_resolution(16, 9);
        m.update_perturbation_state();
        assert!(m.perturbation_active);
        let sampler = m.sampler_for((m.zoom.x, m.zoom.y), 16.0, 9.0, PIXEL_CENTRE);
        let hp = m.high_precision_position.clone().unwrap();
        let (mut escaped, mut agree) = (0, 0);
        for x in 0..16 {
            let (px, py) = (x as f32 + 0.5, 4.5);
            let (_, perturbed) = m.sample(&sampler, px, py);
            let offset = m.view_to_plane((
                (px as f64 / 16.0 * 2.0 - 1.0) * m.zoom.x,
                (py as f64 / 9.0 * 2.0 - 1.0) * m.zoom.y,
            ));
            let c = &hp + complex_from_f64(offset.0, offset.1, hp.precision());
            let exact = test_orbit_hp(&c, m.max_iterations, m.bailout);
            escaped += (exact < m.max_iterations) as usize;
            agree += (perturbed.abs_diff(exact) <= 1) as usize;
        }
        assert!(escaped >= 6, "the row should run from outside into the minibrot");
        assert!(agree >= 15, "{agree} of 16 pixels agree");
    }

    #[test]
    fn renders_paint_the_interior_black_and_the_exterior_in_colour() {
        for rendering in [Rendering::Smooth, Rendering::Fast] {
            let mut m = view((-0.5, 0.0), 1.5, 64, 48, 200);
            m.rendering = rendering;
            let mut pixels = vec![0u8; 64 * 48 * 4];
            m.render(&mut pixels);
            // The view centre is inside the cardioid, the corner far outside.
            assert_eq!(rgba(&pixels, 64, 32, 24), [0, 0, 0, 0xFF], "{rendering}");
            assert_ne!(rgba(&pixels, 64, 0, 0), [0, 0, 0, 0xFF], "{rendering}");
        }
    }

    fn render(m: &Mandelbrot) -> Vec<u8> {
        let mut pixels = vec![0u8; m.width * m.height * 4];
        m.render(&mut pixels);
        pixels
    }

    /// Fast fills the capped regions rather than iterating them, and draws
    /// Smooth's image but where that fill covers an escaping channel finer
    /// than a pixel. Shallow and deep, axis-aligned and turned, the two have
    /// to agree on all but a few such pixels, every one of them black in Fast.
    #[test]
    fn fast_draws_what_smooth_draws() {
        let mut turned = view((-0.743_643_9, 0.131_825_9), 1e-3, 120, 80, 2000);
        turned.rotation = 0.5;
        turned.coloring = Coloring::Palette;
        let mut deep = view(SEAHORSE, 1e-12, 96, 64, 3000);
        deep.update_perturbation_state();
        assert!(deep.perturbation_active);
        for mut fast in [view((-0.6, 0.0), 1.4, 160, 120, 300), turned, deep] {
            fast.rendering = Rendering::Fast;
            let smooth = Mandelbrot {
                rendering: Rendering::Smooth,
                ..fast.clone()
            };
            let (a, b) = (render(&fast), render(&smooth));
            let differing: Vec<_> = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).collect();
            assert!(differing.iter().all(|(x, _)| *x == [0, 0, 0, 0xFF]));
            assert!(differing.len() * 1000 < fast.width * fast.height, "{}", differing.len());
        }
    }

    /// A frame wholly inside the set costs Fast only the tile edges.
    #[test]
    fn fast_fills_a_capped_frame_from_its_tile_edges() {
        let mut m = view(
            (-1.754_877_666_246_693, 0.0),
            1e-8,
            2 * FAST_TILE + 1,
            FAST_TILE + 1,
            500,
        );
        m.update_perturbation_state();
        assert!(m.perturbation_active);
        let mut frame = vec![UNSET; m.width * m.height];
        let iterated = trace(&m, &mut frame);
        assert!(frame.iter().all(|&pixel| pixel == CAPPED));
        // Two tiles, sharing a column: each edge pixel is iterated once, but
        // where both tiles raced to the same one.
        let edges = 2 * (2 * FAST_TILE + 1) + 3 * (FAST_TILE - 1);
        assert!(
            iterated >= edges && iterated < edges + FAST_TILE + 1,
            "{iterated} of {edges}"
        );
    }

    /// A minibrot whose filaments are finer than a pixel is an island of capped
    /// pixels that no outline from the frame's edge reaches. Fast finds it by
    /// iterating the escaped pixels around it, then traces and fills it.
    #[test]
    fn fast_finds_and_fills_a_capped_island() {
        let mut fast = view((-1.7549, 0.0), 0.03, FAST_TILE, FAST_TILE, 1000);
        fast.rendering = Rendering::Fast;
        let smooth = Mandelbrot {
            rendering: Rendering::Smooth,
            ..fast.clone()
        };
        let (a, b) = (render(&fast), render(&smooth));
        let black = |pixels: &[u8], index: usize| pixels[index * 4..][..4] == [0, 0, 0, 0xFF];
        let side = FAST_TILE;
        let on_edge = |index: usize| {
            let (x, y) = (index % side, index / side);
            x == 0 || y == 0 || x == side - 1 || y == side - 1
        };
        assert!(
            (0..side * side).filter(|&i| on_edge(i)).all(|i| !black(&b, i)),
            "the island touches the frame"
        );
        let inside = (0..side * side).filter(|&i| black(&b, i)).count();
        assert!(inside > 50, "{inside}");
        assert_eq!(a, b);
        let iterated = trace(&fast, &mut vec![UNSET; side * side]);
        assert!(iterated + inside / 2 < side * side, "{iterated} iterated");
    }

    /// The whole perturbed path — reference search, basis, BLA, rebasing —
    /// against plain f64 iteration of each pixel's own c.
    #[test]
    fn perturbation_agrees_with_direct_iteration_in_f64() {
        let mut m = view(SEAHORSE, 2e-6, 48, 36, 1000);
        m.update_perturbation_state();
        assert!(m.perturbation_active);
        let sampler = m.sampler_for((m.zoom.x, m.zoom.y), 48.0, 36.0, PIXEL_CENTRE);
        let mut agree = 0;
        for index in 0..48 * 36 {
            let (x, y) = pixel_centre(index, 48);
            let c = (
                SEAHORSE.0 + (x as f64 / 48.0 * 2.0 - 1.0) * m.zoom.x,
                SEAHORSE.1 + (y as f64 / 36.0 * 2.0 - 1.0) * m.zoom.y,
            );
            let direct = test_orbit_f64(c.0, c.1, 1000, m.bailout as f64);
            let (_, perturbed) = m.sample(&sampler, x, y);
            agree += (direct.abs_diff(perturbed) <= 1) as usize;
        }
        assert!(agree * 100 >= 48 * 36 * 95, "{agree} of {} agree", 48 * 36);
    }

    /// The table is the palette at `t = i / (len - 1)`, sampled on that same
    /// grid: an entry gives itself back at its own `t`, the ends land on the
    /// ends, and between two entries the blend is in linear light.
    #[test]
    fn the_smooth_lut_is_sampled_on_its_own_grid() {
        let m = Mandelbrot::default();
        let lut = m.build_smooth_lut();
        assert_eq!(lut.len(), COLORING_LUT_SIZE);
        let encode = |c: [f32; 4]| [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2]), 255];
        let last = COLORING_LUT_SIZE - 1;
        assert_eq!(Mandelbrot::sample_lut(&lut, 0.0), encode(lut[0]));
        assert_eq!(Mandelbrot::sample_lut(&lut, 1.0), encode(lut[last]));
        // Out of range clamps to the ends.
        assert_eq!(Mandelbrot::sample_lut(&lut, -1.0), encode(lut[0]));
        assert_eq!(Mandelbrot::sample_lut(&lut, 2.0), encode(lut[last]));
        for entry in [1, 1000, 2047, last - 1] {
            let t = entry as f32 / last as f32;
            assert_eq!(Mandelbrot::sample_lut(&lut, t), encode(lut[entry]), "entry {entry}");
            let half = (entry as f32 + 0.5) / last as f32;
            let mid: [f32; 4] = std::array::from_fn(|k| 0.5 * (lut[entry][k] + lut[entry + 1][k]));
            let got = Mandelbrot::sample_lut(&lut, half);
            let close = got.iter().zip(encode(mid)).take(3).all(|(a, b)| a.abs_diff(b) <= 1);
            assert!(close, "entry {entry}");
        }
        // And each entry is the palette there, to within the encoding.
        for entry in [0, 7, 1000, last] {
            let want = m.palette_color(entry as f32 / last as f32).to_rgba8();
            let got = encode(lut[entry]);
            assert!((0..3).all(|k| got[k].abs_diff(want[k]) <= 1), "entry {entry}");
        }
    }

    /// The kept table is the one built for the colouring asked about, however
    /// the asking alternates between colourings.
    #[test]
    fn the_kept_table_follows_the_colouring() {
        let mut m = Mandelbrot::default();
        for (coloring, palette) in [
            (Coloring::LCH, 0),
            (Coloring::Palette, 2),
            (Coloring::Palette, 2),
            (Coloring::LCH, 0),
            (Coloring::Palette, 1),
        ] {
            (m.coloring, m.selected_palette) = (coloring, palette);
            assert_eq!(*m.smooth_lut(), *m.build_smooth_lut(), "{coloring} {palette}");
        }
    }

    /// The escape data is what Smooth mode shades, on either path: black
    /// exactly where a pixel never escaped, and elsewhere the palette at its
    /// escape's position.
    #[test]
    fn escape_data_is_what_the_render_shades() {
        for (zoom, rotation) in [(1.5, 0.0), (1e-12, 0.6)] {
            let mut m = view(SEAHORSE, zoom, 48, 32, 2000);
            m.rendering = Rendering::Smooth;
            m.rotation = rotation;
            m.update_perturbation_state();
            assert_eq!(m.perturbation_active, zoom < 1.0);
            let mut pixels = vec![0u8; 48 * 32 * 4];
            m.render(&mut pixels);
            let lut = m.build_smooth_lut();
            let data = m.escape_data();
            assert_eq!(data.len(), 48 * 32);
            assert!(data.iter().any(|&(_, n)| n < m.max_iterations));
            for (i, &(norm_sq, n)) in data.iter().enumerate() {
                let want = if n < m.max_iterations {
                    assert!(norm_sq > m.bailout);
                    Mandelbrot::sample_lut(&lut, m.palette_position(norm_sq, n))
                } else {
                    [0, 0, 0, 0xFF]
                };
                assert_eq!(rgba(&pixels, 48, i % 48, i / 48), want, "pixel {i}");
            }
        }
    }

    /// The histogram mapping draws from the whole frame's escapes, in either
    /// quality alike, as the escapes coloured with their own table; every
    /// other mapping colours its escapes into its own render, stripes and
    /// shading too; and a dump keeps the mapping and the table's mode.
    #[test]
    fn the_escape_frame_colours_into_the_render() {
        use crate::histogram::HistogramMode;
        let mut m = Mandelbrot::default();
        m.set_resolution(48, 32);
        m.max_iterations = 300;
        for mapping in [Mapping::Budget, Mapping::Cyclic, Mapping::Linear, Mapping::Histogram] {
            for (stripes, shading) in [(false, false), (true, false), (true, true)] {
                m.mapping = mapping;
                (m.stripes.enabled, m.shading.distance, m.shading.relief) = (stripes, shading, shading);
                let mut coloured = vec![0u8; 48 * 32 * 4];
                m.colour_escapes(&m.escape_frame(), &mut coloured);
                m.rendering = Rendering::Smooth;
                let smooth = render(&m);
                assert!(coloured == smooth, "{mapping}, stripes {stripes}, shading {shading}");
                m.rendering = Rendering::Fast;
                if mapping == Mapping::Histogram {
                    assert!(render(&m) == smooth, "{mapping}: Fast");
                }
            }
        }
        // Without a table every rank is the first.
        assert_eq!(m.palette_position(16.0, 5), m.cycle(m.phase));
        m.histogram = HistogramMode::Smoothed;
        let loaded = Mandelbrot::load_state(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(
            (loaded.mapping, loaded.histogram),
            (Mapping::Histogram, HistogramMode::Smoothed)
        );
    }

    /// The palette position is the cube root of the normalised, shaped count,
    /// and lands on the palette the direct evaluation gives.
    #[test]
    fn the_palette_position_is_the_cube_root_of_the_shaped_count() {
        let mut m = Mandelbrot {
            max_iterations: 1000,
            mapping: Mapping::Budget,
            ..Default::default()
        };
        let norm_sq = 1e5f32;
        let smooth = 101.0 - ((norm_sq as f64).log2() / 2.0).log2();
        for exponent in [1.0f32, 0.7, 1.3, 3.0] {
            m.exponent = exponent;
            let want = (smooth / 1000.0).powf(exponent as f64 / 3.0);
            let got = m.palette_position(norm_sq, 100) as f64;
            assert!((got - want).abs() < 1e-6, "exponent {exponent}: {got} vs {want}");
            let s = (smooth / 1000.0).powf(exponent as f64) as f32;
            let (a, b) = (
                m.palette_color(s.cbrt()).to_rgba8(),
                m.palette_color(got as f32).to_rgba8(),
            );
            assert!((0..3).all(|k| a[k].abs_diff(b[k]) <= 1));
        }
        // Escaping with |z| at or below 2 would make log2(log2 |z|) undefined;
        // it clamps instead, to a finite position at the far end.
        let t = m.palette_position(1.0, 5);
        assert!(t.is_finite() && t >= 0.0);
    }

    #[test]
    fn each_colouring_and_palette_has_its_own_colours() {
        let mut m = Mandelbrot {
            coloring: Coloring::LCH,
            ..Default::default()
        };
        let lch = m.build_smooth_lut();
        m.coloring = Coloring::Palette;
        let palettes: Vec<_> = (0..m.palettes().len())
            .map(|i| {
                m.selected_palette = i;
                m.build_smooth_lut()
            })
            .collect();
        assert_eq!(palettes.len(), 15);
        assert!(palettes.iter().all(|p| *p != lch));
        for (i, p) in palettes.iter().enumerate() {
            assert!(palettes[..i].iter().all(|q| q != p), "palette {i}");
        }
    }

    #[test]
    fn iterate_catches_cycles_the_interior_test_misses() {
        let m = Mandelbrot {
            max_iterations: 100_000,
            ..Default::default()
        };
        // The centre of the period-3 bulb: outside the cardioid and the
        // period-2 disc, so only cycle detection can call it inside.
        let c = Complex32::new(-0.122_561_17, 0.744_861_8);
        assert!(!Mandelbrot::is_interior(&c));
        assert_eq!(m.iterate(&c).1, 100_000);
        assert!(m.iterate(&Complex32::new(0.5, 0.5)).1 < 10);
    }

    #[test]
    fn reset_view_returns_to_the_default_view() {
        let mut m = view(SEAHORSE, 1e-12, 64, 48, 777);
        m.rotation = 1.0;
        m.update_perturbation_state();
        assert!(m.active_orbit().is_some());
        m.reset_view();
        let defaults = Mandelbrot::default();
        assert_eq!((m.position.x, m.position.y), (defaults.position.x, defaults.position.y));
        assert_eq!((m.zoom.x, m.zoom.y), (2.0, 1.5));
        assert_eq!(m.rotation, 0.0);
        assert!(m.high_precision_position.is_none() && m.active_orbit().is_none());
        // The iteration cap is not the view's to reset.
        assert_eq!(m.max_iterations, 777);
    }

    #[test]
    fn a_table_whose_runs_cover_little_is_dropped() {
        let levels = |name: &str| {
            let mut m = state(name);
            m.update_perturbation_state();
            m.active_orbit().unwrap().bla.levels()
        };
        // Past the frame's head start the corrections have outgrown nearly every
        // run; but beside a minibrot each period takes them back under, and
        // around a reference inside the set it is kept for the pixels inside.
        assert_eq!(levels("deep45_i"), 0);
        assert!(levels("deep_interior") > 0);
        assert!(levels("minibrot60") > 0);
    }

    #[test]
    fn follow_takes_the_view_but_keeps_its_own_aspect() {
        let mut leader = view(SEAHORSE, 1e-12, 100, 100, 777);
        leader.rotation = 0.5;
        let mut follower = Mandelbrot::default();
        follower.set_resolution(200, 100);
        follower.follow(&leader);
        assert_eq!(
            (follower.position.x, follower.position.y),
            (leader.position.x, leader.position.y)
        );
        assert_eq!(follower.high_precision_position, leader.high_precision_position);
        assert_eq!((follower.zoom.x, follower.zoom.y), (leader.zoom.x, leader.zoom.x * 0.5));
        assert_eq!((follower.rotation, follower.max_iterations), (0.5, 777));
    }

    /// A follower takes the reference it is offered when it fits its frame.
    #[test]
    fn a_follower_draws_with_the_leaders_reference() {
        let mut leader = view(SEAHORSE, 1e-12, 64, 64, 2000);
        leader.update_perturbation_state();
        let mut follower = Mandelbrot::default();
        follower.set_resolution(64, 64);
        follower.follow(&leader);
        follower.offer_reference(leader.active_orbit().unwrap());
        follower.update_perturbation_state();
        assert!(Arc::ptr_eq(
            follower.active_orbit().unwrap(),
            leader.active_orbit().unwrap()
        ));
        assert_eq!(follower.reference_offset(), leader.reference_offset());
    }

    #[test]
    fn replace_reference_searches_again() {
        let mut m = view(SEAHORSE, 1e-12, 64, 48, 2000);
        m.update_perturbation_state();
        let first = m.active_orbit().unwrap().clone();
        // Nothing changed: the reference is kept.
        m.update_perturbation_state();
        assert!(Arc::ptr_eq(&first, m.active_orbit().unwrap()));
        m.replace_reference();
        m.update_perturbation_state();
        assert!(!Arc::ptr_eq(&first, m.active_orbit().unwrap()));
    }

    #[test]
    fn perturbation_switches_with_depth_and_widens_its_precision() {
        let mut m = view(SEAHORSE, 1e-3, 64, 48, 300);
        m.update_perturbation_state();
        assert!(!m.perturbation_active && m.active_orbit().is_none());

        m.set_zoom(1e-8);
        m.update_perturbation_state();
        assert!(m.perturbation_active);
        let bits = m.high_precision_position.as_ref().unwrap().precision();

        m.set_zoom(1e-30);
        m.update_perturbation_state();
        assert!(m.high_precision_position.as_ref().unwrap().precision() > bits);

        // Back out of the depth it switches off, keeping the centre.
        m.set_zoom(1e-2);
        m.update_perturbation_state();
        assert!(!m.perturbation_active && m.high_precision_position.is_some());
    }

    /// A view of no rows keeps a reference it can measure against: its
    /// half-height is a row's, not zero, so a second update reuses the first's
    /// reference rather than searching again.
    #[test]
    fn a_view_of_no_rows_keeps_its_reference() {
        let mut m = Mandelbrot {
            max_iterations: 500,
            ..Default::default()
        };
        m.set_resolution(64, 0);
        assert!(m.zoom.y > 0.0);
        m.set_resolution(64, 1);
        let one_row = m.zoom.y;
        m.set_resolution(64, 0);
        assert_eq!(m.zoom.y, one_row);
        m.high_precision_position = Some(complex_from_f64(-0.743_643_9, 0.131_825_9, 128));
        m.set_zoom(1e-12);
        m.update_perturbation_state();
        let first = m.active_orbit().map(Arc::as_ptr);
        assert!(first.is_some());
        m.update_perturbation_state();
        assert_eq!(m.active_orbit().map(Arc::as_ptr), first);
    }

    /// Where the view is moved on one thread and its reference found on another,
    /// the centre has to go exact with the depth on its own, computing no orbit,
    /// and come out where the full update puts it.
    #[test]
    fn the_exact_centre_follows_the_depth_without_an_orbit() {
        let mut light = view(SEAHORSE, 1e-3, 64, 48, 300);
        let mut full = light.clone();
        assert!(!light.update_high_precision_position());
        assert!(light.high_precision_position.is_none());

        // Off-centre clicks, so every one moves the centre, to 1e-18.
        for _ in 0..25 {
            light.zoom_toward(0.6, 0.2, 0.25);
            full.zoom_toward(0.6, 0.2, 0.25);
            let deep = light.update_high_precision_position();
            full.update_perturbation_state();
            assert_eq!(deep, full.perturbation_active);
            assert_eq!(light.high_precision_position, full.high_precision_position);
        }
        let exact = light.high_precision_position.as_ref().unwrap();
        assert!(exact.precision() >= required_precision_bits(light.zoom.x));
        assert!(light.reference.is_none() && !light.perturbation_active);
    }

    #[test]
    fn a_wider_view_rebuilds_the_table_around_the_same_orbit() {
        let mut m = view(SEAHORSE, 1e-20, 64, 48, 3000);
        m.update_perturbation_state();
        let before = m.active_orbit().unwrap().clone();
        m.set_zoom(m.zoom.x * 1.5);
        m.update_perturbation_state();
        let after = m.active_orbit().unwrap();
        assert!(!Arc::ptr_eq(&before, after), "the table should be rebuilt");
        assert!(Arc::ptr_eq(&before.values, &after.values), "around the same orbit");
        assert!(after.bla.max_delta > before.bla.max_delta);
    }

    /// A view zoomed back out computes its orbits at the precision it needs,
    /// not at the wider one its centre kept from deeper in.
    #[test]
    fn a_view_zoomed_back_out_computes_at_the_precision_it_needs() {
        let mut m = view(SEAHORSE, 1e-100, 64, 48, 2000);
        m.update_perturbation_state();
        let deep = m.high_precision_position.as_ref().unwrap().precision();
        m.set_zoom(1e-20);
        m.replace_reference();
        m.update_perturbation_state();
        let needed = required_precision_bits(1e-20);
        assert!(needed < deep);
        assert_eq!(m.high_precision_position.as_ref().unwrap().precision(), deep);
        assert_eq!(m.active_orbit().unwrap().center.precision(), needed);
    }

    /// The rabbit's nucleus, a little off the centre of a deep frame: placed
    /// there, the reference is one period long, draws what the search's would,
    /// and is kept whatever the budget becomes.
    #[test]
    fn a_nucleus_reference_is_one_period_and_serves_any_budget() {
        let centre = (-0.122_561_166_876_653_6 + 3e-10, 0.744_861_766_619_744_2 - 2e-10);
        let mut searched = view(centre, 1e-9, 64, 48, 2000);
        searched.update_perturbation_state();
        let mut m = view(centre, 1e-9, 64, 48, 2000);
        assert!(m.place_reference_at_nucleus(true));
        let orbit = m.active_orbit().unwrap().clone();
        assert_eq!(orbit.values.len(), 4);
        assert!((m.reference_offset().0 + 3e-10).abs() < 1e-15 && (m.reference_offset().1 - 2e-10).abs() < 1e-15);
        assert_eq!(render(&m), render(&searched));
        m.max_iterations *= 4;
        m.update_perturbation_state();
        assert!(Arc::ptr_eq(&m.active_orbit().unwrap().values, &orbit.values));
        // The whole budget of it, kept only while the budget holds.
        assert!(m.place_reference_at_nucleus(false));
        assert_eq!(m.active_orbit().unwrap().values.len(), 8000);

        // Inside the rabbit, but far from its nucleus: none in the frame.
        let mut inside = view((-0.13, 0.75), 1e-9, 64, 48, 2000);
        assert!(!inside.place_reference_at_nucleus(true));
        assert!(inside.active_orbit().is_none());
        // Its nucleus within the frame's disc, which the period is found
        // from, but past the frame's top edge.
        let mut beside = view(
            (-0.122_561_166_876_653_6, 0.744_861_766_619_744_2 - 0.9e-9),
            1e-9,
            64,
            48,
            2000,
        );
        assert!(!beside.place_reference_at_nucleus(true));
        assert!(beside.active_orbit().is_none());
        // And a view too shallow for perturbation needs no reference at all.
        assert!(!view((-1.75, 0.0), 0.5, 64, 48, 2000).place_reference_at_nucleus(true));
    }

    /// A centre that never escapes is the best reference there is.
    #[test]
    fn a_centre_inside_the_set_is_its_own_reference() {
        let mut m = view((-0.122_561_166_876_653_6, 0.744_861_766_619_744_2), 1e-9, 64, 48, 2000);
        m.update_perturbation_state();
        assert_eq!(m.reference_offset(), (0.0, 0.0));
        assert_eq!(m.active_orbit().unwrap().escape_iteration(), 2000);
    }

    /// Both searches — f64 above a zoom of 1e-10, high precision below — keep
    /// a reference no shorter-lived than the centre, inside the frame. The
    /// budget is past the centre's escape at 3088, so the centre is not simply
    /// confirmed as its own reference and the searches have to run.
    #[test]
    fn the_search_finds_a_reference_at_least_as_good_as_the_centre() {
        for zoom in [1e-8, 1e-14] {
            let mut m = view(SEAHORSE, zoom, 64, 48, 5000);
            m.rotation = 0.4;
            m.update_perturbation_state();
            let hp = m.high_precision_position.clone().unwrap();
            let centre = test_orbit_hp(&hp, 5000, m.bailout);
            assert!(centre < 5000, "the centre has to escape for the search to run");
            let orbit = m.active_orbit().unwrap();
            assert!(
                orbit.escape_iteration() >= centre,
                "zoom {zoom}: {} < {centre}",
                orbit.escape_iteration()
            );
            let (x, y) = m.plane_to_view(m.reference_offset());
            assert!(x.abs() <= 0.8 * m.zoom.x * 1.000001 && y.abs() <= 0.8 * m.zoom.y * 1.000001);
        }
    }

    #[test]
    fn longest_lived_decides_as_a_scan_in_order_would() {
        let candidates: Vec<(f64, f64)> = (0..40).map(|i| (i as f64, 0.0)).collect();
        let lengths = |(x, _): (f64, f64)| Ok([5, 9, 9, 3, 12, 12, 7][x as usize % 7]);
        // The first strict improvement wins a tie: 12 appears first at 4.
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 1000, None, lengths),
            Ok((12, (4.0, 0.0)))
        );
        // Nothing beats a strong incumbent.
        assert_eq!(
            longest_lived(&candidates, (20, (-1.0, -1.0)), 1000, None, lengths),
            Ok((20, (-1.0, -1.0)))
        );
        // The first to reach the cap ends the search.
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 9, None, lengths),
            Ok((9, (1.0, 0.0)))
        );
        // Even past the first batch.
        let late = |(x, _): (f64, f64)| Ok(if x as usize == 35 { 50 } else { 1 });
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 50, None, late),
            Ok((50, (35.0, 0.0)))
        );
    }

    /// A search given up says so, rather than answer with what it saw: before
    /// any batch once cancelled, and as soon as a test gives up, though the
    /// rest of its batch answered.
    #[test]
    fn a_cancelled_search_answers_nothing() {
        let candidates: Vec<(f64, f64)> = (0..40).map(|i| (i as f64, 0.0)).collect();
        let tested = std::sync::atomic::AtomicUsize::new(0);
        let cancel = Cancel::new();
        cancel.cancel();
        let counted = |_| {
            tested.fetch_add(1, Ordering::Relaxed);
            Ok(1)
        };
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 1000, Some(&cancel), counted),
            Err(Cancelled)
        );
        assert_eq!(tested.load(Ordering::Relaxed), 0, "no candidate is tested");
        let gives_up = |(x, _): (f64, f64)| if x == 3.0 { Err(Cancelled) } else { Ok(1) };
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 1000, None, gives_up),
            Err(Cancelled)
        );
    }

    /// A job given up returns nothing to adopt: cancelled before it starts,
    /// or part way through a search that would have run for seconds, which
    /// it leaves within milliseconds. The view given up on keeps the
    /// reference it had; and a job left alone answers as it always did.
    #[test]
    fn a_cancelled_reference_job_returns_nothing() {
        use std::time::{Duration, Instant};

        let m = view(SEAHORSE, 1e-12, 64, 48, 2000);
        let job = m.reference_job();
        let wanted = job.run().unwrap();
        let job = m.reference_job();
        job.cancel_token().cancel();
        assert!(job.run().is_none());
        let mut fresh = m.clone();
        fresh.update_perturbation_state();
        assert_eq!(wanted.orbit().values, fresh.active_orbit().unwrap().values);

        let mut turned = fresh.clone();
        turned.rotation = 1.0;
        turned.replace_reference();
        let cancel = Cancel::new();
        cancel.cancel();
        assert_eq!(
            turned.update_perturbation_state_cancellable(Some(&cancel)),
            Err(Cancelled)
        );
        assert!(Arc::ptr_eq(
            &turned.reference.as_ref().unwrap().orbit,
            fresh.active_orbit().unwrap()
        ));

        // Just past the cusp, where every candidate crawls through the
        // parabolic gate for millions of steps before it escapes, if it does.
        let slow = view((0.25 + 1e-12, 0.0), 1e-12, 64, 48, MAX_ITERATIONS);
        let job = slow.reference_job();
        let cancel = job.cancel_token();
        let running = std::thread::spawn(move || job.run());
        std::thread::sleep(Duration::from_millis(20));
        cancel.cancel();
        let cancelled = Instant::now();
        assert!(running.join().unwrap().is_none(), "the search was over in 20 ms");
        assert!(
            cancelled.elapsed() < Duration::from_secs(1),
            "{:?} after the cancel",
            cancelled.elapsed()
        );
    }

    /// A render given up says so: before it starts, having drawn nothing;
    /// part way, at the next run of pixels or tile, most of the frame never
    /// drawn. Left alone, it draws the plain render's frame. The histogram
    /// mapping too, whose frame is iterated whole before any of it is
    /// coloured.
    #[test]
    fn a_cancelled_render_stops_early() {
        use std::time::Duration;

        let mut m = state("deep_interior");
        m.update_perturbation_state();
        let untouched = |pixels: &[u8]| pixels.chunks(4).filter(|&p| p == [0xAB; 4]).count();
        let mapping = m.mapping;
        for (rendering, mapping) in [
            (Rendering::Smooth, mapping),
            (Rendering::Fast, mapping),
            (Rendering::Smooth, Mapping::Histogram),
        ] {
            (m.rendering, m.mapping) = (rendering, mapping);
            let rendering = format!("{rendering}, {mapping}");
            let cancel = Cancel::new();
            let mut small = m.clone();
            small.set_resolution(64, 36);
            small.update_perturbation_state();
            let mut pixels = vec![0xAB; 64 * 36 * 4];
            assert_eq!(
                small.render_cancellable(&mut pixels, (0.25, -0.5), Some(&cancel)),
                Ok(())
            );
            let mut plain = vec![0; 64 * 36 * 4];
            small.render_jittered(&mut plain, (0.25, -0.5));
            assert!(pixels == plain, "{rendering}");

            cancel.cancel();
            let mut pixels = vec![0xAB; m.width * m.height * 4];
            assert_eq!(
                m.render_cancellable(&mut pixels, PIXEL_CENTRE, Some(&cancel)),
                Err(Cancelled)
            );
            assert_eq!(
                untouched(&pixels),
                m.width * m.height,
                "{rendering}: drawn before it started"
            );

            let cancel = Cancel::new();
            let mut pixels = vec![0xAB; m.width * m.height * 4];
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(5));
                    cancel.cancel();
                });
                assert_eq!(
                    m.render_cancellable(&mut pixels, PIXEL_CENTRE, Some(&cancel)),
                    Err(Cancelled),
                    "{rendering}: the frame was done in 5 ms"
                );
            });
            assert!(
                2 * untouched(&pixels) > m.width * m.height,
                "{rendering}: {} of {} pixels drawn",
                m.width * m.height - untouched(&pixels),
                m.width * m.height
            );
        }
    }

    /// Fuzz case 703322: a centre holding far more bits than the zoom needs,
    /// at |c| ~ 1e3, its orbits computed from it cut to the zoom's 153 bits.
    /// The reference lands where the cut puts it, and is measured there from
    /// the start: the next update, measuring it against the whole centre,
    /// finds the table it was built with wide enough, rather than an ulp too
    /// narrow, and builds nothing again.
    #[test]
    fn a_new_reference_is_measured_as_the_next_update_measures_it() {
        let mut m = view((-880.27, 369.41), 1.1e-27, 64, 48, 100);
        assert_eq!(required_precision_bits(m.zoom.x), 153);
        // The centre's last bit at 153 bits is 2^-143. Below it, a hair under
        // one more of them, which cutting the centre drops: the f64 offset
        // of the cut centre from the whole one rounds to 2^-143 exactly, half
        // an ulp of the frame's half-diagonal, which the sum rounds up.
        let below = complex_from_f64(-(2f64).powi(-143), 0.0, 1002) + complex_from_f64((2f64).powi(-300), 0.0, 1002);
        m.high_precision_position = Some(complex_from_f64(-880.27, 369.41, 1002) + below);
        let cut = (2f64.powi(-143), 0.0);
        assert!(
            m.max_delta(cut) > m.max_delta((0.0, 0.0)),
            "not a repro: the cut does not reach max_delta"
        );

        m.update_perturbation_state();
        assert_eq!(m.reference_offset(), cut, "everything escapes at once: the centre wins");
        let orbit = m.active_orbit().unwrap().clone();
        assert_eq!(orbit.bla.max_delta, m.max_delta(cut));
        assert!(!m.update_perturbation_state_deferred(), "nothing left to do");
        m.update_perturbation_state();
        assert!(
            Arc::ptr_eq(m.active_orbit().unwrap(), &orbit),
            "the table was built again"
        );
    }

    /// A view that defers its reference work draws with the reference it has
    /// — directly, with none — and the job's answer is what updating in
    /// place would have given.
    #[test]
    fn a_deferred_update_draws_with_what_it_has_until_the_job_lands() {
        let in_place = |m: &Mandelbrot| {
            let mut m = m.clone();
            m.update_perturbation_state();
            m
        };
        let mut m = view(SEAHORSE, 1e-12, 64, 48, 2000);
        assert!(m.update_perturbation_state_deferred(), "no reference yet");
        assert!(m.active_orbit().is_none(), "drawn directly meanwhile");
        let wanted = in_place(&m);
        let update = m.reference_job().run().unwrap();
        assert_eq!(update.orbit().values, wanted.active_orbit().unwrap().values);
        m.adopt_reference(update);
        assert!(!m.update_perturbation_state_deferred(), "nothing left to do");
        assert_eq!(m.reference_offset(), wanted.reference_offset());
        let orbit = m.active_orbit().cloned().unwrap();

        // Each of the three reasons for work leaves the reference drawing the
        // view, at its offset from the view as it is now.
        let raised = |m: &mut Mandelbrot| m.max_iterations *= 4;
        let widened = |m: &mut Mandelbrot| m.zoom_toward(0.5, 0.5, 1.5);
        let turned = |m: &mut Mandelbrot| {
            m.rotation = 1.0;
            m.replace_reference();
        };
        for change in [raised, widened, turned] {
            let mut m = m.clone();
            change(&mut m);
            let wanted = in_place(&m);
            assert!(m.update_perturbation_state_deferred());
            assert!(Arc::ptr_eq(m.active_orbit().unwrap(), &orbit));
            let [re, im] = to_f64_parts(&(&orbit.center - m.high_precision_position.as_ref().unwrap()));
            assert_eq!(m.reference_offset(), (re, im));
            m.adopt_reference(m.reference_job().run().unwrap());
            assert!(!m.update_perturbation_state_deferred());
            let (got, want) = (m.active_orbit().unwrap(), wanted.active_orbit().unwrap());
            assert_eq!((&got.values, got.bla.max_delta), (&want.values, want.bla.max_delta));
        }

        // Too shallow for perturbation: nothing to do, and nothing drawn by it.
        let mut shallow = view(SEAHORSE, 1e-3, 64, 48, 2000);
        assert!(!shallow.update_perturbation_state_deferred());
        assert!(shallow.active_orbit().is_none());
    }

    /// Two reference orbits, value for value and table entry for table entry.
    fn same_orbit(a: &ReferenceOrbit, b: &ReferenceOrbit) -> bool {
        a.values == b.values
            && (a.escape_iteration(), a.computed_max_iterations) == (b.escape_iteration(), b.computed_max_iterations)
            && a.settling == b.settling
            && a.center == b.center
            && a.center.precision() == b.center.precision()
            && bits(a.bla.coefficients()) == bits(b.bla.coefficients())
            && a.bla.radii() == b.bla.radii()
            && (a.bla.levels(), a.bla.max_delta) == (b.bla.levels(), b.bla.max_delta)
    }

    /// A budget raised over the view a reference was searched for carries its
    /// orbit on wherever searching again would pick the same winner — and
    /// whether it does or searches, the reference is the one a search at the
    /// new budget finds, however the winner won.
    #[test]
    fn a_budget_raised_over_the_same_view_is_what_a_search_would_find() {
        // Above the minibrots of periods 8 and 11 on the antenna, whose
        // cardioids reach 1e-8 and 2.3e-12 from the axis: the centre escapes
        // within a hundred steps, and the frame's lower candidates are inside.
        let above = |nucleus: f64, reach: f64| (nucleus, 1.2 * reach);
        let mut minibrot = state("minibrot60");
        minibrot.set_resolution(64, 48);
        minibrot.max_iterations = 1000;
        let views = [
            // The period-3 bulb's nucleus, its own reference.
            view((-0.122_561_166_876_653_6, 0.744_861_766_619_744_2), 1e-12, 64, 48, 1000),
            // Inside the cardioid by its cusp: still crawling in at the budget.
            view((0.2499, 0.0), 1e-12, 64, 48, 1000),
            // Seahorse Valley's centre lives to 1000 in f64 and high precision,
            // but escapes at 3088: raised past that, it is searched again.
            view(SEAHORSE, 1e-14, 64, 48, 1000),
            // Past 3088, nothing lives to the budget: f64 grid, then high
            // precision.
            view(SEAHORSE, 1e-8, 64, 48, 4000),
            view(SEAHORSE, 1e-14, 64, 48, 4000),
            // A candidate of the f64 grid, and of the high-precision grid,
            // lives to the budget.
            view(above(-1.999_774_048_693_727_4, 1e-8), 1e-8, 64, 48, 200),
            view(above(-1.999_996_470_335_008_6, 2.26e-12), 2.26e-12, 64, 48, 1000),
            minibrot,
        ];
        let (mut extended, mut searched) = (Vec::new(), Vec::new());
        for (i, mut m) in views.into_iter().enumerate() {
            m.update_perturbation_state();
            let won = m.reference.as_ref().unwrap().search.as_ref().unwrap().won;
            let budget = m.max_iterations;
            for raise in [4, 16] {
                m.max_iterations = budget * raise;
                let mut fresh = m.clone();
                fresh.reference = None;
                fresh.update_perturbation_state();
                let carried = m.extend_reference(None).unwrap();
                let name: String = format!("{won:?}").chars().take(3).collect();
                if carried {
                    extended.push(name);
                } else {
                    searched.push(name);
                    m.find_and_compute_reference(None).unwrap();
                }
                assert!(
                    same_orbit(m.active_orbit().unwrap(), fresh.active_orbit().unwrap()),
                    "view {i}, {won:?}, x{raise}, carried {carried}"
                );
                assert_eq!(m.reference_offset(), fresh.reference_offset(), "view {i}");
            }
        }
        for won in ["Cen", "Lon", "F64", "Hp"] {
            assert!(
                extended.iter().any(|w| w == won),
                "{won} never carried on: {extended:?}"
            );
        }
        assert!(!searched.is_empty(), "nothing was searched again");
    }

    /// Only the same view, and a reference nobody gave up, is carried on.
    #[test]
    fn only_the_view_searched_for_is_carried_on() {
        let mut m = view((0.2499, 0.0), 1e-12, 64, 48, 1000);
        m.update_perturbation_state();
        let searched = m.clone();
        m.max_iterations = 4000;
        assert!(m.clone().extend_reference(None).unwrap());

        let mut moved = m.clone();
        moved.pan(1.0, 0.0);
        moved.update_high_precision_position();
        assert!(!moved.extend_reference(None).unwrap(), "a moved view");
        let mut turned = m.clone();
        turned.replace_reference();
        assert!(!turned.extend_reference(None).unwrap(), "a reference given up");
        let mut offered = m.clone();
        offered.offer_reference(&searched.active_orbit().cloned().unwrap());
        assert!(!offered.extend_reference(None).unwrap(), "another's reference");
        let mut lowered = m.clone();
        lowered.max_iterations = 500;
        assert!(
            !lowered.extend_reference(None).unwrap(),
            "a lower budget is no extension"
        );
    }

    #[test]
    fn a_dump_round_trips_and_old_dumps_still_load() {
        let mut m = view(SEAHORSE, 1e-12, 64, 48, 1234);
        m.rotation = 0.25;
        m.coloring = Coloring::Palette;
        m.selected_palette = 2;
        m.update_perturbation_state();
        let loaded = Mandelbrot::load_state(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!((loaded.position.x, loaded.position.y), (m.position.x, m.position.y));
        assert_eq!(
            (loaded.zoom.x, loaded.zoom.y, loaded.rotation),
            (m.zoom.x, m.zoom.y, m.rotation)
        );
        assert_eq!((loaded.max_iterations, loaded.selected_palette), (1234, 2));
        assert_eq!(loaded.high_precision_position, m.high_precision_position);
        // Derived state is rebuilt, not loaded.
        assert!(!loaded.perturbation_active && loaded.active_orbit().is_none());
        assert_eq!(loaded.palettes().len(), 15);

        // An old dump: fields it carried that are gone are ignored, fields it
        // lacks take their defaults, and a palette that no longer exists clamps.
        let old = r#"{"width": 640, "height": 360, "position": {"x": -0.5, "y": 0.0},
            "zoom": {"x": 2.0, "y": 1.125}, "selected_palette": 99,
            "perturbation_dirty": true, "reference_point": null}"#;
        let loaded = Mandelbrot::load_state(old).unwrap();
        assert_eq!((loaded.width, loaded.selected_palette, loaded.rotation), (640, 0, 0.0));
        assert_eq!(loaded.max_iterations, Mandelbrot::default().max_iterations);
        assert!(Mandelbrot::load_state("not json").is_err());
    }

    /// The stripes load with a dump, and a dump from before them loads with
    /// them off; settings out of range are brought into it.
    #[test]
    fn a_dump_keeps_its_stripes() {
        let mut m = view(SEAHORSE, 1e-3, 64, 48, 500);
        m.stripes = Stripes {
            enabled: true,
            density: 7,
            blend: 0.25,
            memory: 40.0,
        };
        let loaded = Mandelbrot::load_state(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(loaded.stripes, m.stripes);
        let old = Mandelbrot::load_state(r#"{"width": 64, "height": 48}"#).unwrap();
        assert_eq!(old.stripes, Stripes::default());
        assert!(!old.stripes.enabled);
        let wild = Mandelbrot::load_state(r#"{"stripes": {"enabled": true, "density": 400, "blend": 7}}"#).unwrap();
        assert_eq!((wild.stripes.density, wild.stripes.blend), (32, 1.0));
        assert_eq!(wild.stripes.memory, Stripes::default().memory);
    }

    /// Through a run of the table the stripe sum takes the reference's terms
    /// for the pixel's, and a run is only taken where they agree to 2^-23
    /// radians: so the stripes drawn through runs — runs over exponents among
    /// them — are the stripes drawn step by step, to well within a palette
    /// entry, wherever the two escape alike.
    #[test]
    fn the_stripes_through_runs_are_the_stripes_step_by_step() {
        for zoom in [1e-20, 1e-60] {
            let mut m = view(SEAHORSE, zoom, 64, 48, 4000);
            m.stripes = Stripes {
                enabled: true,
                density: 8,
                blend: 1.0,
                memory: 8.0,
            };
            m.update_perturbation_state();
            let orbit = m.active_orbit().unwrap().clone();
            assert!(orbit.bla.levels() > 4);
            let mut stepped = m.clone();
            stepped.reference.as_mut().unwrap().orbit = Arc::new(orbit.without_bla());
            assert_eq!(stepped.active_orbit().unwrap().bla.levels(), 0);
            let (runs, steps) = (m.colour_data(), stepped.colour_data());
            let mut errors: Vec<f32> = runs
                .iter()
                .zip(&steps)
                .filter(|((_, n), (_, k))| n == k && *n < m.max_iterations)
                .map(|((a, _), (b, _))| (a - b).abs())
                .collect();
            assert!(
                errors.len() > m.width * m.height * 8 / 10,
                "{} escaped alike",
                errors.len()
            );
            errors.sort_by(f32::total_cmp);
            let (median, worst_percentile) = (errors[errors.len() / 2], errors[errors.len() * 99 / 100]);
            assert!(
                median < 1e-5 && worst_percentile < 1e-3,
                "{zoom:e}: {median} {worst_percentile}"
            );
        }
    }

    /// The palette positions are what the render looks the palette up at, with
    /// the stripes and without, direct and perturbed, along a palette and round
    /// one that wraps.
    #[test]
    fn colour_data_is_what_the_render_shades() {
        let cyclic = palette::all().iter().position(|p| p.cyclic).unwrap();
        for (zoom, enabled, wraps) in [
            (1.5, false, false),
            (1.5, true, false),
            (1e-12, false, false),
            (1e-12, true, false),
            (1e-12, true, true),
        ] {
            let mut m = view(SEAHORSE, zoom, 48, 32, 2000);
            m.rendering = Rendering::Smooth;
            m.rotation = 0.6;
            m.stripes.enabled = enabled;
            (m.coloring, m.selected_palette, m.mapping) = if wraps {
                (Coloring::Palette, cyclic, Mapping::Cyclic)
            } else {
                (Coloring::LCH, 0, Mapping::Budget)
            };
            m.update_perturbation_state();
            assert_eq!(m.wraps(), wraps);
            let mut pixels = vec![0u8; 48 * 32 * 4];
            m.render(&mut pixels);
            let lut = m.build_smooth_lut();
            let data = m.colour_data();
            assert!(data.iter().any(|&(_, n)| n < m.max_iterations));
            for (i, &(t, n)) in data.iter().enumerate() {
                let want = if n < m.max_iterations {
                    Mandelbrot::sample_lut(&lut, t)
                } else {
                    [0, 0, 0, 0xFF]
                };
                assert_eq!(
                    rgba(&pixels, 48, i % 48, i / 48),
                    want,
                    "zoom {zoom}, stripes {enabled}: pixel {i}"
                );
            }
        }
    }

    /// A dump keeps its shading; one from before shading existed loads with
    /// none, and one with a light out of range has it brought back.
    #[test]
    fn a_dump_keeps_its_shading() {
        let mut m = view(SEAHORSE, 1e-3, 64, 48, 500);
        m.shading = Shading {
            distance: true,
            relief: true,
            light_angle: 300.0,
            light_height: 0.7,
            relief_strength: 0.4,
            specular: 1.25,
        };
        let loaded = Mandelbrot::load_state(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(loaded.shading, m.shading);
        let old = Mandelbrot::load_state(r#"{"width": 64, "height": 48}"#).unwrap();
        assert_eq!(old.shading, Shading::default());
        assert!(!old.shading.active());
        let partial =
            Mandelbrot::load_state(r#"{"shading": {"relief": true, "light_angle": -45, "specular": 1e9}}"#).unwrap();
        assert!(partial.shading.relief && !partial.shading.distance);
        assert_eq!((partial.shading.light_angle, partial.shading.specular), (315.0, 2.0));
    }

    /// `(|z|, |∂z/∂c|, count)` at the escape of `c`, by plain f64 iteration.
    fn escape_with_derivative(c: [f64; 2], max_iterations: usize, bailout: f64) -> Option<(f64, f64, usize)> {
        let (mut z, mut u) = ([0.0f64; 2], [0.0f64; 2]);
        for n in 1..=max_iterations {
            u = [
                2.0 * (z[0] * u[0] - z[1] * u[1]) + 1.0,
                2.0 * (z[0] * u[1] + z[1] * u[0]),
            ];
            z = [z[0] * z[0] - z[1] * z[1] + c[0], 2.0 * z[0] * z[1] + c[1]];
            if z[0] * z[0] + z[1] * z[1] > bailout {
                return Some((z[0].hypot(z[1]), u[0].hypot(u[1]), n));
            }
        }
        None
    }

    /// Each pixel's distance estimate, `2·|z|·ln|z| / |∂z/∂c|` in pixels,
    /// against the same from f64 iteration of the very `c` the f32 loops see:
    /// a shallow view drawn directly and a deep one drawn by perturbation,
    /// turned. Where the f32 orbit keeps to the f64 one — the chaotic pixels
    /// whose orbit wanders off are f32's own limit, distance or not — the two
    /// agree to a fraction of a percent; a capped pixel is at distance zero.
    #[test]
    fn the_distance_estimate_matches_f64() {
        let shallow = view(SEAHORSE, 1e-3, 48, 32, 2000);
        let mut deep = view(SEAHORSE, 2e-6, 48, 32, 3000);
        deep.rotation = 0.3;
        deep.update_perturbation_state();
        assert!(!shallow.perturbation_active && deep.perturbation_active);
        for m in [shallow, deep] {
            let (direct, perturbed) = (m.view_basis(48.0, 32.0), m.perturbation_basis(48.0, 32.0));
            let spacing = 2.0 * m.zoom.x / 48.0;
            let (distances, escapes) = (m.distance_data(), m.escape_data());
            let (mut errors, mut capped) = (Vec::new(), 0);
            for (index, (&distance, &(_, count))) in distances.iter().zip(&escapes).enumerate() {
                if count >= m.max_iterations {
                    assert_eq!(distance, 0.0);
                    capped += 1;
                    continue;
                }
                let (x, y) = pixel_centre(index, 48);
                let c = if m.perturbation_active {
                    let (d, s) = (perturbed.at(x, y), 2f64.powi(perturbed.scale_exponent));
                    [
                        SEAHORSE.0 + m.reference_offset().0 + d[0] as f64 * s,
                        SEAHORSE.1 + m.reference_offset().1 + d[1] as f64 * s,
                    ]
                } else {
                    let c = direct.at(x, y);
                    [c.re as f64, c.im as f64]
                };
                // Where the f32 orbit has kept to the f64 one, to its escape.
                if let Some((z, u, n)) = escape_with_derivative(c, m.max_iterations, m.bailout as f64)
                    && n == count
                    && ((escapes[index].0 as f64).sqrt() / z - 1.0).abs() < 1e-4
                {
                    let truth = 2.0 * z * z.ln() / u / spacing;
                    errors.push((distance as f64 / truth).log2().abs());
                }
            }
            errors.sort_by(f64::total_cmp);
            let at = |share: f64| errors[((errors.len() - 1) as f64 * share) as usize];
            eprintln!(
                "zoom {:e}: {} compared, {capped} capped, median {:e} p95 {:e} p99 {:e}",
                m.zoom.x,
                errors.len(),
                at(0.5),
                at(0.95),
                at(0.99)
            );
            assert!(errors.len() >= 50, "{} compared", errors.len());
            // In log2: a ten-thousandth is 0.007%, a thousandth 0.07%.
            assert!(at(0.5) < 1e-4 && at(0.99) < 1e-3, "zoom {:e}", m.zoom.x);
        }
    }

    /// Beside a minibrot at 3e-298 the reference passes as close to zero as
    /// the pixels do, just as a long run has left `w` far from one: the
    /// distance through the table's runs, over their exponents, is the
    /// distance the exact loop gives. When the scaled `z` saturated, the two
    /// were 30-40% apart.
    #[test]
    fn the_distance_through_runs_is_the_exact_loops_beside_a_deep_minibrot() {
        let mut m = state("minibrot298");
        m.set_resolution(48, 27);
        m.update_perturbation_state();
        let orbit = m.active_orbit().unwrap().clone();
        let exact = orbit.without_bla();
        assert!(orbit.bla.levels() > 0 && exact.bla.levels() == 0);
        let (basis, params) = (m.perturbation_basis(48.0, 27.0), m.shading_params(48.0));
        let mut differences = Vec::new();
        for index in (0..48 * 27).step_by(7) {
            let (x, y) = pixel_centre(index, 48);
            let at = |orbit: &ReferenceOrbit| {
                let mut dz = Dzdc::default();
                let (norm_sq, n) = iterate_carrying(
                    orbit,
                    basis.at(x, y),
                    basis.scale_exponent,
                    m.max_iterations,
                    m.bailout,
                    &mut (),
                    (&mut dz, &mut ()),
                    (),
                    None,
                );
                (norm_sq, n, dz)
            };
            let ((a, n, u), (b, p, v)) = (at(&orbit), at(&exact));
            // Where the runs kept to the exact orbit: on a few chaotic pixels
            // the runs' own δ strays by more than the distance could follow.
            if n == p && n < m.max_iterations && (a / b - 1.0).abs() < 0.05 {
                differences.push((u.log2_distance(a, &params) - v.log2_distance(b, &params)).abs());
            }
        }
        differences.sort_by(f32::total_cmp);
        let (median, worst) = (differences[differences.len() / 2], differences[differences.len() - 1]);
        eprintln!("{} compared: median {median}, worst {worst}", differences.len());
        assert!(
            differences.len() > 50 && median < 0.01 && worst < 0.1,
            "median {median}, worst {worst}"
        );
    }

    /// The distance shading leaves the far exterior as the palette draws it
    /// and darkens toward the boundary, to black where a pixel is on it; and
    /// Fast, which shades as it traces, draws Smooth's image with any shading.
    #[test]
    fn shading_darkens_toward_the_boundary_in_both_qualities() {
        let mut m = view((-0.5, 0.0), 1.5, 96, 64, 300);
        m.rendering = Rendering::Smooth;
        let plain = render(&m);
        m.shading.distance = true;
        let shaded = render(&m);
        let distances = m.distance_data();
        let brightness = |p: &[u8]| p[..3].iter().map(|&c| c as u32).sum::<u32>();
        let (mut near, mut far) = (0, 0);
        for ((p, q), &d) in plain.chunks(4).zip(shaded.chunks(4)).zip(&distances) {
            // A quarter of a pixel out the colour keeps under a third of its
            // light, which sRGB shows as about half the code value.
            if d > 0.0 && d < 0.25 {
                assert!(brightness(q) * 10 < brightness(p) * 7 + 10, "{d}: {p:?} to {q:?}");
                near += 1;
            } else if d > 16.0 {
                assert_eq!(p, q);
                far += 1;
            }
        }
        assert!(near > 50 && far > 50, "{near} near, {far} far");

        let mut turned = view((-0.743_643_9, 0.131_825_9), 1e-3, 120, 80, 2000);
        turned.rotation = 0.5;
        let mut deep = view(SEAHORSE, 1e-12, 96, 64, 3000);
        deep.update_perturbation_state();
        for mut fast in [view((-0.6, 0.0), 1.4, 160, 120, 300), turned, deep] {
            fast.shading = Shading {
                distance: true,
                relief: true,
                ..Default::default()
            };
            fast.rendering = Rendering::Fast;
            let smooth = Mandelbrot {
                rendering: Rendering::Smooth,
                ..fast.clone()
            };
            let (a, b) = (render(&fast), render(&smooth));
            let differing: Vec<_> = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).collect();
            assert!(differing.iter().all(|(x, _)| *x == [0, 0, 0, 0xFF]));
            assert!(differing.len() * 1000 < fast.width * fast.height, "{}", differing.len());
        }
    }

    /// A dump from before the mapping could be chosen was drawn by the budget,
    /// and loads so, whatever a new view defaults to; one that chose the
    /// cyclic mapping reloads with its density and phase.
    #[test]
    fn a_dump_keeps_its_mapping() {
        let old = Mandelbrot::load_state(r#"{"width": 64, "height": 48, "coloring": "LCH", "exponent": 1.3}"#).unwrap();
        assert_eq!(old.mapping, Mapping::Budget);
        // Nor did it run backwards.
        assert!(!old.reverse);
        let mut m = Mandelbrot::default();
        (m.mapping, m.density, m.phase) = (Mapping::Cyclic, 0.3, 0.75);
        let loaded = Mandelbrot::load_state(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(
            (loaded.mapping, loaded.density, loaded.phase),
            (Mapping::Cyclic, 0.3, 0.75)
        );
        (m.mapping, m.period, m.reverse) = (Mapping::Linear, 37, true);
        let loaded = Mandelbrot::load_state(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(
            (loaded.mapping, loaded.period, loaded.reverse),
            (Mapping::Linear, 37, true)
        );
        // A period of none takes the default; one past the cap, the cap.
        let none = Mandelbrot::load_state(r#"{"mapping": "Linear", "period": 0}"#).unwrap();
        assert_eq!(none.period, DEFAULT_PERIOD);
        let long = Mandelbrot::load_state(r#"{"period": 4000000000}"#).unwrap();
        assert_eq!(long.period, *PERIOD_RANGE.end());
        assert!(Mandelbrot::load_state(r#"{"mapping": "Spiral"}"#).is_err());
    }

    /// Density and phase from a dump or a form field: a density out of range
    /// clamps, and one with no reading takes the default; a phase turns into
    /// its first cycle, which is the same colouring.
    #[test]
    fn density_and_phase_load_into_range() {
        let defaults = Mandelbrot::default();
        for (density, want) in [
            (f32::NAN, defaults.density),
            (0.0, defaults.density),
            (-2.0, defaults.density),
            (1e-9, *DENSITY_RANGE.start()),
            (f32::INFINITY, *DENSITY_RANGE.end()),
            (0.5, 0.5),
        ] {
            let mut m = Mandelbrot {
                density,
                ..Mandelbrot::default()
            };
            m.sanitize();
            assert_eq!(m.density, want, "{density}");
        }
        for (phase, want) in [
            (f32::NAN, 0.0),
            (f32::INFINITY, 0.0),
            (1.25, 0.25),
            (-0.25, 0.75),
            (-1e-12, 0.0),
            (3.0, 0.0),
            (0.5, 0.5),
        ] {
            let mut m = Mandelbrot {
                phase,
                ..Mandelbrot::default()
            };
            m.sanitize();
            assert_eq!(m.phase, want, "{phase}");
        }
    }

    /// The fold climbs the ramp over the first half of each cycle and comes
    /// back down over the second, meeting itself at every seam, and takes no
    /// rounding of its own anywhere.
    #[test]
    fn the_fold_runs_there_and_back_exactly() {
        for (x, t) in [
            (0.0, 0.0),
            (0.25, 0.5),
            (0.5, 1.0),
            (0.75, 0.5),
            (1.0, 0.0),
            (7.125, 0.25),
        ] {
            assert_eq!(fold(x), t, "{x}");
        }
        let mut x = 0.0f32;
        while x < 300.0 {
            let t = fold(x) as f64;
            let exact = 1.0 - (2.0 * (x as f64).rem_euclid(1.0) - 1.0).abs();
            assert_eq!(t, exact, "{x}");
            // Across each seam, and the turn halfway, it moves by no more than x does.
            let next = f32::from_bits(x.to_bits() + 1);
            assert!((fold(next) - fold(x)).abs() <= 2.0 * (next - x) + f32::EPSILON, "{x}");
            x = x * 1.001 + 0.0137;
        }
        // Negative input, which sanitised views never give it, still lands on the ramp.
        assert!((0.0..=1.0).contains(&fold(-1e-12)) && (0.0..=1.0).contains(&fold(-3.7)));
    }

    /// The cyclic position is the folded octave of the count, density times
    /// over and turned by the phase — and the budget has no say in it, where
    /// it moves every budget-mapped pixel.
    #[test]
    fn the_cyclic_position_follows_the_count_alone() {
        let mut m = Mandelbrot {
            mapping: Mapping::Cyclic,
            coloring: Coloring::LCH,
            density: 0.3,
            phase: 0.2,
            ..Mandelbrot::default()
        };
        let norm_sq = 70_000.0f32;
        for iterations in [0usize, 1, 7, 150, 9_999, 1 << 21] {
            let smooth = Mandelbrot::smoothed(norm_sq, iterations) as f64;
            let x = 0.3 * (smooth + 1.0).log2() + 0.2;
            let want = 1.0 - (2.0 * x.rem_euclid(1.0) - 1.0).abs();
            let got = m.palette_position(norm_sq, iterations);
            assert!((got as f64 - want).abs() < 1e-5, "{iterations}: {got} vs {want}");
            let mut budget = m.clone();
            budget.max_iterations = 3 * iterations + 17;
            assert_eq!(budget.palette_position(norm_sq, iterations), got);
            budget.mapping = Mapping::Budget;
            let mut raised = budget.clone();
            raised.max_iterations += raised.max_iterations / 8 + 1;
            // Below a few iterations the count clamps at zero, the ramp's start.
            if iterations > 4 {
                assert_ne!(
                    budget.palette_position(norm_sq, iterations),
                    raised.palette_position(norm_sq, iterations)
                );
            }
        }
        // A whole cycle of phase is the same colouring.
        let before = m.palette_position(norm_sq, 40);
        m.phase += 1.0;
        assert!((m.palette_position(norm_sq, 40) - before).abs() < 1e-5);
        // At the deepest budget and the top density, f32 still rounds the
        // position to steps no coarser than the table's entries, and tells
        // counts ten iterations apart.
        m.phase = 0.0;
        m.density = *DENSITY_RANGE.end();
        let positions: Vec<f32> = (0..500).map(|i| m.palette_position(norm_sq, (1 << 22) - i)).collect();
        for pair in positions.windows(2) {
            assert!((pair[0] - pair[1]).abs() * (COLORING_LUT_SIZE - 1) as f32 <= 1.0 + 1e-3);
        }
        assert!(
            positions
                .iter()
                .step_by(10)
                .collect::<Vec<_>>()
                .windows(2)
                .all(|p| p[0] != p[1])
        );
    }

    /// The linear position is the count over the period, turned by the phase
    /// and cycled: from the count modulo the period and its fraction apart,
    /// so even at the deepest budget it is as exact as at the shallowest,
    /// where `μ` whole would be off by a quarter of an iteration. The budget
    /// has no say in it.
    #[test]
    fn the_linear_position_is_the_count_over_the_period() {
        let mut m = Mandelbrot {
            mapping: Mapping::Linear,
            coloring: Coloring::LCH,
            period: 7,
            phase: 0.2,
            ..Mandelbrot::default()
        };
        let truth = |m: &Mandelbrot, norm_sq: f32, n: usize| {
            let mu = (n + 1) as f64 - (0.5 * (norm_sq as f64).log2()).log2();
            let x = mu / m.period as f64 + m.phase as f64;
            if m.wraps() {
                x.rem_euclid(1.0)
            } else {
                1.0 - (2.0 * x.rem_euclid(1.0) - 1.0).abs()
            }
        };
        let apart = |a: f64, b: f64| (a - b).abs().min(1.0 - (a - b).abs());
        for (coloring, palette) in [(Coloring::LCH, 0), (Coloring::Palette, 3)] {
            (m.coloring, m.selected_palette) = (coloring, palette);
            assert_eq!(m.wraps(), coloring == Coloring::Palette);
            for norm_sq in [70_000.0f32, 3.3e7, 1e15] {
                for n in [0usize, 1, 6, 7, 8, 150, 9_999, (1 << 22) - 5, (1 << 22) - 1] {
                    let (got, want) = (m.palette_position(norm_sq, n), truth(&m, norm_sq, n));
                    assert!((0.0..=1.0).contains(&got), "{n}: {got}");
                    assert!(
                        apart(got as f64, want) < 2e-6,
                        "{coloring} {n} {norm_sq}: {got} vs {want}"
                    );
                    let mut budget = m.clone();
                    budget.max_iterations = 3 * n + 17;
                    assert_eq!(budget.palette_position(norm_sq, n), got);
                }
            }
        }
        // The period cut into whole iterations and a fraction joins up: the
        // last of one cycle runs into the first of the next.
        m.period = 1000;
        let (end, start) = (m.palette_position(1e10, 999_999), m.palette_position(1e10, 1_000_000));
        assert!(apart(end as f64, start as f64) < 1.5e-3, "{end} {start}");
    }

    /// What the shaders read ahead of the table, word for word, and which
    /// colourings wrap: the cyclic palettes, and nothing else.
    #[test]
    fn the_palette_map_carries_the_mapping_its_parameters_and_the_wrap() {
        let mut m = Mandelbrot {
            coloring: Coloring::LCH,
            mapping: Mapping::Linear,
            density: 0.3,
            phase: 0.75,
            period: 3,
            ..Mandelbrot::default()
        };
        assert_eq!(
            m.palette_map(),
            [
                2,
                0.3f32.to_bits(),
                0.75f32.to_bits(),
                0,
                3,
                ((1.0f64 / 3.0) as f32).to_bits(),
                0,
                0
            ]
        );
        m.coloring = Coloring::Palette;
        for (i, palette) in m.palettes().iter().enumerate() {
            m.selected_palette = i;
            assert_eq!(m.wraps(), palette.cyclic);
            assert_eq!(m.palette_map()[3], palette.cyclic as u32);
        }
        // A cyclic mapping on a wrapping palette goes round it, the octave's
        // fraction, where a ramp folds back.
        (m.mapping, m.selected_palette) = (Mapping::Cyclic, 3);
        let x = 0.3 * (Mandelbrot::smoothed(70_000.0, 40) as f64 + 1.0).log2() + 0.75;
        assert!((m.palette_position(70_000.0, 40) as f64 - x.rem_euclid(1.0)).abs() < 1e-5);
        assert_eq!(m.cycle(2.25), 0.25);
        assert_eq!(wrap(-0.25), 0.75);
        m.selected_palette = 0;
        assert_eq!(m.cycle(2.75), 0.5);
    }

    /// Reversed, the table is the forward one back to front, entry for entry,
    /// in every form it takes: so is the swatch, and the kept table follows.
    #[test]
    fn a_reversed_colouring_is_its_table_back_to_front() {
        for (coloring, palette) in [(Coloring::Palette, 3), (Coloring::LCH, 0), (Coloring::Palette, 0)] {
            let mut m = Mandelbrot {
                coloring,
                selected_palette: palette,
                ..Mandelbrot::default()
            };
            let (smooth, preview) = (m.build_smooth_lut(), m.preview());
            assert_eq!(*m.smooth_lut(), *smooth);
            m.reverse = true;
            assert!(smooth.iter().rev().eq(m.build_smooth_lut().iter()));
            assert!(preview.iter().rev().eq(m.preview().iter()));
            assert_eq!(preview.len(), palette::PREVIEW_SIZE);
            assert!(m.smooth_lut().iter().rev().eq(smooth.iter()));
        }
    }

    /// The phase turns round and stays in [0, 1), whatever it is turned by.
    #[test]
    fn the_phase_advances_round_the_cycle() {
        let mut m = Mandelbrot::default();
        m.advance_phase(0.25);
        assert_eq!(m.phase, 0.25);
        m.advance_phase(0.875);
        assert_eq!(m.phase, 0.125);
        m.advance_phase(-0.5);
        assert_eq!(m.phase, 0.625);
        m.phase = 0.0;
        m.advance_phase(-1e-12);
        assert_eq!(m.phase, 0.0);
        m.advance_phase(f32::NAN);
        assert_eq!(m.phase, 0.0);
    }

    /// Fast and Smooth draw the same cyclically coloured image, and a budget
    /// change leaves every pixel that escaped under both budgets as it was.
    #[test]
    fn a_new_budget_recolours_only_what_it_lets_escape() {
        let mut m = view(SEAHORSE, 1e-4, 96, 64, 400);
        (m.mapping, m.density) = (Mapping::Cyclic, 0.4);
        let mut raised = m.clone();
        raised.max_iterations = 450;
        let (low, high) = (render(&m), render(&raised));
        let escaped = |p: &[u8]| p != [0, 0, 0, 0xFF];
        let mut newly = 0;
        for (p, q) in low.chunks(4).zip(high.chunks(4)) {
            if escaped(p) {
                assert_eq!(p, q);
            } else {
                newly += escaped(q) as usize;
            }
        }
        assert!(newly > 0, "the raise lets some pixels escape");
        let budget = |m: &Mandelbrot| Mandelbrot {
            mapping: Mapping::Budget,
            ..m.clone()
        };
        let (low, high) = (render(&budget(&m)), render(&budget(&raised)));
        let recoloured = low
            .chunks(4)
            .zip(high.chunks(4))
            .filter(|(p, q)| escaped(p) && p != q)
            .count();
        assert!(recoloured * 2 > low.len() / 4, "by the budget, {recoloured} recoloured");
        m.rendering = Rendering::Fast;
        let smooth = Mandelbrot {
            rendering: Rendering::Smooth,
            ..m.clone()
        };
        assert_eq!(render(&m), render(&smooth));
    }

    /// The LCH ramp's colours outside sRGB are gamut-mapped, those inside are
    /// as they were, and every entry of the table is inside — for every
    /// colouring, so per-channel clipping never decides a colour.
    #[test]
    fn the_palette_table_is_in_gamut_and_mapped_where_it_was_not() {
        let mut m = Mandelbrot {
            coloring: Coloring::LCH,
            ..Default::default()
        };
        let last = (COLORING_LUT_SIZE - 1) as f32;
        let mut outside = 0;
        for i in 0..COLORING_LUT_SIZE {
            let t = i as f32 / last;
            let (before, after) = (m.ramp_color(t), m.palette_color(t));
            let linear = before.to_linear_rgba().map(f64::from);
            if [before.r, before.g, before.b].iter().all(|v| (0.0..=1.0).contains(v)) {
                assert_eq!([before.r, before.g, before.b], [after.r, after.g, after.b], "entry {i}");
            } else {
                outside += 1;
                let mapped = after.to_linear_rgba().map(f64::from);
                let ([l0, ..], [l1, ..]) = (
                    gamut::oklab([linear[0], linear[1], linear[2]]),
                    gamut::oklab([mapped[0], mapped[1], mapped[2]]),
                );
                assert!((l1 - l0).abs() < gamut::JND, "entry {i}: lightness {l0} → {l1}");
            }
        }
        // A third of the ramp, at chroma 55.
        assert!((1300..1700).contains(&outside), "{outside} entries outside sRGB");
        for coloring in [Coloring::LCH, Coloring::Palette] {
            m.coloring = coloring;
            for palette in 0..m.palettes().len() {
                m.selected_palette = palette;
                for i in 0..COLORING_LUT_SIZE {
                    let c = m.palette_color(i as f32 / last);
                    assert!(
                        [c.r, c.g, c.b].iter().all(|v| (0.0..=1.0).contains(v)),
                        "{coloring} {palette}: {i}"
                    );
                }
            }
        }
    }

    /// Every pixel of a small render of `m` is opaque: no NaN reached a colour.
    fn renders_opaque(m: &Mandelbrot) -> bool {
        let mut small = m.clone();
        small.set_resolution(16, 9);
        small.update_perturbation_state();
        let mut pixels = vec![0u8; 16 * 9 * 4];
        small.render(&mut pixels);
        pixels.chunks(4).all(|p| p[3] == 0xFF)
    }

    /// A dump can hold anything JSON can. Each field on its own at a value no
    /// session writes loads into the range the renderers are built for, and
    /// what loads renders — where it used to panic, hang, abort on a huge
    /// allocation, or draw garbage.
    #[test]
    fn a_hostile_dump_loads_into_range() {
        let deep = r#""zoom": {"x": 1e-12, "y": 1}, "position": {"x": -0.75, "y": 0.1}"#;
        let fields = [
            r#""width": 0"#,
            r#""width": 100000, "height": 1"#,
            r#""height": 0"#,
            r#""zoom": {"x": 0, "y": 0}"#,
            r#""zoom": {"x": -1e-12, "y": 5}"#,
            r#""zoom": {"x": 1e-310, "y": 1e-310}"#,
            r#""zoom": {"x": 1e300, "y": 1e300}"#,
            r#""rotation": 1e300"#,
            r#""rotation": -7.0"#,
            r#""bailout": 0"#,
            r#""bailout": -1"#,
            r#""bailout": 1e30"#,
            r#""max_iterations": 1000000000000"#,
            r#""max_iterations": 0"#,
            r#""chunk_size": 0, "rendering": "Smooth""#,
            // Four times this wraps to zero.
            r#""chunk_size": 4611686018427387904, "rendering": "Smooth""#,
            r#""chunk_size": 18446744073709551615, "rendering": "Smooth""#,
            r#""period_length": 0"#,
            r#""exponent": 0"#,
            r#""exponent": -1"#,
            r#""selected_palette": 9"#,
            r#""mapping": "Cyclic", "density": 0"#,
            r#""mapping": "Cyclic", "density": 1e30, "phase": -1e30"#,
            r#""mapping": "Cyclic", "density": -1, "phase": 3e38"#,
            r#""position": {"x": 3e38, "y": -3e38}"#,
            r#""high_precision_position": "0.1@99999999+0i""#,
            r#""high_precision_position": "0.1@20000+0i""#,
            r#""high_precision_position": "1.1+0.1i""#,
            r#""high_precision_position": "1001110001000+0.1i""#,
            r#""high_precision_position": "0.1@-99999999+0.1i""#,
            r#""reference_offset": [1e300, 1e300], "reference_point": {"re": [1]}"#,
        ];
        // Past f32's range is refused outright, where it used to load as an
        // infinity.
        for field in [
            r#""bailout": 1e39"#,
            r#""exponent": -1e39"#,
            r#""position": {"x": 1e39, "y": 0}"#,
        ] {
            assert!(Mandelbrot::load_state(&format!("{{{field}}}")).is_err(), "{field}");
        }
        for field in fields {
            for extra in ["", deep] {
                let json = format!("{{{field}{}{extra}}}", if extra.is_empty() { "" } else { ", " });
                // The second `zoom` of a pair repeats a key, which serde refuses.
                let Ok(m) = Mandelbrot::load_state(&json) else {
                    assert!(
                        field.starts_with(r#""zoom""#) || field.starts_with(r#""position""#),
                        "{json}"
                    );
                    continue;
                };
                assert!((1..=MAX_DIMENSION).contains(&m.width) && (1..=MAX_DIMENSION).contains(&m.height));
                assert!((MIN_ZOOM..=MAX_ZOOM).contains(&m.zoom.x), "{json}: zoom {}", m.zoom.x);
                assert_eq!(m.zoom.y, m.zoom.x * (m.height as f64 / m.width as f64), "{json}");
                assert!(m.rotation.abs() <= std::f64::consts::PI, "{json}");
                assert!(BAILOUT_RANGE.contains(&m.bailout), "{json}: bailout {}", m.bailout);
                assert!(
                    (1..=MAX_ITERATIONS).contains(&m.max_iterations)
                        && (1..=MAX_DIMENSION * MAX_DIMENSION).contains(&m.chunk_size),
                    "{json}"
                );
                assert!(m.exponent.is_finite() && m.exponent > 0.0, "{json}");
                assert!(
                    DENSITY_RANGE.contains(&m.density) && (0.0..1.0).contains(&m.phase),
                    "{json}"
                );
                assert!(m.selected_palette < m.palettes().len());
                assert!(m.position.x.abs() as f64 <= MAX_ZOOM && m.position.y.abs() as f64 <= MAX_ZOOM);
                if let Some(hp) = &m.high_precision_position {
                    let [x, y] = to_f64_parts(hp);
                    assert_eq!((x as f32, y as f32), (m.position.x, m.position.y), "{json}");
                }
                assert!(renders_opaque(&m), "{json}");
            }
        }
    }

    /// What is not a number at all takes the default's.
    #[test]
    fn sanitize_takes_the_default_for_what_is_not_a_number() {
        let mut m = Mandelbrot::default();
        m.set_resolution(64, 48);
        (m.zoom.x, m.rotation, m.bailout, m.exponent) = (f64::NAN, f64::NAN, f32::NAN, f32::NAN);
        m.position = Vector::new(f32::NAN, 0.25);
        m.sanitize();
        let defaults = Mandelbrot::default();
        assert_eq!((m.zoom.x, m.zoom.y), (defaults.zoom.x, defaults.zoom.x * 0.75));
        assert_eq!((m.rotation, m.bailout, m.exponent), (0.0, defaults.bailout, 1.0));
        assert_eq!((m.position.x, m.position.y), (defaults.position.x, defaults.position.y));
        assert!(renders_opaque(&m));
    }

    /// The f32 centre is the high-precision one's, whatever the dump says;
    /// and the precision is what the zoom asks for at least and what the
    /// deepest zoom asks for at most.
    #[test]
    fn a_dumps_centre_is_its_high_precision_one_at_a_usable_precision() {
        let dump = |hp: &CBig, zoom: f64| {
            format!(
                r#"{{"position": {{"x": 0.3, "y": 0.3}}, "zoom": {{"x": {zoom:e}, "y": 1}},
                    "high_precision_position": {}}}"#,
                serde_json::to_string(hp).unwrap()
            )
        };
        // Three digits: every move made at them would round to a power of two.
        let short = Mandelbrot::load_state(&dump(&complex_from_f64(-0.75, 0.125, 3), 2.0)).unwrap();
        assert_eq!((short.position.x, short.position.y), (-0.75, 0.125));
        let hp = short.high_precision_position.as_ref().unwrap();
        assert_eq!(hp.precision(), required_precision_bits(2.0));
        let mut moved = short.clone();
        moved.pan(1.0, 0.0);
        assert!((short.position.x - moved.position.x - 2.0 * 2.0 / 1280.0).abs() < 1e-6);

        // A hundred thousand significant digits: a third never ends in binary.
        let third = dashu::float::FBig::ONE.with_precision(100_000).value() / dashu::float::FBig::from(3);
        let long = CBig::from_parts(-third.clone(), third);
        let trimmed = Mandelbrot::load_state(&dump(&long, 1e-20)).unwrap();
        let hp = trimmed.high_precision_position.as_ref().unwrap();
        // Cut to the deepest zoom's 1060 bits it ends in a zero, which is no
        // digit: so 1059, which is also what the dump of it reloads at.
        assert_eq!(hp.precision(), required_precision_bits(MIN_ZOOM) - 1);
        assert_eq!(to_f64_parts(hp), [-1.0 / 3.0, 1.0 / 3.0]);
        let reloaded = Mandelbrot::load_state(&serde_json::to_string(&trimmed).unwrap()).unwrap();
        assert_eq!(reloaded.high_precision_position.as_ref(), Some(hp));
        assert_eq!(reloaded.high_precision_position.unwrap().precision(), hp.precision());

        // A deep centre beside the real axis: its string's imaginary part has a
        // hundred leading zeros, which reload as bits — but it reloads at the
        // precision it was written with, and as the same value.
        let mut beside = view((-1.75, 1e-30), 1e-20, 64, 48, 300);
        beside.update_perturbation_state();
        let written = beside.high_precision_position.clone().unwrap();
        let json = serde_json::to_string(&beside).unwrap();
        let raw: CBig = serde_json::from_value(
            serde_json::from_str::<serde_json::Value>(&json).unwrap()["high_precision_position"].clone(),
        )
        .unwrap();
        assert!(raw.precision() > written.precision() + 16, "{}", raw.precision());
        let reloaded = Mandelbrot::load_state(&json).unwrap().high_precision_position.unwrap();
        assert_eq!((reloaded.precision(), &reloaded), (written.precision(), &written));

        // Past the deepest zoom's precision, a centre whose rounding leaves
        // trailing zeros — here 2^-1 + 2^-1200, which leaves 2^-1 — takes the
        // precision of what is left, so it sanitises and reloads as itself.
        let one = dashu::integer::IBig::ONE;
        let past = FBig::from_parts((one.clone() << 1199) + one, -1200);
        let past = Mandelbrot::load_state(&dump(&CBig::from_parts(past.clone(), past), 1e-20)).unwrap();
        let hp = past.high_precision_position.as_ref().unwrap();
        assert_eq!(hp.precision(), required_precision_bits(1e-20));
        assert_eq!(to_f64_parts(hp), [0.5, 0.5]);
        let mut again = past.clone();
        again.sanitize();
        assert_eq!(
            again.high_precision_position.as_ref().unwrap().precision(),
            hp.precision()
        );

        // A part too small for f64 is zero: written out, it would take a
        // leading zero for each of its hundred million bits of exponent.
        let tiny = Mandelbrot::load_state(r#"{"high_precision_position": "0.1@-99999999+0.1i"}"#).unwrap();
        assert_eq!(to_f64_parts(tiny.high_precision_position.as_ref().unwrap()), [0.0, 0.5]);
        assert!(serde_json::to_string(&tiny).unwrap().len() < 1000);

        // Further out than f64 reaches: dropped, and the dump's own centre used.
        let far =
            Mandelbrot::load_state(r#"{"position": {"x": 0.3, "y": 0.25}, "high_precision_position": "0.1@5000+0i"}"#)
                .unwrap();
        assert!(far.high_precision_position.is_none());
        assert_eq!((far.position.x, far.position.y), (0.3, 0.25));
    }

    /// A zoom about a point at infinity, a drag across a view of no size, a
    /// zoom by nothing or by a negative amount: none moves the view, and none
    /// leaves it somewhere no high-precision centre can follow, which panicked.
    #[test]
    fn a_move_that_is_not_finite_goes_nowhere() {
        for mut m in [Mandelbrot::default(), view(SEAHORSE, 1e-12, 64, 48, 300)] {
            m.update_perturbation_state();
            let (position, zoom) = (m.position, m.zoom.x);
            m.zoom_toward(f64::NAN, 0.5, 1.0);
            m.zoom_toward(f64::INFINITY, 0.5, 1.0);
            m.pan(f64::NAN, 0.0);
            m.pan(f64::NEG_INFINITY, 0.0);
            for factor in [f64::NAN, 0.0, -0.5] {
                m.zoom_toward(0.25, 0.5, factor);
            }
            assert_eq!((m.position.x, m.position.y, m.zoom.x), (position.x, position.y, zoom));

            // A view of no size is taken as one pixel wide: what moves it moves
            // it somewhere finite.
            m.set_resolution(0, 0);
            m.zoom_toward(1.0, 1.0, 0.5);
            m.pan(3.0, 3.0);
            assert!(m.position.x.is_finite() && m.position.y.is_finite());
            assert_eq!(m.zoom.x, zoom * 0.5);
            m.set_resolution(64, 48);
            assert!(renders_opaque(&m));
        }
    }

    /// Zooming out stops at the ceiling and the centre at the fence, with or
    /// without a high-precision centre: a long scroll out from a deep view
    /// used to reach an infinite zoom, and the next drag panicked.
    #[test]
    fn the_view_stops_at_the_ceiling_and_the_fence() {
        for mut m in [Mandelbrot::default(), view(SEAHORSE, 1e-12, 64, 48, 300)] {
            m.update_perturbation_state();
            for _ in 0..2000 {
                m.zoom_toward(0.9, 0.1, 2.0);
            }
            assert_eq!(m.zoom.x, MAX_ZOOM);
            m.zoom_toward(0.9, 0.1, f64::INFINITY);
            assert_eq!(m.zoom.x, MAX_ZOOM);
            m.pan(-1e300, 1e300);
            assert_eq!((m.position.x, m.position.y), (MAX_ZOOM as f32, -MAX_ZOOM as f32));
            if let Some(hp) = &m.high_precision_position {
                assert_eq!(to_f64_parts(hp), [MAX_ZOOM, -MAX_ZOOM]);
            }
            assert!(renders_opaque(&m));
            // And back in: the view still works.
            m.reset_view();
            m.zoom_toward(0.5, 0.5, 1e-301);
            assert_eq!(m.zoom.x, MIN_ZOOM);
        }
    }

    /// A NaN colour coordinate — from a NaN exponent a caller wrote — is the
    /// first texel, opaque, rather than a transparent pixel.
    #[test]
    fn a_nan_colour_coordinate_is_opaque() {
        let m = Mandelbrot::default();
        let lut = m.build_smooth_lut();
        assert_eq!(
            Mandelbrot::sample_lut(&lut, f32::NAN),
            Mandelbrot::sample_lut(&lut, 0.0)
        );
        let nan = Mandelbrot {
            exponent: f32::NAN,
            rendering: Rendering::Smooth,
            ..Mandelbrot::default()
        };
        assert!(renders_opaque(&nan));
        // Nor does a zero chunk size reach rayon, which panics on one.
        let unchunked = Mandelbrot {
            chunk_size: 0,
            rendering: Rendering::Smooth,
            ..Mandelbrot::default()
        };
        assert!(renders_opaque(&unchunked));
    }

    /// A cap of nothing iterates nothing, and its reciprocal, which both
    /// renderers normalise by, is infinite.
    #[test]
    fn a_dump_with_no_iteration_cap_loads_with_one() {
        let m = Mandelbrot::load_state(r#"{"max_iterations": 0}"#).unwrap();
        assert_eq!(m.max_iterations, 1);
        assert!(m.inverse_max_iterations().is_finite());
        assert!(renders_opaque(&m));
    }
}
