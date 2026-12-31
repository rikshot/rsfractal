use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use colorgrad::Color;
use dashu::complex::CBig;
use dashu::float::FBig;
use num_complex::Complex32;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use strum::{Display, EnumString};

use crate::antialias::encode_sum;
use crate::boundary_scanner::{BoundaryScanner, CAPPED, ESCAPED, Shaded, Tile, UNSET, opaque, position_bits};
use crate::cancel::{Cancel, Cancelled, check};
use crate::float::{self, flush, fma, norm_sq};
use crate::histogram::{Bins, HistogramMode, Quantiles, plane_bits};
use crate::jump_lanes::{self, Pixel};
use crate::jumps::{JumpKey, Jumping, Jumps, LEAST_BAILOUT, Limits, off_of};
use crate::kept::unless_taken;
use crate::la::LaTable;
use crate::ladder::{Ladder, Out};
use crate::lanes::{self, Found, Point};
use crate::palette::{self, Palette};
use crate::perturbation::{
    DetailIterations, LoopTally, PINNED_BAILOUT, ReferenceOrbit, cmul, complex_from_f64, compute_orbit,
    compute_reference_orbit, detail_iterations_f64, fixed_scale, iterate_carrying, iterate_tallied, needs_perturbation,
    required_precision_bits, scale_by, scale_exponent_for, tally_perturbation, test_orbit_f64, to_f64_parts,
};
use crate::returns::{self, Map, Places};
use crate::series::{Grid, Head, KeptStarts, Loops, Shallow, Starts};
use crate::shading::{Dzdc, Shading, ShadingParams, Track};
use crate::stripes::{self, Stripe, StripeFrame, StripeTable, Stripes};
use crate::vector::Vector;
use crate::wide;

/// Pixels per work-stealing chunk of a Smooth frame. Enough to keep [`lanes`] busy.
const RUN: usize = 1 << 12;

/// Fast leaves a pixel for tracing after this many steps, or this many times the jumps that pixels take on average.
const LATE_STEPS: usize = 8192;
const LATE_JUMPS: u32 = 8;

/// How long [`Mandelbrot::sample_many`] stays with a pixel before it is late.
#[derive(Clone, Copy)]
struct Patience {
    steps: usize,
    jumps: u32,
}

impl Patience {
    const ENDLESS: Self = Self {
        steps: usize::MAX,
        jumps: u32::MAX,
    };
}

/// The direct loop saves `z` about this often, in iterations, to detect cycles.
const CYCLE_CHECK: usize = 20;

/// Extra factor on the detail criterion's answer, because it only follows the reference's orbit.
const DETAIL_MARGIN: usize = 2;

/// If more than this share of the samples escapes in the top half of the budget, the budget grows.
const CROWDING: f64 = 0.01;

/// Limits how far the samples may raise the budget above the criterion's answer. Near minibrots
/// some samples escape just under any budget.
const PROBE_REACH: usize = 8;

/// The budget rises only if it has to grow by more than 1/8, because each change rebuilds the
/// reference orbit.
const BUDGET_DEADBAND: usize = 8;

/// Half-size of the square patch [`Mandelbrot::probe`] samples, in units of `zoom.x`, so that
/// steering is the same in any window.
const PROBE_EXTENT: f64 = 0.4;

/// Power applied to the scores before taking their centroid, to favour the strongest structure.
const PROBE_SHARPNESS: f64 = 4.0;

/// Width, in units of `zoom.x`, of the Gaussian that favours targets near the current aim. Stops
/// the camera switching between two equal targets.
const PROBE_PROXIMITY: f64 = 0.4;

/// `zoom` and the δc basis are f64, whose smallest normal is ~2.2e-308.
pub const MIN_ZOOM: f64 = 1e-300;

/// Also the limit on the centre's distance from the origin on each axis. The high-precision centre
/// cannot represent infinity.
pub const MAX_ZOOM: f64 = 1e3;

/// Keeps the reference orbit and the BLA table, 16 bytes per iteration each, within wgpu's default
/// 128 MiB storage-buffer binding.
pub const MAX_ITERATIONS: usize = 1 << 22;

/// The largest texture side wgpu offers on any adapter.
pub const MAX_DIMENSION: usize = 1 << 14;

/// Range of `|z|²`. Below 4 the escape test is wrong and the smoothing gives NaN. Above 1e18 the
/// square of the first escaped `|z|²` overflows f32.
pub const BAILOUT_RANGE: RangeInclusive<f32> = 4.0..=1e18;

/// Offered by the UI. A loaded state may have any positive exponent.
pub const EXPONENT_RANGE: RangeInclusive<f32> = 0.1..=5.0;

/// Zoom factor per pixel of mouse-wheel travel.
pub const WHEEL_ZOOM: f64 = 0.997;

pub(crate) fn held(v: f32, range: RangeInclusive<f32>, default: f32) -> f32 {
    if v.is_nan() {
        default
    } else {
        v.clamp(*range.start(), *range.end())
    }
}

/// `v` modulo `period`, or 0 if it is not finite. `rem_euclid` can return `period` itself for a
/// tiny negative `v`.
pub(crate) fn turned(v: f32, period: f32) -> f32 {
    let turned = v.rem_euclid(period);
    if turned < period { turned } else { 0.0 }
}

fn fence(v: f64) -> f64 {
    v.clamp(-MAX_ZOOM, MAX_ZOOM)
}

/// How many bits short of the zoom's precision a reference orbit may be before it is replaced.
/// Found by testing.
const PRECISION_SLACK: usize = 24;

/// Fast mode's tile size in pixels, from one shared edge to the next.
const FAST_TILE: usize = 64;

pub const COLORING_LUT_SIZE: usize = 4096;

/// The colour of a pixel that never escaped.
pub const INSIDE: [u8; 4] = [0, 0, 0, 0xFF];

/// The shaders encode through this table too, because an sRGB render target's hardware encoding
/// rounds differently.
pub const SRGB_ENCODE_SIZE: usize = 1 << 16;

pub fn srgb_encode_table() -> &'static [u8; SRGB_ENCODE_SIZE] {
    static TABLE: std::sync::OnceLock<Box<[u8; SRGB_ENCODE_SIZE]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([0u8; SRGB_ENCODE_SIZE]);
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f32 / (SRGB_ENCODE_SIZE - 1) as f32;
            *slot = Color::from_linear_rgba(c, 0.0, 0.0, 1.0).to_rgba8()[0];
        }
        table
    })
}

/// Must match the shaders bit for bit, so it has no add that a compiler could fuse.
pub fn linear_to_srgb(linear: f32) -> u8 {
    encode_sum(linear, (SRGB_ENCODE_SIZE - 1) as f32)
}

/// Triangle wave: for `x ≥ 0`, rises from 0 to 1 and falls back over each unit. Every operation is
/// exact, so the shaders' `fold` gives the same bits.
#[inline]
fn fold(x: f32) -> f32 {
    let along = 2.0 * (x - x.floor());
    if along > 1.0 { 2.0 - along } else { along }
}

/// The fractional part of `x`, for palettes whose ends meet. A tiny negative `x` gives 1.
#[inline]
pub(crate) fn wrap(x: f32) -> f32 {
    x - x.floor()
}

/// Affine map from pixel to `c`: `c = x·step_x + y·step_y + origin`. The steps include the view
/// rotation.
#[derive(Clone, Copy, Debug)]
pub struct ViewBasis {
    pub step_x: [f32; 2],
    pub step_y: [f32; 2],
    pub origin: [f32; 2],
}

impl ViewBasis {
    /// Must match the shader operation for operation. Adding `origin` last leaves a single rounding
    /// at the scale of `c`.
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> Complex32 {
        Complex32::new(
            fma(x, self.step_x[0], y * self.step_y[0]) + self.origin[0],
            fma(x, self.step_x[1], y * self.step_y[1]) + self.origin[1],
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ViewProbe {
    /// Where the escape count varies fastest, which is where to zoom. An offset from the view
    /// centre along the view's axes, in units of `zoom.x`.
    pub focus: (f64, f64),
    /// 99th percentile of the counts that escaped.
    pub deep: usize,
    /// Share of samples that reached the iteration cap.
    pub capped: f64,
    /// The escape count that the top [`CROWDING`] share of all samples reaches, or 0 if fewer
    /// escaped.
    pub tail: usize,
    /// All samples escaped at about the same count, so the set is out of view. `focus` then points
    /// towards it.
    pub flat: bool,
}

/// [`ViewBasis`] for the perturbation loops: gives `δc / 2^scale_exponent` instead of `c`.
#[derive(Clone, Debug)]
pub struct PerturbationBasis {
    pub d_step_x: [f32; 2],
    pub d_step_y: [f32; 2],
    pub d_origin: [f32; 2],
    pub scale_exponent: i32,
    /// The first iterations, which the pixels of each tile share. `None` with stripes on, because
    /// their sums need every iteration.
    pub starts: Option<Arc<Starts>>,
    /// Only where every pixel can use them.
    pub jumps: Option<Arc<Jumps>>,
    /// From the jumps' `c` to the reference.
    pub jump_offset: [f32; 2],
    pub jump_limits: Limits,
}

impl PerturbationBasis {
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> [f32; 2] {
        [
            fma(x, self.d_step_x[0], y * self.d_step_y[0]) + self.d_origin[0],
            fma(x, self.d_step_x[1], y * self.d_step_y[1]) + self.d_origin[1],
        ]
    }

    /// Where the loops start for a point of the view.
    #[inline]
    pub fn head(&self, x: f32, y: f32) -> Option<Head<'_>> {
        let starts = self.starts.as_ref()?;
        let (tile, [x, y]) = starts.at(x, y);
        let start = &starts.tiles[tile];
        let u = [0, 1].map(|part| fma(x, self.d_step_x[part], y * self.d_step_y[part]));
        let jumping = self.jumps.as_ref().map(|jumps| Jumping {
            jumps,
            cell: &starts.cells[tile],
            power: starts.power,
            spread: starts.spread,
            offset: self.jump_offset,
            limits: self.jump_limits,
            out: None,
            stripes: starts.stripes.get(tile),
        });
        (start.skip > 0).then_some(Head { start, u, jumping })
    }
}

/// Where the pixels of a view without a reference start.
#[derive(Clone, Debug)]
pub struct DirectStarts {
    pub starts: Arc<Starts>,
    /// The pixels' steps over `2^scale_exponent`.
    pub step_x: [f32; 2],
    pub step_y: [f32; 2],
    pub scale_exponent: i32,
}

/// A point on the way: `z`, the iterations made, and `∂z/∂c` over `2^exponent`.
#[derive(Clone, Copy, Default)]
struct DirectStart {
    z: [f32; 2],
    iterations: usize,
    slope: [f32; 2],
    exponent: i32,
}

impl DirectStarts {
    #[inline]
    fn at<D: Track>(&self, x: f32, y: f32) -> DirectStart {
        let (tile, [x, y]) = self.starts.at(x, y);
        let start = &self.starts.tiles[tile];
        if start.skip == 0 {
            return DirectStart::default();
        }
        let u = [0, 1].map(|part| fma(x, self.step_x[part], y * self.step_y[part]));
        DirectStart {
            z: start.correction(u).map(|part| scale_by(part, start.exponent)),
            iterations: start.skip as usize,
            slope: if D::ON { start.slope(u) } else { [0.0; 2] },
            exponent: start.exponent - self.scale_exponent,
        }
    }
}

pub(crate) enum Sampler<'a> {
    Direct(ViewBasis, Option<DirectStarts>),
    Returning(Places, &'a Map),
    Perturbed(&'a ReferenceOrbit, PerturbationBasis, Option<&'a LaTable>),
    /// Pixels go through an inner view first.
    Nested(&'a Inner, Box<Sampler<'a>>, &'a ReferenceOrbit, PerturbationBasis),
}

/// Must stay out of line: inlined next to the plain loop, LLVM vectorises `w` across both and the
/// plain loop gets slower.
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
    start: Option<Head>,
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

/// Must match `centre_of` in `pixels.wgsl`.
#[inline]
pub fn pixel_centre(index: usize, width: usize) -> (f32, f32) {
    ((index % width) as f32 + 0.5, (index / width) as f32 + 0.5)
}

/// Jitter is an offset from the pixel's centre, in pixels. This is none.
pub const PIXEL_CENTRE: (f64, f64) = (0.0, 0.0);

/// Share of iterations the BLA table must cover to be kept, in views whose scale changes.
const TABLE_PAYS: f64 = 0.4;

/// Cost of a pass over the table, in exact steps, in a fixed-scale view.
const TABLE_COST: u64 = 3;

/// What a pass over the BLA table and one over the LA rows cost next to jumps, in exact steps.
const PASS_COSTS: [u64; 2] = [5, 16];

/// The same beside a minibrot, where the numbers carry an exponent and a few pixels take many passes.
const PASS_COSTS_BY_MINIBROT: [u64; 2] = [45, 70];

/// What a step costs that adds up stripes, in the steps that do so after a jump.
const STRIPED_STEP_COST: u64 = 3;

/// The view jumps over returns if its pixels make at least this many on average. A table takes a while to make.
const LEAST_RETURNS: u64 = 40;

/// Views with stripes jump if their budget is this many times the steps that matter to an average.
const STRIPES_FORGET: usize = 4;

/// Inner views of fewer returns don't jump: making the table would take longer.
const LEAST_NESTED: usize = 1000;

/// More than any pixel costs, but few enough to add up.
const FAR_TOO_MUCH: u64 = 1 << 40;

/// What jumping costs a pixel at first, in exact steps.
const JUMPING_COST: u64 = 20;

/// What it costs a pixel to leave a minibrot for the jumps, in exact steps.
const LEAVING_COST: u64 = 30;

/// The LA rows are used if they need at least this many times fewer passes.
const ROWS_PAY: u64 = 2;

/// Half the width of the widest direct view that gets head starts. In wider ones the pixels share too few iterations.
const WIDEST_WITH_STARTS: f64 = 1.0 / 128.0;

/// Side of the pixel grid that [`Mandelbrot::weigh_jumps`] samples, and the most steps from a pixel's start.
const JUMP_SAMPLE: usize = 8;
const JUMP_SAMPLE_STEPS: usize = 1 << 13;

/// Whether a sample that jumps at this cost is faster than the steps it would need.
fn beats_steps((cost, steps): (u64, u64)) -> bool {
    10 * (cost + (JUMP_SAMPLE * JUMP_SAMPLE) as u64 * JUMPING_COST) < 13 * steps
}

/// Side of the pixel grid that [`Mandelbrot::weigh_tables`] samples.
const TABLE_SAMPLE: usize = 4;

/// The escape count in [`EscapeFrame`] of a pixel that never escaped.
pub const NOT_ESCAPED: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LutKey {
    coloring: Coloring,
    palette: usize,
    reverse: bool,
}

struct Depths {
    /// 99th and 1st percentiles of the counts that escaped.
    deep: usize,
    shallow: usize,
    capped: usize,
    tail: usize,
}

impl Depths {
    fn of(counts: &[usize], budget: usize) -> Option<Self> {
        let mut escaping: Vec<usize> = counts.iter().copied().filter(|n| *n < budget).collect();
        escaping.sort_unstable();
        let last = escaping.len().checked_sub(1)?;
        let beyond = ((counts.len() as f64 * CROWDING).ceil() as usize).max(1);
        Some(Self {
            deep: escaping[last * 99 / 100],
            shallow: escaping[last / 100],
            capped: counts.len() - escaping.len(),
            tail: escaping.len().checked_sub(beyond).map_or(0, |i| escaping[i]),
        })
    }
}

/// A frame's escapes, row by row, laid out like the GPU's planes (`keep` in `pixels.wgsl`).
#[derive(Clone, Debug, PartialEq)]
pub struct EscapeFrame {
    pub width: usize,
    pub height: usize,
    /// Escape count or [`NOT_ESCAPED`], and the bits of `|z|²`.
    pub escape: Vec<[u32; 2]>,
    /// Bits of the stripe average, the log2 of the distance estimate and the relief normal; 0 where
    /// not computed. `None` without stripes or shading.
    pub extra: Option<Vec<[u32; 4]>>,
}

/// Missing fields load as their defaults, so old dumps still load.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Mandelbrot {
    pub width: usize,
    pub height: usize,
    pub position: Vector,
    /// Half the view's extent. Set it with [`Self::set_zoom`], which keeps the aspect ratio.
    pub zoom: Vector<f64>,
    /// Radians, counter-clockwise in the complex plane.
    pub rotation: f64,
    pub rendering: Rendering,
    pub bailout: f32,
    pub max_iterations: usize,
    pub coloring: Coloring,
    pub exponent: f32,
    #[serde(default = "Mapping::budget")]
    pub mapping: Mapping,
    /// Cycles per doubling of the count for [`Mapping::Cyclic`], and over the whole frame for
    /// [`Mapping::Histogram`].
    pub density: f32,
    /// Offset into the cycle, from 0 to 1.
    pub phase: f32,
    /// Iterations per cycle for [`Mapping::Linear`].
    pub period: u32,
    /// How the viewer updates [`Mapping::Histogram`]'s table between frames.
    pub histogram: HistogramMode,
    pub reverse: bool,
    pub shading: Shading,
    pub stripes: Stripes,
    /// Use the reference's LA table ([`crate::la`]) where it pays. Left out of dumps when true.
    #[serde(skip_serializing_if = "Clone::clone")]
    pub linear_approximation: bool,
    /// Average [`Self::samples`] jittered subframes while the view is still.
    pub antialiasing: bool,
    pub samples: usize,
    pub selected_palette: usize,
    pub high_precision_position: Option<CBig>,
    /// Can be kept while not in use, so read it through [`Self::active_orbit`].
    #[serde(skip)]
    reference: Option<Reference>,
    #[serde(skip)]
    perturbation_active: bool,
    /// It is the [`Inner::view`] of another.
    #[serde(skip)]
    nested: bool,
    /// For an inner view of a bent minibrot. Its positions are then from the reference's.
    #[serde(skip)]
    map: Option<Arc<Map>>,
    /// For such a view, if they pay.
    #[serde(skip)]
    over_returns: Option<OverReturns>,
}

/// The jumps over returns that a view last had, and the key for which it was decided whether they pay.
#[derive(Clone, Debug)]
struct OverReturns {
    of: Arc<Map>,
    key: JumpKey,
    pays: bool,
    jumps: Option<Arc<Jumps>>,
}

#[derive(Clone, Debug)]
struct Reference {
    orbit: Arc<ReferenceOrbit>,
    /// From the view centre to the reference, in the complex plane.
    offset: (f64, f64),
    search: Option<Search>,
    /// Still used for drawing, but the next update replaces it.
    stale: bool,
    /// May be of an earlier view, so read it through [`PerturbationBasis::jumps`].
    jumps: Option<Arc<Jumps>>,
    /// The view for which [`Mandelbrot::weigh_jumps`] last decided, and whether they pay.
    weighed: Option<(JumpsWeighed, bool)>,
    /// Whether the view had stripes when it was decided if it uses its table.
    striped: bool,
    inner: Option<Inner>,
}

/// Beside a minibrot: see [`crate::ladder`].
#[derive(Clone, Debug)]
pub struct Inner {
    pub ladder: Arc<Ladder>,
    pub view: Box<Mandelbrot>,
    /// [`Ladder::origin`]
    origin: CBig,
}

/// Where a pixel leaves the inner view. `before` is the outer view's iterations up to its last return, or `usize::MAX` if
/// it never leaves. `out` is `None` then, or if the ladder has no rung for it.
struct Left {
    before: usize,
    out: Option<Out>,
}

impl Inner {
    /// `basis` is that of the view around it.
    fn leave(&self, within: &Sampler, basis: &PerturbationBasis, x: f32, y: f32) -> Left {
        let (_, returns, dz) = self.view.sample_carrying::<Dzdc, ()>(within, x, y, &mut ());
        if returns >= self.view.max_iterations {
            return Left {
                before: usize::MAX,
                out: None,
            };
        }
        let before = returns * self.ladder.period as usize;
        let jumps = basis.starts.as_ref().zip(basis.jumps.as_ref());
        let out = jumps.and_then(|(starts, jumps)| {
            let d = (basis.at(x, y), basis.scale_exponent);
            let spread = (starts.spread - 2 * starts.power, basis.jump_limits.landing);
            self.ladder.leave(dz.z(), dz.parts(), d, spread, jumps.key.layout())
        });
        Left {
            before,
            out: out.map(|out| Out {
                n: out.n + before,
                ..out
            }),
        }
    }
}

impl Left {
    /// Where the pixel goes on. Without its jumps it follows the reference all the way, which is slow but exact.
    fn head<'a>(&self, basis: &'a PerturbationBasis, x: f32, y: f32) -> Option<Head<'a>> {
        let head = basis.head(x, y)?;
        let jumping = head.jumping.zip(self.out).map(|(jumping, out)| Jumping {
            out: Some(out),
            ..jumping
        });
        Some(Head { jumping, ..head })
    }
}

#[derive(Clone, Copy, Default)]
struct JumpSample {
    tally: LoopTally,
    /// Whether a pixel ran out of the sample's budget.
    stopped: bool,
    /// [`Mandelbrot::striped_steps`]
    steps: u64,
}

/// What the decision to jump depends on: the table, the zoom's exponent, and whether there are stripes.
type JumpsWeighed = (JumpKey, i32, bool);

/// CPU only. The GPU always iterates every pixel.
#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, Serialize, Deserialize)]
pub enum Rendering {
    Smooth,
    /// Traces and fills the regions that reach the iteration cap. Can miss an escaping channel
    /// thinner than a pixel.
    Fast,
}

#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, Serialize, Deserialize)]
pub enum Coloring {
    Palette,
    LCH,
}

/// How an escaped pixel's smoothed count `μ` becomes a palette coordinate `t`. The shaders use the
/// discriminants.
#[derive(Debug, Clone, Copy, PartialEq, Display, EnumString, Serialize, Deserialize)]
#[repr(u32)]
pub enum Mapping {
    /// `t = (μ / max_iterations)^(exponent / 3)`. Changing the budget recolours the whole frame.
    Budget = 0,
    /// `density` cycles per doubling of `μ + 1`. Independent of the budget.
    Cyclic = 1,
    /// One cycle every `period` iterations. Independent of the budget.
    Linear = 2,
    /// `density` cycles over the pixel's rank among the frame's escapes.
    Histogram = 3,
}

impl Mapping {
    /// Dumps without a mapping predate the setting and were drawn with this one.
    fn budget() -> Self {
        Mapping::Budget
    }
}

/// Above 64 the cycle position runs out of f32 precision.
pub const DENSITY_RANGE: RangeInclusive<f32> = (1.0 / 1024.0)..=64.0;

const DEFAULT_DENSITY: f32 = 1.0;

pub const PERIOD_RANGE: RangeInclusive<u32> = 1..=(MAX_ITERATIONS as u32);

const DEFAULT_PERIOD: u32 = 64;

impl Mandelbrot {
    pub fn set_resolution(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
        self.set_zoom(self.zoom.x);
    }

    /// Sets the half-width, clamped to [`MIN_ZOOM`] and [`MAX_ZOOM`], and the half-height to match
    /// the aspect ratio.
    pub fn set_zoom(&mut self, half_width: f64) {
        let half_width = half_width.clamp(MIN_ZOOM, MAX_ZOOM);
        // An empty view counts as one pixel. With a half-height of zero, no reference would ever be
        // reused.
        let aspect = self.height.max(1) as f64 / self.width.max(1) as f64;
        self.zoom = Vector::new(half_width, half_width * aspect);
    }

    /// `(cos θ, sin θ)` of the view rotation.
    fn rotor(&self) -> (f64, f64) {
        let (sin, cos) = self.rotation.sin_cos();
        (cos, sin)
    }

    /// Turns an offset along the view's axes into one in the complex plane.
    fn view_to_plane(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let (cos, sin) = self.rotor();
        (cos * x - sin * y, sin * x + cos * y)
    }

    fn plane_to_view(&self, (re, im): (f64, f64)) -> (f64, f64) {
        let (cos, sin) = self.rotor();
        (cos * re + sin * im, -sin * re + cos * im)
    }

    /// A pixel grid over the rectangle of half-size `half` about the view centre, as offsets in the
    /// complex plane: the steps along x and y, and the corner of pixel (0, 0). `jitter` is in
    /// pixels.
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

    fn basis_for(&self, half: (f64, f64), viewport_width: f64, viewport_height: f64, jitter: (f64, f64)) -> ViewBasis {
        let [step_x, step_y, corner] = self.frame_for(half, viewport_width, viewport_height, jitter);
        ViewBasis {
            step_x: [flush(step_x.0 as f32), flush(step_x.1 as f32)],
            step_y: [flush(step_y.0 as f32), flush(step_y.1 as f32)],
            origin: [self.position.x + corner.0 as f32, self.position.y + corner.1 as f32],
        }
    }

    pub fn view_basis(&self) -> ViewBasis {
        self.jittered_view_basis(PIXEL_CENTRE)
    }

    /// The starts of [`Self::jittered_view_basis`]'s pixels. `None` with stripes, whose sums need every iteration.
    pub fn jittered_direct_starts(&self, jitter: (f64, f64)) -> Option<DirectStarts> {
        let half = (self.zoom.x, self.zoom.y);
        self.direct_starts_for(half, self.width as f64, self.height as f64, jitter)
    }

    fn direct_starts_for(
        &self,
        half: (f64, f64),
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> Option<DirectStarts> {
        if self.stripes.enabled || half.0.max(half.1) > WIDEST_WITH_STARTS {
            return None;
        }
        let steps = self.frame_for(half, viewport_width, viewport_height, jitter);
        let scale_exponent = scale_exponent_for(half.0.abs().max(half.1.abs()));
        let unscale = float::pow2(-scale_exponent);
        let [step_x, step_y, origin] = steps.map(|(re, im)| [re * unscale, im * unscale]);
        let grid = Grid {
            k0: scale_exponent,
            step_x,
            step_y,
            origin,
            size: (viewport_width as usize, viewport_height as usize),
        };
        let centre = [self.position.x as f64, self.position.y as f64];
        let starts = Shallow::of(centre, self.max_iterations, self.bailout).starts(&grid)?;
        Some(DirectStarts {
            starts,
            step_x: step_x.map(|part| flush(part as f32)),
            step_y: step_y.map(|part| flush(part as f32)),
            scale_exponent,
        })
    }

    pub fn jittered_view_basis(&self, jitter: (f64, f64)) -> ViewBasis {
        let half = (self.zoom.x, self.zoom.y);
        self.basis_for(half, self.width as f64, self.height as f64, jitter)
    }

    pub fn place(&self) -> Place {
        Place {
            centre: self.centre(),
            spacing: self.pixel_spacing(),
            rotation: self.rotation,
            size: (self.width, self.height),
        }
    }

    pub fn pixel_spacing(&self) -> f64 {
        2.0 * self.zoom.x / self.width.max(1) as f64
    }

    /// Samples a square patch of the view on a `grid × grid` lattice to find where to steer the
    /// zoom. `aim`, the previous `focus`, keeps the steering steady. `None` if nothing escapes.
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

        let Depths {
            deep,
            shallow,
            capped,
            tail,
        } = Depths::of(&counts, self.max_iterations)?;
        let flat = capped == 0 && deep - shallow <= 2 + deep / 64;

        let clamped =
            |i: i64, j: i64| j.clamp(0, grid as i64 - 1) as usize * grid + i.clamp(0, grid as i64 - 1) as usize;

        // Variation relative to the local count. Absolute variation would steer into the parabolic
        // point at -0.75, where escape times explode.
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

        // Neighbouring counts are chaotic, so blur the scores.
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

        // Cell centre relative to the view centre, in units of `zoom.x`.
        let offset = |i: usize| (2.0 * (i as f64 + 0.5) / grid as f64 - 1.0) * PROBE_EXTENT;

        // The centroid moves smoothly as the counts change, where the strongest cell would jump
        // around.
        let centroid = |weigh: &dyn Fn(usize, (f64, f64)) -> f64| {
            let (mut weight, mut centroid) = (0.0, (0.0, 0.0));
            for index in 0..grid * grid {
                let at = (offset(index % grid), offset(index / grid));
                let w = weigh(index, at);
                weight += w;
                centroid.0 += w * at.0;
                centroid.1 += w * at.1;
            }
            if weight > 0.0 {
                (centroid.0 / weight, centroid.1 / weight)
            } else {
                aim
            }
        };
        let peak = blurred.iter().copied().fold(0.0, f64::max);
        let focus = if flat {
            // Aim up the slope of the counts, towards the set.
            centroid(&|index, _| (counts[index].saturating_sub(shallow) as f64).powf(PROBE_SHARPNESS))
        } else if peak > 0.0 {
            centroid(&|index, (x, y)| {
                let reach = (x - aim.0).hypot(y - aim.1) / PROBE_PROXIMITY;
                (blurred[index] / peak).powf(PROBE_SHARPNESS) * (-0.5 * reach * reach).exp()
            })
        } else {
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

    pub fn centre(&self) -> CBig {
        self.high_precision_position.clone().unwrap_or_else(|| {
            let precision = required_precision_bits(self.zoom.x);
            complex_from_f64(self.position.x as f64, self.position.y as f64, precision)
        })
    }

    /// Sets both the high-precision and the f32 centre, clamped to [`MAX_ZOOM`].
    pub fn set_centre(&mut self, centre: CBig) {
        let [x, y] = to_f64_parts(&centre);
        let (re, im) = (fence(x), fence(y));
        self.position = Vector::new(re as f32, im as f32);
        self.high_precision_position = Some(if (re, im) == (x, y) {
            centre
        } else {
            complex_from_f64(re, im, centre.precision())
        });
    }

    /// Moves the centre by an offset in the complex plane. Ignores offsets that are not finite.
    fn translate(&mut self, (re, im): (f64, f64)) {
        if !(re.is_finite() && im.is_finite()) {
            return;
        }
        self.update_high_precision_position();
        match self.high_precision_position.take() {
            Some(hp) => {
                let by = complex_from_f64(re, im, hp.precision());
                self.set_centre(hp + by);
            }
            None => {
                self.position = Vector::new(
                    fence(self.position.x as f64 + re) as f32,
                    fence(self.position.y as f64 + im) as f32,
                );
            }
        }
    }

    /// Zooms about the point at `offset` from the view centre, given along the view's axes. Ignores
    /// factors that are not positive.
    pub fn zoom_toward_offset(&mut self, offset: (f64, f64), factor: f64) {
        if factor.is_nan() || factor <= 0.0 {
            return;
        }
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

    /// `(0, 0)` is the viewport's top-left corner.
    pub fn zoom_toward(&mut self, frac_x: f64, frac_y: f64, factor: f64) {
        let offset = ((2.0 * frac_x - 1.0) * self.zoom.x, (2.0 * frac_y - 1.0) * self.zoom.y);
        self.zoom_toward_offset(offset, factor);
    }

    /// The iteration cap for this view. `probe` is the caller's sample of it, if any. Small changes
    /// are ignored, because each one costs a reference orbit rebuild.
    pub fn suggested_max_iterations(&self, probe: Option<&ViewProbe>) -> usize {
        let spacing = self.pixel_spacing();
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
        let shown = probe.map(|p| with_margin(p.deep));
        let needed = match verdict {
            DetailIterations::Sufficient(n) | DetailIterations::Escaped(n) => with_margin(n),
            // This is an extrapolation, and near a parabolic point it keeps growing. Limit it by
            // how late the samples escape.
            DetailIterations::Truncated(n) => {
                let estimate = with_margin(n);
                match shown {
                    Some(shown) => estimate.min(shown.saturating_mul(DETAIL_MARGIN).max(current)),
                    None => estimate,
                }
            }
            // The view is inside the set.
            DetailIterations::Bounded => return current,
        };
        // The criterion follows a single orbit. If many samples escape near the cap, the budget has
        // to grow anyway.
        let kept = probe
            .map_or(0, |p| p.tail.saturating_mul(2))
            .min(needed.saturating_mul(PROBE_REACH));
        // With no sample at the cap, a larger budget would show nothing new.
        let floor = if probe.is_some_and(|p| p.capped > 0.0) { kept } else { 0 };
        let needed = if floor > current {
            needed.max(current.saturating_mul(2).min(floor))
        } else {
            needed
        }
        .clamp(64, MAX_ITERATIONS);

        if needed > current.saturating_add(current / BUDGET_DEADBAND) {
            // Limits the damage of one bad estimate. `max(64)` lets a budget of zero grow.
            needed.min(current.saturating_mul(4).max(64))
        } else if needed * 4 < current {
            // Shrink only when far above what is needed, because the criterion can jump fivefold
            // between references. Below `kept` the budget would oscillate.
            needed.max(kept).min(current)
        } else {
            current
        }
    }

    /// Upper bound on `|δc|` in the view, for a reference at `offset` from its centre.
    pub fn max_delta(&self, offset: (f64, f64)) -> f64 {
        offset.0.hypot(offset.1) + self.zoom.x.hypot(self.zoom.y)
    }

    pub fn active_orbit(&self) -> Option<&Arc<ReferenceOrbit>> {
        self.reference
            .as_ref()
            .filter(|_| self.perturbation_active)
            .map(|reference| &reference.orbit)
    }

    /// The LA table, if this view uses it. It has no constants for stripes.
    pub fn linear_table(&self) -> Option<&LaTable> {
        self.active_orbit()
            .filter(|_| self.linear_approximation && !self.stripes.enabled)?
            .paying_rows()
    }

    pub fn perturbation_active(&self) -> bool {
        self.perturbation_active
    }

    pub fn reference_offset(&self) -> (f64, f64) {
        self.reference.as_ref().map_or((0.0, 0.0), |reference| reference.offset)
    }

    fn sampler_for(
        &self,
        half: (f64, f64),
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> Sampler<'_> {
        if let Some(orbit) = self.active_orbit()
            && let Some(inner) = self.inner()
        {
            let basis = self.perturbation_basis_for(half, viewport_width, viewport_height, jitter);
            if basis.jumps.is_some() {
                // Exactly the inner view's own for a whole frame, as the GPU has it.
                let (own, part) = (inner.view.zoom, (half.0 / self.zoom.x, half.1 / self.zoom.y));
                let half = (own.x * part.0, own.y * part.1);
                let within = inner.view.sampler_for(half, viewport_width, viewport_height, jitter);
                return Sampler::Nested(inner, Box::new(within), orbit, basis);
            }
        }
        if let Some(map) = &self.map {
            let places = self.places_for(map, half, viewport_width, viewport_height, jitter);
            return Sampler::Returning(places, map);
        }
        match self.active_orbit() {
            Some(orbit) => Sampler::Perturbed(
                orbit,
                self.perturbation_basis_for(half, viewport_width, viewport_height, jitter),
                self.linear_table(),
            ),
            None => Sampler::Direct(
                self.basis_for(half, viewport_width, viewport_height, jitter),
                self.direct_starts_for(half, viewport_width, viewport_height, jitter),
            ),
        }
    }

    fn places_for(
        &self,
        map: &Map,
        half: (f64, f64),
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> Places {
        let [step_x, step_y, corner] = self.frame_for(half, viewport_width, viewport_height, jitter);
        let [x, y] = self.centre_f64().unwrap_or_default();
        let grid = Grid::of(
            [step_x, step_y, (x + corner.0, y + corner.1)],
            half,
            viewport_width,
            viewport_height,
        );
        let radius = half.0.hypot(half.1);
        let over_returns = self.over_returns.as_ref().filter(|over| over.pays);
        let jumps = over_returns.and_then(|over| over.jumps.as_ref());
        let jumps = jumps.filter(|jumps| map.jumps_serve(jumps, [x, y], radius));
        Places::of(map, &grid, self.max_iterations, jumps)
    }

    pub fn map(&self) -> Option<&Arc<Map>> {
        self.map.as_ref()
    }

    /// The [`Map`] of an inner view that has one, and its pixels.
    pub fn returns(&self, jitter: (f64, f64)) -> Option<(&Arc<Map>, Places)> {
        let (width, height) = (self.width as f64, self.height as f64);
        let map = self.map.as_ref()?;
        Some((
            map,
            self.places_for(map, (self.zoom.x, self.zoom.y), width, height, jitter),
        ))
    }

    fn frame_sampler(&self, jitter: (f64, f64)) -> Sampler<'_> {
        let (width, height) = (self.width as f64, self.height as f64);
        self.sampler_for((self.zoom.x, self.zoom.y), width, height, jitter)
    }

    /// Returns `(|z|², iterations)`.
    #[inline]
    fn sample(&self, sampler: &Sampler, x: f32, y: f32) -> (f32, usize) {
        let (norm_sq, iterations, ()) = self.sample_carrying::<(), ()>(sampler, x, y, &mut ());
        (norm_sq, iterations)
    }

    /// Iterates these pixels in any order. False if the view or what it tracks needs them one by one.
    fn sample_many<D: Track, S: Stripe>(
        &self,
        sampler: &Sampler,
        indices: std::ops::Range<usize>,
        patience: Patience,
        mut done: impl FnMut(usize, Found),
    ) -> bool {
        if D::ON || S::ON {
            return false;
        }
        match sampler {
            Sampler::Direct(basis, starts) => {
                let mut points = Vec::with_capacity(indices.len());
                for index in indices {
                    let (x, y) = pixel_centre(index, self.width);
                    let c = basis.at(x, y);
                    if Self::is_interior(&c) {
                        done(index, Found::Inside);
                        continue;
                    }
                    let start = starts
                        .as_ref()
                        .map_or_else(DirectStart::default, |starts| starts.at::<()>(x, y));
                    points.push(Point {
                        index,
                        c: [c.re, c.im],
                        z: start.z,
                        iterations: start.iterations,
                    });
                }
                lanes::iterate(
                    points.into_iter(),
                    self.max_iterations,
                    self.bailout,
                    patience.steps,
                    done,
                );
            }
            Sampler::Perturbed(_, basis, None) if basis.jumps.is_some() => {
                let table = basis.jumps.as_ref().expect("just seen");
                let pixels = indices.map(|index| {
                    let (x, y) = pixel_centre(index, self.width);
                    let head = basis.head(x, y).expect("a view that jumps has every start");
                    let jumping = head.jumping.expect("the view's");
                    Pixel {
                        index,
                        u: head.u,
                        off: off_of((basis.at(x, y), basis.scale_exponent), basis.jump_offset),
                        jumping,
                    }
                });
                let (limits, cap) = (basis.jump_limits, self.max_iterations);
                jump_lanes::run(
                    table,
                    pixels,
                    limits,
                    cap,
                    self.bailout,
                    patience.jumps,
                    |index, found| {
                        let found = found.unwrap_or_else(|| {
                            let (x, y) = pixel_centre(index, self.width);
                            match self.sample(sampler, x, y) {
                                (norm_sq, n) if n < cap => Found::Escaped(norm_sq, n),
                                _ => Found::Inside,
                            }
                        });
                        done(index, found);
                    },
                );
            }
            _ => return false,
        }
        true
    }

    /// Also tracks `∂z/∂c` if `D` does, and adds the pixel's stripes to `stripes`.
    #[inline]
    pub(crate) fn sample_carrying<D: Track, S: Stripe>(
        &self,
        sampler: &Sampler,
        x: f32,
        y: f32,
        stripes: &mut S,
    ) -> (f32, usize, D) {
        match sampler {
            Sampler::Direct(basis, starts) => {
                let start = || {
                    starts
                        .as_ref()
                        .map_or_else(DirectStart::default, |starts| starts.at::<D>(x, y))
                };
                let (z, iterations, dz) = self.iterate_with::<D, S>(&basis.at(x, y), start, stripes);
                (norm_sq(z.re, z.im), iterations, dz)
            }
            Sampler::Returning(places, map) => {
                let mut dz = Dzdc::default();
                let (norm_sq, returns) = map.iterate(places, x, y, self.max_iterations, &mut dz);
                (norm_sq, returns, D::of(dz))
            }
            Sampler::Nested(inner, within, orbit, basis) => {
                let mut dz = D::default();
                let left = inner.leave(within, basis, x, y);
                if left.before >= self.max_iterations {
                    return (0.0, self.max_iterations, dz);
                }
                let (norm_sq, iterations) = iterate_carrying(
                    orbit,
                    basis.at(x, y),
                    basis.scale_exponent,
                    self.max_iterations,
                    self.bailout,
                    &mut (),
                    (&mut dz, stripes),
                    (),
                    left.head(basis, x, y),
                );
                (norm_sq, iterations, dz)
            }
            Sampler::Perturbed(orbit, basis, rows) => {
                let mut dz = D::default();
                let (d, k, start) = (basis.at(x, y), basis.scale_exponent, basis.head(x, y));
                // `S::ON` tells the compiler that stripes never use rows.
                let (norm_sq, iterations) = if let Some(table) = rows.filter(|_| !S::ON) {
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

    fn stripe_frame(&self) -> Option<StripeFrame> {
        let setup = self.stripes.setup(self.bailout)?;
        let table = self.active_orbit().map(|orbit| orbit.stripe_table(&setup));
        Some(StripeFrame { setup, table })
    }

    pub fn stripe_table(&self) -> Option<Arc<StripeTable>> {
        self.stripe_frame()?.table
    }

    #[inline]
    pub(crate) fn position<S: Stripe>(&self, norm_sq: f32, iterations: usize, stripes: &S) -> f32 {
        let t = self.palette_position(norm_sq, iterations);
        if S::ON {
            stripes::blend(self.stripes.blend, stripes.average(norm_sq), t, self.wraps())
        } else {
            t
        }
    }

    pub fn shading_params(&self) -> ShadingParams {
        self.shading.params(self.rotation, self.pixel_spacing())
    }

    /// `(|z|², iterations)` for every pixel, with `iterations == max_iterations` if it never
    /// escaped.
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

    /// Iterates every pixel without colouring. [`Self::colour_escapes`] turns this into exactly
    /// what a Smooth [`Self::render`] draws.
    pub fn escape_frame(&self) -> EscapeFrame {
        self.escape_frame_cancellable(PIXEL_CENTRE, None)
            .expect("nothing cancels it")
    }

    fn escape_frame_cancellable(&self, jitter: (f64, f64), cancel: Option<&Cancel>) -> Result<EscapeFrame, Cancelled> {
        match self.stripe_frame() {
            None => self.escapes_carrying(jitter, (), cancel),
            Some(frame) => self.escapes_carrying(jitter, frame.start(), cancel),
        }
    }

    fn escapes_carrying<S: Stripe>(
        &self,
        jitter: (f64, f64),
        start: S,
        cancel: Option<&Cancel>,
    ) -> Result<EscapeFrame, Cancelled> {
        if self.shading.active() {
            self.escapes::<Dzdc, S>(jitter, start, cancel)
        } else {
            self.escapes::<(), S>(jitter, start, cancel)
        }
    }

    fn escapes<D: Track, S: Stripe>(
        &self,
        jitter: (f64, f64),
        start: S,
        cancel: Option<&Cancel>,
    ) -> Result<EscapeFrame, Cancelled> {
        let sampler = self.frame_sampler(jitter);
        let shading = self.shading_params();
        let pixel = |index: usize| {
            let (x, y) = pixel_centre(index, self.width);
            let mut stripes = start;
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
        let pixels = self.width * self.height;
        let carries = D::ON || S::ON;
        let mut escape = vec![[0; 2]; pixels];
        let mut extra = vec![[0; 4]; if carries { pixels } else { 0 }];
        let mut extras: Vec<&mut [[u32; 4]]> = extra.chunks_mut(RUN).collect();
        extras.resize_with(pixels.div_ceil(RUN), Default::default);
        escape
            .par_chunks_mut(RUN)
            .zip(extras)
            .enumerate()
            .try_for_each(|(block, (escape, extra))| {
                check(cancel)?;
                let first = block * RUN;
                let indices = first..first + escape.len();
                let several = self.sample_many::<D, S>(&sampler, indices, Patience::ENDLESS, |index, found| {
                    escape[index - first] = match found {
                        Found::Escaped(norm_sq, iterations) => [iterations as u32, norm_sq.to_bits()],
                        _ => [NOT_ESCAPED, 0],
                    };
                });
                if several {
                    return Ok(());
                }
                for (offset, escape) in escape.iter_mut().enumerate() {
                    let beside;
                    (*escape, beside) = pixel(block * RUN + offset);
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

    /// Colours `frame` into RGBA `pixels`. [`Mapping::Histogram`] ranks by the frame's own table.
    pub fn colour_escapes(&self, frame: &EscapeFrame, pixels: &mut [u8]) {
        let table = (self.mapping == Mapping::Histogram)
            .then(|| Quantiles::of(&Bins::of(frame)))
            .flatten();
        self.colour_escapes_with(frame, table.as_ref(), pixels)
    }

    pub fn colour_escapes_with(&self, frame: &EscapeFrame, table: Option<&Quantiles>, pixels: &mut [u8]) {
        assert_eq!(pixels.len(), frame.escape.len() * 4, "four bytes a pixel");
        assert_eq!(frame.width, self.width, "a frame of this view");
        let lut = self.smooth_lut();
        let shading = self.shading_params();
        let chunk = frame.width.max(1);
        pixels.par_chunks_mut(chunk * 4).enumerate().for_each(|(row, pixels)| {
            for (offset, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let index = row * chunk + offset;
                let extra = frame.extra.as_ref().map_or([0; 4], |extra| extra[index]);
                *pixel = self.colour_escape(&lut, &shading, table, frame.escape[index], extra);
            }
        })
    }

    /// Must match `fs_colour` in `colour.wgsl`.
    fn colour_escape(
        &self,
        lut: &[[f32; 4]],
        shading: &ShadingParams,
        table: Option<&Quantiles>,
        [iterations, norm_sq]: [u32; 2],
        extra: [u32; 4],
    ) -> [u8; 4] {
        if iterations == NOT_ESCAPED {
            return INSIDE;
        }
        let norm_sq = f32::from_bits(norm_sq);
        let mut t = self.palette_position_in(norm_sq, iterations as usize, table);
        if self.stripes.enabled {
            t = stripes::blend(self.stripes.blend, f32::from_bits(extra[0]), t, self.wraps());
        }
        if shading.mode != 0 {
            let colour = Self::lut_colour(lut, t);
            let normal = [f32::from_bits(extra[2]), f32::from_bits(extra[3])];
            Self::encode(shading.apply_escape(colour, f32::from_bits(extra[1]), normal))
        } else {
            Self::sample_lut(lut, t)
        }
    }

    /// Draws RGBA rows into `pixels`, which must be exactly `width × height × 4` bytes.
    pub fn render(&self, pixels: &mut [u8]) {
        self.render_jittered(pixels, PIXEL_CENTRE)
    }

    pub fn render_jittered(&self, pixels: &mut [u8], jitter: (f64, f64)) {
        self.render_cancellable(pixels, jitter, None)
            .expect("nothing cancels it")
    }

    /// Stops soon after `cancel` is set, leaving `pixels` partly drawn.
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
        // Ranking needs every escape first, and the regions Fast fills could hide some.
        if self.mapping == Mapping::Histogram {
            self.colour_escapes(&self.escape_frame_cancellable(jitter, cancel)?, pixels);
            return Ok(());
        }
        match self.stripe_frame() {
            None => self.render_carrying(pixels, jitter, (), cancel),
            Some(frame) => self.render_carrying(pixels, jitter, frame.start(), cancel),
        }
    }

    fn render_carrying<S: Stripe>(
        &self,
        pixels: &mut [u8],
        jitter: (f64, f64),
        start: S,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        match (self.rendering, self.shading.active()) {
            (Rendering::Fast, false) => self.render_fast::<(), S>(pixels, jitter, start, cancel),
            (Rendering::Fast, true) => self.render_fast::<Dzdc, S>(pixels, jitter, start, cancel),
            (Rendering::Smooth, false) => self.render_smooth::<(), S>(pixels, jitter, start, cancel),
            (Rendering::Smooth, true) => self.render_smooth::<Dzdc, S>(pixels, jitter, start, cancel),
        }
    }

    /// The palette in linear light at [`COLORING_LUT_SIZE`] evenly spaced `t`, which the shaders
    /// read too. Reversed entry by entry, because evaluating at `1 - t` would round differently.
    pub fn build_smooth_lut(&self) -> Vec<[f32; 4]> {
        let mut lut: Vec<_> = (0..COLORING_LUT_SIZE)
            .into_par_iter()
            .map(|i| {
                self.palette_color(i as f32 / (COLORING_LUT_SIZE - 1) as f32)
                    .to_linear_rgba()
            })
            .collect();
        if self.reverse {
            lut.reverse();
        }
        lut
    }

    pub fn lut_key(&self) -> LutKey {
        LutKey {
            coloring: self.coloring,
            palette: self.selected_palette,
            reverse: self.reverse,
        }
    }

    /// [`Self::build_smooth_lut`], with the last table cached.
    pub fn smooth_lut(&self) -> Arc<[[f32; 4]]> {
        type Kept = Option<(LutKey, Arc<[[f32; 4]]>)>;
        static LAST: std::sync::Mutex<Kept> = std::sync::Mutex::new(None);
        let key = self.lut_key();
        let last = || unless_taken(&LAST);
        if let Some((kept, lut)) = last().as_deref().and_then(Option::as_ref)
            && *kept == key
        {
            return lut.clone();
        }
        let lut: Arc<[[f32; 4]]> = self.build_smooth_lut().into();
        if let Some(mut last) = last() {
            *last = Some((key, lut.clone()));
        }
        lut
    }

    /// The sRGB colour at `t`, interpolated in linear light. Must match `sample_palette` in
    /// `colour.wgsl` bit for bit.
    pub fn sample_lut(lut: &[[f32; 4]], t: f32) -> [u8; 4] {
        Self::encode(Self::lut_colour(lut, t))
    }

    /// [`Self::sample_lut`] before encoding. Must match `palette_colour` in `colour.wgsl` bit for
    /// bit.
    fn lut_colour(lut: &[[f32; 4]], t: f32) -> [f32; 4] {
        let max_index = (lut.len() - 1) as f32;
        // Not `clamp`, which lets NaN through and gives a transparent pixel.
        let pos = (t * max_index).max(0.0).min(max_index);
        let index = (pos as usize).min(lut.len() - 2);
        let along = pos - index as f32;
        let (c0, c1) = (lut[index], lut[index + 1]);
        let blend = |channel: usize| fma(along, c1[channel] - c0[channel], c0[channel]);
        [blend(0), blend(1), blend(2), blend(3)]
    }

    /// Must match `encode_colour` in `colour.wgsl`.
    fn encode(colour: [f32; 4]) -> [u8; 4] {
        [
            linear_to_srgb(colour[0]),
            linear_to_srgb(colour[1]),
            linear_to_srgb(colour[2]),
            (colour[3] * 255.0 + 0.5) as u8,
        ]
    }

    fn render_smooth<D: Track, S: Stripe>(
        &self,
        pixels: &mut [u8],
        jitter: (f64, f64),
        start: S,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        let sampler = self.frame_sampler(jitter);
        let lut = self.smooth_lut();
        let shading = self.shading_params();

        // Not `by_uniform_blocks`: it waits for each block to finish, and one slow pixel leaves the
        // other threads idle.
        pixels
            .par_chunks_mut(RUN * 4)
            .enumerate()
            .try_for_each(|(block, pixels)| {
                check(cancel)?;
                let pixels = pixels.as_chunks_mut::<4>().0;
                let first = block * RUN;
                let several = self.sample_many::<D, S>(
                    &sampler,
                    first..first + pixels.len(),
                    Patience::ENDLESS,
                    |index, found| {
                        let (norm_sq, iterations) = found.counted(self.max_iterations);
                        pixels[index - first] = self.shade(&lut, &shading, norm_sq, iterations, None, &start);
                    },
                );
                if several {
                    return Ok(());
                }
                for (offset, pixel) in pixels.iter_mut().enumerate() {
                    let (x, y) = pixel_centre(block * RUN + offset, self.width);
                    let mut stripes = start;
                    let (norm_sq, iterations, dz) = self.sample_carrying::<D, S>(&sampler, x, y, &mut stripes);
                    *pixel = self.shade(&lut, &shading, norm_sq, iterations, dz.dzdc(), &stripes);
                }
                Ok(())
            })
    }

    fn render_fast<D: Track, S: Stripe>(
        &self,
        pixels: &mut [u8],
        jitter: (f64, f64),
        start: S,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        match bytemuck::try_cast_slice_mut(pixels) {
            Ok(frame) => self.draw_fast::<D, S>(frame, jitter, start, cancel),
            Err(_) => {
                let mut frame = vec![UNSET; pixels.len() / 4];
                self.draw_fast::<D, S>(&mut frame, jitter, start, cancel)?;
                pixels.copy_from_slice(bytemuck::cast_slice(&frame));
                Ok(())
            }
        }
    }

    /// `frame` holds one RGBA pixel per word. With `D` on, [`Self::trace`] has already shaded the
    /// escaped pixels, because `∂z/∂c` only exists while iterating.
    fn draw_fast<D: Track, S: Stripe>(
        &self,
        frame: &mut [u32],
        jitter: (f64, f64),
        start: S,
        cancel: Option<&Cancel>,
    ) -> Result<(), Cancelled> {
        let lut = self.smooth_lut();
        let shaded = Shaded {
            lut: &lut,
            params: self.shading_params(),
        };
        self.trace::<D, S>(frame, jitter, &shaded, start, cancel)?;
        let inside = u32::from_ne_bytes(INSIDE);
        frame.par_chunks_mut(self.width.max(1)).for_each(|row| {
            for pixel in row {
                debug_assert!(
                    *pixel != UNSET && *pixel != ESCAPED,
                    "the tracing left a pixel unplaced"
                );
                *pixel = match *pixel {
                    CAPPED => inside,
                    colour if D::ON => opaque(colour),
                    position => u32::from_ne_bytes(Self::sample_lut(&lut, f32::from_bits(position))),
                };
            }
        });
        Ok(())
    }

    /// Fills `frame` as far as pixels can be iterated side by side, and returns how many it finished. It leaves those that
    /// take far longer than most [`UNSET`], as they are probably inside. `None` if the view needs them one by one.
    fn sketch<D: Track, S: Stripe>(
        &self,
        sampler: &Sampler,
        frame: &mut [u32],
        cancel: Option<&Cancel>,
    ) -> Result<Option<usize>, Cancelled> {
        let patience = Patience {
            // Tracing goes one by one, so it has to save a lot.
            steps: match self.max_iterations <= 4 * LATE_STEPS {
                true => usize::MAX,
                false => LATE_STEPS,
            },
            jumps: match sampler {
                Sampler::Perturbed(_, basis, _) if basis.jumps.is_some() => {
                    let tally = self.sample_jumps(basis).tally;
                    LATE_JUMPS * (1 + tally.jumps / tally.pixels.max(1)) as u32
                }
                _ => 0,
            },
        };
        frame
            .par_chunks_mut(RUN)
            .enumerate()
            .map(|(block, frame)| {
                check(cancel)?;
                let (first, mut finished) = (block * RUN, 0);
                let indices = first..first + frame.len();
                let several = self.sample_many::<D, S>(sampler, indices, patience, |index, found| {
                    frame[index - first] = match found {
                        Found::Escaped(norm_sq, n) => position_bits(self.palette_position(norm_sq, n)),
                        Found::Inside => CAPPED,
                        Found::Late => UNSET,
                    };
                    finished += (found != Found::Late) as usize;
                });
                Ok(several.then_some(finished))
            })
            .try_reduce(|| Some(0), |a, b| Ok(a.zip(b).map(|(a, b)| a + b)))
    }

    /// Fills `frame` with [`CAPPED`] and palette positions (or, with `D` on, shaded colours), and
    /// returns how many pixels were iterated.
    fn trace<D: Track, S: Stripe>(
        &self,
        frame: &mut [u32],
        jitter: (f64, f64),
        shaded: &Shaded,
        start: S,
        cancel: Option<&Cancel>,
    ) -> Result<usize, Cancelled> {
        let (width, height) = (self.width, self.height);
        let sampler = self.frame_sampler(jitter);

        // The last pixel of one tile is the first of the next.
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
        let known = self.sketch::<D, S>(&sampler, frame, cancel)?;
        let frame = AtomicU32::from_mut_slice(frame);
        // Tiles read their shared edges, so clear all of them first. Each tile clears its own
        // interior.
        if known.is_none() {
            tiles.par_iter().for_each(|tile| {
                tile.edge(width)
                    .for_each(|index| frame[index].store(UNSET, Ordering::Relaxed))
            });
        }
        tiles
            .par_iter()
            .map(|&tile| {
                check(cancel)?;
                let scanner = BoundaryScanner::<D, S>::new(self, &sampler, frame, shaded, start, tile);
                Ok(scanner.run(known.is_some()))
            })
            .try_reduce(|| 0, |a, b| Ok(a + b))
            .map(|traced| traced + known.unwrap_or(0))
    }

    /// Main cardioid or period-2 disc. Must match `mandelbrot.wgsl`, including the fused
    /// operations.
    #[inline]
    fn is_interior(c: &Complex32) -> bool {
        let im2 = c.im * c.im;
        let x = c.re - 0.25;
        let q = fma(x, x, im2);
        let p2 = c.re + 1.0;
        q * (q + x) < 0.25 * im2 || fma(p2, p2, im2) < 0.0625
    }

    #[inline]
    fn iterate_with<D: Track, S: Stripe>(
        &self,
        c: &Complex32,
        start: impl FnOnce() -> DirectStart,
        stripes: &mut S,
    ) -> (Complex32, usize, D) {
        if Self::is_interior(c) {
            (Complex32::ZERO, self.max_iterations, D::default())
        } else {
            self.iterate_inner::<D, S>(c, start(), stripes)
        }
    }

    /// Must match the loop in `mandelbrot.wgsl` operation for operation. `(re - im)(re + im)`
    /// because `re² - im²` loses precision to cancellation.
    fn iterate_inner<D: Track, S: Stripe>(
        &self,
        c: &Complex32,
        start: DirectStart,
        stripes: &mut S,
    ) -> (Complex32, usize, D) {
        let mut z = Complex32::new(start.z[0], start.z[1]);
        let mut iterations = start.iterations;
        let mut old: Complex32 = Complex32::ZERO;
        let mut period = 0;
        let mut dz = D::default();
        if D::ON && iterations > 0 {
            dz.start(start.slope, start.exponent);
        }
        while norm_sq(z.re, z.im) <= self.bailout && iterations < self.max_iterations {
            // ∂z/∂c ← 2·z·∂z/∂c + 1, using the z before the step.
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
            if period > CYCLE_CHECK {
                period = 0;
                old = z;
            }
        }
        if D::ON {
            dz.at([z.re, z.im]);
        }
        (z, iterations, dz)
    }

    pub fn pan(&mut self, screen_dx: f64, screen_dy: f64) {
        let (re, im) = self.view_to_plane((
            screen_dx * 2.0 * self.zoom.x / self.width.max(1) as f64,
            screen_dy * 2.0 * self.zoom.y / self.height.max(1) as f64,
        ));
        self.translate((-re, -im));
    }

    pub fn reset_view(&mut self) {
        let defaults = Self::default();
        self.position = defaults.position;
        self.rotation = defaults.rotation;
        self.set_zoom(defaults.zoom.x);
        self.high_precision_position = None;
        self.reference = None;
        self.perturbation_active = false;
    }

    /// Copies `leader`'s view and iteration cap, but keeps this state's aspect ratio and reference.
    pub fn follow(&mut self, leader: &Mandelbrot) {
        self.position = leader.position;
        self.high_precision_position = leader.high_precision_position.clone();
        self.rotation = leader.rotation;
        self.max_iterations = leader.max_iterations;
        self.set_zoom(leader.zoom.x);
    }

    /// Sets the reference. The next [`Self::update_perturbation_state`] replaces it if it does not
    /// suit this view.
    pub fn offer_reference(&mut self, orbit: &Arc<ReferenceOrbit>) {
        self.take_up(orbit.clone(), None, None);
    }

    fn take_up(&mut self, orbit: Arc<ReferenceOrbit>, search: Option<Search>, jumps: Option<Arc<Jumps>>) {
        self.reference = Some(Reference {
            offset: self.offset_of(&orbit.center),
            orbit,
            search,
            stale: false,
            jumps,
            weighed: None,
            striped: false,
            inner: None,
        });
    }

    /// Zero until the centre is held in high precision.
    fn offset_of(&self, point: &CBig) -> (f64, f64) {
        self.high_precision_position
            .as_ref()
            .map_or((0.0, 0.0), |hp| offset_from(hp, point))
    }

    /// Forces perturbation around the view's own centre at any depth, until the next
    /// [`Self::update_perturbation_state`]. For tools that compare the two paths.
    pub fn perturb_about_centre(&mut self) {
        let centre = self.centre();
        let max_delta = self.max_delta((0.0, 0.0));
        let orbit = compute_reference_orbit(&centre, self.max_iterations, self.bailout, max_delta);
        self.high_precision_position = Some(centre);
        self.offer_reference(&Arc::new(orbit));
        self.perturbation_active = true;
    }

    /// For [`Self::adopt_reference`] on another copy of this view.
    pub fn reference_update(&self) -> Option<ReferenceUpdate> {
        let reference = self.reference.clone().filter(|_| self.perturbation_active);
        reference.map(ReferenceUpdate)
    }

    /// As [`Self::offer_reference`], but keeps the search, so that a later budget rise can extend
    /// the orbit.
    pub fn adopt_reference(&mut self, update: ReferenceUpdate) {
        let reference = update.0;
        self.reference = Some(Reference {
            offset: self.offset_of(&reference.orbit.center),
            stale: false,
            ..reference
        });
    }

    /// The palette coordinate `t` of an escaped pixel. [`Mapping::Linear`] handles the fraction
    /// separately, because a large `μ` in f32 loses it.
    pub fn palette_position(&self, norm_sq: f32, iterations: usize) -> f32 {
        self.palette_position_in(norm_sq, iterations, None)
    }

    fn palette_position_in(&self, norm_sq: f32, iterations: usize, table: Option<&Quantiles>) -> f32 {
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

    /// `μ = n + 1 - log2(log2 |z|)`. Must match `smoothed_count` in `common.wgsl`.
    pub(crate) fn smoothed(norm_sq: f32, iterations: usize) -> f32 {
        // A negative count would reach `pow` as a negative base.
        f32::max((iterations + 1) as f32 - float::escape_fraction(norm_sq), 0.0)
    }

    /// Maps a cyclic mapping's unbounded position onto the table. Must match `cycle` in
    /// `colour.wgsl`.
    pub fn cycle(&self, x: f32) -> f32 {
        if self.wraps() { wrap(x) } else { fold(x) }
    }

    /// Whether the palette's end meets its start.
    pub fn wraps(&self) -> bool {
        self.ramp().cyclic
    }

    fn ramp(&self) -> &'static Palette {
        match self.coloring {
            Coloring::Palette => &palette::all()[self.selected_palette],
            Coloring::LCH => palette::lch(),
        }
    }

    /// For the shaders, whose own division is not correctly rounded.
    fn inverse_period(&self) -> f32 {
        1.0 / self.period as f32
    }

    /// `PaletteMap` in `colour.wgsl`, padded to a multiple of 16 bytes.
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

    pub(crate) fn shade<S: Stripe>(
        &self,
        lut: &[[f32; 4]],
        shading: &ShadingParams,
        norm_sq: f32,
        iterations: usize,
        dz: Option<&Dzdc>,
        stripes: &S,
    ) -> [u8; 4] {
        if iterations >= self.max_iterations {
            return INSIDE;
        }
        let colour = Self::lut_colour(lut, self.position(norm_sq, iterations, stripes));
        Self::encode(match dz {
            Some(dz) => shading.apply(colour, norm_sq, dz),
            None => colour,
        })
    }

    /// For the shaders, whose own division is not correctly rounded.
    pub fn inverse_max_iterations(&self) -> f32 {
        1.0 / self.max_iterations as f32
    }

    /// The palette at `t`, gamut-mapped to sRGB.
    pub fn palette_color(&self, t: f32) -> Color {
        self.ramp().color(t)
    }

    pub fn preview(&self) -> Vec<[u8; 4]> {
        let mut preview = self.ramp().preview().to_vec();
        if self.reverse {
            preview.reverse();
        }
        preview
    }

    pub fn advance_phase(&mut self, cycles: f32) {
        self.phase = turned(self.phase + cycles, 1.0);
    }

    /// The palette at `t` before gamut mapping, so possibly outside sRGB.
    pub fn ramp_color(&self, t: f32) -> Color {
        self.ramp().at(t)
    }
}

impl Mandelbrot {
    /// Makes the next [`Self::update_perturbation_state`] search again, after changes such as
    /// rotation, which leave the reference valid but badly placed. Until then the view still draws
    /// with it.
    pub fn replace_reference(&mut self) {
        if let Some(reference) = &mut self.reference {
            reference.stale = true;
        }
    }

    /// Switches perturbation on or off with depth, and keeps or replaces the reference. Cheap when
    /// nothing changed.
    pub fn update_perturbation_state(&mut self) {
        self.update_perturbation_state_cancellable(None)
            .expect("nothing cancels it")
    }

    /// If cancelled, the view is left half updated and must be updated again before drawing.
    pub fn update_perturbation_state_cancellable(&mut self, cancel: Option<&Cancel>) -> Result<(), Cancelled> {
        check(cancel)?;
        if !self.update_high_precision_position() {
            // Keep the high-precision centre for zooming back in.
            self.perturbation_active = false;
            self.update_over_returns(true);
            return Ok(());
        }

        match self.measure_reference() {
            Upkeep::None => {}
            Upkeep::Table(max_delta) => self.make_table(max_delta),
            Upkeep::Replace => {
                if !self.extend_reference(cancel)? {
                    self.find_and_compute_reference(cancel)?;
                }
            }
        }
        if let Some(key) = self.jumps_due() {
            self.reference_mut().jumps = Some(Jumps::of(&key));
        }
        self.perturbation_active = true;
        self.follow_inner(Mandelbrot::update_perturbation_state);
        self.weigh_jumps();
        // If the view no longer jumps, it needs its table back.
        if let Upkeep::Table(max_delta) = self.measure_reference() {
            self.make_table(max_delta);
        }
        Ok(())
    }

    /// Brings the jumps over returns in step with the view. Returns whether they are still to be made, unless it may
    /// `make` them.
    fn update_over_returns(&mut self, make: bool) -> bool {
        let radius = self.zoom.x.hypot(self.zoom.y);
        let tau = self.centre_f64().unwrap_or_default();
        let Some((map, key)) = self.map.clone().and_then(|map| {
            let key = map.jump_key(tau, radius)?;
            Some((map, key))
        }) else {
            self.over_returns = None;
            return false;
        };
        let last = self.over_returns.take().filter(|over| Arc::ptr_eq(&over.of, &map));
        let mut over = match last {
            Some(over) if over.key == key => over,
            last => OverReturns {
                pays: self.returns_to_jump(&map) >= LEAST_RETURNS,
                jumps: last.and_then(|over| over.jumps),
                of: map.clone(),
                key,
            },
        };
        let has = |over: &OverReturns| over.jumps.as_ref().is_some_and(|jumps| jumps.key == key);
        if over.pays && !has(&over) {
            let jumps = if make {
                Some(map.make_jumps(&key))
            } else {
                map.kept_jumps(&key)
            };
            // Until then the last ones may still serve.
            over.jumps = jumps.or(over.jumps);
        }
        let outstanding = over.pays && !has(&over);
        self.over_returns = Some(over);
        outstanding
    }

    /// The returns that a pixel makes from its start on, on average.
    fn returns_to_jump(&self, map: &Map) -> u64 {
        let (width, height) = (self.width as f64, self.height as f64);
        let half = (self.zoom.x, self.zoom.y);
        let places = self.places_for(map, half, width, height, PIXEL_CENTRE);
        let made = |(x, y)| map.returns_made(&places, x, y, self.max_iterations) as u64;
        let returns = self.sample_points(JUMP_SAMPLE).map(made);
        returns.sum::<u64>() / (JUMP_SAMPLE * JUMP_SAMPLE) as u64
    }

    fn make_table(&mut self, max_delta: f64) {
        let reference = self.reference_mut();
        reference.orbit = Arc::new(reference.orbit.with_bla(max_delta));
        self.weigh_tables();
    }

    /// Jumps wherever it can, even if it doesn't pay. Until the view next changes much.
    #[cfg(any(test, feature = "testing"))]
    pub fn always_jump(&mut self) {
        let jumps = self.reference.as_ref().and_then(|reference| reference.jumps.clone());
        let weighed = jumps.map(|jumps| (self.weighed_as(jumps.key), true));
        if let Some(reference) = &mut self.reference {
            reference.weighed = weighed;
            if let Some(inner) = &mut reference.inner {
                inner.view.always_jump();
            }
        }
    }

    /// Jumps without the inner view, as if this weren't by a minibrot. Until the view next changes much.
    #[cfg(any(test, feature = "testing"))]
    pub fn leave_out_inner(&mut self) {
        self.reference_mut().inner = None;
        self.always_jump();
    }

    /// Uses the table even if jumping is faster. Until the next [`Self::update_perturbation_state`].
    #[cfg(any(test, feature = "testing"))]
    pub fn keep_table(&mut self) {
        let reference = self.reference.as_ref().expect("drawn by perturbation");
        let orbit = reference.orbit.with_bla(self.max_delta(reference.offset));
        self.offer_reference(&Arc::new(orbit.with_rows()));
    }

    /// The middles of `side` times `side` equal parts of the view, in pixels.
    fn sample_points(&self, side: usize) -> impl ParallelIterator<Item = (f32, f32)> {
        let part = [self.width, self.height].map(|size| size as f32 / side as f32);
        (0..side * side).into_par_iter().map(move |index| {
            let (x, y) = pixel_centre(index, side);
            (x * part[0], y * part[1])
        })
    }

    /// What a few pixels do that jump.
    fn sample_jumps(&self, basis: &PerturbationBasis) -> JumpSample {
        let Some(reference) = &self.reference else {
            return JumpSample::default();
        };
        let budget = self.max_iterations.min(JUMP_SAMPLE_STEPS);
        self.sample_points(JUMP_SAMPLE)
            .map(|(x, y)| {
                let head = basis.head(x, y);
                let budget = budget + head.map_or(0, |head| head.start.skip as usize);
                let (orbit, d) = (&reference.orbit, basis.at(x, y));
                let (_, tally) = tally_perturbation(orbit, d, basis.scale_exponent, budget, self.bailout, head, false);
                let stopped = tally.iterations >= budget as u64 && budget < self.max_iterations;
                let striped = head.filter(|_| self.stripes.enabled);
                JumpSample {
                    tally,
                    stopped,
                    steps: striped.map_or(0, |head| self.striped_steps(head, &tally)),
                }
            })
            .reduce(JumpSample::default, |a, b| JumpSample {
                tally: a.tally.merge(&b.tally),
                stopped: a.stopped || b.stopped,
                steps: a.steps + b.steps,
            })
    }

    /// The steps that a pixel makes for its stripes after it has jumped: see [`Jumps::run_striped`].
    fn striped_steps(&self, head: Head, tally: &LoopTally) -> u64 {
        let count = tally.iterations;
        let last = count.saturating_sub(self.stripes.steps() as u64);
        let start = head.jumping.filter(|jumping| jumping.cell.head as u64 > last);
        match start.and_then(|jumping| jumping.stripes) {
            Some(start) => count.saturating_sub(start.after as u64),
            // From half a jump before the last ones, on average.
            None => count - last + tally.jump_iterations / (2 * tally.jumps.max(1)),
        }
    }

    /// Lets the view jump, if that is faster than so many passes a pixel over its table or its LA rows.
    fn jump_instead_of_table(&mut self, passes: u64, rows: bool) -> bool {
        let Some(key) = self.jump_key() else { return false };
        let reference = self.reference_mut();
        let tabled = reference.orbit.clone();
        reference.orbit = Arc::new(tabled.for_jumps());
        let jumps = Jumps::of(&key);
        let view = self.weighed_as(key);
        let reference = self.reference_mut();
        (reference.jumps, reference.weighed) = (Some(jumps), Some((view, true)));
        self.update_inner(Self::update_perturbation_state);
        let (cost, _) = self.weigh_inner();
        let pixels = (JUMP_SAMPLE * JUMP_SAMPLE) as u64;
        let costs = match self.inner() {
            Some(_) => PASS_COSTS_BY_MINIBROT,
            None => PASS_COSTS,
        };
        let pays = cost < costs[rows as usize] * passes * pixels;
        if !pays {
            let reference = self.reference_mut();
            (reference.orbit, reference.weighed, reference.inner) = (tabled, None, None);
        }
        pays
    }

    /// As [`Self::weigh_sample`], but drops the inner view if pixels jump faster without it.
    fn weigh_inner(&mut self) -> (u64, u64) {
        let with = self.weigh_sample(&self.perturbation_basis());
        let Some(inner) = self.reference_mut().inner.take() else {
            return with;
        };
        let basis = self.perturbation_basis();
        let JumpSample { tally, stopped, .. } = self.sample_jumps(&basis);
        let without = (tally.jump_cost(), tally.made());
        if basis.jumps.is_some() && (!stopped && without.0 < with.0 || !beats_steps(with)) {
            return without;
        }
        self.reference_mut().inner = Some(inner);
        with
    }

    /// What a few pixels cost that jump, in exact steps, and the steps they would need.
    fn weigh_sample(&self, basis: &PerturbationBasis) -> (u64, u64) {
        let Some(inner) = self.inner() else {
            if basis.jumps.is_none() {
                return (FAR_TOO_MUCH, 0);
            }
            let JumpSample { tally, steps, .. } = self.sample_jumps(basis);
            if self.stripes.enabled {
                // It jumps twice.
                return (2 * tally.jump_cost() + steps, STRIPED_STEP_COST * tally.iterations);
            }
            return (tally.jump_cost(), tally.made());
        };
        let within = inner.view.frame_sampler(PIXEL_CENTRE);
        let orbit = &self.reference.as_ref().expect("has an inner view").orbit;
        self.sample_points(JUMP_SAMPLE)
            .map(|(x, y)| {
                let left = inner.leave(&within, basis, x, y);
                if left.before >= self.max_iterations {
                    let cost = inner.view.max_iterations as u64 * inner.ladder.cost();
                    return (cost, self.max_iterations as u64);
                }
                // Its neighbours are too close for f32, or there is no rung for it and it has to start over.
                if left.out.is_none_or(|out| out.coarse) {
                    return (FAR_TOO_MUCH, 0);
                }
                let returns = left.before as u64 / inner.ladder.period as u64;
                let (d, k) = (basis.at(x, y), basis.scale_exponent);
                let budget = self.max_iterations.min(left.before + JUMP_SAMPLE_STEPS);
                let head = left.head(basis, x, y);
                let (_, tally) = tally_perturbation(orbit, d, k, budget, self.bailout, head, false);
                let cost = returns * inner.ladder.cost() + LEAVING_COST + tally.jump_cost();
                (cost, tally.iterations)
            })
            .reduce(|| (0, 0), |a, b| (a.0.saturating_add(b.0), a.1 + b.1))
    }

    /// The inner view, if this one is drawn through it.
    pub fn inner(&self) -> Option<&Inner> {
        let reference = self.reference.as_ref().filter(|_| !self.stripes.enabled)?;
        reference.inner.as_ref()
    }

    /// After a change of the view.
    fn follow_inner(&mut self, update: impl FnOnce(&mut Self)) {
        if self.inner().is_some() {
            self.update_inner(update);
            if self.inner().is_none() {
                self.reference_mut().weighed = None;
            }
        }
    }

    /// How far apart the pixels are.
    fn pixel(&self) -> f64 {
        2.0 * self.zoom.x / self.width.max(1) as f64
    }

    /// If the view is by a minibrot.
    fn ladder(&self) -> Option<Arc<Ladder>> {
        // The steps before a pixel leaves the minibrot would be missing from its stripes.
        if self.stripes.enabled {
            return None;
        }
        self.jump_key()?;
        let reference = self.reference.as_ref()?;
        reference.orbit.ladder(self.max_delta(reference.offset), self.pixel())
    }

    /// Brings the inner view in step with this one, or drops it if there is none any more. `update` is for its reference.
    fn update_inner(&mut self, update: impl FnOnce(&mut Self)) {
        let ladder = self.ladder();
        let pixel = self.pixel();
        let Some(reference) = &self.reference else { return };
        let Some(ladder) = ladder else {
            self.reference_mut().inner = None;
            return;
        };
        let (by_c, exponent) = ladder.by_c;
        let across = |v: (f64, f64)| cmul(by_c, [v.0, v.1].map(|part| wide::ldexp(part, exponent)));
        let centre = across((-reference.offset.0, -reference.offset.1));
        let size = across((self.zoom.x, 0.0));
        let zoom = size[0].hypot(size[1]);
        if !zoom.is_normal() {
            self.reference_mut().inner = None;
            return;
        }
        let precision = required_precision_bits(zoom);
        let old = reference.inner.as_ref();
        let kept = old.filter(|old| Arc::ptr_eq(&old.ladder, &ladder) && old.origin.precision() >= precision);
        let origin = kept.map_or_else(
            // Enough for a while of zooming in.
            || ladder.origin(&reference.orbit.center, precision + 128),
            |kept| kept.origin.clone(),
        );
        let mut view = old.map(|old| old.view.clone()).unwrap_or_else(|| {
            Box::new(Mandelbrot {
                nested: true,
                ..Self::default()
            })
        });
        view.stripes.enabled = false;
        view.set_resolution(self.width, self.height);
        view.rotation = self.rotation + by_c[1].atan2(by_c[0]);
        view.bailout = match &ladder.map {
            Some(_) => returns::BAILOUT,
            None => ladder.bailout(pixel),
        };
        view.max_iterations = self.max_iterations / ladder.period as usize + 1;
        view.set_zoom(zoom);
        view.set_centre(match &ladder.map {
            Some(_) => complex_from_f64(centre[0], centre[1], origin.precision()),
            None => &origin + complex_from_f64(centre[0], centre[1], origin.precision()),
        });
        view.map = ladder.map.clone();
        update(&mut view);
        self.reference_mut().inner = Some(Inner { ladder, view, origin });
    }

    /// Decides whether pixels jump, by the passes of a few of them. Where many have to follow the reference first, just
    /// stepping is faster.
    fn weigh_jumps(&mut self) {
        let Some(view) = self.weighing_due() else { return };
        if self.inner().is_none() {
            self.update_inner(Self::update_perturbation_state);
        }
        self.reference_mut().weighed = Some((view, true));
        let pays = beats_steps(self.weigh_inner());
        // Without them the view gets the starts for following the reference.
        self.reference_mut().weighed = Some((view, pays));
    }

    /// What the decision depends on.
    fn weighed_as(&self, key: JumpKey) -> JumpsWeighed {
        (key, self.scale_exponent().div_euclid(3), self.stripes.enabled)
    }

    /// The view for which it hasn't been decided yet.
    fn weighing_due(&self) -> Option<JumpsWeighed> {
        let reference = self.reference.as_ref()?;
        let jumps = reference.jumps.as_ref().filter(|_| self.may_jump())?;
        let view = self.weighed_as(jumps.key);
        reference.weighed.is_none_or(|(of, _)| of != view).then_some(view)
    }

    /// The view's [`Jumps`], if it can use them and its reference has others or none.
    fn jumps_due(&self) -> Option<JumpKey> {
        let reference = self.reference.as_ref().filter(|_| self.may_jump())?;
        let key = self.jump_key()?;
        let has = reference.jumps.as_ref().is_some_and(|jumps| jumps.key == key);
        (!has).then_some(key)
    }

    /// A view that keeps its table doesn't jump.
    fn may_jump(&self) -> bool {
        let orbit = self.reference.as_ref().map(|reference| &reference.orbit);
        orbit.is_some_and(|orbit| orbit.bla.levels() == 0 && orbit.paying_rows().is_none()) && self.jump_key().is_some()
    }

    /// The table of jumps for this view. With stripes a pixel only steps at its end, if they forget the rest.
    fn jump_key(&self) -> Option<JumpKey> {
        if self.nested && self.max_iterations < LEAST_NESTED
            || self.stripes.enabled && STRIPES_FORGET * self.stripes.steps() > self.max_iterations
            || !(LEAST_BAILOUT..=PINNED_BAILOUT).contains(&self.table_bailout())
        {
            return None;
        }
        JumpKey::of(self.centre_f64()?, self.max_delta((0.0, 0.0)), self.table_bailout())
    }

    /// In an inner view pixels escape without the table.
    fn table_bailout(&self) -> f32 {
        if self.nested { LEAST_BAILOUT } else { self.bailout }
    }

    fn centre_f64(&self) -> Option<[f64; 2]> {
        self.high_precision_position.as_ref().map(to_f64_parts)
    }

    /// [`Self::update_perturbation_state`] without the slow reference work. Returns whether that is
    /// needed: run [`Self::reference_job`] on another thread and pass its result to
    /// [`Self::adopt_reference`].
    ///
    /// Until then the view draws with its old reference, or directly if it has none. That is
    /// slightly inaccurate if the view has outgrown the BLA table.
    pub fn update_perturbation_state_deferred(&mut self) -> bool {
        if !self.update_high_precision_position() {
            self.perturbation_active = false;
            return self.update_over_returns(false);
        }
        let mut outstanding = !matches!(self.measure_reference(), Upkeep::None);
        if let Some(key) = self.jumps_due() {
            match Jumps::kept(&key) {
                Some(jumps) => self.reference_mut().jumps = Some(jumps),
                None => outstanding = true,
            }
        }
        self.perturbation_active = self.reference.is_some();
        self.follow_inner(|inner| outstanding |= inner.update_perturbation_state_deferred());
        // A new inner view needs a reference.
        if self.weighing_due().is_some() && self.inner().is_none() && self.ladder().is_some() {
            return true;
        }
        self.weigh_jumps();
        // If the view no longer jumps, it needs its table back.
        outstanding || !matches!(self.measure_reference(), Upkeep::None)
    }

    pub fn reference_job(&self) -> ReferenceJob {
        ReferenceJob { view: self.clone() }
    }

    /// Fills the stripe table and series caches, which a frame would otherwise wait for. They only keep the last few
    /// views' starts, so these are also returned, for [`Self::take_back`].
    pub fn work_out_ahead(&self) -> Option<KeptStarts> {
        self.stripe_table();
        let orbit = self.active_orbit()?;
        orbit.lend_starts(&self.perturbation_basis().starts?)
    }

    /// Must be this view's own.
    pub fn take_back(&self, starts: &KeptStarts) {
        if let Some(orbit) = self.active_orbit() {
            orbit.take_back_starts(starts);
        }
    }

    /// Returns whether the view needs perturbation and, if so, gives the centre enough precision.
    /// Computes no orbit.
    fn update_high_precision_position(&mut self) -> bool {
        let center = [self.position.x as f64, self.position.y as f64];
        if self.map.is_some() || !self.nested && !needs_perturbation((self.zoom.x, self.zoom.y), self.width, center) {
            return false;
        }

        let needed = required_precision_bits(self.zoom.x);
        let held = self.high_precision_position.as_ref();
        if held.is_none_or(|hp| hp.precision() < needed) {
            // Widening is exact.
            self.high_precision_position = Some(with_precision(self.centre(), needed));
        }
        true
    }

    fn measure_reference(&mut self) -> Upkeep {
        let Some((offset, upkeep)) = self.reference_upkeep() else {
            return Upkeep::Replace;
        };
        self.reference_mut().offset = offset;
        upkeep
    }

    fn reference_mut(&mut self) -> &mut Reference {
        self.reference.as_mut().expect("an upkeep is of a reference")
    }

    fn reference_upkeep(&self) -> Option<((f64, f64), Upkeep)> {
        let (
            Some(Reference {
                orbit,
                stale,
                weighed,
                striped,
                ..
            }),
            Some(hp),
        ) = (&self.reference, &self.high_precision_position)
        else {
            return None;
        };
        let offset = offset_from(hp, &orbit.center);

        // The extents are along the view's axes, not the plane's.
        let (along_x, along_y) = self.plane_to_view(offset);
        let in_viewport = along_x.abs() < 2.0 * self.zoom.x && along_y.abs() < 2.0 * self.zoom.y;

        // An orbit that escapes early is fine: pixels that outlast it rebase.
        let orbit_ok = orbit.serves(self.max_iterations) && orbit.bailout == self.bailout;
        // Zooming straight in keeps the reference in view, but needs ever more precision.
        let precise_enough = orbit.center.precision() + PRECISION_SLACK >= required_precision_bits(self.zoom.x);
        if !(in_viewport && orbit_ok && precise_enough) || *stale {
            return Some((offset, Upkeep::Replace));
        }

        // The table's radii assume `|δc| ≤ max_delta`, so only a larger view needs a new one.
        let max_delta = self.max_delta(offset);
        if max_delta > orbit.bla.max_delta {
            return Some((offset, Upkeep::Table(max_delta)));
        }
        // The view no longer jumps, or its stripes were switched, so it may need its table.
        let jumps = self.may_jump() && weighed.is_none_or(|(_, pays)| pays);
        if (orbit.jumps_instead || *striped != self.stripes.enabled) && !jumps {
            return Some((offset, Upkeep::Table(max_delta)));
        }
        Some((offset, Upkeep::None))
    }

    fn perturbation_basis_for(
        &self,
        half: (f64, f64),
        viewport_width: f64,
        viewport_height: f64,
        jitter: (f64, f64),
    ) -> PerturbationBasis {
        // δc = R(θ)·((p / viewport · 2 - 1) · half) - reference_offset, with the rotation folded
        // into the steps.
        let [step_x, step_y, corner] = self.frame_for(half, viewport_width, viewport_height, jitter);
        let offset = self.reference_offset();
        let origin = (corner.0 - offset.0, corner.1 - offset.1);

        // The loops iterate w, where δ = 2^k·w.
        let scale_exponent = scale_exponent_for(half.0.abs().max(half.1.abs()));
        let unscale = float::pow2(-scale_exponent);
        // The GPU flushes subnormals, and even those can tip a tie.
        let narrow = |(re, im): (f64, f64)| [re, im].map(|part| flush((part * unscale) as f32));

        let grid = Grid::of([step_x, step_y, origin], half, viewport_width, viewport_height);
        let reference = self.reference.as_ref();
        let serves = |jumps: &&Arc<Jumps>| {
            let centre = self.centre_f64();
            centre.is_some_and(|centre| jumps.key.holds(centre, half.0.hypot(half.1), self.table_bailout()))
        };
        let jumps = reference
            .filter(|reference| reference.weighed.is_none_or(|(_, pays)| pays))
            // Stripes were turned on, and it isn't decided yet whether to jump without the inner view.
            .filter(|reference| reference.inner.is_none() || !self.stripes.enabled)
            .and_then(|reference| reference.jumps.as_ref())
            .filter(|_| self.may_jump())
            .filter(serves);
        let jump_limits = Limits::of(viewport_width, self.nested);
        let loops = match jumps {
            Some(_) if self.inner().is_some() => Loops::Leaving,
            Some(_) => Loops::Jumping {
                landing: jump_limits.landing,
                stripes: self.stripes.setup(self.bailout),
            },
            None => Loops::Following,
        };
        // Without jumps stripes need every step.
        let starts = reference
            .filter(|_| jumps.is_some() || !self.stripes.enabled)
            .and_then(|reference| reference.orbit.starts(&grid, self.max_iterations, (loops, self.nested)));
        let jumps = jumps
            .filter(|_| starts.as_ref().is_some_and(|starts| starts.complete()))
            .cloned();

        PerturbationBasis {
            d_step_x: narrow(step_x),
            d_step_y: narrow(step_y),
            d_origin: narrow(origin),
            scale_exponent,
            starts,
            jump_offset: jumps.as_ref().map_or([0.0; 2], |jumps| self.jump_offset(jumps)),
            jump_limits,
            jumps,
        }
    }

    fn jump_offset(&self, jumps: &Jumps) -> [f32; 2] {
        let Some(reference) = &self.reference else {
            return [0.0; 2];
        };
        let [re, im] = jumps.key.c;
        let centre = reference.orbit.center();
        let (re, im) = offset_from(&complex_from_f64(re, im, centre.precision()), centre);
        [re as f32, im as f32]
    }

    pub fn perturbation_basis(&self) -> PerturbationBasis {
        self.jittered_perturbation_basis(PIXEL_CENTRE)
    }

    pub fn jittered_perturbation_basis(&self, jitter: (f64, f64)) -> PerturbationBasis {
        let half = (self.zoom.x, self.zoom.y);
        self.perturbation_basis_for(half, self.width as f64, self.height as f64, jitter)
    }

    pub fn scale_exponent(&self) -> i32 {
        scale_exponent_for(self.zoom.x.max(self.zoom.y))
    }

    /// Builds the table for the offset [`Self::reference_upkeep`] will measure, not the candidate's
    /// own: rounding the centre to the zoom's precision shifts it slightly.
    fn set_reference(&mut self, orbit: ReferenceOrbit, won: Won, cancel: Option<&Cancel>) -> Result<(), Cancelled> {
        check(cancel)?;
        let search = self.searched_view().map(|view| Search {
            view,
            budget: self.max_iterations,
            won,
        });
        let jumps = self.reference.take().and_then(|reference| reference.jumps);
        self.take_up(Arc::new(orbit), search, jumps);
        let max_delta = self.max_delta(self.reference_offset());
        let reference = self.reference_mut();
        // An escaped orbit that was extended already has its table.
        if reference.orbit.bla.max_delta != max_delta {
            reference.orbit = Arc::new(reference.orbit.with_bla(max_delta));
        }
        self.weigh_tables();
        Ok(())
    }

    /// Samples a few pixels to decide whether the loops use the BLA table and the LA rows. A pass
    /// over a table costs the GPU several exact steps, so it has to skip enough iterations. Decided
    /// once for both renderers, which have to agree bit for bit.
    ///
    /// With a reference inside the set the BLA table always stays, for the few pixels by the edge
    /// of the component that run for tens of thousands of iterations.
    fn weigh_tables(&mut self) {
        self.reference_mut().striped = self.stripes.enabled;
        let orbit = self.reference_mut().orbit.clone();
        if orbit.bla.levels() == 0 {
            return;
        }
        let has_rows = !orbit.la_table().rows.is_empty();
        let basis = self.perturbation_basis();
        let (k, budget, bailout) = (basis.scale_exponent, self.max_iterations, self.bailout);
        let sample = |rows: bool| {
            self.sample_points(TABLE_SAMPLE)
                .map(|(x, y)| tally_perturbation(&orbit, basis.at(x, y), k, budget, bailout, basis.head(x, y), rows).1)
                .reduce(LoopTally::default, |a, b| a.merge(&b))
        };
        let runs = sample(false);
        let with_rows = if has_rows { sample(true) } else { runs };
        let rows_pay = has_rows && ROWS_PAY * with_rows.passes <= runs.passes;
        let table_pays = if orbit.never_escapes() {
            true
        } else if fixed_scale(k, bailout) {
            TABLE_COST * runs.passes <= runs.made()
        } else {
            runs.covered() as f64 >= TABLE_PAYS * runs.made() as f64
        };
        if !(table_pays || rows_pay) {
            self.reference_mut().orbit = Arc::new(orbit.without_bla());
            return;
        }
        let passes = if rows_pay { with_rows.passes } else { runs.passes };
        if self.jump_instead_of_table(passes / (TABLE_SAMPLE * TABLE_SAMPLE) as u64, rows_pay) {
            return;
        }
        if rows_pay {
            self.reference_mut().orbit = Arc::new(orbit.with_rows());
        }
    }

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

    /// If only the budget was raised since the search, extends the orbit instead of searching
    /// again, provided the same candidate would win. Only tests that reached the old budget can
    /// change the winner.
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
            // Unless the f64 grid might now beat it, which takes an f64 centre that only escapes
            // under the new budget.
            Won::Centre => !self.searches_in_f64() || !(old..new).contains(&centre()),
            Won::F64(re, im) => test_orbit_f64(re, im, new, bailout) >= new,
            Won::Perturbed => true,
        };
        if !wins_again {
            return Ok(false);
        }
        let extended = orbit.extended(new, cancel)?;
        // These won by reaching the budget in high precision.
        if matches!(won, Won::Centre | Won::Perturbed) && !extended.never_escapes() {
            return Ok(false);
        }
        self.set_reference(extended, won, cancel)?;
        Ok(true)
    }

    /// f64 cannot tell candidates apart at deeper zooms.
    fn searches_in_f64(&self) -> bool {
        self.zoom.x > 1e-10
    }

    /// The centre rounded to the precision this zoom needs. After zooming out it can hold far more,
    /// which slows down every orbit.
    fn search_centre(&self) -> CBig {
        let hp = self
            .high_precision_position
            .clone()
            .expect("a search is made once the centre is held");
        let precision = hp.precision().min(required_precision_bits(self.zoom.x));
        with_precision(hp, precision)
    }

    /// Tests the centre, then a grid of candidates: in f64 while that can tell them apart, then by
    /// perturbation around the centre's orbit. Keeps the longest-lived and stops at the first that
    /// never escapes.
    fn find_and_compute_reference(&mut self, cancel: Option<&Cancel>) -> Result<(), Cancelled> {
        let hp = self.search_centre();
        let precision = hp.precision();
        let [center_re, center_im] = to_f64_parts(&hp);
        let (max_iterations, bailout) = (self.max_iterations, self.bailout);

        let mut center_length = test_orbit_f64(center_re, center_im, max_iterations, bailout as f64);
        let mut center_orbit = None;
        if center_length >= max_iterations {
            let orbit = compute_orbit(&hp, max_iterations, bailout, cancel)?;
            if orbit.never_escapes() {
                return self.set_reference(orbit, Won::Centre, cancel);
            }
            center_length = orbit.escape_iteration();
            center_orbit = Some(orbit);
        }

        let grid = |steps: &[f64]| -> Vec<(f64, f64)> {
            steps
                .iter()
                .flat_map(|&fx| steps.iter().map(move |&fy| (fx, fy)))
                .filter(|&(fx, fy)| fx != 0.0 || fy != 0.0)
                .map(|(fx, fy)| self.view_to_plane((fx * self.zoom.x, fy * self.zoom.y)))
                .collect()
        };
        let mut best = (center_length, (0.0, 0.0));

        if self.searches_in_f64() {
            let candidates = grid(&[-0.8, -0.4, -0.2, 0.0, 0.2, 0.4, 0.8]);
            best = longest_lived(&candidates, best, max_iterations, cancel, |(re, im)| {
                test_orbit_f64(center_re + re, center_im + im, max_iterations, bailout as f64)
            })?;
        }
        let mut won = Won::Longest;
        if best.0 >= max_iterations {
            won = Won::F64(center_re + best.1.0, center_im + best.1.1);
        }

        // Perturbation can tell candidates apart at any depth, and only needs the centre's orbit in
        // high precision.
        if best.0 < max_iterations {
            let centre = match center_orbit.take() {
                Some(orbit) => orbit,
                None => compute_orbit(&hp, max_iterations, bailout, cancel)?,
            };
            if centre.never_escapes() {
                return self.set_reference(centre, Won::Centre, cancel);
            }
            if centre.escape_iteration() >= best.0 {
                best = (centre.escape_iteration(), (0.0, 0.0));
            }
            let candidates = grid(&[-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]);
            let k = self.scale_exponent();
            let unscale = float::pow2(-k);
            let reach = self.zoom.x.hypot(self.zoom.y) * unscale;
            let start = centre.whole_start(k, reach, max_iterations);
            best = longest_lived(&candidates, best, max_iterations, cancel, |(re, im)| {
                let d = [(re * unscale) as f32, (im * unscale) as f32];
                let head = start.as_ref().map(|start| Head {
                    start,
                    u: d,
                    jumping: None,
                });
                iterate_tallied(&centre, d, k, max_iterations, bailout, &mut (), head).1
            })?;
            if best.0 >= max_iterations {
                won = Won::Perturbed;
            }
            center_orbit = Some(centre);
        }

        let (_, offset) = best;
        let orbit = match center_orbit {
            Some(orbit) if offset == (0.0, 0.0) => orbit,
            centre => {
                let point = &hp + complex_from_f64(offset.0, offset.1, precision);
                let orbit = compute_orbit(&point, max_iterations, bailout, cancel)?;
                if matches!(won, Won::Perturbed) && !orbit.never_escapes() {
                    // It only seemed to reach the budget because of f32 rounding.
                    won = Won::Longest;
                }
                centre
                    .filter(|centre| centre.escape_iteration() > orbit.escape_iteration())
                    .unwrap_or(orbit)
            }
        };
        self.set_reference(orbit, won, cancel)
    }
}

enum Upkeep {
    None,
    /// Rebuild the table for this `max_delta`.
    Table(f64),
    Replace,
}

/// The work [`Mandelbrot::update_perturbation_state_deferred`] leaves out, to run on any thread.
pub struct ReferenceJob {
    view: Mandelbrot,
}

impl ReferenceJob {
    /// Can take seconds at deep zooms. Returns `None` soon after `cancel` is set.
    pub fn run(self, cancel: Option<&Cancel>) -> Option<ReferenceUpdate> {
        let mut view = self.view;
        view.update_perturbation_state_cancellable(cancel).ok()?;
        view.work_out_ahead();
        view.reference_update()
    }
}

pub struct ReferenceUpdate(Reference);

/// Lets [`Mandelbrot::extend_reference`] tell whether searching again would pick the same winner.
#[derive(Clone, Debug)]
struct Search {
    view: SearchedView,
    budget: usize,
    won: Won,
}

/// Everything a search depends on except the budget.
#[derive(Clone, Debug, PartialEq)]
struct SearchedView {
    centre: CBig,
    precision: usize,
    zoom: (f64, f64),
    rotation: f64,
    bailout: f32,
}

#[derive(Clone, Copy, Debug)]
enum Won {
    /// Nothing reached the budget, and this lived longest.
    Longest,
    /// The centre reached the budget in high precision.
    Centre,
    /// This point of the f64 grid reached the budget in f64.
    F64(f64, f64),
    /// A candidate reached the budget by perturbation, and again in high precision.
    Perturbed,
}

/// Exact when widening. Rounds toward zero when narrowing.
pub fn with_precision(z: CBig, precision: usize) -> CBig {
    let (re, im) = z.into_parts();
    CBig::from_parts(
        re.with_precision(precision).value(),
        im.with_precision(precision).value(),
    )
}

/// The longest-lived of `candidates` if it beats `best`, as `(length, offset)`. Tested in parallel
/// batches, but the first to reach `cap` ends the search and the earlier one wins a tie, as if in
/// order.
fn longest_lived(
    candidates: &[(f64, f64)],
    mut best: (usize, (f64, f64)),
    cap: usize,
    cancel: Option<&Cancel>,
    test: impl Fn((f64, f64)) -> usize + Sync,
) -> Result<(usize, (f64, f64)), Cancelled> {
    for batch in candidates.chunks(rayon::current_num_threads().max(1)) {
        check(cancel)?;
        let lengths: Vec<usize> = batch.par_iter().map(|&candidate| test(candidate)).collect();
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

/// `point - centre`, subtracted in high precision: at depth the two are equal once rounded to f64.
/// Where a view is in the plane, exactly enough to find one view's pixels in another at any depth.
#[derive(Clone, Debug)]
pub struct Place {
    centre: CBig,
    /// Between pixels.
    spacing: f64,
    rotation: f64,
    size: (usize, usize),
}

impl Place {
    /// `(scale, [x, y])`: pixel `(p, q)` of `earlier` is at `(p * scale + x, q * scale + y)` here. Both
    /// views must have the same rotation.
    pub fn motion_from(&self, earlier: &Self) -> (f64, [f64; 2]) {
        let scale = earlier.spacing / self.spacing;
        let (re, im) = offset_from(&self.centre, &earlier.centre);
        let (sin, cos) = self.rotation.sin_cos();
        let along = |shift: f64, now: usize, before: usize| {
            shift / self.spacing + 0.5 * now as f64 - 0.5 * before as f64 * scale
        };
        let x = along(cos * re + sin * im, self.size.0, earlier.size.0);
        let y = along(cos * im - sin * re, self.size.1, earlier.size.1);
        (scale, [x, y])
    }

    /// How much larger this view shows things than the `earlier` one, and how many of its pixels were outside that.
    pub fn compared_to(&self, earlier: &Self) -> (f64, f64) {
        let area = (self.size.0 * self.size.1) as f64;
        if self.rotation != earlier.rotation {
            return (1.0, area);
        }
        let (scale, [x, y]) = self.motion_from(earlier);
        let shared = |start: f64, before: usize, now: usize| {
            let end = start + scale * before as f64;
            (end.min(now as f64) - start.max(0.0)).max(0.0)
        };
        let seen = shared(x, earlier.size.0, self.size.0) * shared(y, earlier.size.1, self.size.1);
        (scale, area - seen)
    }
}

fn offset_from(centre: &CBig, point: &CBig) -> (f64, f64) {
    let [re, im] = to_f64_parts(&(point - centre));
    (re, im)
}

impl Mandelbrot {
    /// Loads a dump's `state.json`, bringing its values into range.
    pub fn load_state(json: &str) -> Result<Self, serde_json::Error> {
        let mut m: Self = serde_json::from_str(json)?;
        m.sanitize();
        Ok(m)
    }

    pub fn save_state(&self) -> String {
        serde_json::to_string_pretty(self).expect("a view is plain data")
    }

    /// Clamps every setting to what the renderers support, so that a bad dump cannot crash or hang
    /// them. Values without a meaning, such as NaN, become the default.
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
            self.rotation =
                (self.rotation + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        }
        self.bailout = held(self.bailout, BAILOUT_RANGE, defaults.bailout);
        self.max_iterations = self.max_iterations.clamp(1, MAX_ITERATIONS);
        // The shaders leave 0^0 undefined.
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
        self.phase = turned(self.phase, 1.0);
        self.shading.sanitize();
        self.stripes.sanitize();

        if let Some(hp) = &self.high_precision_position {
            let [x, y] = to_f64_parts(hp);
            self.high_precision_position = (x.is_finite() && y.is_finite()).then(|| {
                let (mut re, mut im) = hp.clone().into_parts();
                if fence(x) != x || fence(y) != y {
                    // At f64 precision, so that the clamped value is exact.
                    (re, im) = complex_from_f64(fence(x), fence(y), f64::MANTISSA_DIGITS as usize).into_parts();
                }
                // Too small to matter, but dashu would write it with a leading zero for every bit
                // of its exponent.
                if x == 0.0 {
                    re = FBig::ZERO;
                }
                if y == 0.0 {
                    im = FBig::ZERO;
                }
                // dashu counts leading zeros as digits when it reloads a number, which can give it
                // far too much precision. Use the bits the value has, within what this zoom and the
                // deepest zoom need.
                let trimmed = |z: CBig| {
                    let digits = z.re().digits().max(z.im().digits());
                    let (least, most) = (required_precision_bits(self.zoom.x), required_precision_bits(MIN_ZOOM));
                    with_precision(z, digits.clamp(least, most))
                };
                // Twice, because the first rounding can leave trailing zeros, which a second pass
                // would trim. This way a dump reloads as itself.
                trimmed(trimmed(CBig::from_parts(re, im)))
            });
        }
        match self.high_precision_position.take() {
            Some(hp) => self.set_centre(hp),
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
            nested: false,
            map: None,
            over_returns: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gamut;
    use crate::nucleus::{ball_period, nucleus};
    use crate::testing::{RABBIT, SEAHORSE, distance_errors, inside, ready, same_orbit, state, tabled};

    fn smooth(m: &Mandelbrot) -> Vec<u8> {
        let smooth = Mandelbrot {
            rendering: Rendering::Smooth,
            ..m.clone()
        };
        smooth.image(1)
    }

    fn reloaded(m: &Mandelbrot) -> Mandelbrot {
        Mandelbrot::load_state(&m.save_state()).unwrap()
    }

    fn trace(m: &Mandelbrot, frame: &mut [u32]) -> usize {
        let shaded = Shaded {
            lut: &[],
            params: m.shading_params(),
        };
        m.trace::<(), ()>(frame, PIXEL_CENTRE, &shaded, (), None).unwrap()
    }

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
                let smooth = smooth(&fast);
                let case = format!("{width}x{height}, cap {max_iterations}, {mapping:?}");
                // Markers left from an earlier frame must not matter.
                for stale in [UNSET, CAPPED, ESCAPED, 0, 0x1234_5678] {
                    let mut frame = vec![stale; width * height];
                    fast.draw_fast::<(), ()>(&mut frame, PIXEL_CENTRE, (), None).unwrap();
                    assert_eq!(
                        bytemuck::cast_slice::<u32, u8>(&frame),
                        smooth,
                        "{case}, over {stale:#x}"
                    );
                }
                assert_eq!(fast.image(1), smooth, "{case}");
            }
        }
    }

    #[test]
    fn fast_draws_into_a_buffer_at_any_alignment() {
        let mut m = view((-0.6, 0.0), 1.4, 70, 40, 300);
        m.rendering = Rendering::Fast;
        let want = m.image(1);
        let len = want.len();
        for offset in 0..4 {
            let mut buffer = vec![0xAB; len + 4];
            m.render(&mut buffer[offset..offset + len]);
            assert_eq!(buffer[offset..offset + len], want, "offset {offset}");
        }
    }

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
        m.zoom_toward_offset((0.5, 0.25), 0.5);
        assert_eq!((m.zoom.x, m.position.x, m.position.y), (MIN_ZOOM, centre.x, centre.y));
        assert!(required_precision_bits(m.zoom.x) < 2048);
        assert_eq!(required_precision_bits(0.0), usize::MAX);
    }

    #[test]
    fn pan_follows_the_cursor() {
        let mut m = Mandelbrot::default();
        let (x, y) = (m.position.x as f64, m.position.y as f64);
        let spacing = 2.0 * m.zoom.x / m.width as f64;
        m.pan(100.0, 100.0);
        assert!((x - m.position.x as f64 - 100.0 * spacing).abs() < 1e-6);
        assert!((y - m.position.y as f64 - 100.0 * spacing).abs() < 1e-6);
    }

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

    fn rgba(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
        pixels[(y * width + x) * 4..][..4].try_into().unwrap()
    }

    #[test]
    fn srgb_encoding_inverts_the_decoding() {
        for byte in 0..=255u8 {
            let linear = Color::from_rgba8(byte, byte, byte, 255).to_linear_rgba()[0];
            assert_eq!(linear_to_srgb(linear), byte, "byte {byte}");
        }
        assert_eq!(linear_to_srgb(-1.0), 0);
        assert_eq!(linear_to_srgb(2.0), 255);
    }

    #[test]
    fn view_basis_maps_pixels_onto_the_view() {
        let mut m = view((-0.5, 0.25), 0.5, 200, 100, 100);
        assert_eq!(m.zoom.y, 0.25);
        let basis = m.view_basis();
        let centre = basis.at(100.0, 50.0);
        assert!((centre.re + 0.5).abs() < 1e-6 && (centre.im - 0.25).abs() < 1e-6);
        let corner = basis.at(0.0, 0.0);
        assert!((corner.re + 1.0).abs() < 1e-6 && corner.im.abs() < 1e-6);

        // After a quarter turn, right on screen is up in the plane.
        m.rotation = std::f64::consts::FRAC_PI_2;
        let basis = m.view_basis();
        let step = basis.at(150.0, 50.0) - basis.at(100.0, 50.0);
        assert!(step.re.abs() < 1e-6 && (step.im - 0.25).abs() < 1e-6);
    }

    /// The centres are just inside a power of two, beyond which f32 steps are twice as wide.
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
                let basis = m.view_basis();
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

    #[test]
    fn perturbation_basis_is_the_view_relative_to_the_reference() {
        let mut m = view(SEAHORSE, 1e-6, 64, 48, 500);
        m.rotation = 0.3;
        m.update_perturbation_state();
        assert!(m.perturbation_active);
        let basis = m.perturbation_basis();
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

        assert!(view((-0.1, 0.1), 1e-3, 64, 64, 200).probe(24, (0.0, 0.0)).is_none());

        // Far outside, everything escapes at the same count, so the aim is kept.
        let flat = view((300.0, 0.0), 1e-3, 64, 64, 200).probe(24, (0.1, -0.2)).unwrap();
        assert!(flat.flat && !probe.flat);
        // Closer in, the counts climb towards the set, to the left.
        let mut slope = view((0.2501, 0.0), 1e-6, 64, 64, 1000);
        slope.update_perturbation_state();
        let slope = slope.probe(24, (0.0, 0.0)).unwrap();
        assert!(slope.flat && slope.focus.0 < -0.1, "{:?}", slope.focus);
        assert_eq!(flat.focus, (0.1, -0.2));
        assert_eq!(flat.capped, 0.0);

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
            let before = m.view_basis().at(150.0, 20.0);
            m.zoom_toward(150.0 / 200.0, 20.0 / 100.0, 0.5);
            let after = m.view_basis().at(150.0, 20.0);
            assert!(
                (before - after).norm() < 1e-5,
                "rotation {rotation}: {before} moved to {after}"
            );
            assert_eq!(m.zoom.x, 0.25);
        }
    }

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
        // The derivative never grows at the centre of the main cardioid, so more iterations show
        // nothing new.
        let still = view((0.0, 0.0), 1e-3, 64, 64, 500);
        assert_eq!(still.suggested_max_iterations(None), 500);
        let mut whole = Mandelbrot::load_state(r#"{"max_iterations": 0}"#).unwrap();
        assert_eq!(whole.max_iterations, 1);
        for _ in 0..8 {
            whole.max_iterations = whole.suggested_max_iterations(None);
        }
        assert_eq!(whole.max_iterations, 256);

        let mut outside = view((0.5, 0.5), 1e-3, 64, 64, 1 << 20);
        let shed = outside.suggested_max_iterations(None);
        assert!(shed < 1000, "{shed}");
        outside.max_iterations = shed;
        assert_eq!(outside.suggested_max_iterations(None), shed);

        let mut deep = view(SEAHORSE, 1e-12, 64, 64, 1000);
        deep.update_perturbation_state();
        let raised = deep.suggested_max_iterations(None);
        assert!(raised > 1000 + 1000 / 8 && raised <= 4000, "{raised}");
    }

    fn seen(deep: usize, tail: usize) -> ViewProbe {
        ViewProbe {
            focus: (0.0, 0.0),
            deep,
            capped: 0.1,
            tail,
            flat: false,
        }
    }

    #[test]
    fn the_budget_doubles_while_the_view_crowds_its_cap() {
        // The centre escapes at once, so the criterion alone asks for 80.
        let outside = view((0.5, 0.5), 1e-3, 64, 64, 300);
        assert_eq!(outside.suggested_max_iterations(None), 300);
        // Many escapes past half the budget double it, up to `PROBE_REACH` times the criterion.
        assert_eq!(outside.suggested_max_iterations(Some(&seen(280, 140))), 300);
        assert_eq!(outside.suggested_max_iterations(Some(&seen(2000, 1000))), 600);
        let mut far = outside.clone();
        far.max_iterations = 600;
        assert_eq!(far.suggested_max_iterations(Some(&seen(2000, 1000))), 600);
        let generous = view((0.5, 0.5), 1e-3, 64, 64, 3000);
        assert_eq!(generous.suggested_max_iterations(None), 80);
        assert_eq!(generous.suggested_max_iterations(Some(&seen(200, 100))), 200);
        assert_eq!(generous.suggested_max_iterations(Some(&seen(2000, 1000))), 640);
        let still = view((0.0, 0.0), 1e-3, 64, 64, 500);
        assert_eq!(still.suggested_max_iterations(Some(&seen(400, 400))), 500);
        // The criterion alone asks for less than 300 here, so only crowding raises the budget.
        let fine = view((0.3, 0.02), 1e-2, 64, 64, 300);
        assert_eq!(fine.suggested_max_iterations(None), 300);
        assert_eq!(fine.suggested_max_iterations(Some(&seen(250, 100))), 300);
        assert_eq!(fine.suggested_max_iterations(Some(&seen(250, 200))), 400);
        assert_eq!(fine.suggested_max_iterations(Some(&seen(250, 400))), 600);
        let mut deep = view(SEAHORSE, 1e-12, 64, 64, 1000);
        deep.update_perturbation_state();
        assert!(deep.suggested_max_iterations(None) > 1125);
        assert_eq!(deep.suggested_max_iterations(Some(&seen(90, 50))), 1000);
        assert_eq!(deep.suggested_max_iterations(Some(&seen(400, 300))), 1728);
    }

    #[test]
    fn the_budget_settles_rather_than_saws() {
        // Most samples escape early, with a thin tail up to 390.
        let mut counts = vec![30; 540];
        counts.extend((0..12).map(|i| 45 + 3 * i));
        counts.extend((0..12).map(|i| 85 + 6 * i));
        counts.extend((0..8).map(|i| 170 + 18 * i));
        counts.extend([330, 350, 370, 390]);
        let seen_at = |budget: usize| {
            let depths = Depths::of(&counts, budget).unwrap();
            ViewProbe {
                focus: (0.0, 0.0),
                deep: depths.deep,
                capped: depths.capped as f64 / counts.len() as f64,
                tail: depths.tail,
                flat: false,
            }
        };
        let mut m = view((0.5, 0.5), 1e-3, 64, 64, 2000);
        let mut budgets = Vec::new();
        for _ in 0..12 {
            m.max_iterations = m.suggested_max_iterations(Some(&seen_at(m.max_iterations)));
            budgets.push(m.max_iterations);
        }
        assert!(budgets.iter().all(|&b| b > 390), "{budgets:?}");
        assert!(budgets.windows(2).all(|w| w[0] == w[1]), "{budgets:?}");
    }

    #[test]
    fn a_budget_of_zero_or_one_rises() {
        for start in [0, 1] {
            let m = view((0.5, 0.5), 1e-3, 64, 64, start);
            let next = m.suggested_max_iterations(None);
            assert!((64..=80).contains(&next), "from {start}: {next}");
        }
    }

    /// The reference's derivative grows very slowly here, which can look like an orbit inside the
    /// set.
    #[test]
    fn a_low_budget_beside_a_parabolic_point_rises() {
        for start in [64, 256, 600] {
            let mut m = view(SEAHORSE, 1e-12, 64, 64, start);
            let mut budgets = Vec::new();
            for _ in 0..8 {
                m.update_perturbation_state();
                m.max_iterations = m.suggested_max_iterations(None);
                budgets.push(m.max_iterations);
            }
            // The centre escapes at 3088.
            assert!(
                budgets[7] > 3088 && budgets[6] == budgets[7],
                "from {start}: {budgets:?}"
            );
        }
    }

    /// The reference passes near zero once a period, which shrinks the delta below f32's range.
    /// Compares a row of pixels with high-precision iteration.
    #[test]
    fn a_view_beside_a_deep_minibrot_matches_high_precision() {
        let m = ready("minibrot60", 16, 9);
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
            let exact = compute_orbit(&c, m.max_iterations, m.bailout, None)
                .unwrap()
                .escape_iteration();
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
            let pixels = m.image(1);
            assert_eq!(rgba(&pixels, 64, 32, 24), INSIDE, "{rendering}");
            assert_ne!(rgba(&pixels, 64, 0, 0), INSIDE, "{rendering}");
        }
    }

    /// They may differ only where Fast fills over an escaping channel thinner than a pixel.
    #[test]
    fn fast_draws_what_smooth_draws() {
        let mut turned = view((-0.743_643_9, 0.131_825_9), 1e-3, 120, 80, 2000);
        turned.rotation = 0.5;
        let mut deep = view(SEAHORSE, 1e-12, 96, 64, 3000);
        deep.update_perturbation_state();
        assert!(deep.perturbation_active);
        let shaded = Shading {
            distance: true,
            relief: true,
            ..Default::default()
        };
        for mut fast in [view((-0.6, 0.0), 1.4, 160, 120, 300), turned, deep] {
            fast.rendering = Rendering::Fast;
            for shading in [Shading::default(), shaded] {
                fast.shading = shading;
                let (a, b) = (fast.image(1), smooth(&fast));
                let differing: Vec<_> = a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).collect();
                assert!(differing.iter().all(|(x, _)| *x == INSIDE));
                assert!(differing.len() * 1000 < fast.width * fast.height, "{}", differing.len());
            }
        }
    }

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
        // Two tiles sharing a column, where both may iterate the same pixel.
        let edges = 2 * (2 * FAST_TILE + 1) + 3 * (FAST_TILE - 1);
        assert!(
            iterated >= edges && iterated < edges + FAST_TILE + 1,
            "{iterated} of {edges}"
        );
    }

    /// Through the inner view and up the ladder, against every step in f64.
    #[test]
    fn pixels_leave_a_minibrot_where_the_steps_do() {
        // The second time next to the minibrot and closer, where neighbours stay together.
        for (name, closer) in [("minibrot60", 1.0), ("minibrot298", 1.0), ("minibrot60", 0.02)] {
            let mut m = ready(name, 160, 90);
            m.zoom_toward_offset((-0.7 * m.zoom.x, -0.6 * m.zoom.y), closer);
            m.update_perturbation_state();
            let inner = m.inner().expect("beside a minibrot");
            let sampler = inner.view.frame_sampler(PIXEL_CENTRE);
            let (orbit, basis) = (m.active_orbit().unwrap(), m.perturbation_basis());
            let k0 = 2f64.powi(basis.scale_exponent);
            let starts = basis.starts.as_ref().unwrap();
            let layout = basis.jumps.as_ref().unwrap().key.layout();
            let z = |i: usize| orbit.precise_value(i);
            let (mut left, mut sloped, mut worst, mut worst_slope) = (0, 0, 0.0f64, 0.0f64);
            for index in (0..160 * 90).step_by(37) {
                let (x, y) = pixel_centre(index, m.width);
                let (_, returns, leaving) = inner.view.sample_carrying::<Dzdc, ()>(&sampler, x, y, &mut ());
                if returns >= inner.view.max_iterations {
                    continue;
                }
                let d = (basis.at(x, y), basis.scale_exponent);
                let spread = (starts.spread - 2 * starts.power, basis.jump_limits.landing);
                let out = inner
                    .ladder
                    .leave(leaving.z(), leaving.parts(), d, spread, layout)
                    .expect("a way out");
                let n = returns * inner.ladder.period as usize + out.n;
                let dc = basis.at(x, y).map(|part| part as f64 * k0);
                let (mut d, mut slope, mut m, mut full) = ([0.0; 2], ([0.0; 2], 0), 0, [0.0; 2]);
                for _ in 0..n {
                    let (re, im) = (2.0 * full[0], 2.0 * full[1]);
                    let next = cmul([re, im], slope.0);
                    slope.0 = [next[0] + 2f64.powi(-slope.1), next[1]];
                    if slope.0[0].hypot(slope.0[1]) > 1e100 {
                        slope = (slope.0.map(|part| part * 2f64.powi(-300)), slope.1 + 300);
                    }
                    let at = z(m);
                    let step = cmul([2.0 * at[0] + d[0], 2.0 * at[1] + d[1]], d);
                    d = [step[0] + dc[0], step[1] + dc[1]];
                    m += 1;
                    let at = z(m);
                    full = [at[0] + d[0], at[1] + d[1]];
                    if full[0].hypot(full[1]) < d[0].hypot(d[1]) || m + 1 >= orbit.values.len() {
                        (d, m) = (full, 0);
                    }
                }
                let at = [0, 1].map(|part| out.at.0[part] as f64 + out.at.1[part] as f64);
                let off = (at[0] - full[0]).hypot(at[1] - full[1]);
                let apart = slope.0[0].hypot(slope.0[1]) * 2f64.powi(slope.1) * pixel_distance(&basis, k0);
                let scale = 2f64.powi(out.slope.1 - slope.1);
                let slope_off = [0, 1].map(|part| out.slope.0[part] as f64 * scale - slope.0[part]);
                let slope_off = slope_off[0].hypot(slope_off[1]) / slope.0[0].hypot(slope.0[1]);
                (left, worst) = (left + 1, worst.max(off / apart));
                // Where neighbours are far apart, the slope isn't a pixel's own.
                if apart < 0.1 * at[0].hypot(at[1]) {
                    (sloped, worst_slope) = (sloped + 1, worst_slope.max(slope_off));
                }
            }
            assert!(left > 100 && worst < 1e-3, "{name}: {left} left, off by {worst} pixels");
            assert!(
                worst_slope < 1e-4 && (closer == 1.0 || sloped > 100),
                "{name}: {sloped}, {worst_slope}"
            );
        }
    }

    fn pixel_distance(basis: &PerturbationBasis, k0: f64) -> f64 {
        k0 * (basis.d_step_x[0] as f64).hypot(basis.d_step_x[1] as f64)
    }

    /// On views that iterate directly, that jump, and that do neither.
    #[test]
    fn pixels_side_by_side_get_what_they_would_one_by_one() {
        let mut kinds = [0; 3];
        let zooms = [2.0, 1e-2, 1e-3, 2e-5, 3e-6, 1e-8, 1e-11, 1e-16, 1e-30];
        for (zoom, rotation) in zooms.into_iter().flat_map(|zoom| [(zoom, 0.0), (zoom, 0.6)]) {
            let mut m = ready("deep10", 160, 90);
            m.set_centre(m.centre());
            m.rotation = rotation;
            m.max_iterations = 5000;
            m.set_zoom(zoom);
            m.update_perturbation_state();
            m.always_jump();
            let sampler = m.frame_sampler(PIXEL_CENTRE);
            let mut found = vec![None; m.width * m.height];
            let all = 0..found.len();
            let several = m.sample_many::<(), ()>(&sampler, all, Patience::ENDLESS, |index, result| {
                assert!(found[index].replace(result).is_none(), "{index} came twice");
            });
            kinds[if !several { 2 } else { m.perturbation_active() as usize }] += 1;
            for (index, found) in found.into_iter().enumerate().filter(|_| several) {
                let (x, y) = pixel_centre(index, m.width);
                let (norm_sq, iterations) = m.sample(&sampler, x, y);
                let (got, n) = found.expect("every pixel comes back").counted(m.max_iterations);
                assert_eq!(n, iterations, "{zoom:e}, pixel {index}");
                assert!(
                    n >= m.max_iterations || got.to_bits() == norm_sq.to_bits(),
                    "{zoom:e}, pixel {index}"
                );
            }
        }
        assert!(kinds[0] >= 4 && kinds[1] >= 6, "{kinds:?}");
    }

    /// As a window does it: the inner view comes with the reference, and follows the zoom.
    #[test]
    fn a_deferred_minibrot_gets_its_inner_view() {
        let ready = ready("minibrot60", 64, 36);
        let mut m = state("minibrot60");
        m.set_resolution(64, 36);
        assert!(m.update_perturbation_state_deferred());
        m.adopt_reference(m.reference_job().run(None).unwrap());
        assert!(!m.update_perturbation_state_deferred() && m.inner().is_some());
        assert_eq!(m.escape_data(), ready.escape_data());
        for _ in 0..40 {
            m.zoom_toward_offset((0.0, 0.0), 0.9);
            if m.update_perturbation_state_deferred() {
                m.adopt_reference(m.reference_job().run(None).unwrap());
                assert!(!m.update_perturbation_state_deferred());
            }
            assert!(m.inner().is_some(), "zoom {:e}", m.zoom.x);
        }
    }

    /// The minibrot's filaments are thinner than a pixel, so no outline from the frame's edge
    /// reaches it.
    #[test]
    fn fast_finds_and_fills_a_capped_island() {
        let mut fast = view((-1.7549, 0.0), 0.03, FAST_TILE, FAST_TILE, 1000);
        fast.rendering = Rendering::Fast;
        let (a, b) = (fast.image(1), smooth(&fast));
        let black = |pixels: &[u8], index: usize| pixels[index * 4..][..4] == INSIDE;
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
        // Shaded pixels go one by one, so there it pays not to iterate them.
        let shaded = Shaded {
            lut: &fast.smooth_lut(),
            params: fast.shading_params(),
        };
        let mut frame = vec![UNSET; side * side];
        let traced = fast.trace::<Dzdc, ()>(&mut frame, PIXEL_CENTRE, &shaded, (), None);
        let iterated = traced.unwrap();
        assert!(iterated + inside / 2 < side * side, "{iterated} iterated");
    }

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

    #[test]
    fn the_smooth_lut_is_sampled_on_its_own_grid() {
        let m = Mandelbrot::default();
        let lut = m.build_smooth_lut();
        assert_eq!(lut.len(), COLORING_LUT_SIZE);
        let encode = Mandelbrot::encode;
        let last = COLORING_LUT_SIZE - 1;
        assert_eq!(Mandelbrot::sample_lut(&lut, 0.0), encode(lut[0]));
        assert_eq!(Mandelbrot::sample_lut(&lut, 1.0), encode(lut[last]));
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
        for entry in [0, 7, 1000, last] {
            let want = m.palette_color(entry as f32 / last as f32).to_rgba8();
            let got = encode(lut[entry]);
            assert!((0..3).all(|k| got[k].abs_diff(want[k]) <= 1), "entry {entry}");
        }
    }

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

    #[test]
    fn escape_data_is_what_the_render_shades() {
        for (zoom, rotation) in [(1.5, 0.0), (1e-12, 0.6)] {
            let mut m = view(SEAHORSE, zoom, 48, 32, 2000);
            m.rendering = Rendering::Smooth;
            m.rotation = rotation;
            m.update_perturbation_state();
            assert_eq!(m.perturbation_active, zoom < 1.0);
            let pixels = m.image(1);
            let lut = m.build_smooth_lut();
            let data = m.escape_data();
            assert_eq!(data.len(), 48 * 32);
            assert!(data.iter().any(|&(_, n)| n < m.max_iterations));
            for (i, &(norm_sq, n)) in data.iter().enumerate() {
                let want = if n < m.max_iterations {
                    assert!(norm_sq > m.bailout);
                    Mandelbrot::sample_lut(&lut, m.palette_position(norm_sq, n))
                } else {
                    INSIDE
                };
                assert_eq!(rgba(&pixels, 48, i % 48, i / 48), want, "pixel {i}");
            }
        }
    }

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
                let smooth = smooth(&m);
                assert!(coloured == smooth, "{mapping}, stripes {stripes}, shading {shading}");
                m.rendering = Rendering::Fast;
                if mapping == Mapping::Histogram {
                    assert!(m.image(1) == smooth, "{mapping}: Fast");
                }
            }
        }
        // Without a table every rank is zero.
        assert_eq!(m.palette_position(16.0, 5), m.cycle(m.phase));
        m.histogram = HistogramMode::Smoothed;
        let loaded = reloaded(&m);
        assert_eq!(
            (loaded.mapping, loaded.histogram),
            (Mapping::Histogram, HistogramMode::Smoothed)
        );
    }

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
        // `log2(log2 |z|)` is undefined here, so the position is clamped.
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
        let palettes: Vec<_> = (0..palette::all().len())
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
        // The centre of the period-3 bulb, which only cycle detection can recognise.
        let c = Complex32::new(-0.122_561_17, 0.744_861_8);
        assert!(!Mandelbrot::is_interior(&c));
        let escape = |c: &Complex32| m.iterate_with::<(), ()>(c, DirectStart::default, &mut ()).1;
        assert_eq!(escape(&c), 100_000);
        assert!(escape(&Complex32::new(0.5, 0.5)) < 10);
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
        assert_eq!(m.max_iterations, 777);
    }

    #[test]
    fn a_table_whose_runs_cover_little_is_dropped() {
        let levels = |name: &str, stripes: bool| {
            let mut m = state(name);
            m.stripes.enabled = stripes;
            m.update_perturbation_state();
            m.active_orbit().unwrap().bla.levels()
        };
        assert_eq!(levels("deep45_i", false), 0);
        // It stays around a reference inside the set, and beside a minibrot if there can't be an inner view.
        assert!(levels("deep_interior", false) > 0);
        assert!(levels("minibrot60", true) > 0);
        assert_eq!(levels("minibrot60", false), 0);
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

        m.set_zoom(1e-2);
        m.update_perturbation_state();
        assert!(!m.perturbation_active && m.high_precision_position.is_some());
    }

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

    #[test]
    fn the_exact_centre_follows_the_depth_without_an_orbit() {
        let mut light = view(SEAHORSE, 1e-3, 64, 48, 300);
        let mut full = light.clone();
        assert!(!light.update_high_precision_position());
        assert!(light.high_precision_position.is_none());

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

    #[test]
    fn a_centre_inside_the_set_is_its_own_reference() {
        let mut m = view(RABBIT, 1e-9, 64, 48, 2000);
        m.update_perturbation_state();
        assert_eq!(m.reference_offset(), (0.0, 0.0));
        assert_eq!(m.active_orbit().unwrap().escape_iteration(), 2000);
    }

    /// The first zoom searches in f64, the second by perturbation. The centre escapes at 3088, so
    /// it does not win outright.
    #[test]
    fn the_search_finds_a_reference_at_least_as_good_as_the_centre() {
        for zoom in [1e-8, 1e-14] {
            let mut m = view(SEAHORSE, zoom, 64, 48, 5000);
            m.rotation = 0.4;
            m.update_perturbation_state();
            let hp = m.high_precision_position.clone().unwrap();
            let centre = compute_orbit(&hp, 5000, m.bailout, None).unwrap().escape_iteration();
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
        let lengths = |(x, _): (f64, f64)| [5, 9, 9, 3, 12, 12, 7][x as usize % 7];
        // 12 appears first at index 4.
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 1000, None, lengths),
            Ok((12, (4.0, 0.0)))
        );
        assert_eq!(
            longest_lived(&candidates, (20, (-1.0, -1.0)), 1000, None, lengths),
            Ok((20, (-1.0, -1.0)))
        );
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 9, None, lengths),
            Ok((9, (1.0, 0.0)))
        );
        let late = |(x, _): (f64, f64)| if x as usize == 35 { 50 } else { 1 };
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 50, None, late),
            Ok((50, (35.0, 0.0)))
        );
    }

    #[test]
    fn a_cancelled_search_answers_nothing() {
        let candidates: Vec<(f64, f64)> = (0..40).map(|i| (i as f64, 0.0)).collect();
        let tested = std::sync::atomic::AtomicUsize::new(0);
        let cancel = Cancel::new();
        cancel.cancel();
        let counted = |_| {
            tested.fetch_add(1, Ordering::Relaxed);
            1
        };
        assert_eq!(
            longest_lived(&candidates, (0, (0.0, 0.0)), 1000, Some(&cancel), counted),
            Err(Cancelled)
        );
        assert_eq!(tested.load(Ordering::Relaxed), 0, "no candidate is tested");
    }

    #[test]
    fn a_cancelled_reference_job_returns_nothing() {
        use std::time::{Duration, Instant};

        let m = view(SEAHORSE, 1e-12, 64, 48, 2000);
        let cancel = Cancel::new();
        let wanted = m.reference_job().run(Some(&cancel)).unwrap();
        cancel.cancel();
        assert!(m.reference_job().run(Some(&cancel)).is_none());
        let mut fresh = m.clone();
        fresh.update_perturbation_state();
        assert_eq!(wanted.0.orbit.values, fresh.active_orbit().unwrap().values);

        let mut turned = fresh.clone();
        turned.rotation = 1.0;
        turned.replace_reference();
        assert_eq!(
            turned.update_perturbation_state_cancellable(Some(&cancel)),
            Err(Cancelled)
        );
        assert!(Arc::ptr_eq(
            &turned.reference.as_ref().unwrap().orbit,
            fresh.active_orbit().unwrap()
        ));

        // Just past the cusp, every candidate takes millions of steps to escape.
        let slow = view((0.25 + 1e-12, 0.0), 1e-12, 64, 48, MAX_ITERATIONS);
        let job = slow.reference_job();
        let cancel = Cancel::new();
        let stop = cancel.clone();
        let running = std::thread::spawn(move || job.run(Some(&stop)));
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

    /// Cancels the frame from inside its first pixel.
    #[derive(Clone, Copy)]
    struct GivesUp<'a>(&'a Cancel);

    impl Stripe for GivesUp<'_> {
        const ON: bool = true;
        fn pass(&mut self, _: usize, _: usize, _: impl FnOnce() -> [f32; 2]) {
            self.0.cancel();
        }
        fn steps(&self) -> usize {
            0
        }
        fn start(&mut self, _: [f32; 2]) {}
        fn end(&mut self, _: f32) {}
        fn average(&self, _: f32) -> f32 {
            0.0
        }
    }

    #[test]
    fn a_cancelled_render_stops_early() {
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
            let (start, cancel) = (GivesUp(&cancel), Some(&cancel));
            let mut pixels = vec![0xAB; m.width * m.height * 4];
            let given_up = if mapping == Mapping::Histogram {
                m.escapes_carrying(PIXEL_CENTRE, start, cancel).map(|_| ())
            } else {
                m.render_carrying(&mut pixels, PIXEL_CENTRE, start, cancel)
            };
            assert_eq!(given_up, Err(Cancelled), "{rendering}");
            assert!(
                2 * untouched(&pixels) > m.width * m.height,
                "{rendering}: {} of {} pixels drawn",
                m.width * m.height - untouched(&pixels),
                m.width * m.height
            );
        }
    }

    /// Fuzz case 703322. The centre holds more bits than the zoom needs, so the search rounds it
    /// and the reference lands slightly off-centre.
    #[test]
    fn a_new_reference_is_measured_as_the_next_update_measures_it() {
        let mut m = view((-880.27, 369.41), 1.1e-27, 64, 48, 100);
        assert_eq!(required_precision_bits(m.zoom.x), 153);
        // At 153 bits the centre's last bit is 2^-143. Rounding moves the reference by that much,
        // just enough to round `max_delta` up.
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
        let update = m.reference_job().run(None).unwrap();
        assert_eq!(update.0.orbit.values, wanted.active_orbit().unwrap().values);
        m.adopt_reference(update);
        assert!(!m.update_perturbation_state_deferred(), "nothing left to do");
        assert_eq!(m.reference_offset(), wanted.reference_offset());
        let orbit = m.active_orbit().cloned().unwrap();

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
            m.adopt_reference(m.reference_job().run(None).unwrap());
            assert!(!m.update_perturbation_state_deferred());
            let (got, want) = (m.active_orbit().unwrap(), wanted.active_orbit().unwrap());
            assert_eq!((&got.values, got.bla.max_delta), (&want.values, want.bla.max_delta));
        }

        let mut shallow = view(SEAHORSE, 1e-3, 64, 48, 2000);
        assert!(!shallow.update_perturbation_state_deferred());
        assert!(shallow.active_orbit().is_none());
    }

    #[test]
    fn a_budget_raised_over_the_same_view_is_what_a_search_would_find() {
        // Just above the period-8 and period-11 minibrots on the antenna: the centre escapes, but
        // lower candidates are inside.
        let above = |nucleus: f64, reach: f64| (nucleus, 1.2 * reach);
        let mut minibrot = state("minibrot60");
        minibrot.set_resolution(64, 48);
        minibrot.max_iterations = 1000;
        let views = [
            // The nucleus of the period-3 bulb: the centre wins.
            view(RABBIT, 1e-12, 64, 48, 1000),
            // Inside the cardioid by its cusp, still converging at the budget.
            view((0.2499, 0.0), 1e-12, 64, 48, 1000),
            // The centre escapes at 3088, so a budget raised past that searches again.
            view(SEAHORSE, 1e-14, 64, 48, 1000),
            // Nothing reaches the budget, in f64 or by perturbation.
            view(SEAHORSE, 1e-8, 64, 48, 4000),
            view(SEAHORSE, 1e-14, 64, 48, 4000),
            // A candidate reaches the budget, in f64 or by perturbation.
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
        for won in ["Cen", "Lon", "F64", "Per"] {
            assert!(
                extended.iter().any(|w| w == won),
                "{won} never carried on: {extended:?}"
            );
        }
        assert!(!searched.is_empty(), "nothing was searched again");
    }

    /// f64 rounds this centre off its minibrot, so only high precision sees that it never escapes.
    #[test]
    fn a_raised_budget_extends_a_centre_that_escapes_in_f64() {
        let guess = complex_from_f64(0.0, 1.0, 160) + complex_from_f64(6e-10, 8e-10, 160);
        let period = ball_period(&guess, 2.5e-10, 1000).unwrap();
        let centre = nucleus(&guess, period).unwrap().c;
        let [re, im] = to_f64_parts(&centre);
        let f64_length = test_orbit_f64(re, im, 1000, Mandelbrot::default().bailout as f64);
        assert!(f64_length < 1000);
        for (zoom, budget, extends) in [
            (1e-12, 1000, true),
            (1e-12, f64_length - 1, true),
            (5e-10, 1000, true),
            // Here the f64 grid was never tried, and could win under the new budget.
            (5e-10, f64_length - 1, false),
        ] {
            let mut m = view((0.0, 1.0), zoom, 64, 48, budget);
            m.set_centre(centre.clone());
            m.update_perturbation_state();
            let won = m.reference.as_ref().unwrap().search.as_ref().unwrap().won;
            assert!(matches!(won, Won::Centre), "{won:?}");
            m.max_iterations = 4000;
            let mut fresh = m.clone();
            fresh.find_and_compute_reference(None).unwrap();
            assert_eq!(m.extend_reference(None).unwrap(), extends, "{zoom:e} from {budget}");
            if extends {
                assert!(same_orbit(m.active_orbit().unwrap(), fresh.active_orbit().unwrap()));
                assert_eq!(m.reference_offset(), fresh.reference_offset());
            }
        }
    }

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
        let loaded = reloaded(&m);
        assert_eq!((loaded.position.x, loaded.position.y), (m.position.x, m.position.y));
        assert_eq!(
            (loaded.zoom.x, loaded.zoom.y, loaded.rotation),
            (m.zoom.x, m.zoom.y, m.rotation)
        );
        assert_eq!((loaded.max_iterations, loaded.selected_palette), (1234, 2));
        assert_eq!(loaded.high_precision_position, m.high_precision_position);
        assert!(!loaded.perturbation_active && loaded.active_orbit().is_none());

        // An old dump: removed fields, missing fields, and a palette that no longer exists.
        let old = r#"{"width": 640, "height": 360, "position": {"x": -0.5, "y": 0.0},
            "zoom": {"x": 2.0, "y": 1.125}, "selected_palette": 99,
            "perturbation_dirty": true, "reference_point": null}"#;
        let loaded = Mandelbrot::load_state(old).unwrap();
        assert_eq!((loaded.width, loaded.selected_palette, loaded.rotation), (640, 0, 0.0));
        assert_eq!(loaded.max_iterations, Mandelbrot::default().max_iterations);
        assert!(Mandelbrot::load_state("not json").is_err());
    }

    #[test]
    fn a_dump_keeps_its_stripes() {
        let mut m = view(SEAHORSE, 1e-3, 64, 48, 500);
        m.stripes = Stripes {
            enabled: true,
            density: 7,
            blend: 0.25,
            memory: 40.0,
        };
        let loaded = reloaded(&m);
        assert_eq!(loaded.stripes, m.stripes);
        let old = Mandelbrot::load_state(r#"{"width": 64, "height": 48}"#).unwrap();
        assert_eq!(old.stripes, Stripes::default());
        assert!(!old.stripes.enabled);
        let wild = Mandelbrot::load_state(r#"{"stripes": {"enabled": true, "density": 400, "blend": 7}}"#).unwrap();
        assert_eq!((wild.stripes.density, wild.stripes.blend), (32, 1.0));
        assert_eq!(wild.stripes.memory, Stripes::default().memory);
    }

    /// The GPU gets the inner view's own frame. A height that is off in its last digit can start a tile elsewhere.
    #[test]
    fn a_frame_sees_its_inner_view_as_that_sees_itself() {
        let mut m = ready("minibrot60", 96, 54);
        for _ in 0..40 {
            m.set_zoom(0.93 * m.zoom.x);
            m.update_perturbation_state();
            let sampler = m.frame_sampler(PIXEL_CENTRE);
            let Sampler::Nested(inner, within, ..) = &sampler else {
                panic!("beside a minibrot");
            };
            let own = inner.view.frame_sampler(PIXEL_CENTRE);
            let (Sampler::Perturbed(_, a, _), Sampler::Perturbed(_, b, _)) = (&**within, &own) else {
                panic!("a deep one");
            };
            let starts = [a, b].map(|basis| Arc::as_ptr(basis.starts.as_ref().unwrap()));
            assert_eq!(starts[0], starts[1], "zoom {:e}", m.zoom.x);
        }
    }

    /// The GPU takes them for zero.
    #[test]
    fn a_hardly_turned_view_has_no_subnormal_steps() {
        for (name, zoom) in [("deep10", 1e-10), ("deep10", 1e-3), ("deep10", 1.0)] {
            let mut m = ready(name, 96, 54);
            (m.rotation, m.zoom) = (1e-38, Vector::new(zoom, zoom * 0.5625));
            let basis = m.view_basis();
            let deep = m.perturbation_basis();
            let steps = [basis.step_x, basis.step_y, deep.d_step_x, deep.d_step_y];
            assert!(steps.iter().flatten().all(|step| !step.is_subnormal()), "{zoom:e}");
        }
    }

    /// The point of a minibrot of this period where its own `i` is, which has detail at any depth.
    fn preperiodic(near: &CBig, period: usize, precision: usize) -> CBig {
        let number = |re: f64| complex_from_f64(re, 0.0, precision);
        let (one, two) = (number(1.0), number(2.0));
        let mut c = with_precision(near.clone(), precision);
        // Newton's method on z₃ₚ + zₚ = 0.
        for _ in 0..14 {
            let (mut z, mut slope) = (c.clone(), one.clone());
            let mut sum = (number(0.0), number(0.0));
            for n in 2..=3 * period {
                slope = &two * &z * &slope + &one;
                z = &z * &z + &c;
                if n == period || n == 3 * period {
                    sum = (sum.0 + &z, sum.1 + &slope);
                }
            }
            c = with_precision(&c - sum.0 / sum.1, precision);
        }
        c
    }

    /// Far below a minibrot's size, where its bend is too small for f64.
    #[test]
    fn deep_inside_a_minibrot_pixels_escape_when_they_should() {
        let near = inside("minibrot60", [0.0, 1.0], 1e-3, 300, (64, 36)).centre();
        let centre = preperiodic(&near, 81, 1200);
        for zoom in [1e-150, 1e-200, 1e-280] {
            let mut m = Mandelbrot::default();
            m.set_resolution(64, 36);
            m.set_centre(centre.clone());
            m.set_zoom(zoom);
            m.max_iterations = 800 * 81;
            m.update_perturbation_state();
            let mut tabled = m.clone();
            tabled.keep_table();
            let [counts, expected] = [&m, &tabled].map(|m| m.escape_frame().escape);
            let off = counts.iter().zip(&expected).filter(|(a, b)| a[0].abs_diff(b[0]) > 2);
            assert!(off.count() < counts.len() / 50, "zoom {zoom:e}");
        }
    }

    /// The shortest memory still joins the bands of equal counts smoothly.
    #[test]
    fn stripes_that_only_remember_one_step_are_like_those_of_hardly_more() {
        let mut m = Mandelbrot::default();
        m.set_resolution(192, 108);
        m.max_iterations = 5000;
        m.set_centre(complex_from_f64(-0.7334772262591661, 0.18438355317089106, 120));
        m.set_zoom(8.805384687000462e-13);
        let [one, more] = [1.0, 1.0002].map(|memory| {
            (m.stripes.enabled, m.stripes.memory) = (true, memory);
            m.update_perturbation_state();
            assert!(m.perturbation_basis().jumps.is_some());
            m.escape_frame()
        });
        let of = |frame: &EscapeFrame, i: usize| f32::from_bits(frame.extra.as_ref().unwrap()[i][0]);
        let off = (0..one.escape.len())
            .filter(|&i| one.escape[i] == more.escape[i] && (of(&one, i) - of(&more, i)).abs() > 0.02);
        assert_eq!(off.count(), 0);
    }

    #[test]
    fn a_lower_bailout_draws_as_if_it_had_always_been() {
        let mut m = Mandelbrot {
            position: Vector::new(-0.745, 0.2),
            ..Mandelbrot::default()
        };
        m.set_resolution(160, 90);
        m.set_zoom(1e-3);
        m.bailout = 65536.0;
        m.escape_frame();
        m.bailout = 4.0;
        let after = m.escape_frame().escape;
        // Another view, so that nothing is kept.
        let mut other = m.clone();
        other.position = Vector::new(0.1, 0.1);
        other.escape_frame();
        assert!(after == m.escape_frame().escape);
    }

    #[test]
    fn turning_stripes_on_or_off_is_like_opening_the_view_that_way() {
        let means = |m: &Mandelbrot| {
            let table = m.active_orbit().unwrap().bla.levels();
            (table, m.perturbation_basis().jumps.is_some(), m.inner().is_some())
        };
        for name in ["minibrot60", "minibrot6", "deep10"] {
            let mut m = ready(name, 96, 54);
            for enabled in [true, false, true] {
                m.stripes.enabled = enabled;
                let mut deferred = m.clone();
                m.update_perturbation_state();
                while deferred.update_perturbation_state_deferred() {
                    let reference = deferred.reference_job().run(None).expect("not cancelled");
                    deferred.adopt_reference(reference);
                }
                let mut opened = state(name);
                opened.set_resolution(96, 54);
                opened.stripes.enabled = enabled;
                opened.update_perturbation_state();
                let turned = [means(&m), means(&deferred)];
                assert_eq!(turned, [means(&opened); 2], "{name}, stripes {enabled}");
            }
        }
    }

    /// Runs sum the reference's stripe terms in place of the pixel's, so the averages agree only
    /// approximately.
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
            m.keep_table();
            let orbit = m.active_orbit().unwrap().clone();
            assert!(orbit.bla.levels() > 4);
            let mut stepped = m.clone();
            stepped.reference.as_mut().unwrap().orbit = Arc::new(orbit.without_bla());
            assert_eq!(stepped.active_orbit().unwrap().bla.levels(), 0);
            let averages = |m: &Mandelbrot| -> Vec<(u32, f32)> {
                let frame = m.escape_frame();
                let average = frame.extra.unwrap().into_iter().map(|extra| f32::from_bits(extra[0]));
                frame.escape.iter().map(|&[n, _]| n).zip(average).collect()
            };
            let mut errors: Vec<f32> = averages(&m)
                .iter()
                .zip(&averages(&stepped))
                .filter(|((n, _), (k, _))| n == k && *n != NOT_ESCAPED)
                .map(|((_, a), (_, b))| (a - b).abs())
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

    #[test]
    fn the_escapes_colour_into_the_render_with_stripes_too() {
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
            let frame = m.escape_frame();
            assert!(frame.escape.iter().any(|&[n, _]| n != NOT_ESCAPED));
            let mut pixels = vec![0u8; 48 * 32 * 4];
            m.colour_escapes(&frame, &mut pixels);
            assert!(pixels == m.image(1), "zoom {zoom}, stripes {enabled}, wraps {wraps}");
        }
    }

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
        let loaded = reloaded(&m);
        assert_eq!(loaded.shading, m.shading);
        let old = Mandelbrot::load_state(r#"{"width": 64, "height": 48}"#).unwrap();
        assert_eq!(old.shading, Shading::default());
        assert!(!old.shading.active());
        let partial =
            Mandelbrot::load_state(r#"{"shading": {"relief": true, "light_angle": -45, "specular": 1e9}}"#).unwrap();
        assert!(partial.shading.relief && !partial.shading.distance);
        assert_eq!((partial.shading.light_angle, partial.shading.specular), (315.0, 2.0));
    }

    /// `(|z|, |∂z/∂c|, count)` at escape.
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

    fn distances(m: &Mandelbrot) -> Vec<Option<f32>> {
        let mut m = m.clone();
        m.shading.distance = true;
        let frame = m.escape_frame();
        let extra = frame.extra.unwrap();
        let distance = |(&[n, _], extra): (&[u32; 2], &[u32; 4])| {
            (n != NOT_ESCAPED).then(|| float::exp2(f32::from_bits(extra[1])))
        };
        frame.escape.iter().zip(&extra).map(distance).collect()
    }

    /// Compares with `2·|z|·ln|z| / |∂z/∂c|` in f64, from the same `c` the f32 loops see.
    #[test]
    fn the_distance_estimate_matches_f64() {
        let shallow = view(SEAHORSE, 1e-3, 48, 32, 2000);
        let mut deep = view(SEAHORSE, 2e-6, 48, 32, 3000);
        deep.rotation = 0.3;
        deep.update_perturbation_state();
        assert!(!shallow.perturbation_active && deep.perturbation_active);
        for m in [shallow, deep] {
            let (direct, perturbed) = (m.view_basis(), m.perturbation_basis());
            let spacing = 2.0 * m.zoom.x / 48.0;
            let (distances, escapes) = (distances(&m), m.escape_data());
            let mut errors = Vec::new();
            for (index, (&distance, &(_, count))) in distances.iter().zip(&escapes).enumerate() {
                assert_eq!(distance.is_none(), count >= m.max_iterations);
                let Some(distance) = distance else { continue };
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
                // Skip chaotic pixels, where the f32 orbit has left the f64 one.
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
            assert!(errors.len() >= 50, "{} compared", errors.len());
            // In log2, so 1e-3 is 0.07%.
            let (median, worst_percentile) = (at(0.5), at(0.99));
            assert!(
                median < 1e-4 && worst_percentile < 1e-3,
                "zoom {:e}: {median:e} {worst_percentile:e}",
                m.zoom.x
            );
        }
    }

    /// The reference passes as close to zero as the pixels do here, which can saturate the scaled
    /// `z`.
    #[test]
    fn the_distance_through_runs_is_the_exact_loops_beside_a_deep_minibrot() {
        let (errors, tally) = distance_errors(&tabled("minibrot298", 48, 27), false, 7);
        assert!(tally.runs_taken() > 0);
        assert!(errors.len() > 50, "{}", errors.len());
        let (median, worst) = (errors[errors.len() / 2], errors[errors.len() - 1]);
        assert!(median < 0.01 && worst < 0.1, "median {median}, worst {worst}");
    }

    #[test]
    fn shading_darkens_toward_the_boundary() {
        let mut m = view((-0.5, 0.0), 1.5, 96, 64, 300);
        m.rendering = Rendering::Smooth;
        let plain = m.image(1);
        m.shading.distance = true;
        let shaded = m.image(1);
        let distances = distances(&m);
        let brightness = |p: &[u8]| p[..3].iter().map(|&c| c as u32).sum::<u32>();
        let (mut near, mut far) = (0, 0);
        for ((p, q), d) in plain.chunks(4).zip(shaded.chunks(4)).zip(&distances) {
            let Some(d) = *d else { continue };
            // This close, the colour keeps under a third of its light, about half in sRGB.
            if d < 0.25 {
                assert!(brightness(q) * 10 < brightness(p) * 7 + 10, "{d}: {p:?} to {q:?}");
                near += 1;
            } else if d > 16.0 {
                assert_eq!(p, q);
                far += 1;
            }
        }
        assert!(near > 50 && far > 50, "{near} near, {far} far");
    }

    #[test]
    fn a_dump_keeps_its_mapping() {
        let old = Mandelbrot::load_state(r#"{"width": 64, "height": 48, "coloring": "LCH", "exponent": 1.3}"#).unwrap();
        assert_eq!(old.mapping, Mapping::Budget);
        assert!(!old.reverse);
        let mut m = Mandelbrot::default();
        (m.mapping, m.density, m.phase) = (Mapping::Cyclic, 0.3, 0.75);
        let loaded = reloaded(&m);
        assert_eq!(
            (loaded.mapping, loaded.density, loaded.phase),
            (Mapping::Cyclic, 0.3, 0.75)
        );
        (m.mapping, m.period, m.reverse) = (Mapping::Linear, 37, true);
        let loaded = reloaded(&m);
        assert_eq!(
            (loaded.mapping, loaded.period, loaded.reverse),
            (Mapping::Linear, 37, true)
        );
        let none = Mandelbrot::load_state(r#"{"mapping": "Linear", "period": 0}"#).unwrap();
        assert_eq!(none.period, DEFAULT_PERIOD);
        let long = Mandelbrot::load_state(r#"{"period": 4000000000}"#).unwrap();
        assert_eq!(long.period, *PERIOD_RANGE.end());
        assert!(Mandelbrot::load_state(r#"{"mapping": "Spiral"}"#).is_err());
    }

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
            let next = f32::from_bits(x.to_bits() + 1);
            assert!((fold(next) - fold(x)).abs() <= 2.0 * (next - x) + f32::EPSILON, "{x}");
            x = x * 1.001 + 0.0137;
        }
        // Negative input still lands on the ramp.
        assert!((0.0..=1.0).contains(&fold(-1e-12)) && (0.0..=1.0).contains(&fold(-3.7)));
    }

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
            // At the lowest counts the position clamps to zero under any budget.
            if iterations > 4 {
                assert_ne!(
                    budget.palette_position(norm_sq, iterations),
                    raised.palette_position(norm_sq, iterations)
                );
            }
        }
        let before = m.palette_position(norm_sq, 40);
        m.phase += 1.0;
        assert!((m.palette_position(norm_sq, 40) - before).abs() < 1e-5);
        // At the largest budget and density, steps are no coarser than the table, and counts ten
        // apart differ.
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
        // The whole iterations and the fraction join up across a cycle boundary.
        m.period = 1000;
        let (end, start) = (m.palette_position(1e10, 999_999), m.palette_position(1e10, 1_000_000));
        assert!(apart(end as f64, start as f64) < 1.5e-3, "{end} {start}");
    }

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
        for (i, palette) in palette::all().iter().enumerate() {
            m.selected_palette = i;
            assert_eq!(m.wraps(), palette.cyclic);
            assert_eq!(m.palette_map()[3], palette.cyclic as u32);
        }
        (m.mapping, m.selected_palette) = (Mapping::Cyclic, 3);
        let x = 0.3 * (Mandelbrot::smoothed(70_000.0, 40) as f64 + 1.0).log2() + 0.75;
        assert!((m.palette_position(70_000.0, 40) as f64 - x.rem_euclid(1.0)).abs() < 1e-5);
        assert_eq!(m.cycle(2.25), 0.25);
        assert_eq!(wrap(-0.25), 0.75);
        m.selected_palette = 0;
        assert_eq!(m.cycle(2.75), 0.5);
    }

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

    #[test]
    fn a_new_budget_recolours_only_what_it_lets_escape() {
        let mut m = view(SEAHORSE, 1e-4, 96, 64, 400);
        (m.mapping, m.density) = (Mapping::Cyclic, 0.4);
        let mut raised = m.clone();
        raised.max_iterations = 450;
        let (low, high) = (m.image(1), raised.image(1));
        let escaped = |p: &[u8]| p != INSIDE;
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
        let (low, high) = (budget(&m).image(1), budget(&raised).image(1));
        let recoloured = low
            .chunks(4)
            .zip(high.chunks(4))
            .filter(|(p, q)| escaped(p) && p != q)
            .count();
        assert!(recoloured * 2 > low.len() / 4, "by the budget, {recoloured} recoloured");
        m.rendering = Rendering::Fast;
        assert_eq!(m.image(1), smooth(&m));
    }

    #[test]
    fn the_palette_table_is_in_gamut_and_mapped_where_it_was_not() {
        let m = Mandelbrot {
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
        // About a third of the LCH ramp.
        assert!((1300..1700).contains(&outside), "{outside} entries outside sRGB");
        for palette in palette::all().iter().chain([palette::lch()]) {
            for i in 0..COLORING_LUT_SIZE {
                let c = palette.color(i as f32 / last);
                assert!(
                    [c.r, c.g, c.b].iter().all(|v| (0.0..=1.0).contains(v)),
                    "{}: {i}",
                    palette.name
                );
            }
        }
    }

    /// A transparent pixel means a NaN reached a colour.
    fn renders_opaque(m: &Mandelbrot) -> bool {
        let mut small = m.clone();
        small.set_resolution(16, 9);
        small.update_perturbation_state();
        small.image(1).chunks(4).all(|p| p[3] == 0xFF)
    }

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
            r#""chunk_size": 0, "period_length": "none""#,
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
                // serde refuses a repeated key.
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
                assert!((1..=MAX_ITERATIONS).contains(&m.max_iterations), "{json}");
                assert!(m.exponent.is_finite() && m.exponent > 0.0, "{json}");
                assert!(
                    DENSITY_RANGE.contains(&m.density) && (0.0..1.0).contains(&m.phase),
                    "{json}"
                );
                assert!(m.selected_palette < palette::all().len());
                assert!(m.position.x.abs() as f64 <= MAX_ZOOM && m.position.y.abs() as f64 <= MAX_ZOOM);
                if let Some(hp) = &m.high_precision_position {
                    let [x, y] = to_f64_parts(hp);
                    assert_eq!((x as f32, y as f32), (m.position.x, m.position.y), "{json}");
                }
                assert!(renders_opaque(&m), "{json}");
            }
        }
    }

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

    #[test]
    fn a_dumps_centre_is_its_high_precision_one_at_a_usable_precision() {
        let dump = |hp: &CBig, zoom: f64| {
            format!(
                r#"{{"position": {{"x": 0.3, "y": 0.3}}, "zoom": {{"x": {zoom:e}, "y": 1}},
                    "high_precision_position": {}}}"#,
                serde_json::to_string(hp).unwrap()
            )
        };
        // Every move at three digits would round to a power of two.
        let short = Mandelbrot::load_state(&dump(&complex_from_f64(-0.75, 0.125, 3), 2.0)).unwrap();
        assert_eq!((short.position.x, short.position.y), (-0.75, 0.125));
        let hp = short.high_precision_position.as_ref().unwrap();
        assert_eq!(hp.precision(), required_precision_bits(2.0));
        let mut moved = short.clone();
        moved.pan(1.0, 0.0);
        assert!((short.position.x - moved.position.x - 2.0 * 2.0 / 1280.0).abs() < 1e-6);

        // A third never ends in binary.
        let third = dashu::float::FBig::ONE.with_precision(100_000).value() / dashu::float::FBig::from(3);
        let long = CBig::from_parts(-third.clone(), third);
        let trimmed = Mandelbrot::load_state(&dump(&long, 1e-20)).unwrap();
        let hp = trimmed.high_precision_position.as_ref().unwrap();
        // The last of the deepest zoom's 1060 bits is a zero, which does not count as a digit.
        assert_eq!(hp.precision(), required_precision_bits(MIN_ZOOM) - 1);
        assert_eq!(to_f64_parts(hp), [-1.0 / 3.0, 1.0 / 3.0]);
        let again = reloaded(&trimmed);
        assert_eq!(again.high_precision_position.as_ref(), Some(hp));
        assert_eq!(again.high_precision_position.unwrap().precision(), hp.precision());

        // Next to the real axis, the imaginary part is written with a hundred leading zeros.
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

        // 2^-1 + 2^-1200 rounds to 2^-1, which needs fewer digits than the rounding allowed.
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

        // Too small for f64. Written out, it would take a hundred million leading zeros.
        let tiny = Mandelbrot::load_state(r#"{"high_precision_position": "0.1@-99999999+0.1i"}"#).unwrap();
        assert_eq!(to_f64_parts(tiny.high_precision_position.as_ref().unwrap()), [0.0, 0.5]);
        assert!(serde_json::to_string(&tiny).unwrap().len() < 1000);

        // Beyond f64's range: dropped, and the dump's f32 centre is used.
        let far =
            Mandelbrot::load_state(r#"{"position": {"x": 0.3, "y": 0.25}, "high_precision_position": "0.1@5000+0i"}"#)
                .unwrap();
        assert!(far.high_precision_position.is_none());
        assert_eq!((far.position.x, far.position.y), (0.3, 0.25));
    }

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

            m.set_resolution(0, 0);
            m.zoom_toward(1.0, 1.0, 0.5);
            m.pan(3.0, 3.0);
            assert!(m.position.x.is_finite() && m.position.y.is_finite());
            assert_eq!(m.zoom.x, zoom * 0.5);
            m.set_resolution(64, 48);
            assert!(renders_opaque(&m));
        }
    }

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
            m.reset_view();
            m.zoom_toward(0.5, 0.5, 1e-301);
            assert_eq!(m.zoom.x, MIN_ZOOM);
        }
    }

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
    }
}
