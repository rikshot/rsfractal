use std::sync::{Arc, Mutex, OnceLock};

use dashu::complex::CBig;
use dashu::float::FBig;

use crate::cancel::{CANCEL_STEPS, Cancel, Cancelled, check};
use crate::fixed::HpComplex;
use crate::float::{chebyshev, cmul_flushed, exponent_f64, flush, fma, frexp_exponent, ldexp, norm_sq, pow2, scale_of};
use crate::jumps::End;
use crate::kept::unless_taken;
use crate::la::{Climb, LaOptions, LaTable, Linear, MIN_ROW, row_factor, size_of};
use crate::ladder::Ladder;
use crate::series::{Grid, Head, HeadStarts, KeptStarts, Loops, Precise, Start, Starts};
use crate::shading::Track;
use crate::stripes::{Stripe, StripeSetup, StripeTable};
use crate::wide;

/// `precision` is in bits.
pub fn complex_from_f64(re: f64, im: f64, precision: usize) -> CBig {
    let lift = |v: f64| FBig::try_from(v).unwrap().with_precision(precision).value();
    CBig::from_parts(lift(re), lift(im))
}

pub fn to_f64_parts(z: &CBig) -> [f64; 2] {
    [z.re().to_f64().value(), z.im().to_f64().value()]
}

pub fn norm_sqr_f64([re, im]: [f64; 2]) -> f64 {
    re * re + im * im
}

/// `Z_0 = 0`, `Z_1 = c`, … in f64. Endless: the caller has to stop it.
pub(crate) fn orbit_f64(c_re: f64, c_im: f64) -> impl Iterator<Item = [f64; 2]> {
    std::iter::successors(Some([0.0f64, 0.0]), move |&[re, im]| {
        Some([re * re - im * im + c_re, 2.0 * re * im + c_im])
    })
}

/// `(re_mantissa, re_exponent, im_mantissa, im_exponent)`, as `perturbation.wgsl` binds it. f32 alone lacks the range.
pub type OrbitValue = [f32; 4];

/// Mantissa in `±[1, 2]` (2 when f32 rounds it up) and exponent; zeros for zero and non-finite values.
fn split(v: f64) -> (f32, f32) {
    if v == 0.0 || !v.is_finite() {
        return (0.0, 0.0);
    }
    let (mantissa, exponent) = wide::frexp(v);
    (mantissa as f32, exponent as f32)
}

pub fn split_pair([re, im]: [f64; 2]) -> OrbitValue {
    let ((re_m, re_e), (im_m, im_e)) = (split(re), split(im));
    [re_m, re_e, im_m, im_e]
}

pub(crate) type Smallest = Vec<(usize, [f64; 2])>;

/// Smaller values than this go to [`ReferenceOrbit::smallest`].
pub(crate) const SMALL: f32 = 1.0 / (1u128 << 90) as f32;

/// An orbit as it is computed: the values, their tails, and the smallest ones.
type Stored = (Vec<OrbitValue>, Vec<[f32; 2]>, Smallest);

fn store((values, tails, smallest): &mut Stored, z: [f64; 2]) {
    if z[0].abs().max(z[1].abs()) < SMALL as f64 && z != [0.0; 2] {
        smallest.push((values.len(), z));
    }
    values.push(split_pair(z));
    tails.push(z.map(tail));
}

/// What `v` loses as an f32.
fn tail(v: f64) -> f32 {
    flush((v - v as f32 as f64) as f32)
}

/// The larger exponent of the two parts, ignoring zero parts.
#[inline(always)]
pub(crate) fn orbit_exponent(value: &OrbitValue) -> Option<i32> {
    let of = |mantissa: f32, exponent: f32| (mantissa != 0.0).then_some(exponent as i32);
    of(value[0], value[1]).max(of(value[2], value[3]))
}

pub fn unsplit(v: OrbitValue) -> [f64; 2] {
    let whole = |mantissa: f32, exponent: f32| wide::ldexp(mantissa as f64, exponent as i32);
    [whole(v[0], v[1]), whole(v[2], v[3])]
}

/// The radius and the pixel, and the ladder if there is one.
type LadderFor = ([i32; 2], Option<Arc<Ladder>>);

const KEPT_LADDERS: usize = 8;

#[derive(Clone, Debug)]
pub struct ReferenceOrbit {
    pub(crate) center: CBig,
    /// Shared, so that rebuilding the table neither copies the orbit nor uploads it to the GPU again.
    pub values: Arc<Vec<OrbitValue>>,
    /// `values` as plain f32 pairs.
    pub reference: Arc<Vec<[f32; 2]>>,
    /// What rounding the orbit to f32 left out.
    pub tails: Arc<Vec<[f32; 2]>>,
    /// The values so small that their tails would be below f32's range, by index: near-returns, beside deep minibrots.
    smallest: Arc<Smallest>,
    pub(crate) bailout: f32,
    pub(crate) computed_max_iterations: usize,
    /// How fast the orbit settles onto an attracting cycle, in bits per iteration; `None` if it wasn't seen to.
    pub(crate) settling: Option<f64>,
    pub bla: Arc<BlaTable>,
    detail_profile: Arc<OnceLock<DetailProfile>>,
    la: Arc<OnceLock<LaTable>>,
    /// Whether the LA table's rows save time in this view (`Mandelbrot::weigh_tables`).
    rows_pay: bool,
    /// The view jumps, so the table was dropped.
    pub(crate) jumps_instead: bool,
    starts: Arc<HeadStarts>,
    ladders: Arc<Mutex<Vec<LadderFor>>>,
    stripes: Arc<Mutex<Option<StripesOf>>>,
    ended: Ended,
}

/// Keyed by the density and the bits of `α`.
type StripesOf = ((u32, u32), Arc<StripeTable>);

#[derive(Clone, Debug)]
enum Ended {
    Escaped,
    Cycled(usize),
    Ran(Box<Running>),
}

#[derive(Clone, Debug)]
struct Running {
    c: HpComplex,
    z: HpComplex,
    parts: [f64; 2],
    bailout: f32,
    recurrence: Recurrence,
    watch: CycleWatch,
    settling: Option<f64>,
}

impl Running {
    fn new(c: HpComplex, bailout: f32) -> Self {
        let z = c.zero();
        Self {
            recurrence: Recurrence::new(&z),
            c,
            z,
            parts: [0.0, 0.0],
            bailout,
            watch: CycleWatch::new(),
            settling: None,
        }
    }

    /// Extends the orbit until it ends or has `max_iterations`. Returns how it ended and `settling`.
    fn run(
        mut self,
        stored: &mut Stored,
        max_iterations: usize,
        cancel: Option<&Cancel>,
    ) -> Result<(Ended, Option<f64>), Cancelled> {
        for i in stored.0.len()..max_iterations {
            if i % CANCEL_STEPS == 0 {
                check(cancel)?;
            }
            store(stored, self.parts);

            self.z.square_add(&self.c);
            self.parts = self.z.to_f64_parts();

            if escaped(norm_sqr_f64(self.parts), self.bailout) {
                store(stored, self.parts);
                return Ok((Ended::Escaped, self.settling));
            }
            self.settling = self.settling.or_else(|| self.watch.step(self.parts));
            // `z` is `Z_{i+1}`, which is not stored yet.
            if let Some(period) = self.recurrence.period(i + 1, &self.z) {
                let settling = self.settling.or_else(|| attracting(&stored.0, period));
                repeat_stored(stored, period, max_iterations);
                return Ok((Ended::Cycled(period), settling));
            }
        }
        let settling = self.settling;
        Ok((Ended::Ran(Box::new(self)), settling))
    }
}

impl ReferenceOrbit {
    fn of(
        center: &CBig,
        (values, tails, smallest): Stored,
        bailout: f32,
        (ended, settling): (Ended, Option<f64>),
        computed_max_iterations: usize,
    ) -> Self {
        Self {
            center: center.clone(),
            reference: Arc::new(values.iter().map(reference_value).collect()),
            values: Arc::new(values),
            tails: Arc::new(tails),
            smallest: Arc::new(smallest),
            bailout,
            computed_max_iterations,
            settling,
            bla: Arc::new(BlaTable::build(&[], 0.0)),
            detail_profile: Arc::default(),
            la: Arc::default(),
            rows_pay: false,
            jumps_instead: false,
            starts: Arc::default(),
            ladders: Arc::default(),
            stripes: Arc::default(),
            ended,
        }
    }

    pub fn center(&self) -> &CBig {
        &self.center
    }

    /// The budget, if the orbit did not escape.
    pub fn escape_iteration(&self) -> usize {
        match self.ended {
            Ended::Escaped => self.values.len() - 1,
            _ => self.computed_max_iterations,
        }
    }

    pub fn never_escapes(&self) -> bool {
        self.escape_iteration() >= self.computed_max_iterations
    }

    pub(crate) fn serves(&self, max_iterations: usize) -> bool {
        self.computed_max_iterations >= max_iterations
    }

    /// Whether the loops check pixels for settling inside the set ([`Contraction`]). The check slows every pixel, so it
    /// is on only if the reference settles fast enough for it to pay.
    pub fn watches_interior(&self) -> bool {
        self.settling
            .is_some_and(|rate| settles_within(rate) <= self.computed_max_iterations as f64 / 2.0)
    }

    /// `max_delta` is the largest `|δc|` in the view.
    pub fn with_bla(&self, max_delta: f64) -> Self {
        self.with_table(BlaTable::build(&self.values, max_delta))
    }

    /// Keeps `max_delta`, so that the orbit still serves the same view.
    pub fn without_bla(&self) -> Self {
        self.with_table(BlaTable::build(&[], self.bla.max_delta))
    }

    fn with_table(&self, bla: BlaTable) -> Self {
        Self {
            bla: Arc::new(bla),
            rows_pay: false,
            jumps_instead: false,
            ..self.clone()
        }
    }

    /// Without the table, because the view jumps. If that ends, the table has to come back.
    pub(crate) fn for_jumps(&self) -> Self {
        Self {
            jumps_instead: true,
            ..self.without_bla()
        }
    }

    pub(crate) fn with_rows(&self) -> Self {
        Self {
            rows_pay: true,
            ..self.clone()
        }
    }

    pub fn paying_rows(&self) -> Option<&LaTable> {
        self.rows_pay.then(|| self.la_table())
    }

    /// Resumes the computation up to a larger budget. Only an escaped orbit keeps its table.
    pub(crate) fn extended(&self, max_iterations: usize, cancel: Option<&Cancel>) -> Result<Self, Cancelled> {
        let max_iterations = max_iterations.max(self.computed_max_iterations);
        let (orbit, end) = match &self.ended {
            Ended::Escaped => {
                return Ok(Self {
                    computed_max_iterations: max_iterations,
                    ..self.clone()
                });
            }
            Ended::Cycled(period) => {
                let mut stored = self.stored();
                repeat_stored(&mut stored, *period, max_iterations);
                (stored, (Ended::Cycled(*period), self.settling))
            }
            Ended::Ran(running) => {
                // One extra, because the orbit may escape at the next step.
                let added = (max_iterations + 1 - self.values.len()).min(RESERVED);
                let mut values = Vec::with_capacity(self.values.len() + added);
                values.extend_from_slice(&self.values);
                let mut tails = Vec::with_capacity(values.capacity());
                tails.extend_from_slice(&self.tails);
                let mut stored = (values, tails, self.smallest.to_vec());
                let end = Running::clone(running).run(&mut stored, max_iterations, cancel)?;
                stored.0.shrink_to_fit();
                stored.1.shrink_to_fit();
                (stored, end)
            }
        };
        Ok(Self::of(&self.center, orbit, self.bailout, end, max_iterations))
    }

    /// Empty for an exact cycle shorter than [`MIN_ROW`], whose rows would be too short to keep.
    pub fn la_table(&self) -> &LaTable {
        self.la.get_or_init(|| match self.ended {
            Ended::Cycled(period) if period < MIN_ROW => LaTable::default(),
            _ => LaTable::build(&self.values, &LaOptions::default()),
        })
    }

    fn precise(&self) -> Precise<'_> {
        Precise {
            values: &self.values,
            tails: &self.tails,
            smallest: &self.smallest,
        }
    }

    /// `Z_m` to 48 bits.
    #[cfg(any(test, feature = "testing"))]
    pub fn precise_value(&self, m: usize) -> [f64; 2] {
        self.precise().at(m)
    }

    fn stored(&self) -> Stored {
        (self.values.to_vec(), self.tails.to_vec(), self.smallest.to_vec())
    }

    /// The [`Ladder`] for a view of this radius, whose pixels are `pixel` apart.
    pub(crate) fn ladder(&self, radius: f64, pixel: f64) -> Option<Arc<Ladder>> {
        let key = [radius, pixel].map(|v| exponent_f64(v.max(f64::MIN_POSITIVE)));
        let kept = unless_taken(&self.ladders).map_or_else(Vec::new, |kept| kept.clone());
        if let Some((_, ladder)) = kept.iter().find(|(of, _)| *of == key) {
            return ladder.clone();
        }
        let ladders = kept.iter().filter_map(|(_, ladder)| ladder.as_ref());
        let ladder = Ladder::build(self.precise(), pow2(key[0] + 1), pow2(key[1]), ladders);
        if let Some(mut kept) = unless_taken(&self.ladders) {
            if kept.len() >= KEPT_LADDERS {
                kept.remove(0);
            }
            kept.push((key, ladder.clone()));
        }
        ladder
    }

    /// The head start of each tile of a view.
    pub(crate) fn starts(&self, grid: &Grid, max_iterations: usize, loops: (Loops, bool)) -> Option<Arc<Starts>> {
        let values = self.precise();
        self.starts.tiles(values, self.bailout, grid, max_iterations, loops)
    }

    pub(crate) fn lend_starts(&self, starts: &Arc<Starts>) -> Option<KeptStarts> {
        self.starts.lend(starts)
    }

    pub(crate) fn take_back_starts(&self, starts: &KeptStarts) {
        self.starts.take_back(starts);
    }

    /// One head start for every point with `|d| <= reach`, at scale `2^k0`.
    pub(crate) fn whole_start(&self, k0: i32, reach: f64, max_iterations: usize) -> Option<Start> {
        self.starts
            .whole(self.precise(), self.bailout, k0, reach, max_iterations)
    }

    pub(crate) fn stripe_table(&self, setup: &StripeSetup) -> Arc<StripeTable> {
        let key = (setup.density, setup.alpha.to_bits());
        let last = || unless_taken(&self.stripes);
        if let Some((kept, table)) = last().as_deref().and_then(Option::as_ref)
            && *kept == key
        {
            return table.clone();
        }
        let table = Arc::new(StripeTable::build(&self.values, setup));
        if let Some(mut last) = last() {
            *last = Some((key, table.clone()));
        }
        table
    }

    /// How many iterations it takes for new detail to be finer than a pixel. See [`Derivative`].
    pub(crate) fn iterations_for_detail(&self, pixel_spacing: f64, bailout: f32) -> DetailIterations {
        let Some(target) = detail_target(pixel_spacing, bailout) else {
            return DetailIterations::Bounded;
        };
        let profile = self.detail_profile.get_or_init(|| DetailProfile::new(&self.values));
        if let Some(fired) = profile.first_past(target, &self.values) {
            return DetailIterations::Sufficient(fired + 1);
        }
        let ending = if !self.never_escapes() {
            Ending::Escaped(self.escape_iteration())
        } else if self.settling.is_some() {
            Ending::Attracted
        } else {
            Ending::CutShort
        };
        verdict(target, profile.reached, ending, self.values.len())
    }
}

/// Iterate until detail is 1/8 of a pixel, so that the bands don't crawl under a supersampled edge.
const DETAIL: f64 = 8.0;

/// The `log2|D|` at which a step of `1 / DETAIL` pixels passes the bailout.
fn detail_target(pixel_spacing: f64, bailout: f32) -> Option<f64> {
    (pixel_spacing > 0.0 && !pixel_spacing.is_nan())
        .then(|| (bailout as f64).sqrt().log2() - (pixel_spacing / DETAIL).log2())
}

/// `D = dZ/dc` along an orbit. A point `δ` away has `z_n ≈ Z_n + δ·D_n`, so once `|δ·D_n|` passes the bailout radius
/// for a `δ` of one pixel, all other pixels have escaped and more iterations add nothing visible.
#[derive(Clone, Copy, Debug)]
struct Derivative {
    /// `D = (re, im)·2^exponent`, because `|D|` can exceed f64's range.
    re: f64,
    im: f64,
    exponent: i32,
    reached: f64,
}

impl Derivative {
    fn new() -> Self {
        Self {
            re: 0.0,
            im: 0.0,
            exponent: 0,
            reached: f64::NEG_INFINITY,
        }
    }

    /// `D <- 2·Z·D + 1`. Returns `reached`, or infinity once `D` has overflowed.
    fn step(&mut self, z: [f64; 2]) -> f64 {
        const RENORM: i32 = 512;
        // Past this exponent the `+ 1` is negligible.
        let one = if self.exponent > 1022 {
            0.0
        } else {
            pow2(-self.exponent)
        };
        let [re, im] = cmul(z, [self.re, self.im]);
        (self.re, self.im) = (2.0 * re + one, 2.0 * im);
        let magnitude = self.re.hypot(self.im);
        if !magnitude.is_finite() {
            return f64::INFINITY;
        }
        if magnitude > 0.0 {
            self.reached = self.reached.max(magnitude.log2() + self.exponent as f64);
        }
        if magnitude > pow2(RENORM) {
            self.re *= pow2(-RENORM);
            self.im *= pow2(-RENORM);
            self.exponent += RENORM;
        }
        self.reached
    }
}

/// Much stricter than the theorem's 1/2, because `(f^j)''` is taken at one point instead of bounded over the ball.
const KANTOROVICH: f64 = 1.0 / 64.0;

/// Detects an orbit settling onto an attracting cycle, which proves that its `c` is inside the set. A small `D`
/// doesn't: near a parabolic point it stays small for a long time before the orbit escapes.
///
/// Checkpoints are kept at powers of two. When the orbit returns close enough to one, Kantorovich's theorem gives a
/// fixed point of `f^j` nearby, which attracts if its multiplier `|(f^j)'|` is below 1.
#[derive(Clone, Debug)]
struct CycleWatch {
    saved: [f64; 2],
    last: [f64; 2],
    /// `(f^j)'` and `(f^j)''` at `saved`, for `j = steps`.
    first: [f64; 2],
    second: [f64; 2],
    steps: usize,
    window: usize,
    /// False once the derivatives outgrow f64, until the next checkpoint.
    live: bool,
}

impl CycleWatch {
    fn new() -> Self {
        Self {
            saved: [0.0, 0.0],
            last: [0.0, 0.0],
            first: [1.0, 0.0],
            second: [0.0, 0.0],
            steps: 0,
            window: 1,
            live: true,
        }
    }

    /// Once the orbit is certified, returns the bits per iteration that `(f^j)'` shrinks by.
    fn step(&mut self, z: [f64; 2]) -> Option<f64> {
        if self.live {
            // (f∘g)' = 2g·g' and (f∘g)'' = 2g·g'' + 2g'², where g is the j steps so far.
            let twice = [2.0 * self.last[0], 2.0 * self.last[1]];
            let square = cmul(self.first, self.first);
            let second = cmul(twice, self.second);
            self.second = [second[0] + 2.0 * square[0], second[1] + 2.0 * square[1]];
            self.first = cmul(twice, self.first);
            self.live = norm_sqr_f64(self.first) < 1e200 && norm_sqr_f64(self.second) < 1e200;
        }
        self.last = z;
        self.steps += 1;
        let certified =
            (self.live && self.certifies(z)).then(|| -self.first[0].hypot(self.first[1]).log2() / self.steps as f64);
        if self.steps == self.window {
            *self = Self {
                saved: z,
                last: z,
                window: self.window * 2,
                ..Self::new()
            };
        }
        certified
    }

    fn certifies(&self, z: [f64; 2]) -> bool {
        let multiplier = self.first[0].hypot(self.first[1]);
        if multiplier >= 1.0 {
            return false;
        }
        let delta = (z[0] - self.saved[0]).hypot(z[1] - self.saved[1]);
        let slope = (self.first[0] - 1.0).hypot(self.first[1]);
        let curvature = self.second[0].hypot(self.second[1]);
        // Newton's method on f^j(z) - z finds a fixed point within 2·Δ/slope if h < 1/2.
        let h = delta * curvature / (slope * slope);
        h <= KANTOROVICH && multiplier + 2.0 * h * slope < 1.0
    }
}

const PROFILE_BLOCK: usize = 64;

/// [`Derivative`] saved every [`PROFILE_BLOCK`] steps. The running maximum never decreases, so a query finds its block
/// by binary search and replays only that.
#[derive(Debug)]
struct DetailProfile {
    /// The state before each block.
    starts: Vec<Derivative>,
    reached: f64,
}

impl DetailProfile {
    fn new(values: &[OrbitValue]) -> Self {
        let mut starts = Vec::with_capacity(values.len().div_ceil(PROFILE_BLOCK));
        let mut derivative = Derivative::new();
        let mut reached = f64::NEG_INFINITY;
        for block in values.chunks(PROFILE_BLOCK) {
            starts.push(derivative);
            for &value in block {
                reached = derivative.step(unsplit(value));
                if reached.is_infinite() {
                    break;
                }
            }
            if reached.is_infinite() {
                break;
            }
        }
        Self { starts, reached }
    }

    /// The first step after which the running maximum passes `target`. `values` must be the ones this was built from.
    fn first_past(&self, target: f64, values: &[OrbitValue]) -> Option<usize> {
        let started = self.starts.partition_point(|start| start.reached <= target);
        let block = started.checked_sub(1)?;
        let mut derivative = self.starts[block];
        let first = block * PROFILE_BLOCK;
        (first..)
            .zip(&values[first..])
            .find_map(|(n, &value)| (derivative.step(unsplit(value)) > target).then_some(n))
    }
}

/// [`ReferenceOrbit::iterations_for_detail`] without a reference orbit.
pub(crate) fn detail_iterations_f64(
    c: [f64; 2],
    max_iterations: usize,
    pixel_spacing: f64,
    bailout: f32,
) -> DetailIterations {
    let Some(target) = detail_target(pixel_spacing, bailout) else {
        return DetailIterations::Bounded;
    };
    let mut derivative = Derivative::new();
    let mut watch = CycleWatch::new();
    let mut attracted = false;
    for (n, z) in orbit_f64(c[0], c[1]).enumerate() {
        if n > 0 {
            if norm_sqr_f64(z) > bailout as f64 {
                return verdict(target, derivative.reached, Ending::Escaped(n), n);
            }
            attracted = attracted || watch.step(z).is_some();
        }
        if n == max_iterations {
            break;
        }
        if derivative.step(z) > target {
            return DetailIterations::Sufficient(n + 1);
        }
    }
    let ending = if attracted { Ending::Attracted } else { Ending::CutShort };
    verdict(target, derivative.reached, ending, max_iterations)
}

#[derive(Clone, Copy, Debug)]
enum Ending {
    Escaped(usize),
    Attracted,
    CutShort,
}

/// A cycle found in a shorter orbit still asks for more iterations, because the rest of the frame needs them.
const SHORTEST_HOLD: usize = 256;

/// For an orbit whose `log2|D|` only reached `reached`, short of `target`.
fn verdict(target: f64, reached: f64, ending: Ending, length: usize) -> DetailIterations {
    match ending {
        Ending::Escaped(n) => return DetailIterations::Escaped(n),
        // Inside the set `D` converges, so no budget would reach the target.
        Ending::Attracted if length >= SHORTEST_HOLD => return DetailIterations::Bounded,
        Ending::Attracted | Ending::CutShort => {}
    }
    // `log2|D|` grows about linearly in `n` along a bounded orbit.
    let estimate = length as f64 * (target / reached);
    DetailIterations::Truncated(if estimate.is_finite() {
        (estimate as usize).max(length + 1)
    } else {
        length * 2
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DetailIterations {
    Sufficient(usize),
    /// The orbit escaped first, which says nothing about the rest of the frame.
    Escaped(usize),
    /// The orbit was too short. Holds an estimate of the iterations needed.
    Truncated(usize),
    /// Heading into solid interior, where more iterations don't help.
    Bounded,
}

/// `δ²` is dropped where `|δ|² <= ε·|2·Z·δ|`, so a single step's radius is `2·ε·|Z|`. A larger value than f32's
/// rounding gets more pixels wrong.
const EPSILON: f64 = f32::EPSILON as f64 / 2.0;

/// `δ ↦ a·δ + b·δc` over a run of reference iterations, valid while `|δ| < r`.
#[derive(Clone, Copy, Debug)]
struct Bla {
    a: [f64; 2],
    b: [f64; 2],
    r: f64,
}

/// Zhuoran's bivariate linear approximation (BLA).
///
/// Entry `i` of level `l` is a run of `2 << l` iterations from reference index `1 + (i << (l + 1))`. Index 0 is left
/// out because `Z_0 = 0` has a radius of zero, which would close the first run of every level.
#[derive(Clone, Debug)]
pub struct BlaTable {
    /// `(a_re, a_im, b_re, b_im)` per entry, levels back to back, over the power of two in `radii`.
    coefficients: Vec<[f32; 4]>,
    /// The words [`pack`] makes; 0 for a run that never applies.
    radii: Vec<u32>,
    /// Entries in level 0. Each level has half as many as the one below, rounded down.
    level0: usize,
    levels: usize,
    /// Whether any run has a nonzero exponent. The GPU has a faster pipeline for tables without.
    scaled: bool,
    /// The largest `|δc|` the radii are valid for.
    pub(crate) max_delta: f64,
}

/// Closes a run (`r = 0`) that [`pack`] can't store. Must happen before merging, so that every run built from it is
/// closed too.
fn usable(bla: Bla) -> Bla {
    let finite = bla.a.iter().chain(&bla.b).all(|c| c.is_finite());
    let largest = largest_coefficient(&bla);
    let fits = finite && (f64::MIN_POSITIVE..pow2(1023)).contains(&largest);
    Bla {
        r: if fits && bla.r >= f64::MIN_POSITIVE { bla.r } else { 0.0 },
        ..bla
    }
}

fn largest_coefficient(bla: &Bla) -> f64 {
    bla.a.iter().chain(&bla.b).fold(0.0, |largest, c| largest.max(c.abs()))
}

/// Coefficients within this factor of one are stored with an exponent of 0. Squaring a larger run's result could
/// overflow f32.
const PLAIN: f64 = (1u64 << 40) as f64;

pub(crate) const RADIUS_BITS: u32 = 10;

const EXPONENT_SHIFT: u32 = RADIUS_BITS;
const EXPONENT_BIAS: i32 = 1024;

pub(crate) const RADIUS_EXPONENT_SHIFT: u32 = 21;

/// Encodes a run as coefficients over `2^e` and a word: from the top, 11 bits of `-x`, 11 bits of `e + 1024` and 10
/// bits of `f`, for a radius of `1.f·2^x`. `perturbation.wgsl` decodes it.
///
/// `e` is 0 wherever f32 allows ([`PLAIN`]), because changing scale is slow. The radius is rounded down and kept below
/// 1, which never widens it and keeps the order [`BlaTable::lookup`] relies on.
fn pack(bla: &Bla) -> ([f32; 4], u32) {
    if bla.r == 0.0 {
        return ([0.0; 4], 0);
    }
    let largest = largest_coefficient(bla);
    let exponent = if (1.0 / PLAIN..PLAIN).contains(&largest) {
        0
    } else {
        exponent_f64(largest)
    };
    let scale = pow2(-exponent);
    let mantissa = |c: f64| flush((c * scale) as f32);
    let coefficients = [
        mantissa(bla.a[0]),
        mantissa(bla.a[1]),
        mantissa(bla.b[0]),
        mantissa(bla.b[1]),
    ];
    let (radius_exponent, fraction) = match exponent_f64(bla.r) {
        e if e >= 0 => (-1, (1 << RADIUS_BITS) - 1),
        e => (
            e,
            (bla.r.to_bits() >> (52 - RADIUS_BITS)) as u32 & ((1 << RADIUS_BITS) - 1),
        ),
    };
    let word = ((-radius_exponent) as u32) << RADIUS_EXPONENT_SHIFT
        | ((exponent + EXPONENT_BIAS) as u32) << EXPONENT_SHIFT
        | fraction;
    (coefficients, word)
}

pub(crate) fn coefficient_exponent(word: u32) -> i32 {
    ((word >> EXPONENT_SHIFT) & 0x7FF) as i32 - EXPONENT_BIAS
}

pub(crate) fn cmul(p: [f64; 2], q: [f64; 2]) -> [f64; 2] {
    [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]]
}

/// `x` then `y`: `δ'' = a_y·(a_x·δ + b_x·δc) + b_y·δc`, valid where both halves are.
fn merge(x: &Bla, y: &Bla, max_delta: f64) -> Bla {
    let a_x = x.a[0].hypot(x.a[1]);
    let b_x = x.b[0].hypot(x.b[1]);
    let pulled = if a_x > 0.0 {
        ((y.r - b_x * max_delta) / a_x).max(0.0)
    } else if b_x * max_delta < y.r {
        // `a_x` underflows to 0 along an attracting cycle. Then `δ` drops out, and `y` accepts `b_x·δc`.
        f64::INFINITY
    } else {
        0.0
    };
    let ab = cmul(y.a, x.b);
    Bla {
        a: cmul(y.a, x.a),
        b: [ab[0] + y.b[0], ab[1] + y.b[1]],
        r: x.r.min(pulled),
    }
}

const CLOSED: Bla = Bla {
    a: [0.0; 2],
    b: [0.0; 2],
    r: 0.0,
};

impl BlaTable {
    /// Works in blocks along the orbit, because building level by level needs far more memory.
    pub(crate) fn build(values: &[OrbitValue], max_delta: f64) -> Self {
        let steps = values.get(1..values.len().saturating_sub(1)).unwrap_or(&[]);
        let step = |value: OrbitValue| {
            let [z_re, z_im] = unsplit(value);
            usable(Bla {
                a: [2.0 * z_re, 2.0 * z_im],
                b: [1.0, 0.0],
                r: 2.0 * EPSILON * z_re.hypot(z_im),
            })
        };
        let join = |x: &Bla, y: &Bla| usable(merge(x, y, max_delta));

        let level0 = steps.len() / 2;
        let mut offsets = vec![0];
        let mut count = level0;
        while count > 0 {
            offsets.push(offsets[offsets.len() - 1] + count);
            count /= 2;
        }
        let total = offsets[offsets.len() - 1];
        let mut coefficients = vec![[0.0f32; 4]; total];
        let mut radii = vec![0u32; total];
        let mut open = vec![false; offsets.len() - 1];
        let mut scaled = false;
        let mut put = |level: usize, index: usize, runs: &[Bla]| {
            let at = offsets[level] + index..offsets[level] + index + runs.len();
            for ((coefficients, radius), run) in coefficients[at.clone()].iter_mut().zip(&mut radii[at]).zip(runs) {
                // A closed run stays all zeros: its coefficients may not be finite.
                if run.r > 0.0 {
                    open[level] = true;
                    (*coefficients, *radius) = pack(run);
                    scaled |= coefficient_exponent(*radius) != 0;
                }
            }
        };

        // Each block is merged in place. The last run of a full block then carries upwards like a binary counter,
        // waiting at its level for its partner.
        const BLOCK: usize = 64;
        let mut singles = [CLOSED; 2 * BLOCK];
        let mut block = [CLOSED; BLOCK];
        let mut waiting = [CLOSED; usize::BITS as usize];
        for start in (0..level0).step_by(BLOCK) {
            let mut count = (level0 - start).min(BLOCK);
            for (single, &value) in singles.iter_mut().zip(&steps[2 * start..2 * (start + count)]) {
                *single = step(value);
            }
            for (run, pair) in block.iter_mut().zip(singles[..2 * count].as_chunks::<2>().0) {
                *run = join(&pair[0], &pair[1]);
            }
            let mut level = 0;
            loop {
                put(level, start >> level, &block[..count]);
                if count < 2 {
                    break;
                }
                count /= 2;
                for j in 0..count {
                    block[j] = join(&block[2 * j], &block[2 * j + 1]);
                }
                level += 1;
            }
            if level0 - start >= BLOCK {
                let (mut run, mut index) = (block[0], start >> level);
                while index % 2 == 1 {
                    run = join(&waiting[level], &run);
                    level += 1;
                    index /= 2;
                    put(level, index, std::slice::from_ref(&run));
                }
                waiting[level] = run;
            }
        }

        // Every level above a closed one is closed too.
        let levels = open.iter().take_while(|&&open| open).count();
        coefficients.truncate(offsets[levels]);
        coefficients.shrink_to_fit();
        radii.truncate(offsets[levels]);
        radii.shrink_to_fit();

        BlaTable {
            coefficients,
            radii,
            level0: if levels > 0 { level0 } else { 0 },
            levels,
            scaled,
            max_delta,
        }
    }

    /// The longest run from reference index `m` that holds for `w_norm_sq = |w|²`: its length, coefficients and
    /// exponent. Merging never widens a radius, so the search ends at the first level that fails.
    ///
    /// Without `inline(always)` LLVM doesn't inline it, which slows deep frames.
    #[inline(always)]
    fn lookup(&self, m: usize, w_norm_sq: f32, k: i32, max_stride: usize) -> Option<(usize, [f32; 4], i32)> {
        let mut found = None;
        let mut offset = 0;
        let mut count = self.level0;
        let start = m.checked_sub(1)?;
        for level in 0..self.levels {
            let stride = 2usize << level;
            if stride > max_stride || start & (stride - 1) != 0 {
                break;
            }
            let index = start >> (level + 1);
            if index >= count {
                break;
            }
            // The radius bounds `|δ| = 2^k·|w|`. Its square is flushed because the GPU flushes it.
            let word = self.radii[offset + index];
            let r = scaled_radius(word, k);
            if w_norm_sq >= flush(r * r) {
                break;
            }
            found = Some((stride, offset + index));
            offset += count;
            count /= 2;
        }
        let (stride, entry) = found?;
        Some((
            stride,
            self.coefficients[entry],
            coefficient_exponent(self.radii[entry]),
        ))
    }

    pub fn coefficients(&self) -> &[[f32; 4]] {
        &self.coefficients
    }

    pub fn radii(&self) -> &[u32] {
        &self.radii
    }

    pub fn level0(&self) -> usize {
        self.level0
    }

    pub fn levels(&self) -> usize {
        self.levels
    }

    pub fn scaled(&self) -> bool {
        self.scaled
    }
}

/// The initial `k` of `δ = 2^k·w`, which makes `δc/2^k` of order one.
pub(crate) fn scale_exponent_for(extent: f64) -> i32 {
    if extent > 0.0 {
        (extent.log2().floor() as i32).clamp(-1020, 1020)
    } else {
        0
    }
}

/// `v·2^exponent`, saturating at `2^60` so that a square stays finite.
pub(crate) fn scale_by(v: f32, exponent: i32) -> f32 {
    ldexp(v, exponent.min(60))
}

/// [`scale_by`] for a mantissa in `[1, 2]`. Using `scale_by` instead makes LLVM pair the loop's `w` again
/// ([`unpaired`]).
#[inline(always)]
fn scale_mantissa(mantissa: f32, exponent: i32) -> f32 {
    if exponent > -127 {
        (mantissa as f64 * pow2(exponent.min(60))) as f32
    } else {
        0.0
    }
}

fn reference_value(value: &OrbitValue) -> [f32; 2] {
    reference_over_scale(value, 0)
}

/// `Z/2^k`, which saturates at about `2^60` (see [`rebase_shift`]).
fn reference_over_scale(value: &OrbitValue, k: i32) -> [f32; 2] {
    [
        scale_mantissa(value[0], value[1] as i32 - k),
        scale_mantissa(value[2], value[3] as i32 - k),
    ]
}

/// Hides `v` from LLVM's vectorizer. Every write to the loop's `w` must go through this, or LLVM packs its two parts
/// into one register and the shuffles slow the loop down. `tools/loop_lanes.sh` checks for them.
#[inline(always)]
fn unpaired(v: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        let mut v = v;
        // SAFETY: the template is only a comment, so no instruction is emitted.
        unsafe { core::arch::asm!("/* {0:s} */", inout(vreg) v, options(pure, nomem, nostack, preserves_flags)) };
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    v
}

/// `floor(log2 v)` for `v >= 0`; -127 for zero and for subnormals, which the GPU treats as zero.
#[inline(always)]
fn floor_log2(v: f32) -> i32 {
    (v.to_bits() >> 23) as i32 - 127
}

/// A cheap check that skips most calls to [`rebase_test`]: false only if `|Z/S|` is over four times `|w|`, so that the
/// test must fail. True where the exponents of `|Z|²` and `|w|²` can't tell.
#[inline(always)]
fn may_rebase(z_sq: f32, w_sq: f32, k: i32) -> bool {
    let (ez, ew) = (floor_log2(z_sq), floor_log2(w_sq));
    ez == -127 || ew >= 112 || ez - 2 * k < ew + 6
}

/// How many powers of two to scale both sides of the rebase test down by. A long run can leave `|w|` near `2^60`, where
/// `Z/S` saturates; the two could then cancel, and the test would wrongly pass.
#[inline(always)]
fn rebase_shift(w_sq: f32) -> i32 {
    (floor_log2(w_sq) - 100).max(0) >> 1
}

/// Whether `|Z/S + w| < |w|`, followed by `Z/S + w` and its `|·|²`.
#[inline(always)]
fn rebase_test(value: &OrbitValue, w: [f32; 2], k: i32, w_sq: f32) -> (bool, [f32; 2], f32) {
    let shift = rebase_shift(w_sq);
    if shift == 0 {
        let zs = reference_over_scale(value, k);
        let sum = [zs[0] + w[0], zs[1] + w[1]];
        let sum_sq = norm_sq(sum[0], sum[1]);
        (sum_sq < w_sq, sum, sum_sq)
    } else {
        rebase_test_shifted(value, w, k, shift)
    }
}

/// Out of line because it is rare and would slow the common path.
#[cold]
#[inline(never)]
fn rebase_test_shifted(value: &OrbitValue, w: [f32; 2], k: i32, shift: i32) -> (bool, [f32; 2], f32) {
    let zs = reference_over_scale(value, k + shift);
    let ws = [scale_by(w[0], -shift), scale_by(w[1], -shift)];
    let sum = [zs[0] + ws[0], zs[1] + ws[1]];
    let back = [scale_by(sum[0], shift), scale_by(sum[1], shift)];
    (
        norm_sq(sum[0], sum[1]) < norm_sq(ws[0], ws[1]),
        back,
        norm_sq(back[0], back[1]),
    )
}

/// A faster `w_sq > 1e12 || (f32::MIN_POSITIVE..1e-12).contains(&w_sq)`. Subnormals are zero on the GPU.
#[inline(always)]
fn needs_rescale(w_sq: f32) -> bool {
    const LOW: u32 = f32::MIN_POSITIVE.to_bits();
    const SMALL: u32 = 1e-12f32.to_bits();
    const LARGE: u32 = 1e12f32.to_bits();
    const INFINITY: u32 = f32::INFINITY.to_bits();
    let bits = w_sq.to_bits();
    bits.wrapping_sub(LOW) < SMALL - LOW || bits.wrapping_sub(LARGE + 1) < INFINITY - LARGE
}

/// If `k` falls further than this below where it started, [`scale_by`] saturates and `d` is wrong.
const DELTA_C_CEILING: i32 = 60;

/// Replaces [`TINY`] while `d` is wrong, so that every pass goes to [`rescaled_step`]. WGSL can't write infinity.
const OUT_OF_RANGE: f32 = f32::MAX;

/// A step whose result is below this in [`chebyshev`] norm is redone by [`rescaled_step`], because a term that f32
/// underflowed could matter to it.
const TINY: f32 = 1.0 / (1u64 << 56) as f32;

/// Whether the one scale `2^(k/2)` keeps the whole loop within f32's normal range, from the square of a pixel's `δc` to
/// that of a `|z|²` one step past the bailout. The GPU then compiles the scale in, unless the table has exponents.
pub fn fixed_scale(scale_exponent: i32, bailout: f32) -> bool {
    scale_exponent >= -90 && 2.0 * (bailout.log2() + 1.0) - scale_exponent as f32 <= 126.0
}

/// The fixed `k` for a correction with `|δ| >= 2^PIN_BITS`. Almost no run applies at that size, so the loops then take
/// only exact steps, without lookups or rescaling.
pub(crate) const PINNED: i32 = -24;
const PIN_BITS: i32 = -22;

/// The largest bailout for which `|w|²` stays in f32's range at the scale [`PINNED`].
pub const PINNED_BAILOUT: f32 = (1u64 << 38) as f32;

/// Replaces [`TINY`] while pinned: for a smaller `|w|` the `δc` lost at this scale could matter.
const PINNED_LEAST: f32 = 1.0;

/// [`PINNED_LEAST`] and [`PIN_BITS`] for a view with no table to go back to. `|w|²` must not get so small that
/// [`rescaled_sum`] would have to scale it up by more than [`scale_by`] can.
const PINNED_LEAST_ALONE: f32 = 1.0 / (1u32 << 28) as f32;
const PIN_BITS_ALONE: i32 = -50;

/// One exact step, `δ' = 2·Z·δ + δ² + δc`, with an exponent for each term, for when they leave f32's range. Returns the
/// new `w` and `k`. This is Pauldelbrot's full iteration for rescaled perturbation.
#[inline(always)]
fn rescaled_step(z: OrbitValue, w: [f32; 2], k: i32, d0: [f32; 2], k0: i32) -> ([f32; 2], i32) {
    let [linear, square] = step_terms(&z, w, k);
    // All terms are zero only for the reference's own pixel.
    let (w, k) = rescaled_sum([linear, square, (d0, k0)], k);
    ([unpaired(w[0]), unpaired(w[1])], k)
}

/// `2·Z·δ` and `δ²` for `δ = w·2^k`, each as a value and an exponent.
#[inline(always)]
pub(crate) fn step_terms(z: &OrbitValue, w: [f32; 2], k: i32) -> [([f32; 2], i32); 2] {
    let e_z = orbit_exponent(z).unwrap_or(i32::MIN / 2);
    let zm = [scale_by(z[0], z[1] as i32 - e_z), scale_by(z[2], z[3] as i32 - e_z)];
    let linear = [
        flush(2.0 * fma(zm[0], w[0], -flush(zm[1] * w[1]))),
        flush(2.0 * fma(zm[0], w[1], flush(zm[1] * w[0]))),
    ];
    let square = [flush(flush(w[0] - w[1]) * flush(w[0] + w[1])), flush(2.0 * w[0] * w[1])];
    [(linear, e_z + k), (square, 2 * k)]
}

/// Sums terms `v·2^e` at the scale of the largest, or at `fallback` if all are zero.
#[inline(always)]
pub(crate) fn rescaled_sum<const N: usize>(terms: [([f32; 2], i32); N], fallback: i32) -> ([f32; 2], i32) {
    let scale = terms
        .iter()
        .filter_map(|&(v, e)| scale_of(v, e))
        .max()
        .unwrap_or(fallback);
    let part = |i: usize| {
        terms[1..]
            .iter()
            .fold(scale_by(terms[0].0[i], terms[0].1 - scale), |sum, &(v, e)| {
                flush(sum + scale_by(v[i], e - scale))
            })
    };
    ([part(0), part(1)], scale)
}

/// [`twice`] for a `z` too small for f32. It takes the scale of the larger term, because `Z/S` could saturate.
fn twice_scaled(z: OrbitValue, w: [f32; 2], k: i32) -> ([f32; 2], i32) {
    let e_z = orbit_exponent(&z).map_or(i32::MIN / 2, |e| e + 1);
    let scale = e_z.max(frexp_exponent(chebyshev(w[0], w[1])) + k);
    let part = |mantissa: f32, exponent: f32, w: f32| {
        flush(scale_mantissa(mantissa, exponent as i32 - scale) + scale_by(w, k - scale))
    };
    (
        [flush(2.0 * part(z[0], z[1], w[0])), flush(2.0 * part(z[2], z[3], w[1]))],
        scale,
    )
}

/// `2·z` as a value and an exponent, for `z = Z_m + S·w`. `full` is `z` in f32.
#[inline(always)]
fn twice(full: [f32; 2], values: &[OrbitValue], m: usize, w: [f32; 2], k: i32) -> ([f32; 2], i32) {
    if chebyshev(full[0], full[1]) >= TINY {
        ([2.0 * full[0], 2.0 * full[1]], 0)
    } else {
        twice_scaled(values[m], w, k)
    }
}

/// How far the peak of `log2|∂z/∂z₁|` has to fall between windows, twice running, to count as settling.
pub(crate) const CONTRACTION_BITS: i32 = 16;

/// The first `n` [`Contraction`] checks at. Each later one is twice the last.
pub(crate) const CONTRACTION_START: usize = 128;

/// Stands for `log2(0)`.
pub(crate) const NO_PEAK: i32 = i32::MIN / 4;

/// Roughly how many iterations [`Contraction`] needs if the derivative shrinks by `rate` bits per iteration.
fn settles_within(rate: f64) -> f64 {
    ((8 * CONTRACTION_BITS) as f64 / rate).max((4 * CONTRACTION_START) as f64)
}

/// Detects pixels inside the set by a lasting fall of `|∂z/∂z₁|`. `Watch` in `perturbation.wgsl`.
///
/// One small derivative is not enough: passing close to zero or creeping past a parabolic point also shrinks it, and
/// the orbit can still escape. So this compares its peaks over windows that double in length.
struct Contraction {
    v: [f32; 2],
    exponent: i32,
    next: usize,
    /// `log2` of the derivative `v·2^exponent`, its peak in this window, and its peaks in the two before.
    log: i32,
    peak: i32,
    last: [i32; 2],
}

impl Contraction {
    fn new() -> Self {
        Self {
            v: [1.0, 0.0],
            exponent: 0,
            next: CONTRACTION_START,
            log: 0,
            peak: 0,
            last: [NO_PEAK; 2],
        }
    }

    /// For a pixel whose head start skipped the first `n` iterations.
    fn from(n: usize) -> Self {
        Self {
            next: CONTRACTION_START.max((n + 1).next_power_of_two()),
            ..Self::new()
        }
    }

    /// Multiplies in `f·2^e`: a step's `2·z` or a run's `a`.
    fn apply(&mut self, f: [f32; 2], e: i32) {
        self.v = cmul_flushed(f, self.v);
        self.exponent += e;
        let magnitude = chebyshev(self.v[0], self.v[1]);
        if magnitude > 0.0 {
            let shift = frexp_exponent(magnitude);
            self.log = self.exponent + shift;
            if !(-30..=30).contains(&shift) {
                let shift = shift.clamp(-60, 60);
                self.v = [scale_by(self.v[0], -shift), scale_by(self.v[1], -shift)];
                self.exponent += shift;
            }
        } else {
            self.log = NO_PEAK;
        }
        self.peak = self.peak.max(self.log);
    }

    fn settled(&mut self, n: usize) -> bool {
        if n < self.next {
            return false;
        }
        self.next *= 2;
        // Exactly zero means the orbit passed through zero, which only a nucleus's cycle does.
        let settled = self.log == NO_PEAK
            || (self.peak < self.last[0] - CONTRACTION_BITS && self.last[0] < self.last[1] - CONTRACTION_BITS);
        self.last = [self.peak, self.last[0]];
        self.peak = self.log;
        settled
    }
}

/// `r/2^k` from [`pack`]'s word. Saturates the value: clamping the exponent would shrink deep views' radii.
fn scaled_radius(word: u32, k: i32) -> f32 {
    let exponent = -((word >> RADIUS_EXPONENT_SHIFT) as i32) - k;
    if word == 0 || exponent < -126 {
        0.0
    } else if exponent >= 60 {
        1e18
    } else {
        let fraction = (word & ((1 << RADIUS_BITS) - 1)) << (23 - RADIUS_BITS);
        f32::from_bits(((exponent + 127) as u32) << 23 | fraction).min(1e18)
    }
}

/// Non-finite values count as escaped whatever the bailout: squaring on would overflow dashu's exponent and panic.
fn escaped(norm_sq: f64, bailout: f32) -> bool {
    norm_sq > bailout as f64 || !norm_sq.is_finite()
}

/// Brent's cycle detection. At a fixed precision a bounded orbit must end up repeating exactly, so the rest of it can
/// be copied instead of computed.
#[derive(Clone, Debug)]
pub(crate) struct Recurrence {
    saved: HpComplex,
    saved_at: usize,
    span: usize,
}

impl Recurrence {
    pub(crate) fn new(z0: &HpComplex) -> Self {
        Self {
            saved: z0.clone(),
            saved_at: 0,
            span: 1,
        }
    }

    /// Feeds `z_n`, in order. Returns the period once a value repeats.
    pub(crate) fn period(&mut self, n: usize, z: &HpComplex) -> Option<usize> {
        if *z == self.saved {
            return Some(n - self.saved_at);
        }
        if n - self.saved_at == self.span {
            self.saved = z.clone();
            self.saved_at = n;
            self.span *= 2;
        }
        None
    }
}

/// How fast the cycle at the end of `values` attracts, in bits per iteration. `None` if it doesn't: rounding can also
/// make an orbit repeat next to a parabolic point.
fn attracting(values: &[OrbitValue], period: usize) -> Option<f64> {
    let log_multiplier: f64 = values[values.len() - period..]
        .iter()
        .map(|&v| {
            let [re, im] = unsplit(v);
            (2.0 * re).hypot(2.0 * im).log2()
        })
        .sum();
    (log_multiplier < 0.0).then_some(-log_multiplier / period as f64)
}

fn repeat_stored((values, tails, smallest): &mut Stored, period: usize, length: usize) {
    let first = values.len() - period.min(values.len());
    let within = smallest.partition_point(|(index, _)| *index < first);
    let cycle = smallest[within..].to_vec();
    for turn in 1..=length.saturating_sub(first) / period.max(1) {
        let later = cycle.iter().map(|(index, z)| (index + turn * period, *z));
        smallest.extend(later.filter(|(index, _)| *index < length));
    }
    repeat_cycle(values, period, length);
    repeat_cycle(tails, period, length);
}

fn repeat_cycle<T: Copy>(values: &mut Vec<T>, period: usize, length: usize) {
    values.reserve_exact(length.saturating_sub(values.len()));
    let start = values.len() - period;
    while values.len() < length {
        let added = (values.len() - start).min(length - values.len());
        values.extend_from_within(start..start + added);
    }
}

/// The iteration `c` escapes at, or `max_iterations`.
pub(crate) fn test_orbit_f64(c_re: f64, c_im: f64, max_iterations: usize, bailout: f64) -> usize {
    orbit_f64(c_re, c_im)
        .take(max_iterations)
        .position(|z| norm_sqr_f64(z) > bailout)
        .unwrap_or(max_iterations)
}

/// Whether a view with half-extents `zoom` is too deep for the direct path, where each pixel has its own f32 `c`.
///
/// Neighbouring pixels have to stay a few ulps apart, so the limit scales with the ulp of the view's largest
/// coordinate. Perturbation is more accurate well before it, but several times slower.
pub(crate) fn needs_perturbation(zoom: (f64, f64), width: usize, center: [f64; 2]) -> bool {
    /// 1e-7 in ulps of `[0.5, 1)`.
    const MARGIN_ULPS: f64 = 1e-7 / (f32::EPSILON as f64 / 2.0);
    let pixel_spacing = (2.0 * zoom.0) / width as f64;
    let magnitude = center[0].abs().max(center[1].abs()) + zoom.0.hypot(zoom.1);
    let ulp = if magnitude > 0.0 {
        (magnitude.log2().floor() - f32::MANTISSA_DIGITS as f64 + 1.0).exp2()
    } else {
        0.0
    };
    pixel_spacing < (MARGIN_ULPS * ulp).max(1e-7)
}

/// `zoom_x` is the view's half-width.
pub fn required_precision_bits(zoom_x: f64) -> usize {
    let log2_zoom = -(zoom_x.ln() / std::f64::consts::LN_2);
    (log2_zoom.max(0.0) as usize).saturating_add(64)
}

/// How many orbit values to reserve at most. The budget can be larger than memory, and most orbits escape early.
const RESERVED: usize = 1 << 20;

pub fn compute_reference_orbit(center: &CBig, max_iterations: usize, bailout: f32, max_delta: f64) -> ReferenceOrbit {
    compute_orbit(center, max_iterations, bailout, None)
        .expect("nothing cancels it")
        .with_bla(max_delta)
}

pub(crate) fn compute_orbit(
    center: &CBig,
    max_iterations: usize,
    bailout: f32,
    cancel: Option<&Cancel>,
) -> Result<ReferenceOrbit, Cancelled> {
    let reserved = max_iterations.saturating_add(1).min(RESERVED);
    let mut stored = (Vec::with_capacity(reserved), Vec::with_capacity(reserved), Vec::new());
    let running = Running::new(HpComplex::new(center, bailout), bailout);
    let end = running.run(&mut stored, max_iterations, cancel)?;
    stored.0.shrink_to_fit();
    stored.1.shrink_to_fit();
    Ok(ReferenceOrbit::of(center, stored, bailout, end, max_iterations))
}

/// One pass of the loop, before any rebase. The pairs are values and exponents: `(w, k)` for `before` and `after`, and
/// `δc` for `d`.
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    pub m: usize,
    pub stride: usize,
    pub row: bool,
    pub rescaled: bool,
    /// Whether `d` held `δc/S` exactly. If not, the pass is always `rescaled`.
    pub d_holds: bool,
    pub before: ([f32; 2], i32),
    pub after: ([f32; 2], i32),
    pub d: ([f32; 2], i32),
}

/// Observes a pixel's loop, for the tools. The renderers use `()`, which compiles away.
pub trait Tally {
    fn pass(&mut self, _pass: &Pass) {}
    fn lookup(&mut self) {}
    fn rebase(&mut self) {}
    /// A jump or a single step of [`crate::jumps`]. `apart` if it needed no reference.
    fn jump(&mut self, _steps: usize, _apart: bool) {}
}

impl Tally for () {}

impl Tally for Vec<Pass> {
    fn pass(&mut self, pass: &Pass) {
        self.push(*pass);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoopTally {
    pub pixels: u64,
    pub iterations: u64,
    pub passes: u64,
    pub lookups: u64,
    pub rescaled: u64,
    pub out_of_range: u64,
    pub rebases: u64,
    /// `runs[j]` counts the runs of `2^j` iterations.
    pub runs: [u64; 32],
    /// LA rows, which are not in `runs`.
    pub rows: u64,
    pub row_iterations: u64,
    /// [`crate::jumps`], which are not in `runs` either.
    pub jumps: u64,
    pub jump_iterations: u64,
    /// Single steps between jumps, without the reference.
    pub single: u64,
}

impl LoopTally {
    /// The iterations actually made; `iterations` counts a pixel that settled early as the whole budget.
    pub fn made(&self) -> u64 {
        let steps = self.passes - self.runs_taken() - self.rows - self.jumps;
        steps + self.covered() + self.row_iterations + self.jump_iterations
    }

    /// The GPU time of these jumps, and of following the reference between them, in exact steps. From timing 78 views.
    pub(crate) fn jump_cost(&self) -> u64 {
        13 * self.jumps + 6 * (self.passes - self.jumps)
    }

    pub fn runs_taken(&self) -> u64 {
        self.runs.iter().sum()
    }

    pub fn covered(&self) -> u64 {
        self.runs.iter().enumerate().map(|(j, runs)| runs << j).sum()
    }
}

impl Tally for LoopTally {
    fn pass(&mut self, pass: &Pass) {
        self.passes += 1;
        self.rescaled += pass.rescaled as u64;
        self.out_of_range += !pass.d_holds as u64;
        if pass.row {
            self.rows += 1;
            self.row_iterations += pass.stride as u64;
        } else if pass.stride > 1 {
            self.runs[pass.stride.ilog2() as usize] += 1;
        }
    }

    fn lookup(&mut self) {
        self.lookups += 1;
    }

    fn rebase(&mut self) {
        self.rebases += 1;
    }

    fn jump(&mut self, steps: usize, apart: bool) {
        self.passes += 1;
        self.single += (steps == 1 && apart) as u64;
        if steps > 1 {
            self.jumps += 1;
            self.jump_iterations += steps as u64;
        }
    }
}

impl LoopTally {
    pub fn merge(mut self, other: &Self) -> Self {
        self.pixels += other.pixels;
        self.iterations += other.iterations;
        self.passes += other.passes;
        self.lookups += other.lookups;
        self.rescaled += other.rescaled;
        self.out_of_range += other.out_of_range;
        self.rebases += other.rebases;
        self.rows += other.rows;
        self.row_iterations += other.row_iterations;
        self.jumps += other.jumps;
        self.jump_iterations += other.jump_iterations;
        self.single += other.single;
        for (mine, theirs) in self.runs.iter_mut().zip(&other.runs) {
            *mine += theirs;
        }
        self
    }
}

/// One pixel's `|z|²` and tally. `rows` makes the loop use the LA table too.
pub fn tally_perturbation(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
    start: Option<Head>,
    rows: bool,
) -> (f32, LoopTally) {
    let mut tally = LoopTally {
        pixels: 1,
        ..LoopTally::default()
    };
    let (norm_sq, n) = if rows {
        let nothing = (&mut (), &mut ());
        iterate_carrying(
            orbit,
            d,
            scale_exponent,
            max_iterations,
            bailout,
            &mut tally,
            nothing,
            orbit.la_table(),
            start,
        )
    } else {
        iterate_tallied(orbit, d, scale_exponent, max_iterations, bailout, &mut tally, start)
    };
    tally.iterations = n as u64;
    (norm_sq, tally)
}

/// [`iterate_carrying`] without shading, stripes or LA rows.
#[inline(always)]
pub fn iterate_tallied<T: Tally>(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
    tally: &mut T,
    start: Option<Head>,
) -> (f32, usize) {
    iterate_carrying(
        orbit,
        d,
        scale_exponent,
        max_iterations,
        bailout,
        tally,
        (&mut (), &mut ()),
        (),
        start,
    )
}

/// Perturbation with rebasing (Zhuoran's method). Returns `|z|²` at the escape, or 0, and the iteration count.
///
/// Must match `perturbation.wgsl` operation for operation, helpers included, because the CPU and the GPU have to agree
/// bit for bit. The rules are in [`crate::float`].
///
/// `z_n = Z_m + δ`, where `m` indexes the reference orbit. If `|z_n| < |δ|`, or the stored orbit runs out, `m` goes
/// back to 0 and `δ` becomes `z_n`, which is exact because `Z_0 = 0`. `δ` is held as `S·w` with `S = 2^k`, because f32
/// has the precision for any depth but not the range. `d` is `δc/S` at the initial `k`, `scale_exponent`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn iterate_carrying<T: Tally, D: Track, S: Stripe, L: Linear>(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
    tally: &mut T,
    (dz, stripes): (&mut D, &mut S),
    linear: L,
    start: Option<Head>,
) -> (f32, usize) {
    let values = &orbit.values;
    let bla = &*orbit.bla;
    let reference = &orbit.reference[..];
    let orbit_len = reference.len();
    // A rebase restarts at Z_0 and then needs Z_1.
    if orbit_len < 2 {
        return (0.0, max_iterations);
    }
    if let Some(head) = start
        && let Some(jumping) = head.jumping
    {
        let (jumps, place) = (jumping.jumps, (d, scale_exponent));
        let orbit = (reference, &orbit.tails[..]);
        if S::ON {
            let (mut slope, mut sums) = (*dz, *stripes);
            let carried = (&mut slope, &mut sums);
            let budget = (max_iterations, bailout);
            if let Some(found) = jumps.run_striped(orbit, head, jumping, place, budget, tally, carried) {
                (*dz, *stripes) = (slope, sums);
                return found;
            }
        } else {
            let budget = (max_iterations, bailout, usize::MAX);
            if let Some(End::Done(size, n)) = jumps.run(orbit, head, jumping, place, budget, tally, dz) {
                return (size, n);
            }
        }
    }

    // `d` is always recomputed from `d0`: rescaled in place, it could underflow and never recover.
    let (d0, k0) = (d, scale_exponent);
    let (mut d_re, mut d_im) = (d[0], d[1]);
    // While `d` is saturated, every pass goes to `rescaled_step`, which reads `d0` and `k0` instead.
    let d0_zero = d0 == [0.0, 0.0];
    let tiny_at = |k: i32| {
        if k0 - k <= DELTA_C_CEILING || d0_zero {
            TINY
        } else {
            OUT_OF_RANGE
        }
    };
    let mut tiny = TINY;
    let (mut w_re, mut w_im) = (0.0f32, 0.0f32);
    let mut k = scale_exponent;
    let (mut m, mut n) = (0usize, 0usize);
    // Updated together with `k` and `m`: `s = 2^k` and `z = Z_m`.
    let mut s = scale_by(1.0, k);
    let mut z = reference[0];
    let watch = orbit.watches_interior();
    let mut contraction = Contraction::new();
    let mut twice_z = ([0.0f32; 2], 0);
    let mut mag_sq = 0.0f32;
    let pins = (L::ON || bla.scaled() || !fixed_scale(k0, bailout)) && bailout <= PINNED_BAILOUT;
    let mut pinned = false;
    // Without a table nothing is gained by leaving the pinned scale, and the GPU's fastest loop never does.
    let alone = !L::ON && bla.levels() == 0;
    let (pin_bits, pinned_least) = if alone {
        (PIN_BITS_ALONE, PINNED_LEAST_ALONE)
    } else {
        (PIN_BITS, PINNED_LEAST)
    };
    let outgrown = |w_sq: f32, k: i32| floor_log2(w_sq) + 2 * k >= 2 * pin_bits;
    // Whether to try LA rows. Off after a climb fails at its first row, until the next rebase.
    let mut armed = true;
    let mut next_start = 0;
    let dc_size = size_of(d0, k0);

    let (mut full_re, mut full_im) = (0.0f32, 0.0f32);
    // Stripe sums need every iteration, so they can't use the head start.
    if let Some(Head { start, u, .. }) = start.filter(|_| !S::ON) {
        let w = start.correction(u);
        (w_re, w_im) = (unpaired(w[0]), unpaired(w[1]));
        k = start.exponent;
        (m, n) = (start.index as usize, start.skip as usize);
        z = reference[m];
        mag_sq = norm_sq(w_re, w_im);
        tiny = tiny_at(k);
        if pins && outgrown(mag_sq, k) {
            w_re = unpaired(scale_by(w_re, k - PINNED));
            w_im = unpaired(scale_by(w_im, k - PINNED));
            k = PINNED;
            tiny = pinned_least;
            mag_sq = norm_sq(w_re, w_im);
            pinned = true;
        }
        (d_re, d_im) = (scale_by(d0[0], k0 - k), scale_by(d0[1], k0 - k));
        s = scale_by(1.0, k);
        (full_re, full_im) = (flush(fma(s, w_re, z[0])), flush(fma(s, w_im, z[1])));
        let doubled = twice([full_re, full_im], values, m, [w_re, w_im], k);
        if D::ON {
            dz.start(start.slope(u), start.exponent - k0);
            dz.at_scaled(doubled.0, doubled.1);
        }
        if watch {
            contraction = Contraction::from(n);
            twice_z = doubled;
        }
    }

    // Invariant: `m + 1 < orbit_len`, so the indexing below is in bounds. The rebase restores it.
    while n < max_iterations {
        // Leaves the escape test a reference value to read.
        let max_stride = (max_iterations - n).min(orbit_len - 1 - m);
        let skip = if pinned {
            None
        } else {
            bla.lookup(m, mag_sq, k, max_stride)
        };
        if m & 1 == 1 && bla.levels > 0 && !pinned {
            tally.lookup();
        }
        let (next_re, next_im, mut stride, exponent) = match skip {
            // δ' = a·δ + b·δc, so w' = a·w + b·d, in units of S·2^exponent.
            Some((stride, c, exponent)) => (
                fma(c[0], w_re, fma(-c[1], w_im, fma(c[2], d_re, -(c[3] * d_im)))),
                fma(c[0], w_im, fma(c[1], w_re, fma(c[2], d_im, c[3] * d_re))),
                stride,
                exponent,
            ),
            // w' = (Z + z)·w + d, because 2·Z·δ + δ² = (Z + z)·δ.
            None => {
                let (t_re, t_im) = (flush(z[0] + full_re), flush(z[1] + full_im));
                (
                    fma(t_re, w_re, fma(-t_im, w_im, d_re)),
                    fma(t_re, w_im, fma(t_im, w_re, d_im)),
                    1,
                    0,
                )
            }
        };
        // An LA row replaces the run or step if it is at least as long. Stripe sums only support BLA runs. Only indices
        // where a row starts are tried, because trying every pass slows exact steps.
        let mut row = None;
        if L::ON && !S::ON && (m >= next_start || m == 0) {
            armed |= m == 0;
            if m == 0 || m > next_start {
                next_start = linear.table().starts.next(m);
            }
            if armed && m == next_start && tiny == TINY {
                let longer_than = skip.map_or(1, |(stride, ..)| stride);
                let (z, w, dc) = (&values[m], ([w_re, w_im], k), (d0, k0));
                match linear.table().pass(z, m, w, dc, dc_size, max_stride, longer_than) {
                    Climb::Taken(taken) => row = Some(taken),
                    Climb::Failed => armed = false,
                    Climb::NoRow | Climb::Shorter => {}
                }
            }
        }
        let (next_re, next_im, exponent) = match row {
            Some(row) => {
                stride = row.stride;
                (row.w[0], row.w[1], row.k - k)
            }
            None => (next_re, next_im, exponent),
        };
        let (before, before_holds) = (([w_re, w_im], k), tiny != OUT_OF_RANGE);
        let rescaled = chebyshev(next_re, next_im) < tiny;
        // Both cases share one branch because a second one slows the shader down.
        if rescaled || exponent != 0 {
            if rescaled {
                ([w_re, w_im], k) = rescaled_step(values[m], [w_re, w_im], k, d0, k0);
                stride = 1;
            } else {
                (w_re, w_im) = (unpaired(next_re), unpaired(next_im));
                k += exponent;
            }
            (d_re, d_im) = (scale_by(d0[0], k0 - k), scale_by(d0[1], k0 - k));
            s = scale_by(1.0, k);
            tiny = tiny_at(k);
            pinned = false;
        } else {
            (w_re, w_im) = (unpaired(next_re), unpaired(next_im));
        }
        tally.pass(&Pass {
            m,
            stride,
            row: row.is_some() && !rescaled,
            rescaled,
            d_holds: before_holds,
            before,
            after: ([w_re, w_im], k),
            d: (d0, k0),
        });
        if watch && n > 0 {
            match (row, skip) {
                (Some(row), _) => {
                    let (f, e) = row_factor(&row, twice_z);
                    contraction.apply(f, e)
                }
                (None, Some((_, c, _))) if stride > 1 => contraction.apply([c[0], c[1]], exponent),
                _ => contraction.apply(twice_z.0, twice_z.1),
            }
        }
        // ∂z/∂c: a row's `A·2·z·u + B`, a run's `a·u + b`, or a step's `2·z·u + 1`.
        if D::ON {
            match (row, skip) {
                (Some(row), _) => dz.row(row.a, row.a_exp, row.b, row.b_exp),
                (None, Some((_, c, _))) if stride > 1 => dz.run([c[0], c[1]], [c[2], c[3]], exponent),
                _ => dz.step(),
            }
        }
        n += stride;
        m += stride;

        // Unscaled, because `z` is well within f32's range near the bailout.
        z = reference[m];
        (full_re, full_im) = (flush(fma(s, w_re, z[0])), flush(fma(s, w_im, z[1])));
        let full_norm_sq = norm_sq(full_re, full_im);
        if D::ON {
            let (doubled, scale) = twice([full_re, full_im], values, m, [w_re, w_im], k);
            dz.at_scaled(doubled, scale);
        }
        if S::ON {
            stripes.pass(m - stride, stride, || {
                if chebyshev(full_re, full_im) >= TINY {
                    [full_re, full_im]
                } else {
                    let zs = reference_over_scale(&values[m], k);
                    [zs[0] + w_re, zs[1] + w_im]
                }
            });
        }
        if full_norm_sq > bailout {
            return (full_norm_sq, n);
        }

        if watch {
            if contraction.settled(n) {
                return (0.0, max_iterations);
            }
            twice_z = twice([full_re, full_im], values, m, [w_re, w_im], k);
        }
        mag_sq = norm_sq(w_re, w_im);
        if m + 1 >= orbit_len || may_rebase(norm_sq(z[0], z[1]), mag_sq, k) {
            let (closer, [sum_re, sum_im], sum_sq) = rebase_test(&values[m], [w_re, w_im], k, mag_sq);
            if m + 1 >= orbit_len || closer {
                (w_re, w_im) = (unpaired(sum_re), unpaired(sum_im));
                mag_sq = sum_sq;
                m = 0;
                z = [0.0, 0.0];
                tally.rebase();
            }
        }

        // Keep |w| near one. A pinned `w` is rescaled only if a rebase made it small enough for the table.
        if (!pinned && needs_rescale(mag_sq)) || (pinned && mag_sq < pinned_least * pinned_least) {
            // Brings |w|² into [½, 2), over several passes if `scale_by` can't move it that far.
            let shift = if mag_sq < f32::MIN_POSITIVE {
                0
            } else {
                (frexp_exponent(mag_sq) >> 1).clamp(-60, 60)
            };
            w_re = unpaired(scale_by(w_re, -shift));
            w_im = unpaired(scale_by(w_im, -shift));
            k += shift;
            (d_re, d_im) = (scale_by(d0[0], k0 - k), scale_by(d0[1], k0 - k));
            s = scale_by(1.0, k);
            tiny = tiny_at(k);
            mag_sq = norm_sq(w_re, w_im);
            pinned = false;
        }
        if pins && !pinned && outgrown(mag_sq, k) {
            w_re = unpaired(scale_by(w_re, k - PINNED));
            w_im = unpaired(scale_by(w_im, k - PINNED));
            k = PINNED;
            (d_re, d_im) = (scale_by(d0[0], k0 - k), scale_by(d0[1], k0 - k));
            s = scale_by(1.0, k);
            tiny = pinned_least;
            mag_sq = norm_sq(w_re, w_im);
            pinned = true;
        }
    }

    (0.0, max_iterations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{RABBIT, Random, SEAHORSE, TableBits, bits, same_orbit, table_bits, tabled};

    fn iterate_perturbation(
        orbit: &ReferenceOrbit,
        d: [f32; 2],
        scale_exponent: i32,
        max_iterations: usize,
        bailout: f32,
    ) -> (f32, usize) {
        iterate_tallied(orbit, d, scale_exponent, max_iterations, bailout, &mut (), None)
    }

    fn make_orbit(center_re: f64, center_im: f64, max_iterations: usize, max_delta: f64) -> ReferenceOrbit {
        compute_reference_orbit(
            &complex_from_f64(center_re, center_im, 128),
            max_iterations,
            4.0,
            max_delta,
        )
    }

    fn entry(table: &BlaTable, level: usize, index: usize) -> ([f64; 4], f64) {
        let (mut offset, mut count) = (0usize, table.level0);
        for _ in 0..level {
            offset += count;
            count /= 2;
        }
        assert!(index < count, "level {level} holds only {count} entries");
        let word = table.radii[offset + index];
        let scale = pow2(coefficient_exponent(word));
        (
            table.coefficients[offset + index].map(|c| c as f64 * scale),
            radius(word),
        )
    }

    fn radius(word: u32) -> f64 {
        if word == 0 {
            return 0.0;
        }
        let fraction = (word & ((1 << RADIUS_BITS) - 1)) as f64 / (1 << RADIUS_BITS) as f64;
        (1.0 + fraction) * pow2(-((word >> RADIUS_EXPONENT_SHIFT) as i32))
    }

    fn word(r: f64) -> u32 {
        pack(&Bla {
            a: [1.0, 0.0],
            b: [1.0, 0.0],
            r,
        })
        .1
    }

    /// `δc` as the renderers pass it: divided by `2^k`, and `k`.
    fn scaled(dc: [f64; 2], extent: f64) -> ([f32; 2], i32) {
        let k = scale_exponent_for(extent);
        (dc.map(|part| (part * pow2(-k)) as f32), k)
    }

    fn iterate(
        orbit: &ReferenceOrbit,
        dc_re: f64,
        dc_im: f64,
        extent: f64,
        max_iterations: usize,
        bailout: f32,
    ) -> (f32, usize) {
        let (d, k) = scaled([dc_re, dc_im], extent);
        iterate_perturbation(orbit, d, k, max_iterations, bailout)
    }

    fn direct_iterate(c_re: f64, c_im: f64, max_iterations: usize, bailout: f64) -> (f64, usize) {
        orbit_f64(c_re, c_im)
            .take(max_iterations)
            .enumerate()
            .map(|(i, z)| (norm_sqr_f64(z), i))
            .find(|&(norm, _)| norm > bailout)
            .unwrap_or((0.0, max_iterations))
    }

    /// The counts must match, except on the boundary, where they may differ by as much as one ULP of `c` makes.
    fn assert_grid_matches_direct(
        orbit: &ReferenceOrbit,
        center_re: f64,
        center_im: f64,
        grid_size: usize,
        dc_half_range: f64,
        max_iter: usize,
        bailout: f32,
    ) {
        for i in 0..grid_size {
            for j in 0..grid_size {
                let dc_re = (i as f64 / (grid_size - 1) as f64 * 2.0 - 1.0) * dc_half_range;
                let dc_im = (j as f64 / (grid_size - 1) as f64 * 2.0 - 1.0) * dc_half_range;
                let (_, pert) = iterate(orbit, dc_re, dc_im, dc_half_range, max_iter, bailout);

                let (c_re, c_im) = (center_re + dc_re, center_im + dc_im);
                let direct = test_orbit_f64(c_re, c_im, max_iter, bailout as f64);
                let ulp = c_re.abs() * f32::EPSILON as f64;
                let nudged = test_orbit_f64(c_re + ulp, c_im, max_iter, bailout as f64);

                let spread = direct.abs_diff(nudged);
                assert!(
                    pert.abs_diff(direct) <= spread,
                    "dc=({dc_re}, {dc_im}): perturbed {pert} vs direct {direct}, \
                     which one f32 ULP of c moves only to {nudged}"
                );
            }
        }
    }

    fn assert_runs_change_no_count(orbit: &ReferenceOrbit, half_range: f64, max_iterations: usize) {
        let exact = orbit.without_bla();
        let grid = 16;
        let dc = |p: usize| (p as f64 / (grid - 1) as f64 * 2.0 - 1.0) * half_range;
        for py in 0..grid {
            for px in 0..grid {
                let run = |orbit| iterate(orbit, dc(px), dc(py), half_range, max_iterations, 65536.0).1;
                assert_eq!(
                    run(orbit),
                    run(&exact),
                    "pixel ({px}, {py}) diverged from the exact loop"
                );
            }
        }
    }

    /// Close enough to `i` for a view of 1e-100 to contain both.
    fn beside_i() -> CBig {
        complex_from_f64(0.0, 1.0, 400) + complex_from_f64(2.5e-101, 1.1e-101, 400)
    }

    #[test]
    fn bla_run_matches_exact_iteration() {
        // Radii are at most about 2·ε·|Z|, so runs survive only in a view smaller than that.
        let max_delta = 1e-24;
        let orbit = make_orbit(-0.75, 0.1, 1000, max_delta);

        let level = 3usize;
        let stride = 2usize << level;
        assert!(orbit.bla.levels() > level, "orbit is too short for a level-{level} run");
        let m = 1 + stride;
        let (c, r) = entry(&orbit.bla, level, 1);
        assert!(r > 0.0, "run should have a usable radius");

        let (dc_re, dc_im) = (3e-25, 5e-25);
        let (start_re, start_im) = (r * 0.5, 0.0);
        let (mut d_re, mut d_im) = (start_re, start_im);
        for v in &orbit.values[m..m + stride] {
            let [z_re, z_im] = unsplit(*v);
            let a_re = 2.0 * z_re + d_re;
            let a_im = 2.0 * z_im + d_im;
            (d_re, d_im) = (a_re * d_re - a_im * d_im + dc_re, a_re * d_im + a_im * d_re + dc_im);
        }

        let a = [c[0], c[1]];
        let b = [c[2], c[3]];
        let ad = cmul(a, [start_re, start_im]);
        let bc = cmul(b, [dc_re, dc_im]);
        let error = (ad[0] + bc[0] - d_re).hypot(ad[1] + bc[1] - d_im);
        let exact = d_re.hypot(d_im);
        assert!(
            error < 1e-6 * exact,
            "linear run should track the exact one over {stride} iterations: error {error}, exact {exact}"
        );
    }

    /// The simple level-by-level build, to check the one-pass build against.
    fn build_by_levels(values: &[OrbitValue], max_delta: f64) -> TableBits {
        let n = values.len().saturating_sub(1);
        let mut level: Vec<Bla> = values[1.min(n)..n]
            .iter()
            .map(|&v| {
                let [z_re, z_im] = unsplit(v);
                usable(Bla {
                    a: [2.0 * z_re, 2.0 * z_im],
                    b: [1.0, 0.0],
                    r: 2.0 * EPSILON * z_re.hypot(z_im),
                })
            })
            .collect();
        let (mut coefficients, mut radii, mut level0, mut levels) = (Vec::new(), Vec::new(), 0, 0);
        loop {
            let merged: Vec<Bla> = level
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| usable(merge(&p[0], &p[1], max_delta)))
                .collect();
            if merged.iter().all(|bla| bla.r == 0.0) {
                break;
            }
            coefficients.extend(merged.iter().map(|e| pack(e).0));
            radii.extend(merged.iter().map(|e| pack(e).1));
            if levels == 0 {
                level0 = merged.len();
            }
            levels += 1;
            level = merged;
        }
        let scaled = radii.iter().any(|&word| word != 0 && coefficient_exponent(word) != 0);
        (bits(&coefficients), radii, level0, levels, scaled)
    }

    #[test]
    fn the_one_pass_table_is_the_level_by_level_one() {
        let cases = [
            (complex_from_f64(-0.75, 0.1, 128), 1000, 1e-24),
            (complex_from_f64(-0.75, 0.1, 128), 1001, 1e-24),
            (complex_from_f64(-0.75, 0.1, 128), 777, 1e-10),
            (complex_from_f64(-0.1, 0.1, 128), 5000, 1e-30),
            (complex_from_f64(-0.1, 0.1, 128), 4097, 1e-30),
            (complex_from_f64(-0.1, 0.1, 128), 4096, 1e-30),
            (complex_from_f64(-0.1, 0.1, 128), 257, 1e-30),
            (complex_from_f64(-0.1, 0.1, 128), 129, 1e-30),
            (complex_from_f64(-0.1, 0.1, 128), 3, 1e-30),
            (complex_from_f64(-0.1, 0.1, 128), 2, 1e-30),
            (complex_from_f64(-0.1, 0.1, 128), 1, 1e-30),
            (complex_from_f64(0.3, 0.5, 128), 300, 1e-30),
            (beside_i(), 8000, 2e-100),
        ];
        for (centre, length, max_delta) in cases {
            let values = compute_reference_orbit(&centre, length, 65536.0, max_delta).values;
            let table = BlaTable::build(&values, max_delta);
            assert_eq!(
                table_bits(&table),
                build_by_levels(&values, max_delta),
                "{length} at {max_delta:e}"
            );
            assert_eq!(table.coefficients.capacity(), table.coefficients.len());
        }
    }

    #[test]
    fn the_one_pass_table_is_the_level_by_level_one_at_every_length() {
        let mut random = Random::new();
        let lengths = (0..700).chain((2..40).flat_map(|blocks| [128 * blocks, 128 * blocks + 1, 128 * blocks + 2]));
        for length in lengths {
            let magnitude = [1e-30, 1e-6, 0.5, 2.0, 1e7][(random.next() % 5) as usize];
            let rarity = [16, 1024, u64::MAX][(random.next() % 3) as usize];
            let values: Vec<OrbitValue> = (0..length)
                .map(|_| {
                    let mut part = || match random.next() % rarity {
                        0 => 0.0,
                        1 => 1e30,
                        2 => 1e-300,
                        _ => (random.unit() - 0.5) * magnitude,
                    };
                    split_pair([part(), part()])
                })
                .collect();
            for max_delta in [1e-40, 1e-25, 1e-12] {
                let table = BlaTable::build(&values, max_delta);
                assert_eq!(
                    table_bits(&table),
                    build_by_levels(&values, max_delta),
                    "length {length}, |Z| ~ {magnitude:e}, δc {max_delta:e}"
                );
            }
        }
    }

    #[test]
    fn bla_radius_shrinks_with_level() {
        let orbit = make_orbit(-0.75, 0.1, 1000, 1e-24);
        // The lookup relies on this: it stops at the first level that fails.
        let mut count = orbit.bla.level0() / 2;
        for level in 1..orbit.bla.levels() {
            for i in 0..count {
                let (_, merged) = entry(&orbit.bla, level, i);
                let (_, half) = entry(&orbit.bla, level - 1, 2 * i);
                assert!(merged <= half, "level {level} entry {i} widened its radius");
            }
            count /= 2;
        }
    }

    #[test]
    fn bla_reaches_deeper_at_smaller_delta() {
        let values: Vec<OrbitValue> = std::iter::once([0.0, 0.0])
            .chain(std::iter::repeat_n([-0.46113, -0.33428], 1499))
            .map(split_pair)
            .collect();
        let longest = |max_delta: f64| {
            let table = BlaTable::build(&values, max_delta);
            let k = scale_exponent_for(max_delta);
            table.lookup(1, 0.0, k, usize::MAX).map_or(0, |(stride, ..)| stride)
        };
        let wide = longest(1e-10);
        let deep = longest(1e-20);
        assert!(deep > wide, "deeper zoom should skip further: wide={wide}, deep={deep}");
    }

    #[test]
    fn a_pixel_escapes_where_direct_iteration_does() {
        // Centre, orbit budget, orbit bailout, view extent; then the pixel's δc, budget and bailout.
        let (inside, outside) = ((-0.5, 0.0), (0.3, 0.0));
        let mut cases = vec![
            (inside, 100, 4.0, 0.01, (0.0, 0.0), 100, 4.0),
            (outside, 100, 4.0, 0.01, (0.0, 0.0), 100, 4.0),
            (outside, 200, 4.0, 0.5, (-0.8, 0.0), 200, 4.0),
            (outside, 20, 4.0, 0.01, (0.0, 0.0), 5, 4.0),
            (inside, 50, 4.0, 0.1, (0.06, 0.06), 50, 4.0),
            (inside, 50, 4.0, 0.01, (0.001, 0.001), 100, 4.0),
        ];
        for dc in [(0.001, 0.001), (-0.005, 0.003), (0.0, 0.008), (0.009, 0.0)] {
            cases.push((inside, 200, 4.0, 0.01, dc, 200, 4.0));
            cases.push((outside, 200, 4.0, 0.01, dc, 200, 4.0));
        }
        for bailout in [4.0, 16.0, 256.0, 65536.0] {
            cases.push((outside, 200, 65536.0, 0.01, (0.0, 0.0), 200, bailout));
            cases.push(((0.3, 0.5), 200, 65536.0, 0.01, (0.0, 0.0), 200, bailout));
        }
        let mut escapes = std::collections::BTreeSet::new();
        for case in cases {
            let (centre, orbit_budget, orbit_bailout, extent, dc, budget, bailout) = case;
            let c = complex_from_f64(centre.0, centre.1, 128);
            let orbit = compute_reference_orbit(&c, orbit_budget, orbit_bailout, extent);
            assert_eq!(
                orbit.escape_iteration(),
                test_orbit_f64(centre.0, centre.1, orbit_budget, orbit_bailout as f64),
                "the reference of {case:?}"
            );
            let (norm, count) = iterate(&orbit, dc.0, dc.1, extent, budget, bailout);
            let (want, direct) = direct_iterate(centre.0 + dc.0, centre.1 + dc.1, budget, bailout as f64);
            assert_eq!(count, direct, "{case:?}");
            assert!(
                (norm as f64 - want).abs() <= 1e-5 * want,
                "{case:?}: |z|² of {norm}, not {want}"
            );
            if direct < budget {
                escapes.insert(direct);
            }
        }
        assert!([12, 13, 14, 15].iter().all(|n| escapes.contains(n)), "{escapes:?}");
    }

    #[test]
    fn an_orbit_holds_its_length_not_its_budget() {
        let escaping = make_orbit(0.3, 0.0, usize::MAX, 0.01);
        assert!(escaping.escape_iteration() < 100);
        assert_eq!(escaping.values.capacity(), escaping.values.len());
        let at_once = make_orbit(3.0, 0.0, usize::MAX / 2, 0.01);
        assert_eq!((at_once.escape_iteration(), at_once.values.capacity()), (1, 2));
        let bounded = make_orbit(-0.5, 0.0, 300, 0.01);
        assert_eq!((bounded.values.len(), bounded.values.capacity()), (300, 300));
    }

    #[test]
    fn escaping_orbit_stores_escaped_value() {
        let orbit = make_orbit(0.3, 0.0, 100, 0.01);
        assert!(orbit.escape_iteration() < 100, "Reference should escape");
        assert_eq!(
            orbit.values.len(),
            orbit.escape_iteration() + 1,
            "Orbit should store Z_0 through Z_escape"
        );
        let [re, im] = unsplit(orbit.values[orbit.escape_iteration()]);
        assert!(re * re + im * im > 4.0, "Last orbit value should be escaped");
    }

    #[test]
    fn grid_perturbation_vs_direct() {
        let center_re = -0.75;
        let center_im = 0.1;
        let orbit = make_orbit(center_re, center_im, 300, 0.1);
        assert_grid_matches_direct(&orbit, center_re, center_im, 11, 0.025, 300, 4.0);
    }

    #[test]
    fn grid_perturbation_vs_direct_escaping_reference() {
        let center_re = -0.75;
        let center_im = 0.15;
        let orbit = make_orbit(center_re, center_im, 200, 0.1);
        assert!(
            orbit.escape_iteration() < 200,
            "Reference should escape (at {})",
            orbit.escape_iteration()
        );
        assert_grid_matches_direct(&orbit, center_re, center_im, 11, 0.025, 200, 4.0);
    }

    #[test]
    fn grid_perturbation_vs_direct_large_dc() {
        let orbit = make_orbit(-0.5, 0.0, 200, 1.0);
        assert_eq!(orbit.escape_iteration(), 200);
        assert_grid_matches_direct(&orbit, -0.5, 0.0, 16, 1.0, 200, 4.0);
    }

    #[test]
    fn bla_matches_exact_loop() {
        let max_delta = 1e-24;
        let orbit = make_orbit(-0.75, 0.1, 500, max_delta);
        let exact = orbit.without_bla();

        let (dc_re, dc_im) = (5e-25, 3e-25);
        let (norm_bla, iter_bla) = iterate(&orbit, dc_re, dc_im, max_delta, 500, 4.0);
        let (norm_exact, iter_exact) = iterate(&exact, dc_re, dc_im, max_delta, 500, 4.0);

        assert_eq!(
            iter_bla, iter_exact,
            "approximated run should not change the escape iteration"
        );
        assert!(
            (norm_bla - norm_exact).abs() <= 0.01 * norm_exact.max(1e-30),
            "approximated run should not change the escape norm: bla={norm_bla}, exact={norm_exact}"
        );
    }

    #[test]
    fn orbit_values_match_direct() {
        let orbit = make_orbit(-0.5, 0.0, 50, 0.01);
        assert_eq!(orbit.values.len(), 50);
        for (i, (&value, direct)) in orbit.values.iter().zip(orbit_f64(-0.5, 0.0)).enumerate() {
            let stored = unsplit(value);
            let error = (stored[0] - direct[0]).hypot(stored[1] - direct[1]);
            assert!(error < 1e-6, "step {i}: stored {stored:?}, direct {direct:?}");
        }
    }

    fn extents(zoom_x: f64) -> (f64, f64) {
        (zoom_x, zoom_x * 1080.0 / 1920.0)
    }

    #[test]
    fn needs_perturbation_threshold() {
        let origin = [0.0, 0.0];
        assert!(
            !needs_perturbation(extents(1.0), 1920, origin),
            "Default zoom should not need perturbation"
        );
        assert!(
            !needs_perturbation(extents(0.01), 1920, origin),
            "Moderate zoom should not need perturbation"
        );
        assert!(
            needs_perturbation(extents(1e-7), 1920, origin),
            "Deep zoom should need perturbation"
        );
        assert!(
            needs_perturbation(extents(1e-10), 1920, origin),
            "Very deep zoom should need perturbation"
        );
    }

    #[test]
    fn needs_perturbation_scales_with_the_ulp() {
        // Fine below |c| = 1 ...
        let zoom = extents(1.1e-7 * 1920.0 / 2.0);
        assert!(!needs_perturbation(zoom, 1920, [-0.75, 0.1]));
        // ... but less than one ulp, 1.19e-7, at |Re c| = 1.75.
        assert!(needs_perturbation(zoom, 1920, [-1.75, 0.0]));
    }

    #[test]
    fn needs_perturbation_measures_the_whole_view() {
        // The view reaches past Im c = 1, where the ulp doubles.
        let zoom = extents(1.05e-7 * 1920.0 / 2.0);
        assert!(needs_perturbation(zoom, 1920, [0.0, 0.9999]));
        assert!(needs_perturbation(zoom, 1920, [-0.9999, 0.0]));
        assert!(!needs_perturbation(zoom, 1920, [0.0, 0.999]));
    }

    /// At this depth the longest runs' coefficients exceed f32's range, so they need their exponents.
    #[test]
    fn bla_grid_matches_exact_loop_at_1e_100() {
        let orbit = compute_reference_orbit(&beside_i(), 8000, 65536.0, 2e-100);
        assert!(orbit.bla.levels() > 0, "the table should have runs to test");
        assert!(
            orbit
                .bla
                .coefficients()
                .iter()
                .flatten()
                .all(|c| c.is_finite() && c.abs() < PLAIN as f32),
            "the stored coefficients are within f32's reach"
        );
        assert!(
            orbit.bla.radii().iter().any(|&word| coefficient_exponent(word) > 126),
            "some runs multiply by more than f32 holds"
        );
        assert!(orbit.bla.scaled());

        assert_runs_change_no_count(&orbit, 1e-100, 8000);
    }

    #[test]
    fn a_tiny_z_is_doubled_on_its_own_scale() {
        let value = split_pair([1.5 * 2f64.powi(-494), -0.75 * 2f64.powi(-497)]);
        let whole = |(twice, scale): ([f32; 2], i32)| [twice[0] as f64 * pow2(scale), twice[1] as f64 * pow2(scale)];
        // S = 2^-560 and w = 2^64·(-1, 1). Z/S is 1.5·2^66, where `reference_over_scale` saturates.
        assert_eq!(reference_over_scale(&value, -560)[0], 1.5 * 2f32.powi(60));
        let got = whole(twice_scaled(value, [-2f32.powi(64), 2f32.powi(64)], -560));
        let want = [
            2.0 * (1.5 * 2f64.powi(-494) - 2f64.powi(-496)),
            2.0 * (-0.75 * 2f64.powi(-497) + 2f64.powi(-496)),
        ];
        assert_eq!(got, want);
        assert_eq!(
            whole(twice_scaled([0.0; 4], [3.0, -1.0], -900)),
            [6.0 * pow2(-900), -2.0 * pow2(-900)]
        );
        assert_eq!(
            whole(twice_scaled(value, [0.0, 0.0], -900)),
            [3.0 * pow2(-494), -1.5 * pow2(-497)]
        );
    }

    /// Compares the f32 loop's `∂z/∂c` with plain f64 perturbation around the same reference.
    #[test]
    fn the_derivative_follows_exact_perturbation_at_depth() {
        let (extent, max_iterations, bailout) = (1e-100, 8000, 65536.0f32);
        let orbit = compute_reference_orbit(&beside_i(), max_iterations, bailout, 2.0 * extent);
        assert!(orbit.bla.levels() > 0);
        let values: Vec<[f64; 2]> = orbit.values.iter().map(|&v| unsplit(v)).collect();
        let exact = |dc: [f64; 2]| {
            let (mut delta, mut u, mut m) = ([0.0f64; 2], [0.0f64; 2], 0usize);
            for n in 1..=max_iterations {
                let z = [values[m][0] + delta[0], values[m][1] + delta[1]];
                u = [
                    2.0 * (z[0] * u[0] - z[1] * u[1]) + 1.0,
                    2.0 * (z[0] * u[1] + z[1] * u[0]),
                ];
                let zr = values[m];
                delta = [
                    2.0 * (zr[0] * delta[0] - zr[1] * delta[1]) + delta[0] * delta[0] - delta[1] * delta[1] + dc[0],
                    2.0 * (zr[0] * delta[1] + zr[1] * delta[0]) + 2.0 * delta[0] * delta[1] + dc[1],
                ];
                m += 1;
                let z = [values[m][0] + delta[0], values[m][1] + delta[1]];
                if z[0].hypot(z[1]).powi(2) > bailout as f64 {
                    return Some((z[0].hypot(z[1]), u[0].hypot(u[1]), n));
                }
                if m + 1 >= values.len() || z[0].hypot(z[1]) < delta[0].hypot(delta[1]) {
                    (delta, m) = (z, 0);
                }
            }
            None
        };
        let (grid, mut errors, mut capped) = (12, Vec::new(), 0);
        for py in 0..grid {
            for px in 0..grid {
                let dc = [
                    (px as f64 / (grid - 1) as f64 * 2.0 - 1.0) * extent,
                    (py as f64 / (grid - 1) as f64 * 2.0 - 1.0) * extent,
                ];
                let (d, k) = scaled(dc, extent);
                let seen = d.map(|part| part as f64 * pow2(k));
                let mut dz = crate::shading::Dzdc::default();
                let (norm_sq, n) = iterate_carrying(
                    &orbit,
                    d,
                    k,
                    max_iterations,
                    bailout,
                    &mut (),
                    (&mut dz, &mut ()),
                    (),
                    None,
                );
                match exact(seen) {
                    Some((z, u, count)) if count == n => {
                        let got = 0.5 * (norm_sq as f64).log2() - dz.log2_magnitude();
                        errors.push((got - (z / u).log2()).abs());
                    }
                    None if n == max_iterations => capped += 1,
                    _ => {}
                }
            }
        }
        errors.sort_by(f64::total_cmp);
        assert!(
            errors.len() > grid * grid * 3 / 4,
            "{} compared, {capped} capped",
            errors.len()
        );
        let (median, worst) = (errors[errors.len() / 2], errors[errors.len() - 1]);
        assert!(median < 1e-4 && worst < 1e-2, "median {median:e}, worst {worst:e}");
    }

    /// The two can differ slightly, because the stored orbit has 24-bit mantissas.
    #[test]
    fn detail_from_the_stored_orbit_matches_detail_from_f64() {
        for (c, max, spacing) in [
            ((0.3, 0.5), 500, 3e-6),
            ((-0.5, 0.0), 500, 3e-6),
            ((0.0, 0.0), 300, 3e-6),
            ((-0.75, 0.05), 200, 3e-6),
            ((-0.75, 0.05), 200, 3e-14),
        ] {
            let orbit = compute_reference_orbit(&complex_from_f64(c.0, c.1, 128), max, 65536.0, 1e-4);
            let stored = orbit.iterations_for_detail(spacing, 65536.0);
            let direct = detail_iterations_f64([c.0, c.1], max, spacing, 65536.0);
            let close = |a: usize, b: usize| a.abs_diff(b) <= 1 + a / 100;
            assert!(
                match (stored, direct) {
                    (
                        DetailIterations::Sufficient(a) | DetailIterations::Escaped(a),
                        DetailIterations::Sufficient(b) | DetailIterations::Escaped(b),
                    )
                    | (DetailIterations::Truncated(a), DetailIterations::Truncated(b)) => close(a, b),
                    (a, b) => a == b,
                },
                "c {c:?} at {spacing:e}: stored {stored:?}, direct {direct:?}"
            );
        }
    }

    #[test]
    fn detail_names_all_three_cases() {
        let detail = |c: (f64, f64), max, spacing| detail_iterations_f64([c.0, c.1], max, spacing, 65536.0);
        let escape = test_orbit_f64(2.0, 2.0, 500, 65536.0);
        assert_eq!(detail((2.0, 2.0), 500, 3e-6), DetailIterations::Escaped(escape));
        assert_eq!(detail((0.0, 0.0), 300, 3e-6), DetailIterations::Bounded);
        // The bands get fine enough before the orbit escapes, at 3088.
        assert!(matches!(detail(SEAHORSE, 5000, 3e-6), DetailIterations::Sufficient(n) if n < 3088));
        assert!(matches!(detail(SEAHORSE, 1000, 3e-14), DetailIterations::Truncated(n) if n > 1000));
        assert_eq!(
            detail_iterations_f64([0.3, 0.5], 10, 0.0, 65536.0),
            DetailIterations::Bounded
        );
        let orbit = make_orbit(0.3, 0.5, 50, 0.01);
        assert_eq!(orbit.iterations_for_detail(f64::NAN, 4.0), DetailIterations::Bounded);
    }

    #[test]
    fn the_detail_profile_is_built_once_and_shared_with_rebuilt_tables() {
        let orbit = make_orbit(-0.75, 0.05, 400, 1e-4);
        assert!(orbit.detail_profile.get().is_none());
        let first = orbit.iterations_for_detail(1e-6, 4.0);
        assert!(orbit.detail_profile.get().is_some());
        assert_eq!(orbit.iterations_for_detail(1e-6, 4.0), first);

        let wider = orbit.with_bla(1e-3);
        assert!(Arc::ptr_eq(&orbit.values, &wider.values));
        assert!(Arc::ptr_eq(&orbit.detail_profile, &wider.detail_profile));
        assert_eq!(wider.bla.max_delta, 1e-3);
        assert_eq!(
            (wider.escape_iteration(), wider.computed_max_iterations),
            (orbit.escape_iteration(), 400)
        );
    }

    #[test]
    fn verdict_covers_every_ending() {
        use Ending::*;
        assert_eq!(verdict(30.0, 10.0, Escaped(7), 8), DetailIterations::Escaped(7));
        assert_eq!(verdict(30.0, 10.0, Attracted, SHORTEST_HOLD), DetailIterations::Bounded);
        assert_eq!(verdict(30.0, 10.0, Attracted, 100), DetailIterations::Truncated(300));
        assert_eq!(verdict(60.0, 30.0, CutShort, 100), DetailIterations::Truncated(200));
        assert_eq!(verdict(60.0, 3.0, CutShort, 100), DetailIterations::Truncated(2000));
        assert_eq!(verdict(25.0, 30.0, CutShort, 100), DetailIterations::Truncated(101));
        assert_eq!(
            verdict(f64::INFINITY, 30.0, CutShort, 100),
            DetailIterations::Truncated(200)
        );
        assert_eq!(verdict(30.0, 0.0, CutShort, 100), DetailIterations::Truncated(200));
    }

    /// `Ok(n)` when the orbit is certified, `Err(Some(n))` when it escapes, `Err(None)` at the limit.
    fn settles(c: (f64, f64), limit: usize) -> Result<usize, Option<usize>> {
        let mut watch = CycleWatch::new();
        for (n, z) in orbit_f64(c.0, c.1).enumerate().skip(1).take(limit) {
            if norm_sqr_f64(z) > 65536.0 {
                return Err(Some(n));
            }
            if watch.step(z).is_some() {
                return Ok(n);
            }
        }
        Err(None)
    }

    #[test]
    fn only_orbits_settling_onto_attracting_cycles_are_certified() {
        for (c, by) in [
            ((0.0, 0.0), 1),
            (RABBIT, 10),
            ((-1.754_877_666_246_693, 0.0), 10),
            ((0.2, 0.0), 30),
            ((0.2499, 0.0), 1 << 14),
            ((-0.74, 0.01), 1000),
            ((-1.2499, 0.0), 1 << 15),
            ((-1.2501, 0.0), 1 << 15),
        ] {
            assert!(
                matches!(settles(c, 1 << 16), Ok(n) if n <= by),
                "{c:?}: {:?}",
                settles(c, 1 << 16)
            );
        }
        for (c, escapes) in [
            (SEAHORSE, Some(3089)),
            ((0.25 + 1e-6, 0.0), Some(3143)),
            ((0.25 + 1e-10, 0.0), None),
            ((-0.75, 1e-5), None),
            ((0.25, 0.0), None),
            ((-0.75, 0.0), None),
            ((-1.401_155_189_092_051, 0.0), None),
            ((0.0, 1.0), None),
        ] {
            assert_eq!(settles(c, 1 << 18), Err(escapes), "{c:?}");
        }
    }

    #[test]
    fn a_reference_settled_onto_its_cycle_is_bounded() {
        let orbit = make_orbit(RABBIT.0, RABBIT.1, 5000, 1e-4);
        assert!(orbit.settling.is_some() && orbit.never_escapes());
        assert_eq!(orbit.iterations_for_detail(1e-12, 4.0), DetailIterations::Bounded);
        let p3: Vec<OrbitValue> = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.0], [0.1, 0.0]]
            .map(split_pair)
            .to_vec();
        assert!(attracting(&p3, 2).is_some());
        let repelling: Vec<OrbitValue> = [[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0]].map(split_pair).to_vec();
        assert!(attracting(&repelling, 2).is_none());
    }

    #[test]
    fn only_a_quickly_settling_reference_is_watched_around() {
        let nucleus = make_orbit(RABBIT.0, RABBIT.1, 5000, 1e-4);
        assert!(nucleus.settling.is_some_and(|rate| rate > 1.0) && nucleus.watches_interior());
        // Near the cusp, where it settles too slowly.
        let slow = make_orbit(0.2499, 0.0, 5000, 1e-4);
        assert!(slow.settling.is_some_and(|rate| rate < 0.05), "{:?}", slow.settling);
        assert!(!slow.watches_interior());
        let escaping = make_orbit(0.3, 0.0, 5000, 1e-4);
        assert!(escaping.settling.is_none() && !escaping.watches_interior());
        assert_eq!(settles_within(1e3), 512.0);
    }

    #[test]
    fn only_sustained_contraction_settles_a_pixel() {
        let run = |factor: &dyn Fn(usize) -> ([f32; 2], i32)| {
            let mut contraction = Contraction::new();
            (1..1 << 16).find(|&n| {
                let (f, e) = factor(n);
                contraction.apply(f, e);
                contraction.settled(n)
            })
        };
        let cycle = |n: usize| {
            if n.is_multiple_of(3) {
                ([0.9, 0.0], 0)
            } else {
                ([1.0, 0.0], 0)
            }
        };
        assert_eq!(run(&cycle), Some(4096));
        // Falls by 2^100 once every 81 iterations and then grows back.
        let dips = |n: usize| match n % 81 {
            0 => ([1.0, 0.0], -100),
            r if r <= 50 => ([1.0, 0.0], 2),
            _ => ([1.0, 0.0], 0),
        };
        assert_eq!(run(&dips), None);
        // Creeping past the cusp at 0.25, where 2z = 1 - 2/n.
        let creep = |n: usize| ([1.0 - 2.0 / (n + 2) as f32, 0.0], 0);
        assert_eq!(run(&creep), None);
        assert_eq!(run(&|_| ([0.0, 0.0], 0)), Some(128));
        let swing = |n: usize| if n < 400 { ([1e6, 0.0], 0) } else { ([1e-6, 0.0], 0) };
        assert!(run(&swing).is_some());
    }

    #[test]
    fn a_merge_through_a_vanished_first_half_asks_the_second() {
        let collapse = |r: f64| Bla {
            a: [0.0, 0.0],
            b: [2.0, 0.0],
            r,
        };
        let next = |r: f64| Bla {
            a: [1.5, 0.0],
            b: [1.0, 0.0],
            r,
        };
        assert_eq!(merge(&collapse(1e-3), &next(1e-2), 1e-3).r, 1e-3);
        assert_eq!(merge(&collapse(1e-3), &next(1e-3), 1e-3).r, 0.0);
        assert_eq!(merge(&collapse(1e-3), &next(0.0), 1e-3).r, 0.0);
    }

    #[test]
    fn a_rescaled_step_carries_terms_past_f32() {
        // In units of 2^-200 every term is below f32's normal range.
        let z = split_pair([2f64.powi(-150), 0.0]);
        let (w, k) = rescaled_step(z, [1.0, 0.0], -200, [1.0, 0.0], -420);
        let value = w[0] as f64 * 2f64.powi(k);
        let exact = 2.0 * 2f64.powi(-150) * 2f64.powi(-200) + 2f64.powi(-400) + 2f64.powi(-420);
        assert!((value / exact - 1.0).abs() < 1e-6, "{value:e} vs {exact:e}");
        assert!((0.25..=4.0).contains(&w[0].abs()));
        assert_eq!(
            rescaled_step([0.0; 4], [0.0, 0.0], -30, [0.0, 0.0], -30),
            ([0.0, 0.0], -30)
        );
    }

    #[test]
    fn an_overflowing_derivative_passes_every_target() {
        let mut derivative = Derivative::new();
        assert_eq!(derivative.step([f64::MAX, 0.0]), 0.0);
        assert_eq!(derivative.step([f64::MAX, 0.0]), f64::INFINITY);

        let values: Vec<OrbitValue> = [[0.0, 0.0], [1e300, 0.0], [1e300, 0.0], [1e300, 0.0]]
            .into_iter()
            .map(split_pair)
            .collect();
        let profile = DetailProfile::new(&values);
        assert_eq!(profile.reached, f64::INFINITY);
        assert_eq!(profile.first_past(1e300, &values), Some(2));
        assert_eq!(profile.first_past(-1.0, &values), Some(0));

        // Grows by 3.8 a step to past f64's range.
        let mut derivative = Derivative::new();
        for _ in 0..1500 {
            derivative.step([1.9, 0.0]);
        }
        // log2 of (3.8^1500 - 1) / 2.8, the sum of the series.
        let want = 1500.0 * 3.8f64.log2() - 2.8f64.log2();
        assert!(derivative.exponent > 1022, "{derivative:?}");
        assert!((derivative.reached - want).abs() < 1e-9, "{derivative:?}, not {want}");
    }

    /// The running maximum after every step.
    fn every_answer(values: &[OrbitValue]) -> Vec<f64> {
        let mut derivative = Derivative::new();
        let mut answers = Vec::new();
        for &value in values {
            answers.push(derivative.step(unsplit(value)));
            if answers[answers.len() - 1].is_infinite() {
                break;
            }
        }
        answers
    }

    #[test]
    fn the_checkpointed_profile_stops_where_every_answer_would() {
        for (c, length) in [
            (SEAHORSE, 3000),
            ((-0.75, 0.05), PROFILE_BLOCK * 7),
            ((0.0, 0.0), PROFILE_BLOCK + 5),
            ((-0.1, 0.1), 10),
        ] {
            let orbit = compute_reference_orbit(&complex_from_f64(c.0, c.1, 128), length, 65536.0, 1e-4);
            let values = &orbit.values;
            let answers = every_answer(values);
            let profile = DetailProfile::new(values);
            assert_eq!(profile.reached, answers.last().copied().unwrap_or(f64::NEG_INFINITY));
            assert_eq!(profile.starts.len(), answers.len().div_ceil(PROFILE_BLOCK));

            let mut targets: Vec<f64> = answers.iter().flat_map(|&a| [a, a.next_down(), a.next_up()]).collect();
            targets.extend([f64::NEG_INFINITY, -1.0, 0.0, 1e9]);
            for target in targets {
                let walked = answers.partition_point(|&reached| reached <= target);
                let expected = (walked < answers.len()).then_some(walked);
                assert_eq!(profile.first_past(target, values), expected, "c {c:?}, target {target}");
            }
        }
        let empty = DetailProfile::new(&[]);
        assert_eq!((empty.reached, empty.first_past(0.0, &[])), (f64::NEG_INFINITY, None));
    }

    #[test]
    fn an_orbit_escapes_where_f64s_does() {
        for c in [(0.3, 0.5), (-0.75, 0.1), (0.26, 0.0), (-2.0, 0.0), (-0.1, 0.1)] {
            let hp = compute_orbit(&complex_from_f64(c.0, c.1, 128), 300, 65536.0, None).unwrap();
            assert_eq!(hp.escape_iteration(), test_orbit_f64(c.0, c.1, 300, 65536.0), "c {c:?}");
        }
    }

    #[test]
    fn an_orbit_too_short_to_rebase_on_draws_nothing() {
        let orbit = make_orbit(0.3, 0.5, 0, 0.01);
        assert!(orbit.values.len() < 2);
        assert_eq!(iterate(&orbit, 1e-3, 1e-3, 0.01, 100, 4.0), (0.0, 100));
    }

    #[test]
    fn the_table_accessors_describe_its_levels() {
        let orbit = make_orbit(-0.75, 0.1, 1000, 1e-24);
        let table = &orbit.bla;
        assert!(table.levels() > 1);
        assert!(!table.scaled() && !BlaTable::build(&[], 1e-24).scaled());
        let entries: usize = (0..table.levels()).map(|level| table.level0() >> level).sum();
        assert_eq!(table.coefficients().len(), entries);
        assert_eq!(table.radii().len(), entries);
        assert!(table.lookup(1 + 2 * table.level0(), 0.0, 0, usize::MAX).is_none());
        assert!(table.lookup(0, 0.0, 0, usize::MAX).is_none());
    }

    #[test]
    fn scale_mantissa_is_scale_by_for_stored_values() {
        let mut mantissas = vec![0.0f32, 1.0, 1.5, 2.0, 1.0 + f32::EPSILON, 2.0 - f32::EPSILON];
        mantissas.extend(mantissas.clone().iter().map(|m| -m));
        mantissas.extend([1e-3f64, 0.7, 3.9e-39, 1.17e-38, 2.35e-38].map(|v| split(v).0));
        for exponent in -200..80 {
            for &m in &mantissas {
                assert_eq!(scale_mantissa(m, exponent), scale_by(m, exponent), "{m} * 2^{exponent}");
            }
        }
        for v in [
            5e-324f64,
            3e-310,
            1.5 * 2f64.powi(-1021),
            1e-300,
            3e-39,
            1.1754943e-38,
            0.999_999_999_999,
            1.0,
            2.0 - 1e-16,
            7.5,
            -3.3e5,
        ] {
            let (m, e) = split(v);
            assert!((1.0..=2.0).contains(&m.abs()), "{v}: {m}");
            let whole = unsplit([m, e, 0.0, 0.0])[0];
            assert!((whole - v).abs() <= v.abs() * 2f64.powi(-24), "{v}: {whole}");
        }
    }

    #[test]
    fn unpaired_is_the_identity() {
        for bits in [
            0u32,
            0x8000_0000,
            1,
            0x807F_FFFF,
            0x3F80_0001,
            0x7F7F_FFFF,
            0xFF80_0000,
            0x7FC0_1234,
            0xFFA0_0001,
        ] {
            assert_eq!(unpaired(f32::from_bits(bits)).to_bits(), bits, "{bits:#x}");
        }
    }

    #[test]
    fn the_rebase_gate_skips_only_tests_that_fail() {
        let mut random = Random::new();
        let (mut skipped, mut fired) = (0, 0);
        for _ in 0..1_000_000 {
            // `|w|` is usually close to `Z/S`, where the answer turns.
            let e = random.below(88) - 80;
            let over = random.below(220) - 150;
            let k = e - over;
            let w_exponent = if random.below(4) == 0 {
                random.below(260) - 150
            } else {
                over + random.below(10) - 7
            };
            let mut part = |exponent: i32| {
                let bits = random.next();
                let mantissa = 1.0 + (bits >> 40) as f32 / (1u64 << 24) as f32;
                let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
                match bits >> 1 & 15 {
                    0 => (0.0, 0),
                    1 => (sign * mantissa, exponent - 30),
                    _ => (sign * mantissa, exponent),
                }
            };
            let ((re_m, re_e), (im_m, im_e)) = (part(e), part(e));
            let value = [re_m, re_e as f32, im_m, im_e as f32];
            let ((w_re, w_re_e), (w_im, w_im_e)) = (part(w_exponent), part(w_exponent));
            let w = [scale_by(w_re, w_re_e), scale_by(w_im, w_im_e)];

            let z = reference_value(&value);
            let w_sq = norm_sq(w[0], w[1]);
            let (rebases, ..) = rebase_test(&value, w, k, w_sq);
            if !may_rebase(norm_sq(z[0], z[1]), w_sq, k) {
                assert!(!rebases, "Z {value:?} at k = {k}, w {w:?}");
                skipped += 1;
            }
            fired += rebases as usize;
        }
        assert!(fired > 10_000 && skipped > 200_000, "{fired} fired, {skipped} skipped");
    }

    /// Compares with the same test in f64, which doesn't saturate. They may differ only where the two sides nearly tie.
    #[test]
    fn the_rebase_test_holds_where_z_over_s_saturates() {
        let mut random = Random::new();
        let (mut shifted, mut fired, mut saturated_wrongly) = (0, 0, 0);
        for _ in 0..1_000_000 {
            let w_exponent = random.below(63);
            let over = if random.below(2) == 0 {
                random.below(400) - 100
            } else {
                w_exponent + random.below(5) - 2
            };
            let e = random.below(88) - 80;
            let k = e - over;
            let mut part = |exponent: i32| {
                let bits = random.next();
                let mantissa = 1.0 + (bits >> 40) as f64 / (1u64 << 24) as f64;
                let sign = if bits & 1 == 0 { 1.0 } else { -1.0 };
                if bits >> 1 & 15 == 0 {
                    0.0
                } else {
                    sign * mantissa * pow2(exponent)
                }
            };
            let (z_re, z_im) = (part(e), part(e));
            let value = split_pair([z_re, z_im]);
            let w = [part(w_exponent) as f32, part(w_exponent) as f32];
            let w_sq = norm_sq(w[0], w[1]);
            let (closer, sum, sum_sq) = rebase_test(&value, w, k, w_sq);
            assert_eq!(sum_sq, norm_sq(sum[0], sum[1]));

            let [z_re, z_im] = unsplit(value);
            let exact = [z_re * pow2(-k) + w[0] as f64, z_im * pow2(-k) + w[1] as f64];
            let (exact_sq, w_sq64) = (
                exact[0].hypot(exact[1]).powi(2),
                (w[0] as f64).hypot(w[1] as f64).powi(2),
            );
            if (exact_sq - w_sq64).abs() > 1e-5 * w_sq64 {
                assert_eq!(closer, exact_sq < w_sq64, "Z {value:?} at k = {k}, w {w:?}");
            }
            if closer {
                let error = (sum[0] as f64 - exact[0]).hypot(sum[1] as f64 - exact[1]);
                assert!(
                    error <= 1e-6 * w_sq64.sqrt(),
                    "Z {value:?} at k = {k}, w {w:?}: {sum:?}"
                );
            }
            // The test without the shift, which saturation breaks.
            let zs = reference_over_scale(&value, k);
            let unscaled = norm_sq(zs[0] + w[0], zs[1] + w[1]) < w_sq;
            saturated_wrongly += (unscaled && exact_sq > (1.0 + 1e-5) * w_sq64) as usize;
            shifted += (rebase_shift(w_sq) > 0) as usize;
            fired += closer as usize;
        }
        assert!(
            saturated_wrongly > 1000 && shifted > 100_000 && fired > 100_000,
            "{saturated_wrongly} saturated wrongly, {shifted} shifted, {fired} fired"
        );
    }

    /// Regression test: a long run left these pixels' `w` at `2^60`, the rebase test wrongly passed, and they were
    /// drawn inside the set.
    #[test]
    fn a_long_run_rebases_no_pixel_beside_a_deep_minibrot_onto_zero() {
        let m = tabled("minibrot60", 320, 180);
        let orbit = m.active_orbit().expect("drawn by perturbation").clone();
        let exact = orbit.without_bla();
        let basis = m.perturbation_basis();
        let mut tally = LoopTally::default();
        for x in 158..173 {
            let d = basis.at(x as f32 + 0.5, 12.5);
            let (_, with) = iterate_tallied(
                &orbit,
                d,
                basis.scale_exponent,
                m.max_iterations,
                m.bailout,
                &mut tally,
                None,
            );
            let (_, without) = iterate_perturbation(&exact, d, basis.scale_exponent, m.max_iterations, m.bailout);
            assert!(without < 4300, "pixel {x} escapes at {without}");
            assert!(
                with.abs_diff(without) <= 8,
                "pixel {x}: {with} with the table, {without} without"
            );
        }
        assert!(tally.runs[5..].iter().sum::<u64>() > 0, "{:?}", tally.runs);
    }

    #[test]
    fn the_shaders_constants_are_these() {
        let shaders = std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../gpu/src")).unwrap();
        let source: String = shaders
            .map(|file| file.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "wgsl"))
            .map(|path| std::fs::read_to_string(path).unwrap())
            .collect();
        let constant = |name: &str| -> f64 {
            let of = |line: &'_ str| -> Option<String> {
                let line = line.strip_prefix("const ")?.strip_prefix(name)?.strip_prefix(": ")?;
                Some(line.split(';').next()?.to_string())
            };
            let line = source
                .lines()
                .find_map(of)
                .unwrap_or_else(|| panic!("no shader has {name}"));
            match line.split_once(" = ").unwrap() {
                ("f32", value) => value.parse::<f32>().unwrap().into(),
                ("i32", value) => value.parse::<i32>().unwrap().into(),
                ("u32", value) => {
                    let value = value.strip_suffix('u').unwrap();
                    match value.strip_prefix("0x") {
                        Some(digits) => u32::from_str_radix(digits, 16).unwrap().into(),
                        None => value.parse::<u32>().unwrap().into(),
                    }
                }
                (kind, _) => panic!("{name} is of type {kind}"),
            }
        };
        for (name, want) in [
            ("TINY", f64::from(TINY)),
            ("OUT_OF_RANGE", f64::from(OUT_OF_RANGE)),
            ("PINNED", f64::from(PINNED)),
            ("PIN_BITS", f64::from(PIN_BITS)),
            ("PINNED_LEAST", f64::from(PINNED_LEAST)),
            ("PINNED_BAILOUT", f64::from(PINNED_BAILOUT)),
            ("CONTRACTION_BITS", f64::from(CONTRACTION_BITS)),
            ("CONTRACTION_START", CONTRACTION_START as f64),
            ("NO_PEAK", f64::from(NO_PEAK)),
            ("NO_ROW", f64::from(crate::la::NONE)),
            ("STRIPE_TERM_FLOOR", f64::from(crate::stripes::TERM_FLOOR)),
        ] {
            assert_eq!(constant(name), want, "{name}");
        }
    }

    #[test]
    fn the_rescale_test_on_bits_is_the_test_on_values() {
        let by_value = |w_sq: f32| w_sq > 1e12 || (f32::MIN_POSITIVE..1e-12).contains(&w_sq);
        let edges = [0.0, f32::MIN_POSITIVE, 1e-12, 1e12, f32::INFINITY, f32::NAN].map(f32::to_bits);
        let around = edges
            .iter()
            .flat_map(|&b| [b.wrapping_sub(1), b, b + 1].map(|b| [b, b | 1 << 31]));
        let spread = (0..u32::MAX / 4099).map(|i| i * 4099);
        for bits in around.flatten().chain(spread) {
            let w_sq = f32::from_bits(bits);
            assert_eq!(needs_rescale(w_sq), by_value(w_sq), "{w_sq:e} ({bits:#x})");
        }
    }

    #[test]
    fn scaled_radius_saturates_the_value_not_the_exponent() {
        // 1e-40 · 2^200 is far past any |w|, so the run applies. Clamping the exponent would reject it.
        assert_eq!(scaled_radius(word(1e-40), -200), 1e18);
        assert_eq!(scaled_radius(word(0.75), -3), 6.0);
        assert_eq!(scaled_radius(word(0.0), -900), 0.0);
        assert_eq!(
            scaled_radius(word(1e-300), -990),
            (radius(word(1e-300)) * 2f64.powi(990)) as f32
        );
        assert_eq!(scaled_radius(word(1e-300), -800), 0.0);
        assert_eq!(scaled_radius(word(0.5), 126), 0.0);
        assert_eq!(scaled_radius(word(0.5), 125), f32::MIN_POSITIVE);
        assert_eq!(scaled_radius(word(0.5), -61), 1e18);
        assert_eq!(scaled_radius(word(0.5), -60), 2f32.powi(59));
        assert_eq!(scaled_radius(word(0.99), -60), 1e18);
    }

    #[test]
    fn a_packed_run_keeps_its_radius_and_its_coefficients_exponent() {
        for (a, b, r) in [
            ([2.5, -1.0], [1.0, 0.0], 3e-8),
            ([3e200, 1e199], [-2e190, 7.0], 1e-290),
            ([1e-30, 0.0], [0.5, -0.25], 0.7),
            ([-1.0, 1.0], [1e-50, 0.0], 2.3e-308),
            ([1e-20, 0.0], [3e-21, -1e-22], 1e-9),
        ] {
            let (coefficients, word) = pack(&Bla { a, b, r });
            assert_ne!(word, 0);
            let stored = radius(word);
            assert!(stored <= r && stored > r * (1.0 - 2f64.powi(-10)), "{r:e}: {stored:e}");
            let scale = pow2(coefficient_exponent(word));
            for (c, want) in coefficients.iter().zip([a[0], a[1], b[0], b[1]]) {
                let tolerance = (want.abs() * 2f64.powi(-24)).max(scale * 2f64.powi(-126));
                assert!(
                    (*c as f64 * scale - want).abs() <= tolerance,
                    "{want:e}: {c} · {scale:e}"
                );
            }
            let largest = coefficients.iter().fold(0.0f32, |m, c| m.max(c.abs()));
            match coefficient_exponent(word) {
                0 => assert!(largest < PLAIN as f32 && largest >= 1.0 / PLAIN as f32),
                _ => assert!((1.0..2.0).contains(&largest)),
            }
        }
        assert_eq!(radius(word(1.0)), radius(word(5.0)));
        assert!(radius(word(1.0)) < 1.0 && radius(word(1.0)) > 0.999);
        assert_eq!(word(0.0), 0);
        // Rounding has to keep the order, which the lookup's early exit relies on.
        let radii = [1e-9, 1.0001e-9, 1.001e-9, 2e-9, 3.9e-9, 4e-9];
        for pair in radii.windows(2) {
            assert!(radius(word(pair[0])) <= radius(word(pair[1])));
        }
    }

    #[test]
    fn only_runs_f64_can_carry_are_usable() {
        let run = |a: f64, b: f64, r: f64| {
            usable(Bla {
                a: [a, 0.0],
                b: [b, 0.0],
                r,
            })
            .r
        };
        assert_eq!(run(2.0, 1.0, 1e-8), 1e-8);
        assert_eq!(run(1e300, 1e290, 1e-300), 1e-300);
        assert_eq!(run(f64::INFINITY, 1.0, 1e-8), 0.0);
        assert_eq!(run(f64::NAN, 1.0, 1e-8), 0.0);
        assert_eq!(run(2f64.powi(1023), 1.0, 1e-8), 0.0);
        assert_eq!(run(1e-310, 1e-310, 1e-8), 0.0);
        assert_eq!(run(2.0, 1.0, 1e-310), 0.0);
    }

    fn synthetic(values: &[[f64; 2]], max_delta: f64) -> ReferenceOrbit {
        let mut stored = Stored::default();
        values.iter().for_each(|z| store(&mut stored, *z));
        let budget = values.len();
        ReferenceOrbit::of(
            &complex_from_f64(0.0, 0.0, 64),
            stored,
            4.0,
            (Ended::Cycled(budget), None),
            budget,
        )
        .with_bla(max_delta)
    }

    /// The run of four leaves `k` so far below `k0` that `d` saturates, so the next step has to take `δc` from `d0`.
    #[test]
    fn a_scale_far_below_the_start_steps_with_dc_whole() {
        let mut values = vec![[0.0, 0.0], [2f64.powi(-100), 0.0]];
        values.extend([[-0.5, 0.0]; 3]);
        values.extend([[0.25, 0.0]; 5]);
        let orbit = synthetic(&values, 2f64.powi(-129));
        assert_eq!(
            orbit.bla.lookup(1, 1.0, -130, 6).map(|(s, _, e)| (s, e)),
            Some((4, -99))
        );
        let mut passes: Vec<Pass> = Vec::new();
        iterate_tallied(&orbit, [1.0, 0.0], -130, 7, 4.0, &mut passes, None);
        let strides: Vec<_> = passes.iter().map(|p| (p.m, p.stride, p.rescaled, p.d_holds)).collect();
        assert_eq!(
            strides,
            [
                (0, 1, false, true),
                (1, 4, false, true),
                (5, 1, true, false),
                (6, 1, false, true)
            ]
        );
        let ([w, _], k) = passes[3].after;
        assert_eq!(w as f64 * 2f64.powi(k), 1.5 * 2f64.powi(-130));
        let mut passes: Vec<Pass> = Vec::new();
        iterate_tallied(&orbit, [0.0, 0.0], -130, 7, 4.0, &mut passes, None);
        assert!(passes.iter().all(|p| p.d_holds));
    }

    #[test]
    fn a_run_past_f32s_range_lands_where_the_exact_loop_does() {
        let values: Vec<[f64; 2]> = std::iter::once([0.0, 0.0])
            .chain(std::iter::repeat_n([1.9, 0.0], 200))
            .collect();
        let max_delta = 1e-60;
        let orbit = synthetic(&values, max_delta);
        let exact = orbit.without_bla();
        let k = scale_exponent_for(max_delta);
        let (stride, c, exponent) = orbit.bla.lookup(1, 1.0, k, usize::MAX).unwrap();
        assert!(stride >= 32 && exponent > 60, "stride {stride}, exponent {exponent}");
        assert!(c.iter().all(|c| c.abs() <= 2.0));
        let mut tally = LoopTally::default();
        let d = [0.3, -0.2];
        let with = iterate_tallied(&orbit, d, k, 150, 65536.0, &mut tally, None);
        let without = iterate_perturbation(&exact, d, k, 150, 65536.0);
        assert_eq!(with.1, without.1);
        assert!((with.0 - without.0).abs() <= 1e-5 * without.0);
        assert!(tally.runs[5..].iter().sum::<u64>() > 0, "{:?}", tally.runs);
        assert!(tally.passes < 50, "{} passes", tally.passes);
    }

    #[test]
    fn every_level_starts_one_past_the_critical_point() {
        let orbit = make_orbit(-0.75, 0.1, 1000, 1e-24);
        let table = &orbit.bla;
        let k = scale_exponent_for(1e-24);
        let (stride, ..) = table.lookup(1, 0.25, k, usize::MAX).unwrap();
        assert_eq!(stride, 2 << (table.levels() - 1));
        assert!(table.lookup(0, 0.25, k, usize::MAX).is_none());
        assert!(table.lookup(2, 0.25, k, usize::MAX).is_none());
        assert_eq!(table.lookup(5, 0.25, k, usize::MAX).unwrap().0, 4);
        // Every radius's square underflows at this scale, so not even `w = 0` takes a run, as on the GPU.
        assert!(table.lookup(1, 0.0, 70, usize::MAX).is_none());
        assert!(table.lookup(1, 0.0, k, usize::MAX).is_some());
    }

    #[test]
    fn a_tally_counts_every_pass_of_the_loop() {
        let orbit = make_orbit(-0.75, 0.1, 1000, 1e-24);
        let (d, k) = scaled([5e-25, 3e-25], 1e-24);
        let (_, tally) = tally_perturbation(&orbit, d, k, 1000, 4.0, None, false);
        let runs = tally.runs_taken();
        assert_eq!(tally.pixels, 1);
        assert_eq!(tally.iterations, iterate_perturbation(&orbit, d, k, 1000, 4.0).1 as u64);
        assert_eq!(tally.made(), tally.iterations);
        assert!(runs > 0 && tally.lookups >= runs);
        let twice = tally.merge(&tally);
        assert_eq!(
            (twice.pixels, twice.passes, twice.runs),
            (2, 2 * tally.passes, tally.runs.map(|n| 2 * n))
        );
        assert_eq!((twice.rebases, twice.rescaled), (2 * tally.rebases, 2 * tally.rescaled));
    }

    #[test]
    fn bla_grid_matches_exact_loop_at_deep_zoom() {
        let max_iterations = 2000;
        let max_delta = 3e-20;
        let orbit = make_orbit(-0.6748093390464783, -0.4372471585273743, max_iterations, max_delta);

        assert_runs_change_no_count(&orbit, max_delta, max_iterations);
    }

    /// The orbit without cycle detection.
    fn every_value(center: &CBig, max_iterations: usize, bailout: f32) -> (Vec<OrbitValue>, usize) {
        let c = HpComplex::new(center, bailout);
        let mut z = c.zero();
        let mut values = vec![split_pair([0.0, 0.0])];
        for i in 0..max_iterations {
            z.square_add(&c);
            let parts = z.to_f64_parts();
            if norm_sqr_f64(parts) > bailout as f64 {
                values.push(split_pair(parts));
                return (values, i + 1);
            }
            if i + 1 < max_iterations {
                values.push(split_pair(parts));
            }
        }
        (values, max_iterations)
    }

    #[test]
    fn an_extended_orbit_is_the_one_computed_at_the_larger_budget() {
        let ran: fn(&Ended) -> bool = |ended| matches!(ended, Ended::Ran(_));
        for ((re, im), precision, ended) in [
            ((0.2499, 0.0), 400, ran),
            (SEAHORSE, 200, ran),
            ((-1.754877666246693, 0.0), 90, |ended| matches!(ended, Ended::Cycled(_))),
            ((0.5, 0.5), 200, |ended| matches!(ended, Ended::Escaped)),
        ] {
            let center = complex_from_f64(re, im, precision);
            let short = compute_reference_orbit(&center, 2000, 65536.0, 1e-20);
            assert!(ended(&short.ended), "{re}+{im}i");
            let extend = |orbit: &ReferenceOrbit, budget| orbit.extended(budget, None).unwrap().with_bla(1e-20);
            let extended = extend(&extend(&short, 5000), 9000);
            let computed = compute_reference_orbit(&center, 9000, 65536.0, 1e-20);
            assert!(same_orbit(&extended, &computed), "{re}+{im}i");
            let kind = std::mem::discriminant::<Ended>;
            assert_eq!(kind(&extended.ended), kind(&computed.ended));
            if matches!(short.ended, Ended::Escaped) {
                assert!(Arc::ptr_eq(&extended.values, &short.values));
                let wider = short.extended(9000, None).unwrap().with_bla(1e-10);
                assert!(Arc::ptr_eq(&wider.values, &short.values));
                assert!(same_orbit(
                    &wider,
                    &compute_reference_orbit(&center, 9000, 65536.0, 1e-10)
                ));
            }
        }
        let orbit = make_orbit(0.2499, 0.0, 300, 1e-20);
        assert_eq!(orbit.extended(100, None).unwrap().computed_max_iterations, 300);
    }

    #[test]
    fn a_cancelled_orbit_gives_nothing() {
        // Near the cusp, so the orbit neither escapes nor repeats within the budget.
        let center = complex_from_f64(0.2499, 0.0, 400);
        let cancel = Cancel::new();
        let budget = 4 * CANCEL_STEPS;
        let orbit = compute_orbit(&center, budget, 65536.0, Some(&cancel)).unwrap();
        assert_eq!(
            orbit.values,
            compute_reference_orbit(&center, budget, 65536.0, 1e-20).values
        );
        let short = compute_reference_orbit(&center, CANCEL_STEPS + 1, 65536.0, 1e-20);

        cancel.cancel();
        assert!(compute_orbit(&center, budget, 65536.0, Some(&cancel)).is_err());
        assert!(short.extended(budget, Some(&cancel)).is_err());
        // It stops at the next multiple of `CANCEL_STEPS`.
        let Ended::Ran(running) = &short.ended else {
            panic!("the orbit crawls on past its budget")
        };
        let mut stored = short.stored();
        let run = Running::clone(running).run(&mut stored, budget, Some(&cancel));
        assert!(run.is_err());
        assert_eq!((stored.0.len(), stored.1.len()), (2 * CANCEL_STEPS, 2 * CANCEL_STEPS));
    }

    #[test]
    fn a_cycling_orbit_is_filled_in_exactly() {
        let max_iterations = 30_000;
        let cases = [
            // The period-3 nucleus.
            (-1.754877666246693, 0.0, 90, false),
            // Settles slowly, with a multiplier of 0.98.
            (0.2499, 0.0, 400, false),
            (-1.2, 0.0, 1060, false),
            (-0.11, 0.67, 400, false),
            // Escapes at once, escapes late, and `i`, whose orbit is preperiodic.
            (0.5, 0.5, 200, true),
            (SEAHORSE.0, SEAHORSE.1, 200, true),
            (0.0, 1.0, 400, false),
        ];
        for (re, im, precision, escapes) in cases {
            let center = complex_from_f64(re, im, precision);
            let orbit = compute_reference_orbit(&center, max_iterations, 65536.0, 1e-20);
            let (values, escape) = every_value(&center, max_iterations, 65536.0);
            assert_eq!(escape < max_iterations, escapes, "{re}+{im}i escapes at {escape}");
            assert_eq!(bits(&orbit.values), bits(&values), "{re}+{im}i at {precision} bits");
            assert_eq!(orbit.escape_iteration(), escape);

            assert_eq!(table_bits(&orbit.bla), table_bits(&BlaTable::build(&values, 1e-20)));
            let profile = |v: &[OrbitValue]| {
                let p = DetailProfile::new(v);
                let answers = p.starts.iter().map(|start| start.reached).chain([p.reached]);
                answers.map(f64::to_bits).collect::<Vec<_>>()
            };
            assert_eq!(profile(&orbit.values), profile(&values));
        }
    }

    /// A bailout this large doesn't fit fixed point, so the orbit is computed in dashu.
    #[test]
    fn a_cycling_orbit_is_filled_in_exactly_in_dashu() {
        let bailout = 1e30;
        for (re, im, precision, escapes) in [(-1.754877666246693, 0.0, 90, false), (0.5, 0.5, 200, true)] {
            let center = complex_from_f64(re, im, precision);
            assert!(matches!(HpComplex::new(&center, bailout), HpComplex::Big(_)));
            let orbit = compute_reference_orbit(&center, 5000, bailout, 1e-20);
            let (values, escape) = every_value(&center, 5000, bailout);
            assert_eq!(escape < 5000, escapes);
            assert_eq!(*orbit.values, values, "{re}+{im}i");
            assert_eq!(orbit.escape_iteration(), escape);
        }
    }

    #[test]
    fn recurrence_finds_the_period_once_inside_the_cycle() {
        let value = |v: f64| HpComplex::new(&complex_from_f64(v, 0.0, 64), 65536.0);
        // 9, 8, 7, then 1, 2, 3 repeating.
        let orbit = |n: usize| value(if n < 3 { 9.0 - n as f64 } else { (n % 3 + 1) as f64 });
        let mut recurrence = Recurrence::new(&orbit(0));
        let found = (1..100).find_map(|n| recurrence.period(n, &orbit(n)).map(|p| (n, p)));
        let (n, period) = found.unwrap();
        assert_eq!(period, 3);
        assert!((6..3 + 2 * 8).contains(&n), "found at {n}");

        let mut values = vec![[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]];
        repeat_cycle(&mut values, 2, 6);
        assert_eq!(
            values.iter().map(|v| v[0]).collect::<Vec<_>>(),
            [1.0, 2.0, 3.0, 2.0, 3.0, 2.0]
        );
    }

    #[test]
    fn an_orbit_past_f64s_range_escapes_whatever_the_bailout() {
        let center = complex_from_f64(0.5, 0.5, 128);
        for bailout in [f32::INFINITY, f32::NAN] {
            let orbit = compute_reference_orbit(&center, 1000, bailout, 1e-20);
            assert!(orbit.escape_iteration() < 20, "{bailout}: {}", orbit.escape_iteration());
        }
    }

    #[test]
    fn one_scale_serves_the_shallower_views() {
        for (exponent, bailout, fixed) in [
            (1, 4.0, true),
            (-24, 65536.0, true),
            (-90, 65536.0, true),
            (-91, 65536.0, false),
            (-1000, 4.0, false),
            (-1, 1e18, true),
            (-24, 1e18, false),
        ] {
            assert_eq!(fixed_scale(exponent, bailout), fixed, "2^{exponent}, bailout {bailout}");
        }
    }
}
